#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/launch.h"

#include <nlohmann/json.hpp>

namespace shifter_native::models::qwen4_moe {

const Blas& Program::Impl::blas_on() {
    const cudaStream_t stream = context.stream();
    if (stream == blas.stream()) return blas;
    if (stream == auxiliary_blas.stream()) return auxiliary_blas;
    auto& handle = stream_blas[stream];
    if (!handle) handle = std::make_unique<Blas>(stream, std::size_t(4) << 20);
    return *handle;
}

void Program::Impl::reserve_workspace(int columns) {
    if (!elastic_work.size()) return;
    const int floor = std::max(1, sequences * (mtp_depth + 1));
    const auto required = std::min(elastic_work.size(), workspace_bytes(geometry, context_size, std::max(columns, floor), sequences, mtp_depth,
        tuning.workspace_output_rows ? tuning.workspace_output_rows : chunk));
    if (required == work_slice) return;
    context.synchronize();
    const bool wide = columns > floor;
    if (wide && weights.residency().cold_cache_enabled()) weights.residency().lend_cold_cache();
    const auto growth = elastic_work.growth(required);
    if (growth > device_available() && !warming && expert_device_bytes) rebudget(false, growth, true);
    if (const auto free = device_available(); growth > free)
        throw LowMemory("Qwen4 prefill workspace", growth - free);
    elastic_work.ensure(required, context.stream());
    elastic_work.trim(required);
    work = MemoryArena(elastic_work.span().subspan(0, required));
    if (!wide && weights.residency().cold_cache_bytes() && !weights.residency().cold_cache_enabled()) {
        const auto cache = weights.residency().cold_cache_bytes();
        if (cache > device_available() && expert_device_bytes) rebudget(false, cache, true);
        if (const auto free = device_available(); cache > free)
            throw LowMemory("Qwen4 persistent expert cache", cache - free);
        weights.residency().restore_cold_cache(context.stream());
    }
    work_slice = required;
}

Program::Impl::Impl(const std::filesystem::path& artifact, const nlohmann::json& inventory, int device, int capacity, int batch, bool graphs, bool prefill_a8, bool decode_a8, KvCacheStorage kv_storage, bool use_int8_index, int depth, const std::string& proposal_head, int sequence_count,
     const std::string& expert_placement, const std::string& kv_placement, bool file_engram, int expert_cache_mib, bool tier_mtp_experts, bool elastic_workspace, bool shared_prefix_cache,
     int expert_host_cache_mib, bool direct_expert_io, bool expert_prefetch, bool expert_file_graphs,
     const Tuning& settings)
    : tuning(settings), host_timing{settings.diagnostics, settings.memory_log}, context(device, settings.capability_ceiling), geometry(inventory), context_size(validate_capacity(capacity, batch, geometry.max_context)), chunk(batch),
      weights(artifact, inventory, context.device(), depth != 0, proposal_head != "full", offload_experts(expert_placement), file_engram,
              expert_placement == "file" || expert_placement == "file-slots",
              depth && tier_mtp_experts ? int(geometry.layers.size()) : -1, direct_expert_io, settings.diagnostics),
      work_storage(context.device(), elastic_workspace ? 0 : workspace_bytes(geometry, capacity, std::max(batch, sequence_count * (depth + 1)), sequence_count, depth,
              settings.workspace_output_rows ? settings.workspace_output_rows : batch)),
      elastic_work(context.device(), elastic_workspace ? workspace_bytes(geometry, capacity, std::max(batch, sequence_count * (depth + 1)), sequence_count, depth,
              settings.workspace_output_rows ? settings.workspace_output_rows : batch) : 0, TieredBuffer::kChunk),
      work(elastic_workspace ? elastic_work.span() : work_storage.span()), blas(context.stream()),
      embeddings(std::size_t(batch) * (geometry.width + geometry.engram_dim) * sizeof(std::uint16_t)
                 + 256),
      graph_enabled(graphs && !weights.residency().experts_file_backed()), a8_prefill(prefill_a8), a8_decode(decode_a8), protected_kv(kv_storage == KvCacheStorage::Int8HadamardVector), protected_index(use_int8_index), mtp_depth(depth) {
    if (tuning.flexible_qsa && protected_kv)
        throw std::invalid_argument("flexible QSA binding requires BF16 KV");
    resolve_qsa_storage(kv_cache_profile_info(kv_storage).name, geometry.attn_dim,
                        geometry.attn_heads, geometry.kv_heads);
    if (sequence_count < 1 || sequence_count > 32) throw std::invalid_argument("Qwen4 sequence capacity must be in [1,32]");
    draft_policy.diagnostics = tuning.diagnostics;
    draft_policy.configure(tuning.adaptive_depth, tuning.depth_costs_ms);
    sequences = sequence_count;
    share_kv_blocks = shared_prefix_cache;
    reserve_workspace(1);
    memory_mark("weights and workspace");
    // Pooling consumes the current compressed block. Preserve a full forward window and
    // the partial block before it so save_index can publish the entire window before pooling.
    index_ring = std::min(capacity, (batch + 3 * geometry.compression - 1) /
                                     geometry.compression * geometry.compression);
    if (depth < 0 || depth > 8 || (depth && chunk < depth + 1)) throw std::invalid_argument("invalid Qwen4 MTP window");
    context.bind_to_current_thread();
    if (proposal_head != "auto" && proposal_head != "optimized" && proposal_head != "full")
        throw std::invalid_argument("invalid Qwen4 MTP proposal head");
    const bool has_proposal = weights.entries().contains("mtp.proposal_head.weight");
    if (has_proposal)
        for (const auto& [name, field] : weights.at("mtp.proposal_head.weight").fields) load_ledger.proposal += field.gpu.size();
    if (has_proposal != weights.entries().contains("mtp.proposal_token_ids") ||
        (proposal_head == "optimized" && !has_proposal))
        throw std::invalid_argument("indexed MTP requires a proposal weight bank and token IDs");
    if (has_proposal) {
        const auto& head = weights.at("mtp.proposal_head.weight");
        const auto& ids = weights.at("mtp.proposal_token_ids");
        if (head.shape.size() != 2 || head.width != geometry.width || head.rows > geometry.vocab ||
            head.host_resident || ids.host_resident || ids.packed ||
            ids.shape != std::vector<int>{head.rows} || ids.at("weight").dtype != DType::I32)
            throw std::invalid_argument("invalid indexed MTP head geometry");
        proposal_ids.resize(head.rows);
        ids.at("weight").gpu.copy_to_host(proposal_ids.data(), proposal_ids.size() * sizeof(std::int32_t));
        std::vector<bool> seen(geometry.vocab);
        for (int id : proposal_ids) {
            if (id < 0 || id >= geometry.vocab || seen[id])
                throw std::invalid_argument("invalid or duplicate MTP proposal token ID");
            seen[id] = true;
        }
    }
    const auto dev = context.device();
    // This program owns one sequence. All dense attention calls address KV batch row zero.
    attention_sequence_row = DeviceBuffer(dev, sizeof(int));
    CUDA_CHECK(cudaMemsetAsync(attention_sequence_row.data(), 0, sizeof(int), context.stream()));
    weights.prepare_experts(context.stream());
    if (expert_placement == "slots" || expert_placement == "fixed-slots" || expert_placement == "file-slots") {
        if (expert_cache_mib || tier_mtp_experts)
            throw std::invalid_argument("Qwen4 expert slots require resident MTP experts and replace the staging cache");
        weights.prepare_expert_slots(int(geometry.layers.size()), geometry.experts, expert_placement == "slots");
        if (weights.residency().file_expert_slots()) weights.residency().prepare_expert_ram_cache(expert_host_cache_mib, expert_prefetch);
        if (!weights.residency().direct_expert_slots() && !weights.residency().file_expert_slots())
            throw std::invalid_argument("the Qwen4 artifact has no eligible expert slot banks");
    }
    memory_mark("expert layouts");
    int indexed = 0, linear_layers = 0;
    for (const auto& kind : geometry.layers) linear_layers += kind == "linear_attention";
    {
        StateImageBuilder builder;
        gdn_fields = plan_linear_attention_state(builder, {std::uint32_t(linear_layers), geometry.gdn_channels(), 3,
                                                           geometry.v_heads, geometry.gdn_value_dim, geometry.gdn_dim, DType::BF16});
        gdn_image = builder.finish();
        gdn_arena = DeviceBuffer(dev, std::size_t(sequences) * gdn_image.image_bytes);
        gdn_storage.emplace(gdn_arena.span(), gdn_image);
        gdn_states.emplace(*gdn_storage, *gdn_fields);
    }
    if (mtp_depth) {
        // The draft mixers ship as grouped SQ codes. Widened to SQ8 (exact), they take the
        // same fused mixing kernels as the target layers.
        std::vector<std::string> mixers;
        for (const std::string base : {"mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection."})
            for (const char* bank : {"input_mix_weight_down.weight", "block_inject_weight.weight", "input_mix_weight_up.weight"})
                mixers.push_back(base + bank);
        for (const char* bank : {"input_mix_weight_down.weight", "input_mix_weight_up.weight"})
            mixers.push_back(std::string("mtp.hyper_connection_mixer.") + bank);
        weights.widen_to_sq8(mixers);
    }
    int compact = 0;
    for (std::size_t layer = 0; layer < geometry.layers.size(); ++layer) {
        LayerState state;
        if (geometry.layers[layer] == "linear_attention") {
            state.compact = compact++;
            state.convolution = DeviceBuffer(dev, std::size_t(geometry.gdn_channels()) * 4 * 2);
            auto source = bf_weight(prefix(layer) + "linear_attn.conv1d.weight", {4, geometry.gdn_channels()});
            Tensor prepared(state.convolution.span(), DType::BF16, {geometry.gdn_channels(), 4});
            transpose_bf16(source, prepared, exec());
            prepare_gdn_decode(prefix(layer) + "linear_attn.", state);
        } else {
            state.indexed = indexed++;
            if (!a8_decode || a8_prefill) prepare_attention_decode(prefix(layer) + "self_attn.", state);
            state.index_keys = DeviceBuffer(dev, std::size_t(index_ring) * geometry.index_dim * 2);
            const auto blocks = std::size_t(index_storage_blocks());
            state.index_blocks = DemandDeviceBuffer(dev, blocks * geometry.index_dim * (protected_index ? 1 : 2));
            if (protected_index) state.index_scales = DemandDeviceBuffer(dev, blocks * 2);
        }
        state.router = prepare_router(prefix(layer) + "mlp.");
        if (a8_prefill) {
            const std::array names{prefix(layer) + "mlp.shared_expert.gate_proj.weight",
                                   prefix(layer) + "mlp.shared_expert.up_proj.weight"};
            const auto& gate = weights.at(names[0]);
            const auto& up = weights.at(names[1]);
            const bool joinable = gate.width == up.width && gate.width % 512 == 0 && gate.rows == up.rows &&
                gate.rows % 128 == 0 && gate.rotation_signs == up.rotation_signs;
            const auto materializable = [](const Bank& bank) {
                return bank.packed && !bank.host_resident && bank.shape.size() == 2 &&
                       bank.encoding != ops::PackedRowEncoding::SQ8;
            };
            if (joinable && device_sq8(gate) && device_sq8(up))
                prepare_joined_sq8(names, state.shared_gate_up);
            // Packed SQ shared experts: one joined INT8 projection instead of two materialized GEMMs per window.
            else if (joinable && materializable(gate) && materializable(up))
                prepare_materialized_sq8(names, state.shared_gate_up);
        }
        layers.emplace_back(std::move(state));
    }
    bind_gdn();
    if (a8_prefill) {
        for (const auto& entry : weights.entries()) {
            const auto& bank = entry.second;
            if (!bank.host_resident && bank.packed && bank.shape.size() == 2 &&
                bank.width % 512 == 0 && bank.rows % 128 == 0)
                channel_weight(bank);
        }
    }
    if (mtp_depth) {
        draft_layer.indexed = indexed++;
        draft_layer.router = prepare_router("mtp.layers.0.mlp.");
        draft_layer.index_keys = DeviceBuffer(dev,std::size_t(index_ring)*geometry.index_dim*2);
        draft_layer.index_blocks = DemandDeviceBuffer(dev, std::size_t(index_storage_blocks()) * geometry.index_dim * (protected_index ? 1 : 2));
        if (protected_index) draft_layer.index_scales = DemandDeviceBuffer(dev, index_storage_blocks() * 2);
        const std::size_t row_bytes = geometry.full_width()*2;
        // Several sequences keep only the verifier window per slot; prefill borrows a shared scratch.
        taps = DeviceBuffer(dev,(sequences == 1 ? batch+1 : depth+2)*row_bytes);
        if (sequences > 1) tap_scratch = DeviceBuffer(dev,(batch+1)*row_bytes);
        draft_hidden = DeviceBuffer(dev,row_bytes);
        saved_hidden = DeviceBuffer(dev,row_bytes);
    }
    LayoutBuilder layout;
    kv_layers = indexed;
    const auto kv_layout = models::context::plan_paged_kv_cache(layout, indexed, capacity, geometry.kv_heads,
                                                      geometry.attn_dim, kv_storage, sequences);
    tables = DeviceBuffer(dev, layout.finish(256));
    logical_pages = int(kv_layout.execution_tables.spec.logical_page_capacity);
    page_bytes = kv_layout.pages.page_bytes;

    const auto ple = prefix(geometry.ple_layer) + "ple.ple_embedding.";
    shard_offsets = {0};
    for (int i = 0; i < geometry.ple_shards; ++i) {
        const auto& bank = weights.at(ple + "ngram_embedding.shard_" + std::to_string(i) + ".weight");
        if (!bank.host_resident || bank.width != geometry.engram_dim / ((geometry.ngrams - 1) * geometry.ngram_heads))
            throw std::invalid_argument("invalid Qwen4 host engram shard");
        shards.push_back(&bank);
        shard_offsets.push_back(shard_offsets.back() + bank.rows);
    }
    mult = control(ple + "layer_multipliers", geometry.ngrams);
    vocab_offsets = control(ple + "ngram_heads_offsets", (geometry.ngrams - 1) * geometry.ngram_heads);
    vocab_sizes = control(ple + "ngram_heads_vocab_sizes", int(vocab_offsets.size()));
    for (std::size_t i = 0; i < vocab_sizes.size(); ++i)
        if (vocab_offsets[i] < 0 || vocab_sizes[i] <= 0 || vocab_sizes[i] > shard_offsets.back() - vocab_offsets[i])
            throw std::invalid_argument("invalid Qwen4 engram vocabulary range");
    {
        const auto packed_host = [](const Bank& b) {
            return b.host_resident && b.packed && !b.row_file && !b.rotation_signs && !b.fields.contains("signs") &&
                   b.width % 16 == 0 && !ops::codebook_encoding(b.encoding);
        };
        token_bank = &weights.at(kText + "embed_tokens.weight");
        raw_rows = packed_host(*token_bank) && token_bank->rows >= geometry.vocab &&
            std::all_of(shards.begin(), shards.end(), [&](const Bank* b) {
                return packed_host(*b) && b->encoding == shards.front()->encoding && b->width == shards.front()->width;
            });
        if (raw_rows) {
            token_planes = token_bank->packed_rows();
            for (const Bank* bank : shards) shard_planes.push_back(bank->packed_rows());
        }
        setup_resident_rows();
    }
    ple_state = DeviceBuffer(dev, std::size_t(geometry.full_width()) * (geometry.ple_taps - 1) * geometry.ngrams * 2);
    if (mtp_depth) {
        for (auto& state : layers) if (state.compact >= 0) {
            state.conv_prefixes = DeviceBuffer(dev, (mtp_depth + 1) * state.conv.size());
            state.recurrence_prefixes = DeviceBuffer(dev, (mtp_depth + 1) * state.recurrence.size());
            snapshots.push_back({&state.conv, nullptr, &state.conv_prefixes});
            snapshots.push_back({&state.recurrence, nullptr, &state.recurrence_prefixes});
        }
        ple_prefixes = DeviceBuffer(dev, (mtp_depth + 1) * ple_state.size());
        snapshots.push_back({nullptr, &ple_state, &ple_prefixes});
    }
    CUDA_CHECK(cudaMemcpyAsync(attention_sequence_row.data(), &active, sizeof(int), cudaMemcpyHostToDevice, context.stream()));
    context.synchronize();
    memory_mark("layer state and tables");
    slots.resize(sequences);
    for (int s = 1; s < sequences; ++s) {
        auto& slot = slots[s];
        const auto like = [&](const DeviceBuffer& b) { return b.size() ? DeviceBuffer(dev, b.size()) : DeviceBuffer(); };
        for (auto& layer : layers) {
            slot.keys.push_back(like(layer.index_keys));
            slot.blocks.emplace_back(dev, layer.index_blocks.size());
            slot.scales.emplace_back(dev, layer.index_scales.size());
        }
        slot.draft_keys = like(draft_layer.index_keys);
        slot.draft_blocks = DemandDeviceBuffer(dev, draft_layer.index_blocks.size());
        slot.draft_scales = DemandDeviceBuffer(dev, draft_layer.index_scales.size());
        slot.taps = like(taps);
        slot.draft_hidden = like(draft_hidden); slot.saved_hidden = like(saved_hidden);
        slot.ple_state = like(ple_state); slot.ple_prefixes = like(ple_prefixes); slot.row = like(attention_sequence_row);
        slot.row.copy_from_host(&s, sizeof(int));
    }
    slots[0].keys.resize(layers.size()); slots[0].blocks.resize(layers.size()); slots[0].scales.resize(layers.size());
    // One sequence maps its whole context. Several share a pool sized by free memory and
    // map pages as each sequence grows.
    std::size_t pool_pages = logical_pages;
    // The reserve only splits memory between the KV plan and the experts at load; the experts
    // are re-budgeted from measured free memory after the warm pass. The joint KV/expert split
    // by marginal value replaces it (memory hierarchy step 4).
    std::size_t reserve = kRequestReserve;
    if (tuning.kv_reserve) reserve = tuning.kv_reserve;
    if (!weights.residency().experts_tiered() && weights.residency().experts_file_backed()) {
        // Routing counts without offloading, for measuring routed-expert traffic.
        route_counts = DeviceBuffer(dev, (geometry.layers.size() + weights.residency().draft_experts_tiered()) * geometry.experts * sizeof(std::int32_t));
        route_counts.fill(0);
    }
    if (!kv_placement.empty() && kv_placement != "auto" && kv_placement != "device" && kv_placement != "streamed")
        throw std::invalid_argument("Qwen4 KV placement requires auto, device or streamed");
    const bool tiered_experts = weights.residency().experts_tiered();
    const bool forced_kv_stream = kv_placement == "streamed";
    const bool forced_kv_device = kv_placement == "device";
    const std::size_t want = std::size_t(sequences) * logical_pages * page_bytes;
    // Resident experts cannot yield memory to the index planes as a context grows, so a KV
    // budgeted beside them leaves the index growth of a whole context free.
    const std::size_t index_room = tiered_experts ? 0 : index_growth_bytes(context_size);
    // With resident experts, an automatic KV that does not fit beside them spills its oldest
    // blocks, as it does beside tiered experts. Its device share is then fixed here, so the
    // reserve for request-time KV growth reduces to the runtime headroom and the index room.
    const bool spill_kv = kv_placement.empty() && !tiered_experts && sequences == 1 &&
        budget_free() < want + reserve + index_room;
    if (tiered_experts || forced_kv_stream || !kv_placement.empty() || spill_kv) {
        const std::size_t free = budget_free();
        const std::size_t expert_floor = tiered_experts ? weights.residency().staging_floor() : 0;
        const std::size_t reserved = (kv_placement.empty() && !spill_kv ? reserve : headroom()) + expert_floor + index_room;
        if (free < reserved)
            throw LowMemory("Qwen4 staging and runtime headroom", reserved - free);
        const std::size_t room = free - reserved;
        const std::size_t experts = tiered_experts && weights.residency().tiered_bytes() > expert_floor
            ? weights.residency().tiered_bytes() - expert_floor : 0;
        // A host expert is read on every use, a streamed KV block only when it misses the block
        // cache (about 5% of selections): experts come first and the oldest KV spills.
        const std::size_t per_token = page_bytes / kPagedKVPageSize * std::size_t(sequences);
        // A streamed KV keeps each sequence's newest tokens (recent_kv_tokens) and its block cache
        // on the device: a cached block saves a PCIe read every round, an expert byte saves one
        // per use, so both come before the experts.
        kv_slots = sequences == 1 ? 2048 : 1024;
        if (tuning.kv_cache_slots) kv_slots = tuning.kv_cache_slots / 16 * 16;
        const std::size_t slot_bytes = std::size_t(kv_slots) * 4 * per_token;
        const auto floor = std::min(want, recent_kv_tokens() * per_token + slot_bytes);
        const runtime::CacheDemand caches[] = {
            {std::min(floor, room), want, kStreamedKvValue}, {0, experts, kExpertCacheValue}};
        const auto cache_plan = runtime::plan_caches(room, caches);
        std::size_t kv_first = cache_plan.bytes[0];
        // Stream the KV when it does not fit its share (or when asked): only its device budget
        // counts against the room, and the pool's pages live in pinned RAM.
        if (forced_kv_device && want > room)
            throw LowMemory("the requested device KV pool", want - room);
        kv_stream = forced_kv_stream || (!forced_kv_device && kv_first < want);
        allocate_kv_by_heat = kv_stream && tiered_experts && kv_placement == "auto" && !forced_kv_stream &&
            !tuning.kv_resident_tokens;
        if (!kv_stream) kv_slots = 0;
        if (kv_stream) {
            // kv_resident_tokens can narrow each sequence's resident window.
            const char* reason = forced_kv_stream ? "explicit streaming setting"
                : spill_kv ? "KV pool does not fit beside resident experts"
                : "VRAM budget after protecting the recent KV window and sizing expert storage";
            if (tuning.kv_resident_tokens)
                kv_first = std::min(kv_first, std::size_t(tuning.kv_resident_tokens) * per_token + slot_bytes);
            kv_first = std::min(kv_first, room);
            if (kv_first < slot_bytes + 256 * per_token) kv_slots = 256;
            kv_device_chunks = (kv_first - std::min(kv_first, std::size_t(kv_slots) * 4 * per_token)) / TieredBuffer::kChunk;
            report(tuning.diagnostics, LogLevel::Info, "Offload cache policy | recent KV first, then expert cache: "
                "streamed KV selected (%s, %s device budget for %s of logical KV)\n",
                reason, mib(kv_first).c_str(), mib(want).c_str());
        }
    }
    // A streamed KV takes the room left beside resident experts, which cannot later yield memory
    // to the index planes: map the planes for the whole context now and keep them mapped.
    if (kv_stream && !tiered_experts && !weights.residency().experts_file_backed() && sequences == 1) {
        ensure_index(std::span<const int>(&active, 1), index_storage_blocks());
        index_premapped = true;
    }
    if (tiered_experts) {
        route_counts = DeviceBuffer(dev, (geometry.layers.size() + weights.residency().draft_experts_tiered()) * geometry.experts * sizeof(std::int32_t));
        route_counts.fill(0);
        auto heat = expert_heat();
        if (!heat.empty() && weights.residency().draft_experts_tiered()) {
            const auto mean = std::accumulate(heat.begin(), heat.end(), 0.0) / heat.size();
            heat.resize(heat.size() + geometry.experts, mean * mtp_depth);
        }
        if (expert_cache_mib != 0) {
            const auto free = budget_free(), floor = weights.residency().staging_floor() + headroom();
            const auto limit = expert_cache_mib < 0 ? std::min(free / 16, weights.residency().staging_floor() / 2)
                                                     : std::size_t(expert_cache_mib) << 20;
            weights.residency().prepare_cold_cache(std::min(limit, free > floor ? free - floor : 0),
                                       geometry.experts, expert_cache_mib < 0);
            initial_expert_cache_trial = weights.residency().cold_cache_auto();
        }
        // Only the staging floor now: the warm pass at the end of construction makes the lazy
        // allocations, and the experts then take what is measured free (rebudget).
        expert_budget = weights.residency().staging_floor();
        expert_device_bytes = weights.residency().place_experts(expert_budget, heat.empty() ? nullptr : &heat, geometry.experts);
        if (!heat.empty()) {
            // Same scale as one window of routing (sums to 1), so live counts can overrule it.
            double sum = 0;
            for (double h : heat) sum += h;
            live_heat = heat;
            if (sum > 0) for (auto& h : live_heat) h /= sum;
        }
        report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: %.2f of %.2f GiB of routed experts in VRAM, KV pool wants %.2f GiB\n",
                     expert_device_bytes / 1073741824.0, weights.residency().tiered_bytes() / 1073741824.0, want / 1073741824.0);
    }
    if (kv_stream) {
        pool_pages = std::size_t(sequences) * logical_pages;
        // The expert banks are already allocated. Size pinned KV from the remaining
        // host budget so scheduler admissions can wait on a genuinely shared pool.
        const auto host = pinned_host_available(dev);
        if (host / page_bytes < std::size_t(logical_pages))
            throw HostAllocationError("insufficient host memory for one Qwen4 KV context");
        pool_pages = std::min(pool_pages, host / page_bytes);
        page_owner.assign(pool_pages, -1);
        page_index.assign(pool_pages, 0);
        kv_extent.assign(sequences, 0);
        if (sequences > 1) {
            page_staging = PinnedHostBuffer(std::size_t(sequences) * logical_pages * sizeof(std::int64_t));
            for (std::size_t i = pool_pages; i-- > 0;) free_pages.push_back(std::int64_t(i));
        }
        report(tuning.diagnostics, LogLevel::Info, "Qwen4 offload: KV streaming, %.2f GiB of KV in pinned RAM, %.2f GiB device-resident\n",
                     pool_pages * page_bytes / 1073741824.0, kv_device_chunks * TieredBuffer::kChunk / 1073741824.0);
    } else if (sequences > 1) {
        const std::size_t free = budget_free();
        const std::size_t budget = free > reserve ? (free - reserve) / page_bytes : 0;
        pool_pages = forced_kv_device ? std::size_t(sequences) * logical_pages
                                      : std::min<std::size_t>(std::size_t(sequences) * logical_pages, budget);
        if (const auto minimum = std::size_t(std::min(logical_pages, 64)); pool_pages < minimum)
            throw LowMemory("the Qwen4 KV page pool", (minimum - pool_pages) * page_bytes);
        page_staging = PinnedHostBuffer(std::size_t(sequences) * logical_pages * sizeof(std::int64_t));
        for (std::size_t i = pool_pages; i-- > 0;) free_pages.push_back(std::int64_t(i));
    }
    kv_page_count = int(pool_pages);
    if (sequences > 1) page_users.resize(pool_pages);
    if (kv_stream) kv_tier = TieredBuffer(dev, pool_pages * page_bytes);
    else pool = DeviceBuffer(dev, pool_pages * page_bytes);
    memory_mark("expert staging floor and KV pool");
    kv = std::make_unique<models::context::PagedKVCache>(kv_span(), tables.span(), kv_layout);
    if (sequences == 1) {
        std::vector<std::int64_t> offsets(logical_pages);
        for (std::size_t i = 0; i < offsets.size(); ++i) offsets[i] = i * page_bytes;
        PinnedHostBuffer pinned(offsets.size() * sizeof(std::int64_t));
        kv->tables().publish(0, 0, offsets, pinned.span(), exec());
    }
    if (kv_stream) setup_kv_slots();
    // The MTP catch-up's router GEMM runs on its own stream. Other secondary streams (the
    // per-row chains, which reach cuBLAS only past 32K tokens) get a handle on first use; a
    // batch step's first run is eager, so no handle is created while a stream is capturing.
    prepare_blas(catch_up_stream.stream());
    context.synchronize();
    for (int s = sequences; s-- > 0;) { select(s); reset(); }
    if (weights.residency().file_expert_slots()) {
        file_graphs_enabled = graphs && expert_file_graphs;
        rebudget(true);
    }
    memory_mark("buffers");
}

Program::Impl::~Impl() {
    try { context.synchronize(); } catch (...) {}
    cudaStreamSynchronize(fold_stream.stream());
    for (auto event : row_events) cudaEventDestroy(event);
    cudaStreamSynchronize(catch_up_stream.stream());
    if (catch_up_ready) cudaEventDestroy(catch_up_ready);
    if (catch_up_done) cudaEventDestroy(catch_up_done);
    if (fold_ready) cudaEventDestroy(fold_ready);
    if (fold_done) cudaEventDestroy(fold_done);
}

std::vector<std::int64_t> Program::Impl::control(const std::string& name, int size) {
    const auto& field = weights.at(name).at("weight");
    if (field.dtype != DType::I64 || field.shape != std::vector<int>{size})
        throw std::invalid_argument("invalid engram control bank");
    std::vector<std::int64_t> out(size);
    field.gpu.copy_to_host(out.data(), out.size() * sizeof(std::int64_t));
    return out;
}

Program::Program(const std::filesystem::path& root, const nlohmann::json& inventory, int device, const ExecutionOptions& execution,
                 const PlacementOptions& placement, const Tuning& tuning,
                 std::shared_ptr<AllocationBudget> budget)
    : resources_(std::move(budget))
{
    const auto& [context, chunk, sequences, mtp_depth, graphs, a8_prefill, a8_decode,
                 protected_index, elastic_workspace, shared_prefix_cache, kv_format, proposal_head] = execution;
    const auto kv_storage = kv_cache_storage_from_option(kv_format == "int8-protected" ? "int8-hadamard" : kv_format);
    const auto& [placements, expert_placement, kv_placement, requested_file_engram, host_engram_required,
                 tier_mtp_experts, expert_cache_mib, expert_host_cache_mib, direct_expert_io,
                 expert_prefetch, expert_file_graphs] = placement;
    bool file_engram = requested_file_engram;
    // Serving: the engine prepares the program inside its budget and chose the placements from
    // the recipe's declaration (recipes/shifter/qwen4_moe/cuda.py). Without a budget, a
    // development program places what it is told and nothing is charged.
    const bool serving = bool(resources_);
    AllocationBudgetScope allocation_scope(resources_);
    begin_load_ledger(device, serving);
    auto kv = kv_placement;
    if (serving) {
        // An explicit offloaded placement authorizes its own tier.
        const bool legacy_ram = expert_placement == "tiered" || expert_placement == "slots" ||
            expert_placement == "fixed-slots" || kv == "streamed" || tier_mtp_experts;
        if (!(resources_->host_offload || legacy_ram) && expert_host_cache_mib)
            throw std::invalid_argument("dev_overrides.expert_host_cache_mib requires memory.ram_limit_gib");
    }
    const auto prepare = [&](const std::string& placement) {
        if (serving && (placement == "file" || placement == "file-slots")) {
            const auto staging = WeightBanks::file_staging_requirement(inventory, direct_expert_io);
            const auto minimum = WeightBanks::host_weight_requirement(inventory, false, file_engram) + staging;
            if (tuning.memory_log) report(tuning.diagnostics, LogLevel::Debug, "Qwen4 SSD needs %s of pinned staging before loading (%s with host weights)\n",
                         mib(staging).c_str(), mib(minimum).c_str());
            if (minimum > resources_->host_limit.load())
                throw HostAllocationError("Qwen4 SSD staging and host weights need at least " + mib(minimum) +
                                          " under memory.ram_limit_gib.");
        }
        impl_ = std::make_unique<Impl>(root, inventory, device, context, chunk, graphs, a8_prefill, a8_decode, kv_storage,
            protected_index, mtp_depth, proposal_head, sequences, placement, kv, file_engram,
            expert_cache_mib, tier_mtp_experts, elastic_workspace, shared_prefix_cache,
            expert_host_cache_mib, direct_expert_io, expert_prefetch, expert_file_graphs, tuning);
        warm_up();
        if (const auto missing = device_shortfall())
            throw LowMemory("the prepared Qwen4 memory budget", missing);
        if (serving) {
            // A prepared placement must admit its first prefill chunk and decode step.
            const int tokens = std::min(context, chunk + mtp_depth + 1);
            const auto needed = index_bytes_needed(tokens);
            const auto available = index_budget_bytes();
            if (needed > available)
                throw LowMemory("Qwen4 index memory for the first prefill chunk", needed - available);
        }
    };
    try {
        if (serving) {
            const Geometry geometry(inventory);
            validate_capacity(context, chunk, geometry.max_context);
            const auto host = WeightBanks::host_weight_requirement(inventory, false, false);
            const auto allowance = host_available();
            const auto staging = TieredBuffer::kChunk;
            // A refusal here lets the recipe try its next placement candidate.
            const auto binding = [&](const char* resource) {
                const auto found = placements.find(resource);
                if (found == placements.end())
                    throw std::invalid_argument(std::string("Qwen4 serving needs a placement for ") + resource);
                return found->second;
            };
            const auto expert_binding = binding("trunk experts");
            file_engram = binding("Engram") == "file";
            kv = binding("sparse KV");
            if (host_engram_required && !file_engram && host + staging > allowance)
                throw runtime::CapacityError("memory.backing.engram=ram requires at least " + mib(host + staging) +
                    " of host memory for weights and staging; the profile's host budget is " + mib(allowance), 0);
            try {
                prepare(expert_binding);
            } catch (const LowMemory& error) {
                impl_.reset();
                throw runtime::CapacityError(std::string(error.what()) + " needs " + mib(error.missing) +
                                             " more device memory", error.missing);
            } catch (const DeviceAllocationError& error) {
                impl_.reset();
                throw runtime::CapacityError(error.what(), error.requested_bytes());
            } catch (const HostAllocationError& error) {
                impl_.reset();
                throw runtime::CapacityError(error.what(), 0);
            }
        } else {
            // Development programs: automatic placement belongs to the engine
            // (shifter/runtime/budgets.py); here "auto" keeps the experts resident.
            prepare(expert_placement.empty() || expert_placement == "auto" ? "device" : expert_placement);
        }
    } catch (const runtime::CapacityError&) {
        throw;
    } catch (const std::exception& error) {
        const auto* known = dynamic_cast<const LowMemory*>(&error);
        const std::string cause = error.what();
        if (!known && !dynamic_cast<const DeviceAllocationError*>(&error) && cause.find("out of memory") == std::string::npos && cause.find("MemoryAllocation") == std::string::npos) throw;
        impl_.reset();
        throw std::runtime_error(low_memory_report(inventory, context, chunk, sequences, mtp_depth, proposal_head, tuning.workspace_output_rows, known, cause));
    }
}

void Program::warm_up() {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    if (!m.weights.residency().experts_tiered()) {
        // One wide prefill makes the lazy allocations and first-use initialization of the chunk
        // paths here rather than in the first request, which would otherwise pay several ms.
        m.warming = true;
        const auto columns = std::max(1, std::min(m.chunk, m.context_size - 2 * (m.mtp_depth + 1)));
        std::vector<int> prompt(columns);
        for (int i = 0; i < columns; ++i) prompt[i] = 1000 + (i * 7919) % 20000;
        DeviceBuffer scores(m.context.device(), std::size_t(m.mtp_depth + 1) * m.geometry.vocab * sizeof(float));
        select(0);
        reset();
        execute_device(prompt, 0, std::vector<int>{columns - 1}, scores.data());
        reset();
        m.context.synchronize();
        m.prefill_replays.clear();
        m.warming = false;
        m.prime_kv_window();
        return;
    }
    m.warming = true;
    const std::size_t captured = graph_captured_bytes();
    const int width = m.mtp_depth + 1, lanes = m.sequences;
    DeviceBuffer scores(m.context.device(), std::size_t(lanes) * width * m.geometry.vocab * sizeof(float));
    const auto token = [](int i) { return 1000 + (i * 7919) % 20000; };
    const auto warm_columns = std::max(1, std::min(m.chunk, m.context_size - 2 * width));
    std::vector<int> prompt(warm_columns);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = token(int(i));
    select(0);
    reset();
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    execute_device(prompt, 0, std::vector<int>{int(prompt.size()) - 1}, scores.data());
    m.context.synchronize();
    const auto prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    const auto link = (m.elastic_work.size() || m.allocate_kv_by_heat || m.weights.residency().cold_cache_auto()) && !m.weights.residency().experts_file_backed()
        ? m.weights.residency().measure_staging_bandwidth(m.context.stream()) : 0;
    m.measured_link_bytes_per_ms = link;
    const auto transfer_floor = link > 0 ? m.weights.residency().staged_weight_bytes() / link : 0.;
    // Exercise both the first eager occurrence and graph replay before growing the caches.
    for (int round = 0; round < 3 && frontier() + width <= m.context_size; ++round) {
        const int pending = token(int(prompt.size()) + round);
        if (m.mtp_depth) {
            draft_verify(pending, m.mtp_depth, scores.data());
            commit(1);
        } else {
            execute_device(std::vector<int>{pending}, frontier(), std::vector<int>{0}, scores.data());
        }
    }
    if (lanes > 1 && m.mtp_depth && m.context_size > 2 * width + 2) {
        std::vector<int> slots(lanes), pending(lanes), counts(lanes, 1);
        for (int s = 0; s < lanes; ++s) {
            slots[s] = s;
            std::vector<int> short_prompt(width + 1);
            for (int i = 0; i <= width; ++i) short_prompt[i] = token(s * 31 + i);
            select(s);
            reset();
            execute_device(short_prompt, 0, std::vector<int>{width}, scores.data());
            pending[s] = token(s * 31 + width + 1);
        }
        for (int round = 0; round < 2; ++round) {
            propose_verify_batch(slots, pending, m.mtp_depth, scores.data());
            commit_batch(slots, counts);
        }
    }
    for (int s = lanes; s-- > 0;) { select(s); reset(); }
    m.context.synchronize();
    // The serving thread must run each fresh-prefill shape eagerly once so its
    // thread-local cuBLAS resources exist before CUDA Graph capture.
    m.prefill_replays.clear();
    auto warm_routes = m.expert_counts(true);
    if (m.kv_page_misses.size()) m.kv_page_misses.fill(0);
    m.adapt_seed = false;
    m.adapt_rounds = 0;
    m.warming = false;
    m.graph_budget = std::max<std::size_t>(std::size_t(128) << 20, 2 * (graph_captured_bytes() - captured));
    m.memory_mark("warm pass");
    m.prime_kv_window();
    m.rebudget(true);
    if (m.weights.residency().direct_expert_slots()) {
        // Seed layouts without teaching the live heat policy from synthetic prompts.
        const auto configured = m.expert_heat();
        m.weights.residency().seed_expert_slots(configured.empty() ? warm_routes : configured, m.context.stream());
        m.context.synchronize();
    }
    if (link > 0 && prefill_ms > transfer_floor) {
        // The warm pass gives an exposed compute rate and the copy-engine measurement
        // bounds time on the link. Round to the compression block so chunking does not
        // manufacture a partial index block at every boundary.
        const auto compute_ms = prefill_ms - transfer_floor;
        const auto remaining_ms = m.weights.residency().staged_weight_bytes() / link;
        const auto estimate = std::clamp(remaining_ms * warm_columns / compute_ms, 1., double(m.chunk));
        const int block = m.geometry.compression;
        const int wide = (512 / m.geometry.paths + block) / block * block;
        m.prefill_hint = std::clamp(int(std::ceil(estimate / block)) * block, std::min(m.chunk, wide), m.chunk);
    }
    m.memory_mark("expert tier");
}
std::size_t Program::cache_bytes() const { return impl_->expert_device_bytes; }
std::size_t Program::cache_target_bytes() const { return impl_->expert_budget; }
void Program::select(int slot) { AllocationBudgetScope scope(resources_); impl_->settle(); impl_->select(slot); }
void Program::release(int slot) { AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->select(slot);
    if (impl_->verification_start >= 0) impl_->commit(0);
    impl_->drafting = false; impl_->proposal.clear();
    impl_->release_pages();
}
int Program::sequences() const { return impl_->sequences; }
int Program::frontier_of(int slot) const { return impl_->frontier_of(slot); }
int Program::kv_pages() const { return impl_->kv_page_count; }
int Program::free_kv_pages() const { return impl_->sequences == 1 ? impl_->kv_page_count : int(impl_->free_pages.size()); }
std::pair<int, int> Program::slot_kv_pages(int slot) const {
    if (slot < 0 || slot >= impl_->sequences) throw std::invalid_argument("invalid Qwen4 sequence slot");
    if (impl_->sequences == 1) return {0, 0};
    const auto& pages = slot == impl_->active ? impl_->pages : impl_->slots[slot].pages;
    const auto reclaimable = std::count_if(pages.begin(), pages.end(), [&](auto offset) {
        return impl_->page_users[std::size_t(offset) / impl_->page_bytes] == 1;
    });
    return {int(pages.size()), int(reclaimable)};
}
int Program::prefill_chunk_hint() const { return impl_->prefill_hint; }
int Program::kv_pages_needed(int tokens) const {
    if (tokens < 0 || tokens > impl_->context_size) throw std::invalid_argument("invalid Qwen4 KV reservation");
    return (tokens + kPagedKVPageSize - 1) / kPagedKVPageSize;
}
std::size_t Program::index_bytes_needed(int tokens) const {
    if (tokens < 0 || tokens > impl_->context_size) throw std::invalid_argument("invalid Qwen4 index reservation");
    auto& m = *impl_;
    const auto blocks = m.index_blocks_for(tokens);
    std::size_t bytes = 0;
    m.visit_index_planes(m.active, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
        bytes += plane.mapped_bytes_for(std::size_t(blocks) * stride);
    });
    return bytes;
}
std::size_t Program::index_budget_bytes() const {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.context.bind_to_current_thread();
    std::size_t available = device_available();
    const auto floor = m.weights.residency().staging_floor();
    if (m.expert_device_bytes > floor) available += m.expert_device_bytes - floor;
    std::size_t committed = 0;
    for (int slot = 0; slot < m.sequences; ++slot)
        m.visit_index_planes(slot, [&](const DemandDeviceBuffer& plane, std::size_t) {
            committed += plane.committed_bytes();
        });
    // Headroom limits new allocations. It cannot make existing index mappings unusable.
    const auto reserved = m.headroom();
    return committed + (available > reserved ? available - reserved : 0);
}
bool Program::experts_tiered() const { return impl_->weights.residency().experts_tiered(); }
bool Program::experts_file_backed() const { return impl_->weights.residency().experts_file_backed(); }
bool Program::kv_streamed() const { return impl_->kv_stream; }
bool Program::engram_file_backed() const { return !impl_->shards.empty() && bool(impl_->shards.front()->row_file); }
Program::Checkpoint Program::snapshot(int slot, std::size_t max_bytes) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->select(slot);
    try {
        return impl_->snapshot(max_bytes);
    } catch (const HostAllocationError&) {
        // A snapshot is optional. Keep the live sequence if its budget was consumed concurrently.
        return {};
    }
}
void Program::restore(int slot, const Checkpoint& checkpoint) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->select(slot);
    impl_->restore(checkpoint);
}
bool Program::supports_batched_mtp() const {
    const auto& g = impl_->geometry;
    const int linear_layers = std::count(g.layers.begin(), g.layers.end(), "linear_attention");
    return ops::detail::gated_delta_net::find_fold_geometry(
        {linear_layers, impl_->sequences, 4, g.gdn_channels(), g.qk_heads, g.v_heads,
         g.gdn_dim, g.gdn_value_dim}).has_value();
}

int Program::proposal_rows() const { return impl_->proposal_ids.size(); }
std::vector<int> Program::draft(int pending,int count) { AllocationBudgetScope scope(resources_); impl_->settle(); return impl_->draft(pending,count); }
std::vector<float> Program::verify(std::span<const int> ids) { AllocationBudgetScope scope(resources_); impl_->settle(); return impl_->verify(ids); }
std::uintptr_t Program::cuda_stream() const {
    return reinterpret_cast<std::uintptr_t>(impl_->context.stream());
}
std::vector<int> Program::draft_verify(int pending, int count, void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    if (!scores) throw std::invalid_argument("missing MTP device scores");
    auto tokens = impl_->draft(pending, count);
    impl_->verify(impl_->proposal, scores);
    return tokens;
}
void Program::verify_device(std::span<const int> ids, void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    if (!scores) throw std::invalid_argument("missing MTP device scores");
    impl_->verify(ids,scores);
}
void Program::enqueue_prefill(std::span<const int> ids, int start) { AllocationBudgetScope scope(resources_); impl_->settle();
    const bool overlap = !impl_->mtp_depth && impl_->verification_start < 0 && ids.size() >= 64;
    impl_->execute(ids, start, {}, nullptr, nullptr, overlap);
}
void Program::execute_device(std::span<const int> ids,int start,std::span<const int> outputs,void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    if (!scores) throw std::invalid_argument("missing target device scores");
    impl_->execute(ids,start,outputs,nullptr,scores);
}
void Program::execute_decode_batch(std::span<const int> slots, std::span<const int> tokens, void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    if (!scores) throw std::invalid_argument("missing target device scores");
    if (impl_->mtp_depth) throw std::invalid_argument("batched ordinary decode requires MTP off");
    impl_->execute_decode_batch(slots, tokens, scores);
}
void Program::commit(int count) { AllocationBudgetScope scope(resources_); impl_->settle(); impl_->commit(count); }
std::vector<std::vector<int>> Program::draft_batch(std::span<const int> slots, std::span<const int> pending, int count) {
    AllocationBudgetScope scope(resources_);
    return impl_->draft_batch(slots, pending, count);
}
void Program::verify_batch(std::span<const int> slots, std::span<const int> ids, int width, void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->verify_batch(slots, ids, width, scores);
}
void Program::commit_batch(std::span<const int> slots, std::span<const int> counts) { AllocationBudgetScope scope(resources_); impl_->settle(); impl_->commit_batch(slots, counts); }
std::vector<std::vector<int>> Program::propose_verify_batch(std::span<const int> slots, std::span<const int> pending, int count,
                                                            void* scores) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    return impl_->propose_verify_batch(slots, pending, count, scores);
}
void Program::abort() { AllocationBudgetScope scope(resources_); impl_->settle();
    if (impl_->verification_start>=0) impl_->commit(0);
    impl_->drafting=false; impl_->proposal.clear();
}
int Program::frontier() const { return int(impl_->history.size()); }
Program::~Program() = default;
void Program::reset() { AllocationBudgetScope scope(resources_); impl_->settle(); impl_->reset(); }
int Program::vocabulary() const { return impl_->geometry.vocab; }
std::size_t Program::managed_host_bytes() const { return resources_ ? resources_->host_used.load() : 0; }
std::size_t Program::host_weight_bytes() const { return impl_->weights.host_bytes(); }
std::size_t Program::device_weight_bytes() const { return impl_->weights.device_bytes() + impl_->token_device.size(); }
bool Program::resident_mtp_rows() const { return impl_->resident_rows; }
Program::WeightTraffic Program::weight_traffic() const {
    WeightTraffic traffic;
    const auto& g = impl_->geometry;
    traffic.experts = g.experts;
    traffic.paths = g.paths;
    traffic.expert_bytes.assign(g.layers.size(), 0);
    std::map<std::string, std::size_t> parts;
    for (const auto& [name, bank] : impl_->weights.entries()) {
        if (bank.host_resident) continue;
        std::size_t bytes = 0;
        for (const auto& [field, data] : bank.fields) bytes += data.bytes();
        if (bank.joined_codes) bytes += std::size_t(bank.rows) * bank.width;   // SQ8 codes moved to a joined buffer
        const bool mtp = name.starts_with("mtp.");
        if (name.find(".mlp.experts.") != std::string::npos && bank.shape.size() == 3) {
            const std::size_t per_expert = bytes / std::size_t(bank.shape[0]);
            if (mtp) traffic.mtp_expert_bytes += per_expert;
            else traffic.expert_bytes.at(std::size_t(std::atoi(name.c_str() + 28))) += per_expert;
            continue;
        }
        std::string part;
        if (name == "lm_head.weight") part = "lm head";
        else if (name.starts_with("mtp.proposal")) part = "proposal head";
        else if (mtp) part = "mtp block";
        else if (name.find("hyper_connection") != std::string::npos) part = "hyperconnections";
        else if (name.find(".shared_expert") != std::string::npos) part = "shared experts";
        else if (name.find(".linear_attn.") != std::string::npos) part = "gdn";
        else if (name.find(".self_attn.") != std::string::npos) part = "attention";
        else if (name.find(".mlp.gate") != std::string::npos) part = "router";
        else part = "other";
        parts[part] += bytes;
    }
    for (auto& entry : parts) traffic.components.emplace_back(entry.first, entry.second);
    return traffic;
}

Program::ExpertStats Program::expert_stats(bool reset) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    ExpertStats stats;
    stats.counts = impl_->expert_counts(reset);
    if (!stats.counts.empty()) stats.resident_share = impl_->weights.residency().resident_share(stats.counts, impl_->geometry.experts);
    stats.device_bytes = impl_->expert_device_bytes;
    if (impl_->weights.residency().experts_file_backed()) {
        const auto file = impl_->weights.residency().file_expert_statistics(reset);
        report(impl_->tuning.diagnostics, LogLevel::Debug, "Qwen4 file experts: %d GPU slots/layer, %zu file payload bytes, %zu read bytes, "
                     "%zu GPU hits, %zu GPU misses, %zu RAM hits, %zu RAM misses, %zu pinned bytes, "
                     "%zu prefetched bytes, %zu prefetch hits, %.3f ms blocked on host cache and file reads\n",
                     impl_->weights.residency().expert_slot_quota(), file.bytes, file.read_bytes, file.gpu_hits, file.gpu_misses,
                     file.ram_hits, file.ram_misses, file.pinned_bytes, file.prefetched_bytes, file.prefetched_hits,
                     file.blocked_ns / 1e6);
        if (impl_->file_graphs_enabled || impl_->file_graph_launches) {
            report(impl_->tuning.diagnostics, LogLevel::Debug, "Qwen4 file experts: %zu segmented graph launches\n", impl_->file_graph_launches);
            if (reset) impl_->file_graph_launches = 0;
        }
    }
    if (impl_->weights.residency().direct_expert_slots()) {
        const auto [hits, fills, fallback, ghosts] = impl_->weights.residency().expert_slot_statistics(reset);
        report(impl_->tuning.diagnostics, LogLevel::Debug, "Qwen4 expert slots: %d per layer, %llu hits, %llu fills, %llu fallbacks, %llu repeated evictions\n",
                     impl_->weights.residency().expert_slot_quota(), hits, fills, fallback, ghosts);
    }
    if (impl_->kv_stats.size()) {
        unsigned long long kv[5];
        CUDA_CHECK(cudaMemcpy(kv, impl_->kv_stats.data(), sizeof(kv), cudaMemcpyDeviceToHost));
        const double looked = double(kv[0] + kv[1] + kv[2]);
        report(impl_->tuning.diagnostics, LogLevel::Debug, "Qwen4 KV block cache: %llu resolves, %.1f host blocks per resolve, %.1f%% hits, %.1f%% filled, %.1f%% read in place\n",
                     kv[3], kv[3] ? looked / kv[3] : 0.0, looked ? 100 * kv[0] / looked : 0.0,
                     looked ? 100 * kv[1] / looked : 0.0, looked ? 100 * kv[2] / looked : 0.0);
        if (reset) impl_->kv_stats.fill(0);
    }
    return stats;
}
std::vector<float> Program::execute(std::span<const int> ids, int start, std::span<const int> outputs) { AllocationBudgetScope scope(resources_); impl_->settle();
    return impl_->execute(ids, start, outputs);
}

int Program::execute_argmax(std::span<const int> ids, int start, int output) { AllocationBudgetScope scope(resources_); impl_->settle();
    int token = 0;
    impl_->execute(ids, start, std::span<const int>(&output, 1), &token);
    return token;
}

} // namespace shifter_native::models::qwen4_moe
