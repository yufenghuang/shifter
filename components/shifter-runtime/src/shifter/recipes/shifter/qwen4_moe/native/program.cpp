#include <sys/mman.h>
#include <cuda.h>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"
#include "shifter/recipes/shared/native/common/cpu_decode.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/regions/shared/experts/parallel/decode_offload.h"
#include "shifter/kernels/cuda/linear/largest_score.h"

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

void Program::Impl::RoundAhead::close(cudaStream_t on) {
    void* gate = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&gate, &static_cast<Control*>(host.data())->gate, 0));
    if (cuStreamWaitValue32(on, reinterpret_cast<CUdeviceptr>(gate), ++round, CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS) {
        --round;
        throw std::runtime_error("the round's inputs cannot wait for the host");
    }
}

void Program::Impl::RoundAhead::set_projected(cudaStream_t on, bool value) {
    if (cuStreamWriteValue32(on, reinterpret_cast<CUdeviceptr>(projected.data()), value, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS)
        throw std::runtime_error("the round's inputs cannot be marked");
}

void Program::Impl::reserve_workspace(int columns) {
    weights.residency().share_staging(columns * geometry.paths, context.stream());
    if (!elastic_work.size()) return;
    const int floor = verifier_columns(sequences, mtp_depth, tuning.supplied_rows);
    const auto required = std::min(elastic_work.size(), workspace_bytes(geometry, context_size, std::max(columns, floor), sequences, mtp_depth,
        tuning.workspace_output_rows ? tuning.workspace_output_rows : chunk, tuning.supplied_rows));
    if (required == work_slice) return;
    context.synchronize();
    const bool wide = columns > floor;
    if (wide && weights.residency().cold_cache_enabled()) { weights.residency().lend_cold_cache(); declare_experts(); }
    const auto growth = elastic_work.growth(required);
    if (growth) claim(regions.workspace, growth, "Qwen4 prefill workspace", false);
    elastic_work.ensure(required, context.stream());
    elastic_work.trim(required);
    work = MemoryArena(elastic_work.span().subspan(0, required));
    if (!wide && weights.residency().cold_cache_bytes() && !weights.residency().cold_cache_enabled()) {
        const auto cache = weights.residency().cold_cache_bytes();
        const auto& experts = weights.residency().region();
        if (cache > room(experts)) release_experts(cache);              // placed experts make room for the ones kept by use
        if (const auto free = room(experts); cache > free)
            throw LowMemory("Qwen4 persistent expert cache", cache - free);
        weights.residency().restore_cold_cache(context.stream());
        declare_experts();
    }
    work_slice = required;
}

Program::Impl::Impl(const std::filesystem::path& artifact, const nlohmann::json& inventory, int device, int capacity, int batch, bool graphs, bool prefill_a8, bool decode_a8, KvCacheStorage kv_storage, bool use_int8_index, int depth, const std::string& proposal_head, int sequence_count,
     const std::string& expert_placement, const std::string& kv_placement, bool file_engram, int expert_cache_mib, bool tier_mtp_experts, bool elastic_workspace, bool shared_prefix_cache,
     int expert_host_cache_mib, bool direct_expert_io, bool expert_prefetch, bool expert_file_graphs,
     const Tuning& settings)
    : tuning(settings), host_timing{settings.diagnostics, settings.memory_log}, context(device, settings.capability_ceiling, settings.multiprocessor_ceiling, settings.l2_ceiling_bytes), geometry(inventory), context_size(validate_capacity(capacity, batch, geometry.max_context)), chunk(batch),
      weights(in_region(regions.state, [&] { return WeightBanks(artifact, inventory, context.device(), depth && !settings.external_drafter, loads_short_head(proposal_head), offload_experts(expert_placement), file_engram,
              expert_placement == "file" || expert_placement == "file-slots",
              depth && tier_mtp_experts && !settings.external_drafter ? int(geometry.layers.size()) : -1, direct_expert_io, settings.diagnostics,
              settings.expert_ram_bytes, settings.expert_store); })),
      work_storage(in_region(regions.workspace, [&] { return DeviceBuffer(context.device(), elastic_workspace ? 0 : workspace_bytes(geometry, capacity, std::max(batch, verifier_columns(sequence_count, depth, settings.supplied_rows)), sequence_count, depth,
              settings.workspace_output_rows ? settings.workspace_output_rows : batch, settings.supplied_rows)); })),
      elastic_work(in_region(regions.workspace, [&] { return DemandDeviceBuffer(context.device(), elastic_workspace ? workspace_bytes(geometry, capacity, std::max(batch, verifier_columns(sequence_count, depth, settings.supplied_rows)), sequence_count, depth,
              settings.workspace_output_rows ? settings.workspace_output_rows : batch, settings.supplied_rows) : 0, TieredBuffer::kChunk); })),
      work(elastic_workspace ? elastic_work.span() : work_storage.span()), blas(context.stream()),
      embeddings(std::size_t(batch) * (geometry.width + geometry.engram_dim) * sizeof(std::uint16_t)
                 + 256),
      graph_enabled(graphs && !weights.residency().experts_file_backed()), a8_prefill(prefill_a8), a8_decode(decode_a8), protected_kv(kv_storage == KvCacheStorage::Int8HadamardVector), protected_index(use_int8_index), mtp_depth(depth), native_draft(depth && !settings.external_drafter) {
    if (tuning.flexible_qsa && protected_kv)
        throw std::invalid_argument("flexible QSA binding requires BF16 KV");
    resolve_qsa_storage(kv_cache_profile_info(kv_storage).name, geometry.attn_dim,
                        geometry.attn_heads, geometry.kv_heads);
    if (sequence_count < 1 || sequence_count > 32) throw std::invalid_argument("Qwen4 sequence capacity must be in [1,32]");
    if (!tuning.owned_layers.empty()) {
        owned_mask.assign(geometry.layers.size(), 0);
        for (const int layer : tuning.owned_layers) {
            if (layer < 0 || std::size_t(layer) >= owned_mask.size()) throw std::invalid_argument("owned layer outside the Qwen4 model");
            owned_mask[std::size_t(layer)] = 1;
        }
    }
    draft_policy.configure(tuning.adaptive_depth, tuning.depth_costs_ms, depth);
    sequences = sequence_count;
    // From here on, what is allocated belongs to the program's state unless an inner scope says otherwise.
    const RegionScope state_scope(regions.state.id());
    if (tuning.cpu_expert_misses) weights.residency().expect_host_policy();
    if (weights.residency().experts_tiered()) declare_experts();
    regions.workspace.declare(regions.workspace.held(), elastic_work.size() ? elastic_work.mapped_bytes_for(elastic_work.size()) : 0);
    consistent_decode = (!owned_mask.empty() && sequences > 1 && !depth) || tuning.row_exact;
    share_kv_blocks = shared_prefix_cache;
    reserve_workspace(1);
    regions.workspace.declare(regions.workspace.held(), elastic_work.size() ? elastic_work.mapped_bytes_for(elastic_work.size()) : 0);
    weights.residency().on_release([this](std::size_t bytes) { release_experts(bytes); });
    regions.window.on_release([this](std::size_t bytes) { narrow_kv_window(bytes); });
    memory_mark("weights and workspace");
    index_ring = index_ring_rows(capacity, batch, geometry.compression);
    if (depth < 0 || depth > 8 || (depth && chunk < depth + 1)) throw std::invalid_argument("invalid Qwen4 MTP window");
    if (tuning.supplied_rows < 0 || tuning.supplied_rows == 1 || tuning.supplied_rows > std::min(chunk, 32))
        throw std::invalid_argument("invalid Qwen4 window of supplied tokens");
    context.bind_to_current_thread();
    if (proposal_head != "auto" && proposal_head != "optimized" && proposal_head != "full" && proposal_head != "shared")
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
    if (native_draft && proposal_head == "shared") {
        if (!drafts_from_output_head() || geometry.width != 2048)
            throw std::invalid_argument("the shared draft head needs the whole packed output head, SQ4 to SQ8, in device memory");
        const auto& head = weights.at("lm_head.weight");
        auto rows = head.packed_rows();
        rows.signs = head.rotation_signs;
        draft_head = std::make_unique<ops::DraftHead>(ops::DraftHeadSetup{rows, head.encoding, tuning.draft_ids, geometry.vocab, std::max(sequences, 1),
                                                                          context.device().index()});
        load_ledger.proposal += draft_head->device_bytes();
    }
    const auto dev = context.device();
    // This program owns one sequence. All dense attention calls address KV batch row zero.
    attention_sequence_row = DeviceBuffer(dev, sizeof(int));
    CUDA_CHECK(cudaMemsetAsync(attention_sequence_row.data(), 0, sizeof(int), context.stream()));
    router_ticket = DeviceBuffer(dev, sizeof(unsigned));
    CUDA_CHECK(cudaMemsetAsync(router_ticket.data(), 0, sizeof(unsigned), context.stream()));
    weights.prepare_experts(context.stream());
    if (expert_placement == "slots" || expert_placement == "fixed-slots" || expert_placement == "file-slots") {
        if (expert_cache_mib || tier_mtp_experts)
            throw std::invalid_argument("Qwen4 expert slots require resident MTP experts and replace the staging cache");
        weights.prepare_expert_slots(int(geometry.layers.size()), geometry.experts, geometry.paths, expert_placement == "slots");
        if (weights.residency().file_expert_slots()) weights.residency().prepare_expert_ram_cache(expert_host_cache_mib, expert_prefetch);
        if (!weights.residency().direct_expert_slots() && !weights.residency().file_expert_slots())
            throw std::invalid_argument("the Qwen4 artifact has no eligible expert slot banks");
    }
    memory_mark("expert layouts");
    int indexed = 0;
    {
        StateImageBuilder builder;
        gdn_fields = plan_linear_attention_state(builder, linear_state_spec(geometry, tuning.owned_layers));
        gdn_image = builder.finish();
        gdn_arena = DeviceBuffer(dev, std::size_t(sequences) * gdn_image.image_bytes);
        gdn_storage.emplace(gdn_arena.span(), gdn_image);
        gdn_states.emplace(*gdn_storage, *gdn_fields);
        if (consistent_decode) {
            std::vector<std::int64_t> offsets(sequences);
            for (int slot = 0; slot < sequences; ++slot) offsets[slot] = gdn_offset(slot);
            slot_offsets = DeviceBuffer(context.device(), offsets.size() * sizeof(offsets[0]));
            slot_offsets.copy_from_host(offsets.data(), slot_offsets.size(), 0);
        }
    }
    {
        std::vector<std::string> mixers;
        for (const auto& [name, bank] : weights.entries())
            if (widened_mixer(name)) mixers.push_back(name);
        weights.widen_to_sq8(mixers);      // exact: a grouped code is a small integer times the row scale
    }
    if (native_draft) {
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
        const bool owned = owns(layer);   // another stage's layer has no state here and loads no dense weights
        if (geometry.layers[layer] == "linear_attention") {
            if (owned) {
                state.compact = compact++;
                state.convolution = DeviceBuffer(dev, std::size_t(geometry.gdn_channels()) * 4 * 2);
                auto source = bf_weight(prefix(layer) + "linear_attn.conv1d.weight", {4, geometry.gdn_channels()});
                Tensor prepared(state.convolution.span(), DType::BF16, {geometry.gdn_channels(), 4});
                transpose_bf16(source, prepared, exec());
                prepare_gdn_decode(prefix(layer) + "linear_attn.", state);
            }
        } else if (owned) {
            // Another stage's attention layer has no KV planes and no index here: `indexed` stays negative, and the
            // cache-wide loops (growth, trimming, checkpoints) skip it.
            state.indexed = indexed++;
            if (!a8_decode || a8_prefill) prepare_attention_decode(prefix(layer) + "self_attn.", state);
            state.index_keys = DeviceBuffer(dev, std::size_t(index_ring) * geometry.index_dim * 2);
            const auto blocks = std::size_t(index_storage_blocks());
            state.index_blocks = in_region(regions.index, [&] { return DemandDeviceBuffer(dev, blocks * geometry.index_dim * (protected_index ? 1 : 2)); });
            if (protected_index) state.index_scales = in_region(regions.index, [&] { return DemandDeviceBuffer(dev, blocks * 2); });
        }
        if (!owned) {
            layers.emplace_back(std::move(state));
            continue;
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
                       bank.encoding != ops::PackedRowEncoding::SQ8 && bank.encoding != ops::PackedRowEncoding::SQ9;
            };
            if (joinable && device_channel(gate) && device_channel(up) && gate.encoding == up.encoding)
                prepare_joined_sq8(names, state.shared_gate_up);
            // Packed SQ shared experts: one joined INT8 projection of rows that every window unpacks, instead of two materialized GEMMs.
            else if (joinable && materializable(gate) && materializable(up)) {
                join_channel_scales(names, state.shared_gate_up);
                state.shared_gate_up.view.qdata = nullptr;
            }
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
    if (native_draft) {
        draft_layer.indexed = indexed++;
        draft_layer.router = prepare_router("mtp.layers.0.mlp.");
        draft_layer.index_keys = DeviceBuffer(dev,std::size_t(index_ring)*geometry.index_dim*2);
        draft_layer.index_blocks = in_region(regions.index, [&] { return DemandDeviceBuffer(dev, std::size_t(index_storage_blocks()) * geometry.index_dim * (protected_index ? 1 : 2)); });
        if (protected_index) draft_layer.index_scales = in_region(regions.index, [&] { return DemandDeviceBuffer(dev, index_storage_blocks() * 2); });
        const std::size_t row_bytes = geometry.full_width()*2;
        // Several sequences keep only the verifier window per slot; prefill borrows a shared scratch.
        // The draft layer has a cache of its own, which follows the prompt: it reads the final rows of every chunk.
        features.final_rows = true;
        features.queued = [this](const Tensor& embedding, int start) { extend_mtp_cache(embedding, start); };
        taps = DeviceBuffer(dev,(sequences == 1 ? batch+1 : verification_width()+1)*row_bytes);
        if (sequences > 1) tap_scratch = DeviceBuffer(dev,(batch+1)*row_bytes);
        draft_hidden = DeviceBuffer(dev,row_bytes);
        saved_hidden = DeviceBuffer(dev,row_bytes);
    }
    LayoutBuilder layout;
    kv_layers = kv_layer_count(geometry, tuning.owned_layers, native_draft);
    const auto kv_layout = models::context::plan_paged_kv_cache(layout, kv_layers, capacity, geometry.kv_heads,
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
            state.conv_prefixes = DeviceBuffer(dev, prefix_rows() * state.conv.size());
            state.recurrence_prefixes = DeviceBuffer(dev, prefix_rows() * state.recurrence.size());
            snapshots.push_back({&state.conv, nullptr, &state.conv_prefixes});
            snapshots.push_back({&state.recurrence, nullptr, &state.recurrence_prefixes});
        }
        snapshots.push_back({nullptr, &ple_state, &ple_prefixes});
    }
    if (mtp_depth || tuning.supplied_rows) ple_prefixes = DeviceBuffer(dev, verification_width() * ple_state.size());
    if (tuning.supplied_rows && (consistent_decode || sequences > 1 || !native_draft)) records_for(tuning.supplied_rows);     // now, not in a request
    CUDA_CHECK(cudaMemcpyAsync(attention_sequence_row.data(), &active, sizeof(int), cudaMemcpyHostToDevice, context.stream()));
    context.synchronize();
    memory_mark("layer state and tables");
    slots.resize(sequences);
    for (int s = 1; s < sequences; ++s) {
        auto& slot = slots[s];
        const auto like = [&](const DeviceBuffer& b) { return b.size() ? DeviceBuffer(dev, b.size()) : DeviceBuffer(); };
        for (auto& layer : layers) {
            slot.keys.push_back(like(layer.index_keys));
            const RegionScope index(regions.index.id());
            slot.blocks.emplace_back(dev, layer.index_blocks.size());
            slot.scales.emplace_back(dev, layer.index_scales.size());
        }
        slot.draft_keys = like(draft_layer.index_keys);
        slot.draft_blocks = in_region(regions.index, [&] { return DemandDeviceBuffer(dev, draft_layer.index_blocks.size()); });
        slot.draft_scales = in_region(regions.index, [&] { return DemandDeviceBuffer(dev, draft_layer.index_scales.size()); });
        slot.taps = like(taps);
        slot.draft_hidden = like(draft_hidden); slot.saved_hidden = like(saved_hidden);
        slot.ple_state = like(ple_state); slot.ple_prefixes = like(ple_prefixes); slot.row = like(attention_sequence_row);
        slot.row.copy_from_host(&s, sizeof(int));
    }
    slots[0].keys.resize(layers.size()); slots[0].blocks.resize(layers.size()); slots[0].scales.resize(layers.size());
    // One sequence maps its whole context. Several share a pool sized by free memory and
    // map pages as each sequence grows.
    std::size_t pool_pages = logical_pages;
    // An automatic KV leaves the reserve for the headroom and for what the first passes make. A placement that was asked for takes all it may.
    set_device_headroom(runtime_headroom());
    const std::size_t reserve = tuning.kv_reserve ? tuning.kv_reserve : kRequestReserve;
    const std::size_t first_use = reserve > runtime_headroom() ? reserve - runtime_headroom() : 0;
    if (!weights.residency().experts_tiered() && weights.residency().experts_file_backed()) {
        // Routing counts without offloading, for measuring routed-expert traffic.
        route_counts = DeviceBuffer(dev, (geometry.layers.size() + weights.residency().draft_experts_tiered()) * geometry.experts * sizeof(std::int32_t));
        route_counts.fill(0);
    }
    if (!kv_placement.empty() && kv_placement != "auto" && kv_placement != "device" && kv_placement != "streamed")
        throw std::invalid_argument("Qwen4 KV placement requires auto, device or streamed");
    const bool tiered_experts = weights.residency().experts_tiered();
    // An owned stage publishes expert slots after construction. Reserve its index
    // storage before those slots can consume the budget needed by a long request.
    bool stage_index = false;
    if (sequences == 1 && !owned_mask.empty() &&
        (tiered_experts || weights.residency().experts_file_backed())) {
        const auto initial = std::size_t(index_blocks_for(std::min(context_size, batch + 1)));
        const auto full = std::size_t(index_storage_blocks());
        visit_index_planes(active, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
            stage_index |= plane.mapped_bytes_for(full * stride) > plane.mapped_bytes_for(initial * stride);
        });
    }
    const bool forced_kv_stream = kv_placement == "streamed";
    const bool forced_kv_device = kv_placement == "device";
    const std::size_t want = std::size_t(sequences) * logical_pages * page_bytes;
    // Any one sequence can use the whole context it was promised: its index has room beside everything that never gives memory back.
    // Beside resident experts it is taken at once, so it is owed from now on.
    const std::size_t whole_index = index_growth_bytes(context_size) + regions.index.held();
    regions.index.declare(!tiered_experts || stage_index ? whole_index : 0, whole_index);
    // With resident experts, an automatic KV that does not fit beside them spills its oldest
    // blocks, as it does beside tiered experts. What the recipe loads afterwards (a drafter) has its region already.
    context.synchronize();
    regions.first_use.declare(0, kv_placement.empty() ? first_use : 0);
    const bool spill_kv = kv_placement.empty() && !tiered_experts && sequences == 1 &&
        device_uncommitted(regions.kv.id()) < std::int64_t(want);
    if (tiered_experts || forced_kv_stream || !kv_placement.empty() || spill_kv) {
        // A KV that spills anyway gets what the 1-bit copy of the output head leaves: its bytes save more a round than as many bytes of old KV.
        if (spill_kv) {
            regions.first_use.declare(0);
            fit_screened_head();
        }
        const auto uncommitted = device_uncommitted(regions.kv.id());
        if (uncommitted < 0)
            throw LowMemory("Qwen4 without any KV on the card (" + region_promises() + ")", std::size_t(-uncommitted));
        const std::size_t room = std::size_t(uncommitted), expert_floor = tiered_experts ? weights.residency().staging_floor() : 0;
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
    // Experts on the card give no memory back later: a single sequence takes the index of the whole context that it was promised now,
    // before graphs and drafters can use the room, and keeps it. Several sequences take their shares with the pool below.
    if (stage_index || (!tiered_experts && !weights.residency().experts_file_backed() && sequences == 1)) {
        ensure_index(std::span<const int>(&active, 1), index_storage_blocks());
        index_premapped = true;
    }
    if (kv_stream) regions.kv.declare(std::size_t(kv_slots) * 4 * (page_bytes / kPagedKVPageSize) * std::size_t(sequences));
    else if (tiered_experts && sequences == 1) regions.kv.declare(want);
    if (tiered_experts) {
        route_counts = DeviceBuffer(dev, (geometry.layers.size() + weights.residency().draft_experts_tiered()) * geometry.experts * sizeof(std::int32_t));
        route_counts.fill(0);
        auto heat = expert_heat();
        if (!heat.empty() && weights.residency().draft_experts_tiered()) {
            const auto mean = std::accumulate(heat.begin(), heat.end(), 0.0) / heat.size();
            heat.resize(heat.size() + geometry.experts, mean * mtp_depth);
        }
        if (expert_cache_mib != 0) {
            const auto free = room(weights.residency().region()), floor = weights.residency().staging_floor() + headroom();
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
        declare_experts();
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
    // The index pages of every slot at `share` tokens, and the most they can be: one of the slots may still grow to the whole context.
    struct IndexNeed { std::size_t shares, most; };
    const auto every_share = [&](int share) {
        const auto of = [&](int slot) {
            std::size_t bytes = 0;
            visit_index_planes(slot, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
                bytes += plane.mapped_bytes_for(std::size_t(index_blocks_for(share)) * stride);
            });
            return bytes;
        };
        std::size_t shares = 0;
        for (int slot = 0; slot < sequences; ++slot) shares += of(slot);
        const auto one = of(active);
        return IndexNeed{shares, shares + (whole_index > one ? whole_index - one : 0)};
    };
    if (kv_stream) {
        pool_pages = std::size_t(sequences) * logical_pages;
        // The expert banks are already allocated. Size pinned KV from the remaining
        // host budget so scheduler admissions can wait on a genuinely shared pool.
        const auto host = pinned_host_available(dev);
        if (host / page_bytes < std::size_t(logical_pages))
            throw HostAllocationError("insufficient host memory for one Qwen4 KV context");
        pool_pages = std::min(pool_pages, host / page_bytes);
        if (sequences > 1) {
            const auto share = std::size_t(context_size) * pool_pages / (std::size_t(logical_pages) * sequences);
            regions.index.declare(regions.index.row().minimum, every_share(int(std::min<std::size_t>(context_size, share))).most);
        }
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
        // A request needs index pages beside its KV: without room for every slot's share, the pool admits fewer requests than it holds.
        const auto pages_free = [&] { return std::size_t(std::max<std::int64_t>(device_uncommitted(regions.kv.id()), 0)) / page_bytes; };
        const std::size_t most = pages_free();
        const int share = int(std::min<std::size_t>(std::size_t(context_size), std::size_t(context_size) * most / (std::size_t(logical_pages) * sequences)));
        const auto index = every_share(share);
        regions.index.declare(tiered_experts || weights.residency().experts_file_backed() ? 0 : index.shares, index.most);
        const std::size_t budget = pages_free();
        pool_pages = forced_kv_device ? std::size_t(sequences) * logical_pages
                                      : std::min<std::size_t>(std::size_t(sequences) * logical_pages, budget);
        // One request must be able to use the whole context it was promised.
        if (const auto minimum = std::size_t(logical_pages); pool_pages < minimum)
            throw LowMemory("the Qwen4 KV page pool and its request reserve", (minimum - pool_pages) * page_bytes);
        page_staging = PinnedHostBuffer(std::size_t(sequences) * logical_pages * sizeof(std::int64_t));
        for (std::size_t i = pool_pages; i-- > 0;) free_pages.push_back(std::int64_t(i));
        // Beside resident experts nothing gives memory back later: every slot takes its share of the index now and keeps it.
        if (!tiered_experts && !weights.residency().experts_file_backed()) index_share_blocks = index_blocks_for(share);
    }
    kv_page_count = int(pool_pages);
    if (sequences > 1) page_users.resize(pool_pages);
    if (index_share_blocks) {
        std::vector<int> every(sequences);
        std::iota(every.begin(), every.end(), 0);
        ensure_index(every, index_share_blocks);
    }
    if (kv_stream) kv_tier = in_region(regions.window, [&] { return TieredBuffer(dev, pool_pages * page_bytes); });
    else {
        pool = in_region(regions.kv, [&] { return DeviceBuffer(dev, pool_pages * page_bytes); });
        regions.kv.declare(regions.kv.held());
    }
    memory_mark("expert staging floor and KV pool");
    kv = std::make_unique<models::context::PagedKVCache>(kv_span(), tables.span(), kv_layout);
    if (sequences == 1) {
        std::vector<std::int64_t> offsets(logical_pages);
        for (std::size_t i = 0; i < offsets.size(); ++i) offsets[i] = i * page_bytes;
        PinnedHostBuffer pinned(offsets.size() * sizeof(std::int64_t));
        kv->tables().publish(0, 0, offsets, pinned.span(), exec());
    }
    if (kv_stream) {
        setup_kv_slots();
        regions.kv.declare(regions.kv.held());
        const auto staging = prefill_staging_bytes();
        regions.staging.declare(staging);
    }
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
    regions.first_use.declare(0);
    fit_screened_head();
    regions.state.declare(regions.state.held());
}

Program::Impl::~Impl() {
    try { context.synchronize(); } catch (...) {}
    if (export_ready) cudaEventDestroy(export_ready);
    if (cpu_miss_workspace) cudaStreamSynchronize(routed_stream.stream());
    cudaStreamSynchronize(fold_stream.stream());
    for (auto event : row_events) cudaEventDestroy(event);
    cudaStreamSynchronize(catch_up_stream.stream());
    if (catch_up_ready) cudaEventDestroy(catch_up_ready);
    if (catch_up_done) cudaEventDestroy(catch_up_done);
    if (fold_ready) cudaEventDestroy(fold_ready);
    if (features_done) cudaEventDestroy(features_done);
    if (fold_done) cudaEventDestroy(fold_done);
    report_screened_head();
    if (greedy_ready) cudaEventDestroy(greedy_ready);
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
        impl_.value = std::make_unique<Impl>(root, inventory, device, context, chunk, graphs, a8_prefill, a8_decode, kv_storage,
            protected_index, mtp_depth, proposal_head, sequences, placement, kv, file_engram,
            expert_cache_mib, tier_mtp_experts, elastic_workspace, shared_prefix_cache,
            expert_host_cache_mib, direct_expert_io, expert_prefetch, expert_file_graphs, tuning);
        warm_up();
        if (const auto missing = device_shortfall())
            throw LowMemory("the prepared Qwen4 memory budget", missing);
        // Everything the program and its recipe declared must be able to reach its peak beside the rest.
        set_device_headroom(impl_->runtime_headroom());
        if (const auto missing = region_shortfall())
            throw LowMemory("this placement (" + region_promises() + ")", missing);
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
                impl_.value.reset();
                throw runtime::CapacityError(std::string(error.what()) + " needs " + mib(error.missing) +
                                             " more device memory", error.missing);
            } catch (const DeviceAllocationError& error) {
                impl_.value.reset();
                throw runtime::CapacityError(error.what(), error.requested_bytes());
            } catch (const HostAllocationError& error) {
                impl_.value.reset();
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
        impl_.value.reset();
        throw std::runtime_error(low_memory_report(inventory, context, chunk, sequences, mtp_depth, proposal_head, tuning.workspace_output_rows, known, cause));
    }
}

void Program::warm_up() {
    impl_->context.bind_to_current_thread();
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
    // A partial store does not cover every expert yet, and a graph cannot contain a read from the file. Its windows
    // are captured by the first requests instead.
    struct Eager {
        bool& graphs;
        const bool before;
        ~Eager() { graphs = before; }
    } eager{m.graph_enabled, m.graph_enabled};
    if (m.mtp_depth && m.tuning.partial_expert_store) m.graph_enabled = false;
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
    m.read_engram_rows(prompt);
    const auto started = Clock::now();
    execute_device(prompt, 0, std::vector<int>{int(prompt.size()) - 1}, scores.data());
    m.context.synchronize();
    const auto prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    const auto link = (m.elastic_work.size() || m.allocate_kv_by_heat || m.weights.residency().cold_cache_auto() || m.weights.residency().stages_beside_compute()) && !m.weights.residency().experts_file_backed()
        ? m.weights.residency().measure_staging_bandwidth(m.context.stream()) : 0;
    m.measured_link_bytes_per_ms = link;
    const auto transfer_floor = link > 0 ? m.weights.residency().staged_weight_bytes() / link : 0.;
    // Exercise both the first eager occurrence and graph replay before growing the caches.
    for (int round = 0; round < 3 && frontier() + width <= m.context_size; ++round) {
        const int pending = token(int(prompt.size()) + round);
        if (m.mtp_depth) {
            if (m.native_draft) {
                draft_verify(pending, m.mtp_depth, scores.data());
            } else {
                std::vector<int> window(width, pending);
                adopt_proposals(std::vector<int>{0}, window, width);
                verify_device(window, scores.data());
            }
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
            if (m.native_draft) {
                propose_verify_batch(slots, pending, m.mtp_depth, scores.data());
            } else {
                std::vector<int> windows;
                for (const int id : pending) windows.insert(windows.end(), width, id);
                adopt_proposals(slots, windows, width);
                verify_batch(slots, windows, width, scores.data());
            }
            commit_batch(slots, counts);
        }
    }
    for (int s = lanes; s-- > 0;) { select(s); reset(); }
    m.context.synchronize();
    // The serving thread must run each fresh-prefill shape eagerly once so its
    // thread-local cuBLAS resources exist before CUDA Graph capture.
    m.prefill_replays.clear();
    auto warm_routes = m.expert_counts(true);
    m.kv_blocks.reset_page_misses();
    m.adapt_seed = false;
    m.adapt_rounds = 0;
    m.warming = false;
    m.graph_budget = std::max<std::size_t>(std::size_t(128) << 20, 2 * (graph_captured_bytes() - captured));
    m.memory_mark("warm pass");
    m.prime_kv_window();
    // Seed layouts without teaching the live heat policy from synthetic prompts. They do not tell either how many slots a
    // layer needs: a layout by their routes missed a fifth more than the uniform one (RTX 4090, SQ6, DFlash2: 24.0 to 29.3).
    const auto configured = m.expert_heat();
    if (m.weights.residency().direct_expert_slots()) m.weights.residency().set_slot_heat(configured);
    // The prompt timed below maps its index pages again, and a warm pass takes nothing back from the experts.
    m.rebudget(true, m.index_growth_bytes(warm_columns));
    if (m.weights.residency().direct_expert_slots()) {
        m.weights.residency().seed_expert_slots(configured.empty() ? warm_routes : configured, m.context.stream());
        m.context.synchronize();
    }
    if (link > 0 && m.weights.residency().stages_beside_compute()) {
        struct Kernels {
            std::remove_reference_t<decltype(m.weights.residency())>& experts;
            explicit Kernels(decltype(experts) experts) : experts(experts) { experts.suspend_staging(true); }
            ~Kernels() { experts.suspend_staging(false); }
        };
        m.warming = true;
        m.read_engram_rows(prompt);     // other programs may have pushed them out since
        const auto begin = Clock::now();
        {
            const Kernels only(m.weights.residency());
            execute_device(prompt, 0, std::vector<int>{warm_columns - 1}, scores.data());
            m.context.synchronize();
        }
        m.prefill_token_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count() / warm_columns;
        reset();
        m.context.synchronize();
        m.prefill_replays.clear();
        m.expert_counts(true);
        m.kv_blocks.reset_page_misses();
        m.warming = false;
        report(m.tuning.diagnostics, LogLevel::Info, "Qwen4 offload: a prompt token computes in %.4f ms, the link moves %.1f GB/s\n",
               m.prefill_token_ms, link / 1e6);
    }
    if (link > 0 && prefill_ms > transfer_floor) {
        // The warm pass gives an exposed compute rate and the copy-engine measurement
        // bounds time on the link. Round to the compression block so chunking does not
        // manufacture a partial index block at every boundary.
        // Copies planned by the host run beside the layers, so the pass took the longer of the two and not their sum.
        const auto compute_ms = m.weights.residency().stages_beside_compute() ? prefill_ms : prefill_ms - transfer_floor;
        const int block = m.geometry.compression;
        const int wide = (512 / m.geometry.paths + block) / block * block;
        m.prefill_hint = shifter_native::experts::prefill::chunk_that_hides_copies(
            m.weights.residency().staged_weight_bytes(), link, compute_ms, warm_columns, block, wide, m.chunk);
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
void Program::set_media(int slot, std::vector<int> positions, std::vector<std::pair<int, std::vector<std::uint16_t>>> spans) {
    std::vector<Impl::Media::Span> rows;
    for (auto& [start, values] : spans) rows.push_back({start, std::move(values)});
    impl_->set_media(slot, std::move(positions), std::move(rows));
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
    // What the caches can give counts, and what other parts of the program still need does not.
    set_device_headroom(m.runtime_headroom());
    const auto attainable = device_attainable(m.regions.index.id());
    std::size_t committed = 0;
    for (int slot = 0; slot < m.sequences; ++slot)
        m.visit_index_planes(slot, [&](const DemandDeviceBuffer& plane, std::size_t) {
            committed += plane.committed_bytes();
        });
    return committed + std::size_t(std::max<std::int64_t>(attainable, 0));
}
std::size_t Program::index_shortfall(std::size_t demand, int lanes) const {
    auto& m = *impl_;
    // The share that a slot keeps serves that slot alone; the rest of the budget serves whoever grows beyond it.
    std::size_t share = 0;
    if (m.index_share_blocks) m.visit_index_planes(m.active, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
        share += plane.mapped_bytes_for(std::size_t(m.index_share_blocks) * stride);
    });
    const std::size_t kept = share * std::size_t(m.sequences), budget = index_budget_bytes();
    const std::size_t room = budget > kept ? budget - kept : 0;
    const std::size_t wanted = (demand > share ? demand - share : 0) * std::size_t(std::max(lanes, 0));
    return wanted > room ? wanted - room : 0;
}
void Program::make_room(std::size_t bytes) {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.context.bind_to_current_thread();
    m.settle();
    set_device_headroom(m.runtime_headroom());
    claim_device(current_region(), bytes, true);
}
bool Program::experts_tiered() const { return impl_->weights.residency().experts_tiered(); }
bool Program::experts_file_backed() const { return impl_->weights.residency().experts_file_backed(); }
bool Program::kv_streamed() const { return impl_->kv_stream; }
bool Program::engram_file_backed() const { return !impl_->shards.empty() && bool(impl_->shards.front()->row_file); }
std::pair<std::size_t, std::size_t> Program::checkpoint_bytes(int slot) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->select(slot);
    const auto size = impl_->checkpoint_size();
    return {size.whole, size.fresh};
}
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
    return ops::detail::gated_delta_net::find_fold_geometry(impl_->replay_spec(4)).has_value();
}

int Program::proposal_rows() const { return impl_->draft_head ? impl_->draft_head->rows() : int(impl_->proposal_ids.size()); }
std::vector<std::pair<int, float>> Program::probe_draft_head(std::span<const std::uint16_t> hidden, std::span<const int> slots,
                                                                    const std::vector<std::vector<int>>& histories) {
    auto& m = *impl_;
    if (!m.draft_head || slots.empty() || hidden.size() != slots.size() * 2048 || histories.size() != slots.size())
        throw std::invalid_argument("invalid draft head probe");
    m.context.bind_to_current_thread();
    const auto stream = m.context.stream();
    DeviceBuffer rows(m.context.device(), hidden.size_bytes()), out(m.context.device(), slots.size() * 4 + 4);
    rows.copy_from_host(hidden.data(), hidden.size_bytes());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const auto& text = histories[i];
        if (text.empty()) m.draft_head->reset(slots[i]);
        else m.draft_head->refresh(slots[i], std::span(text).first(text.size() - 1), text.back(), stream);
        m.context.synchronize();
    }
    std::vector<std::pair<int, float>> result(slots.size());
    auto* tokens = static_cast<std::int32_t*>(out.data());
    m.draft_head->propose(rows.data(), slots, tokens, nullptr, stream);
    m.context.synchronize();
    std::vector<std::int32_t> best(slots.size());
    out.copy_to_host(best.data(), best.size() * 4);
    for (std::size_t i = 0; i < slots.size(); ++i) {        // the share is of a row that is drafted alone
        std::int32_t both[2];
        m.draft_head->propose(static_cast<const std::uint16_t*>(rows.data()) + i * 2048, slots.subspan(i, 1), tokens, reinterpret_cast<float*>(tokens + 1), stream);
        m.context.synchronize();
        out.copy_to_host(both, sizeof(both));
        if (both[0] != best[i]) throw std::logic_error("a draft head's row has another token alone than among others");
        result[i] = {best[i], std::bit_cast<float>(both[1])};
    }
    return result;
}
std::vector<int> Program::draft(int pending,int count) { AllocationBudgetScope scope(resources_); impl_->settle();
    // Drafts that supplied tokens may replace come from the kernels of the rounds around them.
    if (impl_->tuning.supplied_rows && impl_->sequences > 1)
        return impl_->draft_batch(std::vector<int>{impl_->active}, std::vector<int>{pending}, count).front();
    return impl_->draft(pending,count);
}
std::vector<float> Program::verify(std::span<const int> ids) { AllocationBudgetScope scope(resources_); impl_->settle(); return impl_->verify(ids); }
std::uintptr_t Program::cuda_stream() const {
    return reinterpret_cast<std::uintptr_t>(impl_->context.stream());
}
std::vector<int> Program::draft_verify(int pending, int count, void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    if (!scores) throw std::invalid_argument("missing MTP device scores");
    auto tokens = impl_->draft(pending, count);
    // Consistent execution verifies a sequence alone as it verifies several.
    if (impl_->consistent_decode && !tokens.empty() && impl_->proposal.size() > 1)
        impl_->verify_batch(std::vector<int>{impl_->active}, std::vector<int>(impl_->proposal), int(impl_->proposal.size()), scores);
    else impl_->verify(impl_->proposal, scores);
    return tokens;
}
void Program::verify_device(std::span<const int> ids, void* scores) { AllocationBudgetScope scope(resources_); impl_->settle();
    if (!scores) throw std::invalid_argument("missing MTP device scores");
    const std::vector<int> slot{impl_->active};
    impl_->supply_proposals(slot, ids, int(ids.size()));
    // Several sequences, and a program without a draft layer, verify through the GDN records alone.
    if (ids.size() > 1 && (impl_->consistent_decode || (impl_->tuning.supplied_rows && (impl_->sequences > 1 || !impl_->native_draft))))
        impl_->verify_batch(slot, ids, int(ids.size()), scores);
    else impl_->verify(ids,scores);
}
void Program::enqueue_prefill(std::span<const int> ids, int start) { AllocationBudgetScope scope(resources_); impl_->settle();
    // With a drafter too: it reads features and draft cache only after the prompt's last chunk, which waits for all of them.
    const bool overlap = impl_->verification_start < 0 && ids.size() >= 64;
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
std::vector<int> Program::execute_decode_batch_argmax(std::span<const int> slots, std::span<const int> tokens) {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    if (impl_->mtp_depth) throw std::invalid_argument("batched ordinary decode requires MTP off");
    std::vector<int> winners(tokens.size());
    impl_->execute_decode_batch(slots, tokens, nullptr, winners);
    return winners;
}
void Program::prepare_external_verifier(int width, bool consistent) {
    AllocationBudgetScope scope(resources_);
    auto& target = *impl_;
    target.settle();
    if (width < 1 || width > 8 || width > target.chunk || target.mtp_depth ||
        target.sequences != 1 || target.kv_stream || !target.history.empty() ||
        target.verification_start >= 0 || target.external_verification_width)
        throw std::invalid_argument("external verification requires one reset resident sequence");
    target.context.bind_to_current_thread();
    // Allocate the complete snapshot set before publishing the verifier.
    std::vector<Impl::Snapshot> snapshots;
    std::vector<DeviceBuffer> buffers;
    // Consistent windows of two or more rows record their GDN transitions and fold the accepted rows at the commit
    // (the batched path's records, one set per window width); only a one-row window then needs a GDN prefix copy.
    bool fold = consistent && width >= 2;
    for (int rows = 2; fold && rows <= width; ++rows)
        fold = ops::detail::gated_delta_net::find_fold_geometry(target.replay_spec(rows)).has_value();
    auto reserve = [&](Impl::Snapshot snapshot, int slots) {
        const auto bytes = snapshot.state().bytes;
        buffers.emplace_back(target.context.device(), slots * bytes);
        snapshots.push_back(snapshot);
    };
    for (auto& layer : target.layers) {
        if (layer.compact < 0) continue;
        reserve({&layer.conv, nullptr, &layer.conv_prefixes, true}, fold ? 1 : width);
        reserve({&layer.recurrence, nullptr, &layer.recurrence_prefixes, true}, fold ? 1 : width);
    }
    reserve({nullptr, &target.ple_state, &target.ple_prefixes}, width);
    target.clear_graphs();
    for (std::size_t i = 0; i < snapshots.size(); ++i)
        *snapshots[i].prefixes = std::move(buffers[i]);
    target.snapshots = std::move(snapshots);
    target.external_verification_width = width;
    target.consistent_decode = consistent;
    target.window_records = fold;
    if (fold) {
        target.window_offsets = DeviceBuffer(target.context.device(), sizeof(std::int64_t));
        const std::int64_t offset = target.gdn_offset(target.active);
        CUDA_CHECK(cudaMemcpy(target.window_offsets.data(), &offset, sizeof(offset), cudaMemcpyHostToDevice));
        for (int rows = 2; rows <= width; ++rows) target.records_for(rows);
    }
    // Consistent execution gives every window width of an INT8 channel projection the tensor-core kernel;
    // views prepared later take the flag from the program when they are built.
    const auto mark = [&](PreparedSq8& prepared) { prepared.view.narrow_window_mma = consistent; };
    for (auto& entry : target.channel_weights) mark(entry.second);
    for (auto& layer : target.layers) {
        mark(layer.gdn_input);
        mark(layer.attention_input);
        mark(layer.shared_gate_up);
        mark(layer.gdn_unpacked);
    }
}

void Program::Impl::begin_external_verification(std::span<const int> ids) {
    if (ids.empty() || ids.size() > std::size_t(external_verification_width) ||
        verification_start >= 0 || failed ||
        ids.size() + history.size() > std::size_t(context_size) ||
        std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= geometry.vocab; }))
        throw std::invalid_argument("invalid external verification window");
    verified.assign(ids.begin(), ids.end());
    verification_start = int(history.size());
    window_recorded = window_records && ids.size() >= 2;
}

std::vector<int> Program::verify_external(std::span<const int> ids) {
    AllocationBudgetScope scope(resources_);
    auto& target = *impl_;
    target.settle();
    std::vector<int> rows(ids.size()), winners(ids.size());
    std::iota(rows.begin(), rows.end(), 0);
    target.begin_external_verification(ids);
    target.execute(ids, target.verification_start, rows, winners.data());
    return winners;
}

std::uintptr_t Program::record_features(const std::vector<int>& layers, bool on_card) {
    AllocationBudgetScope scope(resources_);
    auto& target = *impl_;
    target.settle();
    auto& features = target.features;
    if (layers.empty() || std::any_of(layers.begin(), layers.end(), [&](int layer) { return layer < 0 || layer >= int(target.geometry.layers.size()); }))
        throw std::invalid_argument("the requested feature layers are not layers of this model");
    if (features.ring && features.layers != layers) throw std::invalid_argument("the target records other feature layers already");
    if (!features.ring) {
        features.layers = layers;
        features.ring_bytes = layers.size() * features.kPositions * target.geometry.width * sizeof(std::uint16_t);
        const std::size_t bytes = std::size_t(std::max(target.sequences, 1)) * features.ring_bytes;
        if (on_card) {
            target.tap_device = DeviceBuffer(target.context.device(), bytes);
            CUDA_CHECK(cudaMemsetAsync(target.tap_device.data(), 0, bytes, target.context.stream()));
            features.ring = static_cast<std::byte*>(target.tap_device.data());
        } else {
            target.tap_host = PinnedHostBuffer(bytes);
            std::memset(target.tap_host.data(), 0, bytes);
            features.ring = static_cast<std::byte*>(target.tap_host.data());
        }
        target.clear_graphs();
    }
    return reinterpret_cast<std::uintptr_t>(features.ring);
}

// The copy is fitted from the packed rows themselves, tile by tile, in the basis they are stored in. It only saves time, so it is made last (a KV that spills is planned after it) and
// takes nothing from the experts, the KV pool, the index of the whole context, a drafter to come or the headroom: without room the packed head scores every row.
void Program::Impl::fit_screened_head() {
    using Head = ops::ScreenedHead;
    if (screened_head_memory.size() || !weights.entries().contains("lm_head.weight")) return;
    const auto& bank = weights.at("lm_head.weight");
    constexpr int kTile = 4096;
    const std::size_t proxy = Head::proxy_bytes(bank.rows), size = proxy + Head::scratch_bytes(bank.rows);
    screened_head_state = {tuning.screened_head, bank.packed ? int(bank.encoding) : 0, consistent_decode, !bank.joined_codes, !bank.host_resident,
                           !expert_device_bytes, bank.packed && !bank.tile_columns && bank.width == Head::kWidth && bank.rows % 16 == 0 &&
                               (ops::grouped_encoding(bank.encoding) || bank.encoding == ops::PackedRowEncoding::SQ8),
                           size + std::size_t(kTile) * bank.width * 2, std::size_t(std::max<std::int64_t>(device_uncommitted(regions.copy.id()), 0))};
    if (!screened_head_state.fits()) return;
    screened_head_memory = in_region(regions.copy, [&] { return DeviceBuffer(context.device(), size); });
    regions.copy.declare(regions.copy.held());
    load_ledger.weights += screened_head_memory.size();
    screened_head_state.bytes = screened_head_memory.size();
    auto* memory = static_cast<std::byte*>(screened_head_memory.data());
    CUDA_CHECK(cudaMemsetAsync(memory, 0, screened_head_memory.size(), context.stream()));
    screened_head.proxy = memory;
    screened_head.scratch = memory + proxy;
    screened_head.rows = bank.rows;
    auto rows = bank.packed_rows();
    rows.signs = nullptr;
    DeviceBuffer values(context.device(), std::size_t(kTile) * bank.width * 2);
    for (int first = 0; first < bank.rows; first += kTile) {
        const int count = std::min(kTile, bank.rows - first);
        CUDA_CHECK(ops::materialize_packed_rows(rows, bank.encoding, bank.width, first, count, values.data(), context.stream()));
        CUDA_CHECK(ops::fit_screened_head(screened_head, values.data(), first, count, context.stream()));
    }
    if (tuning.screened_head == 2) {
        screened_head_audit = DeviceBuffer(context.device(), 5 * sizeof(std::uint64_t));
        CUDA_CHECK(cudaMemsetAsync(screened_head_audit.data(), 0, screened_head_audit.size(), context.stream()));
    }
    context.synchronize();
}

void Program::Impl::report_screened_head() {
    if (!screened_head_audit.size()) return;
    std::uint64_t n[5]{};
    if (cudaMemcpy(n, screened_head_audit.data(), sizeof(n), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    std::fprintf(stderr, "screened head: %llu rows, best row listed %llu, same best row %llu, %.1f rows scored again a pass, %llu passes\n",
                 (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)n[2], n[4] ? double(n[3]) / double(n[4]) : 0.0,
                 (unsigned long long)n[4]);
}

bool Program::Impl::drafts_from_output_head() const {
    if (!weights.entries().contains("lm_head.weight")) return false;
    const auto& head = weights.at("lm_head.weight");
    return head.packed && ops::projects_mapped_rows(head.encoding) && !head.joined_codes && !head.host_resident &&
           !head.tile_columns && head.rows == geometry.vocab;
}
bool Program::supports_block_drafter() const { return impl_->drafts_from_output_head(); }

std::shared_ptr<ops::BlockDrafter> Program::create_block_drafter(ops::BlockDrafterSetup setup, bool recorded,
                                                                std::shared_ptr<AllocationBudget> budget) {
    auto& m = *impl_;
    if (!supports_block_drafter()) throw std::invalid_argument("the CUDA block drafter needs the whole packed output head in device memory");
    const auto& head = m.weights.at("lm_head.weight");
    if (recorded && !m.features.ring) throw std::invalid_argument("the target records no features for the block drafter");
    m.context.bind_to_current_thread();
    setup.device = m.context.device().index();
    setup.head = head.packed_rows();
    setup.head.signs = head.rotation_signs;
    setup.head_encoding = head.encoding;
    // A drafter that reads the program's features may queue its next block behind the window on the card, which then reads
    // the anchor's embedding row itself: from the device, or from the host planes, pinned here once.
    if (const Bank* bank = m.token_bank; recorded && bank && bank->packed && !bank->row_file && !bank->rotation_signs &&
        !bank->fields.contains("signs") && !bank->tile_columns && bank->width == 2048 && bank->rows >= m.geometry.vocab) {
        const int bits = int(bank->encoding);
        if (bits == 4 || bits == 5 || bits == 6 || bits == 8 || bits == 9) {
            if (!m.drafter_tokens.codes) {
                ops::PackedRows planes = bank->packed_rows();
                const std::size_t rows = std::size_t(bank->rows), code = rows * (bank->width / 8 * bits);
                const std::size_t group = planes.groups ? rows * (bank->width / 16) : 0;
                const auto up = [](std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); };
                if (bank->at("q").host.size()) {        // else the planes are in device memory
                    m.drafter_token_pages = PinnedHostBuffer(up(code) + up(group) + rows * 2);
                    auto* at = static_cast<std::uint8_t*>(m.drafter_token_pages.data());
                    std::memcpy(at, planes.codes, code);
                    planes.codes = at;
                    if (group) planes.groups = static_cast<std::uint8_t*>(std::memcpy(at + up(code), planes.groups, group));
                    planes.scales = std::memcpy(at + up(code) + up(group), planes.scales, rows * 2);
                }
                m.drafter_tokens = planes;
            }
            setup.tokens = m.drafter_tokens;
            setup.token_encoding = bank->encoding;
        }
    }
    for (int slot = 0; slot < std::max(m.sequences, 1); ++slot)
        setup.features.push_back(recorded ? m.features.rows_of(slot) : nullptr);
    {
        // Experts partly in RAM hold all the memory measured free at load: they make room for the drafter.
        AllocationBudgetScope scope(resources_);
        m.settle();
        set_device_headroom(m.runtime_headroom());
        // A drafter with a reservation of its own (on a split) is charged there, and takes nothing from this program.
        claim_device(current_region(), (budget ? 0 : ops::BlockDrafter::required_bytes(setup)) + (recorded ? m.round_ahead_bytes() : 0), true);
        if (recorded) m.setup_round_ahead();
        if (!impl_.rounds) impl_.rounds = std::make_unique<host::RoundWorker>();
    }
    AllocationBudgetScope scope(budget ? std::move(budget) : resources_);
    return std::make_shared<ops::BlockDrafter>(setup);
}

std::vector<float> Program::score_external(std::span<const int> ids) {
    AllocationBudgetScope scope(resources_);
    auto& target = *impl_;
    target.settle();
    std::vector<int> rows(ids.size());
    std::iota(rows.begin(), rows.end(), 0);
    target.begin_external_verification(ids);
    return target.execute(ids, target.verification_start, rows);
}

void Program::commit(int count) { AllocationBudgetScope scope(resources_); impl_->settle(); impl_->commit(count); }
std::vector<std::vector<int>> Program::draft_batch(std::span<const int> slots, std::span<const int> pending, int count) {
    AllocationBudgetScope scope(resources_);
    return impl_->draft_batch(slots, pending, count);
}
void Program::adopt_proposals(std::span<const int> slots, std::span<const int> ids, int width) {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    impl_->adopt_proposals(slots, ids, width);
}
void Program::verify_batch(std::span<const int> slots, std::span<const int> ids, int width, void* scores, std::span<const std::uint32_t> trees) { AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->supply_proposals(slots, ids, width);
    impl_->verify_batch(slots, ids, width, scores, nullptr, trees);
}
Program::DraftedRound Program::verify_drafted(int slot, int pending, ops::BlockDrafter& drafter, int sequence, std::span<const double> row_worth,
                                              double trust, const std::int32_t* tail, int tree, float temperature, int first) {
    DraftedRound round;
    round.block.resize(ops::BlockDrafter::kResult);
    auto* block = round.block.data();
    if (row_worth.size() < 2 || row_worth.size() > 8 || tree < 0 || tree > ops::BlockDrafter::kGuesses || !(temperature > 0)) throw std::invalid_argument("invalid Qwen4 drafted round");
    // From here to the end of the gather the card holds work back: only host work and the wait for the draft may come in between.
    struct Held {
        Impl::RoundAhead* round;
        ~Held() { if (round) round->open(), round->slot = -1; }
    } held{impl_->ahead.get()};
    bool queued = false;
    {
        AllocationBudgetScope scope(resources_); impl_->settle();
        queued = impl_->queue_round_ahead(slot, pending);
    }
    // The rows of a proposal are gathered as soon as the card has chosen it.
    std::vector<int> found{pending};
    const auto gather = [&] { impl_->gather_round_ahead(found, int(found.size()) - 1); };
    impl_->host_timing.start();
    if (queued) {
        gather();
        while (found.size() < row_worth.size()) {
            const auto id = drafter.early(sequence, int(found.size()) - 1);
            if (id < 0) break;
            found.push_back(id);
            gather();
        }
    }
    drafter.take(sequence, block);
    if (tail) drafter.set_tail(sequence, tail);
    const auto* confidence = reinterpret_cast<const float*>(block) + 8;
    double survival = 1, tokens = 1, best = 0;
    std::size_t count = 0;
    for (std::size_t k = 1; k < row_worth.size(); ++k) {
        const double value = confidence[k - 1];
        survival *= std::isfinite(value) ? std::min(std::max(value * trust, 0.0), 1.0) : 0.0;
        tokens += survival;
        if (const double gain = tokens - row_worth[k]; !count || gain > best) { best = gain; count = k; }
    }
    shifter::draft_tree::Window window{{pending}, {-1}};
    const auto table = drafter.candidates(sequence);
    if (tree && !table.empty()) {
        const int side_depth = impl_->tree_side_depth(int(impl_->history_of(slot).size()), int(row_worth.size()), 0);       // 0: a line, the tree's likeliest path
        const auto words = shifter::draft_tree::grow({table.data(), ops::BlockDrafter::kGuesses}, temperature);
        const auto nodes = shifter::draft_tree::nodes_of(words.data(), std::min(tree, int(row_worth.size()) - 1), side_depth);
        window = shifter::draft_tree::grown(pending, std::span(nodes).first(shifter::draft_tree::paid(nodes, row_worth)));
    } else {
        for (std::size_t k = 0; k < count; ++k) { window.tokens.push_back(int(block[k])); window.parents.push_back(int(k)); }
    }
    const int width = int(window.tokens.size()), line = window.line();
    const auto word = window.word();
    AllocationBudgetScope scope(resources_); impl_->settle();
    if (queued) {
        // The first rows are the likeliest path, which the drafter's own walk took and the gather above knows.
        found.resize(std::min<std::size_t>(found.size(), line));
        for (int row = 1; row < line; ++row) {
            if (row < int(found.size()) && found[row] == window.tokens[row]) continue;
            found.assign(window.tokens.begin(), window.tokens.begin() + row + 1);
            gather();
        }
        for (int row = line; row < width; ++row) {
            const auto path = window.path(row);
            impl_->gather_round_ahead(path, int(path.size()) - 1, row);
        }
        impl_->open_round_ahead(window.tokens);
        held.round = nullptr;
    }
    impl_->adopt_proposals({&slot, 1}, window.tokens, width);
    const auto best_ids = impl_->verify_greedy({&slot, 1}, window.tokens, width, &drafter, first, {&word, 1});
    round.rows = width;
    round.line = line;
    const auto& taken = impl_->taken;
    if (word && taken.last >= line) {
        for (int n = 0; n < taken.count; ++n) {
            const int row = int(window_tree::on_path(taken.path, n));
            round.aside += row >= line;
            round.best.push_back(best_ids[row]);
            if (n) round.drafts.push_back(window.tokens[row]);
        }
    } else {
        impl_->taken = {};
        round.best.assign(best_ids.begin(), best_ids.begin() + line);
        round.drafts.assign(window.tokens.begin() + 1, window.tokens.begin() + line);
    }
    return round;
}
void Program::begin_drafted(int slot, int pending, std::shared_ptr<ops::BlockDrafter> drafter, int sequence, std::vector<double> row_worth,
                            double trust, std::vector<std::int32_t> tail, int tree, float temperature, int first) {
    if (!drafter || (!tail.empty() && tail.size() != std::size_t(ops::BlockDrafter::kTail))) throw std::invalid_argument("invalid Qwen4 drafted round");
    impl_->context.bind_to_current_thread();
    if (!impl_.rounds) throw std::logic_error("the Qwen4 program has no block drafter to begin a round with");
    drafted_error_ = nullptr;
    drafted_open_ = true;
    impl_.rounds->start([this, slot, pending, sequence, trust, tree, temperature, first, drafter = std::move(drafter), row_worth = std::move(row_worth), tail = std::move(tail)] {
        const auto before = work_mark();
        try {
            impl_->context.bind_to_current_thread();
            drafted_ = verify_drafted(slot, pending, *drafter, sequence, row_worth, trust, tail.empty() ? nullptr : tail.data(), tree, temperature, first);
        } catch (...) {
            drafted_error_ = std::current_exception();
            drafted_began_ = work_mark() != before;
        }
    });
}

void Program::rethrow_drafted() {
    if (!drafted_error_) return;
    if (std::exchange(drafted_began_, false)) ++impl_->begun;       // the caller took its mark after the round had begun: this one tells it
    std::rethrow_exception(std::exchange(drafted_error_, nullptr));
}

void Program::abandon_drafted() {
    static_cast<void>(*impl_);
    drafted_open_ = false;
    rethrow_drafted();
}

Program::DraftedRound Program::finish_drafted() {
    static_cast<void>(*impl_);
    if (!std::exchange(drafted_open_, false)) throw std::logic_error("no Qwen4 drafted round was begun");
    rethrow_drafted();
    return std::exchange(drafted_, {});
}

std::vector<int> Program::verify_greedy(std::span<const int> slots, std::span<const int> ids, int width,
                                       ops::BlockDrafter* drafter, int first, std::span<const std::uint32_t> trees) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->supply_proposals(slots, ids, width);
    return impl_->verify_greedy(slots, ids, width, drafter, first, trees);
}
bool Program::takes_trees() { return !*tree_refusal(); }
const char* Program::tree_refusal() { impl_->settle(); return impl_->tree_refusal(); }
int Program::tree_side_depth(int start, int columns, int longest) { impl_->settle(); return impl_->tree_side_depth(start, columns, longest); }
void Program::commit_batch(std::span<const int> slots, std::span<const int> counts, std::span<const std::uint32_t> paths) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    impl_->commit_batch(slots, counts, paths);
}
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
void Program::close() { impl_.rounds.reset(); impl_.value.reset(); }
std::vector<unsigned long long> Program::replay_counters() {
    impl_->context.synchronize();
    return impl_->weights.residency().replay_counters();
}

std::vector<std::array<std::uint64_t, 10>> Program::prefill_traffic(bool enabled) {
    return impl_->weights.residency().prefill_traffic(enabled);
}

void Program::set_miss_timing(const std::string& path) {
    auto& m = *impl_;
    m.settle();
    m.miss_timing.reset(path.empty() ? nullptr : std::fopen(path.c_str(), "a"));
    if (!path.empty() && !m.miss_timing) throw std::runtime_error("cannot open the miss timing log");
}

namespace {
struct RegisteredExpertRows : shifter_native::experts::HostExpertRows {
    static constexpr std::size_t alignment = 64 * 1024;
    static constexpr std::size_t huge_alignment = std::size_t(2) << 20;
    HostReservation reservation;
    std::unique_ptr<void, decltype(&std::free)> allocation;

    // `huge` asks for transparent huge pages: a large buffer another driver imports as user memory then costs far fewer
    // page-table entries per submission.
    explicit RegisteredExpertRows(std::size_t capacity, bool huge = false)
        : HostExpertRows{nullptr, (capacity + (huge ? huge_alignment : alignment) - 1) / (huge ? huge_alignment : alignment) *
                                      (huge ? huge_alignment : alignment)},
          reservation(bytes), allocation(std::aligned_alloc(huge ? huge_alignment : alignment, bytes), &std::free) {
        if (!allocation) throw std::bad_alloc();
        if (huge) madvise(allocation.get(), bytes, MADV_HUGEPAGE);
        std::memset(allocation.get(), 0, bytes);
        CUDA_CHECK(cudaHostRegister(allocation.get(), bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
        data = allocation.get();
    }
    ~RegisteredExpertRows() { cudaHostUnregister(data); }
};
}

void Program::set_layer_split(int first_layer) {
    auto& m = *impl_;
    m.context.bind_to_current_thread();
    if (first_layer < 0 || first_layer >= int(m.layers.size())) throw std::invalid_argument("invalid split layer");
    const std::size_t bytes = std::max(std::size_t(m.geometry.full_width()) * 2, m.split_input_capacity());
    if (first_layer && m.split_input.size() < bytes) {
        m.clear_graphs();   // captured steps read the previous address
        m.split_input = DeviceBuffer(m.context.device(), bytes);
    }
    if (first_layer != m.split_first_layer) m.clear_graphs();   // captured steps start at a fixed layer
    m.split_first_layer = first_layer;
}

void Program::set_layer_split_input(const std::uint16_t* residual, std::size_t count) {
    auto& m = *impl_;
    const auto width = std::size_t(m.geometry.full_width());
    if (!m.split_first_layer || !count || count % width || count / width > m.split_input_rows())
        throw std::invalid_argument("layer split input has the wrong size");
    m.context.bind_to_current_thread();
    if (m.split_input.size() < std::max(count * 2, m.split_input_capacity())) {
        AllocationBudgetScope scope(resources_);
        m.clear_graphs();
        m.split_input = DeviceBuffer(m.context.device(), std::max(count * 2, m.split_input_capacity()));
    }
    m.split_input_bytes = count * 2;
    CUDA_CHECK(cudaMemcpyAsync(m.split_input.data(), residual, count * 2, cudaMemcpyHostToDevice, m.context.stream()));
}

void Program::set_head_export(bool enabled, int first, int stop) {
    auto& m = *impl_;
    m.export_scored = false;
    m.export_first = first;
    m.export_stop = stop;
    if (enabled == m.exports_head) return;
    if (enabled && (!m.split_first_layer || m.mtp_depth))
        throw std::invalid_argument("only an ordinary split stage exports its head input");
    m.context.bind_to_current_thread();
    m.context.synchronize();
    m.clear_graphs();       // captured steps end differently
    if (!m.head_export) {
        const AllocationBudgetScope scope(resources_);
        const auto best = (std::size_t(m.geometry.width) * 2 + alignof(Impl::HeadBest) - 1) / alignof(Impl::HeadBest) * alignof(Impl::HeadBest);
        m.head_export_memory = PinnedHostBuffer(best + sizeof *m.export_best);
        m.head_export = static_cast<std::uint16_t*>(m.head_export_memory.data());
        m.export_best = reinterpret_cast<Impl::HeadBest*>(static_cast<std::byte*>(m.head_export_memory.data()) + best);
    }
    if (!m.export_ready) CUDA_CHECK(cudaEventCreateWithFlags(&m.export_ready, cudaEventDisableTiming));
    m.exports_head = enabled;
}

std::span<const std::uint16_t> Program::head_input() const {
    if (!impl_->head_export) throw std::invalid_argument("no head input was exported");
    return {impl_->head_export, std::size_t(impl_->geometry.width)};
}

void Program::Impl::score_head_range(std::span<const std::uint16_t> input, int first, int stop) {
    auto& m = *this;
    const auto& bank = m.weights.at("lm_head.weight");
    const int width = m.geometry.width, rows = stop - first;
    if (!bank.packed || bank.host_resident || bank.encoding != ops::PackedRowEncoding::SQ6 || bank.tile_columns ||
        first < 0 || rows <= 0 || stop > bank.rows || first % 16 || rows % 16 || input.size() != std::size_t(width))
        throw std::invalid_argument("a head range needs a resident SQ6 head, 16-row bounds and one input row");
    m.context.bind_to_current_thread();
    if (m.range_logits.size() < std::size_t(rows) * 4) {
        const auto device = m.context.device();
        m.context.synchronize();
        m.range_row = DeviceBuffer(device, std::size_t(width) * 2);
        m.range_staging = DeviceBuffer(device, std::size_t(width) * 4);
        m.range_parts = DeviceBuffer(device, std::size_t(width) * 2 * 2);
        m.range_logits = DeviceBuffer(device, std::size_t(rows) * 4);
        m.range_best = DeviceBuffer(device, 8);
    }
    auto packed = bank.packed_rows();
    packed.codes += std::size_t(first) * width * static_cast<int>(bank.encoding) / 8;
    packed.groups += std::size_t(first) * (width / 16);
    packed.scales = static_cast<const std::uint16_t*>(packed.scales) + first;
    const auto stream = m.context.stream();
    CUDA_CHECK(cudaMemcpyAsync(m.range_row.data(), input.data(), input.size_bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(ops::prepare_packed_a16(m.range_row.data(), bank.rotation_signs, static_cast<float*>(m.range_staging.data()),
                                       width, 1, stream));
    // FP32 scores: rounding this range first could tie or reorder it against another GPU's.
    CUDA_CHECK(ops::project_sq6_g4_head(packed, static_cast<const float*>(m.range_staging.data()), m.range_parts.data(),
                                        width, rows, 1, m.range_logits.data(), stream, true));
}

std::vector<float> Program::project_head(std::span<const std::uint16_t> input, int first, int stop) {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.score_head_range(input, first, stop);
    std::vector<float> scores(stop - first);
    CUDA_CHECK(cudaMemcpyAsync(scores.data(), m.range_logits.data(), scores.size() * 4, cudaMemcpyDeviceToHost, m.context.stream()));
    m.context.synchronize();
    return scores;
}

void Program::Impl::queue_head_best(std::span<const std::uint16_t> input, int first, int stop, HeadBest* out) {
    score_head_range(input, first, stop);
    CUDA_CHECK(ops::largest_score(static_cast<const float*>(range_logits.data()), stop - first,
                                                     range_best.data(), context.stream()));
    CUDA_CHECK(cudaMemcpyAsync(out, range_best.data(), sizeof *out, cudaMemcpyDeviceToHost, context.stream()));
}

static std::pair<float, int> checked_best(float score, int row, int first, int stop) {
    if (row < 0 || row >= stop - first) throw std::runtime_error("the head scores are not numbers");
    return {score, first + row};
}

std::pair<float, int> Program::head_winner(std::span<const std::uint16_t> input, int first, int stop) {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    Impl::HeadBest best{};
    m.queue_head_best(input, first, stop, &best);
    m.context.synchronize();
    return checked_best(best.score, best.row, first, stop);
}

std::pair<float, int> Program::take_head_best() {
    auto& m = *impl_;
    if (!m.export_scored) throw std::logic_error("no step scored its own head rows");
    m.export_scored = false;
    m.context.bind_to_current_thread();
    m.context.synchronize();
    return checked_best(m.export_best->score, m.export_best->row, m.export_first, m.export_stop);
}

void Program::wait_for_layer_stage() {
    auto& m = *impl_;
    m.context.bind_to_current_thread();
    m.context.synchronize();
}

void Program::prepare_partial_layer() {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.settle();
    m.context.bind_to_current_thread();      // stages on several GPUs are filled from one thread
    auto& residency = m.weights.residency();
    if (!residency.pooled() || m.replay_policy != 5 || !m.all_reset())
        throw std::logic_error("partial placement requires the pooled store on a reset stage");
    // Shape the cache around the largest declared prompt workspace before publishing
    // any VRAM-only expert. A later legacy resize could evict its sole copy.
    m.reserve_workspace(m.chunk);
    std::vector<std::int32_t> seed(m.layers.size() * m.geometry.experts);
    for (std::size_t layer = 0; layer < m.layers.size(); ++layer)
        if (m.owns(layer))
            for (int e = 0; e < m.geometry.experts; ++e)
                seed[layer * m.geometry.experts + e] = m.geometry.experts - e;
    residency.fill_host_policy(seed, int(residency.host_policy_seed_tokens()), m.context.stream());
    residency.seal_partial_store();
}

std::array<unsigned long long, 4> Program::kv_cache_counters() {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    const auto counts = impl_->kv_blocks.counters();
    return {counts[0], counts[1], counts[2], counts[3]};
}

std::array<std::uint64_t, 8> Program::partial_layer_statistics() {
    impl_->settle();
    return impl_->weights.residency().partial_statistics();
}

void Program::set_compact_layer_decode(bool enabled, bool retain_wide) {
    impl_->compact_layer_decode = enabled;
    impl_->retain_wide_expert_staging = retain_wide;
}

void Program::set_selection_log(const std::string& path) {
    impl_->settle();
    if (!path.empty() && impl_->graph_enabled) throw std::invalid_argument("selection traces need cuda_graphs disabled");
    impl_->selection_log.reset(path.empty() ? nullptr : std::fopen(path.c_str(), "wb"));
    if (!path.empty() && !impl_->selection_log) throw std::runtime_error("cannot open the selection log");
}

void Program::set_residency_log(const std::string& path) {
    impl_->settle();
    impl_->weights.residency().set_residency_log(path.c_str());
}

void Program::configure_expert_residency(int lag, long long hysteresis, unsigned long long budget_bytes, unsigned heat_keep,
                                          int seed_tokens, int max_slots, bool exchange) {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.settle();
    ExpertResidency::HostPolicy policy;
    policy.lag = lag; policy.hysteresis = hysteresis; policy.budget_bytes = budget_bytes;
    policy.heat_keep = heat_keep; policy.seed_tokens = seed_tokens; policy.max_slots = max_slots;
    policy.exchange = exchange;
    auto& residency = m.weights.residency();
    residency.configure_host_policy(policy);
    if (residency.below_least_slots()) m.expert_device_bytes = m.expert_budget = residency.place_experts(residency.staging_floor(), nullptr, m.geometry.experts);
}

std::array<unsigned long long, 3> Program::residency_counters() {
    AllocationBudgetScope scope(resources_);
    impl_->settle();
    return impl_->weights.residency().host_policy_statistics();
}

void Program::Impl::host_policy_boundary(int count, int sequence_rows) {
    auto& residency = weights.residency();
    if (replay_policy != 5 || !residency.host_policy_configured() || verification_start >= 0) return;
    if (count == 1 && sequence_rows == 1 && residency.host_policy_filled() && geometry.paths == 8 && geometry.experts >= 20 &&
        (compact_layer_decode || std::getenv("SHIFTER_CUDA_COMPACT_DECODE") || std::getenv("SHIFTER_CUDA_FAST_WIDTH_ONE"))) {
        const auto entries = layers.size() * 8;
        if (host_policy_width_one_ids.size() != entries * sizeof(int))
            host_policy_width_one_ids = PinnedHostBuffer(entries * sizeof(int));
        auto* ids = static_cast<int*>(host_policy_width_one_ids.data());
        residency.read_width_one_routes(ids, context.stream());
        context.synchronize();
        // Keep the dense baseline consistent for the next prefill chunk.
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            if (!owns(layer)) continue;
            for (const int id : std::span(ids + layer * 8, 8))
                if (id >= 0 && id < geometry.experts) ++host_policy_previous[layer * geometry.experts + id];
        }
        residency.step_host_policy({ids, entries}, context.stream(), true);
        return;
    }
    if (host_policy_counts.size() != route_counts.size())
        host_policy_counts = PinnedHostBuffer(route_counts.size());
    CUDA_CHECK(cudaMemcpyAsync(host_policy_counts.data(), route_counts.data(), route_counts.size(),
                               cudaMemcpyDeviceToHost, context.stream()));
    context.synchronize();
    const std::span<const std::int32_t> now{static_cast<const std::int32_t*>(host_policy_counts.data()),
                                           route_counts.size() / sizeof(std::int32_t)};
    host_policy_previous.resize(now.size());
    std::vector<std::int32_t> delta(now.size());
    for (std::size_t i = 0; i < now.size(); ++i) {
        const auto previous = host_policy_previous[i];
        delta[i] = now[i] >= previous ? now[i] - previous : now[i];
        host_policy_previous[i] = now[i];
    }
    if (stage.active && count > 1 && geometry.experts <= cuda_slots::kMaxSlotExperts &&
        (stage_prefill_prediction || std::getenv("SHIFTER_CUDA_PREFILL_PREDICTION"))) {
        prefill_predictions.assign(layers.size(), {});
        for (std::size_t i = 0; i < delta.size() && i < layers.size() * geometry.experts; ++i) {
            if (!delta[i]) continue;
            const unsigned expert = i % geometry.experts;
            prefill_predictions[i / geometry.experts][expert / 32] |= 1u << (expert % 32);
        }
    }
    if (!residency.host_policy_filled()) {
        // Prompt chunks only count. The first decode step ranks the experts of the prompt's last chunks (at least the
        // seed horizon) and gives each layer its capacity.
        if (count > 1) {
            host_policy_chunks.emplace_back(unsigned(count), std::move(delta));
            return;
        }
        std::vector<std::int32_t> seed(delta.size(), 0);
        unsigned tokens = 0;
        for (auto it = host_policy_chunks.rbegin(); it != host_policy_chunks.rend() && tokens < residency.host_policy_seed_tokens(); ++it) {
            for (std::size_t i = 0; i < seed.size(); ++i) seed[i] += it->second[i];
            tokens += it->first;
        }
        if (!tokens && live_heat.size() == seed.size()) {
            // Refilled between decode steps, after a resize: no prompt was counted, so rank by the measured heat.
            const double total = std::accumulate(live_heat.begin(), live_heat.end(), 0.0);
            tokens = unsigned(std::max(residency.host_policy_seed_tokens(), 1u));
            std::size_t owned = 0;
            for (std::size_t layer = 0; layer < layers.size(); ++layer) owned += owns(layer);
            const double scale = total > 0 ? double(tokens) * 8 * double(owned) / total : 0;
            for (std::size_t i = 0; i < seed.size(); ++i) seed[i] = std::int32_t(std::lround(live_heat[i] * scale));
        }
        residency.fill_host_policy(seed, int(std::max(tokens, 1u)), context.stream());
        host_policy_chunks.clear();
        return;
    }
    if (count == 1) residency.step_host_policy(delta, context.stream());
}

void Program::begin_expert_replay(bool cpu, bool async, bool retain, int policy, unsigned budget, unsigned window, bool mapped,
                                  const shifter_native::assignment::Calibration& cost, bool split,
                                  bool notify, bool graph, bool warp) {
    const bool costed = cpu && cost.cpu_us_per_route > 0;
    if (policy < 0 || policy > 5 || !window || (mapped && async) || ((costed || split) && !policy) || (costed && !split))
        throw std::invalid_argument("invalid expert policy or request mode");
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.settle();
    // Policy 5 keeps its state per layer. The others also keep a row of the one sequence they serve.
    if ((m.sequences != 1 && policy != 5) || !m.all_reset())
        throw std::logic_error("expert replay requires reset sequences, and only one without the shared policy");
    // The captured split path uses the GPU layer clock and a live mailbox
    // generation. Never reuse a capture across policies.
    m.clear_graphs();
    m.expert_notify = notify;
    m.replay_warp = warp;
    m.graph_enabled = (!cpu || (mapped && split && costed && notify)) &&
        policy >= 4 && !m.weights.residency().experts_file_backed() && graph;
    m.context.synchronize();
    if (policy == 5) {
        if (!m.weights.residency().host_policy_configured()) throw std::logic_error("expert policy 5 needs configure_expert_residency");
        m.weights.residency().begin_host_policy(m.context.stream());
        m.host_policy_previous.clear();
        m.host_policy_chunks.clear();
        m.prefill_predictions.clear();
    }
    // The shared policy fills the slots anew behind this. A tier that was resized after its seeding (a card with little free memory) needs
    // one for its present size; the paired replays of the other policies must not move theirs.
    if (policy == 5 && !m.weights.residency().seed_current()) m.weights.residency().seed_expert_slots(m.expert_heat(), m.context.stream());
    m.weights.residency().restore_expert_seed(m.context.stream());
    m.expert_counts(true);
    m.adapt_seed = false;
    m.adapt_rounds = 0;
    if (m.weights.residency().pooled() && !cpu && policy != 5)
        throw std::invalid_argument("the RAM-limited expert store serves a miss from the CPU worker: enable CPU expert misses");
    m.tuning.cpu_expert_misses = cpu;
    m.async_expert_replay = cpu && async;
    m.mapped_expert_request = cpu && mapped;
    m.replay_policy = policy;
    m.replay_split = split && cpu;
    m.replay_cost = costed ? cost : shifter_native::assignment::Calibration{};
    m.replay_cpu_visits = shifter_native::assignment::decode_cpu_visits(m.replay_cost, -1, m.geometry.paths);
    m.replay_budget = budget;
    m.replay_window = window;
    m.retain_prompt = retain;
}

void Program::reset() { AllocationBudgetScope scope(resources_); impl_->settle(); impl_->reset(); }
int Program::vocabulary() const { return impl_->geometry.vocab; }
std::pair<std::size_t, std::size_t> Program::recurrent_state_bytes() const {
    std::size_t undo = impl_->record_storage.size();
    for (const auto& layer : impl_->layers) undo += layer.conv_prefixes.size() + layer.recurrence_prefixes.size();
    return {impl_->gdn_arena.size(), undo};
}
std::size_t Program::managed_host_bytes() const { return resources_ ? resources_->host_used.load() : 0; }
std::size_t Program::host_weight_bytes() const { return impl_->weights.host_bytes(); }
std::size_t Program::device_weight_bytes() const { return impl_->weights.device_bytes() + impl_->token_device.size() + impl_->screened_head_memory.size(); }
const ScreenedHeadState& Program::screened_head_state() const { return impl_->screened_head_state; }
std::size_t Program::place_token_inputs() {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.context.bind_to_current_thread();
    if (!m.raw_rows || m.mtp_depth || m.sequences != 1 || !m.owned_mask.empty() ||
        m.resident_rows || !m.history.empty() || m.vocab_offsets.size() > kMaxEngramHeads ||
        m.geometry.ngrams > kMaxNgrams || m.shards.size() > 1024)
        throw std::invalid_argument("device input tables require standalone ordinary packed Qwen4 weights");
    m.context.synchronize();
    m.clear_graphs();
    m.map_resident_rows(true);
    auto bytes = m.token_device.size() + m.row_arrays.size();
    for (const auto& buffer : m.device_shards) bytes += buffer.size();
    return bytes;
}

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
    if (impl_->kv_blocks.counting()) {
        const auto kv = impl_->kv_blocks.counters();
        const double looked = double(kv[0] + kv[1] + kv[2]);
        report(impl_->tuning.diagnostics, LogLevel::Debug, "Qwen4 KV block cache: %llu resolves, %.1f host blocks per resolve, %.1f%% hits, %.1f%% filled, %.1f%% read in place\n",
                     kv[3], kv[3] ? looked / kv[3] : 0.0, looked ? 100 * kv[0] / looked : 0.0,
                     looked ? 100 * kv[1] / looked : 0.0, looked ? 100 * kv[2] / looked : 0.0);
        if (reset) impl_->kv_blocks.reset_counters();
    }
    return stats;
}
std::vector<float> Program::execute(std::span<const int> ids, int start, std::span<const int> outputs) { AllocationBudgetScope scope(resources_); impl_->settle();
    return impl_->execute(ids, start, outputs);
}

std::shared_ptr<shifter_native::experts::HostExpertRows> Program::allocate_stage_rows(std::size_t bytes, bool huge_pages) {
    AllocationBudgetScope scope(resources_);
    impl_->context.bind_to_current_thread();
    return std::make_shared<RegisteredExpertRows>(bytes, huge_pages);
}

void Program::prime_prefill_stage(int layer, int start, int tokens) {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    auto& experts = m.weights.residency();
    if (layer < 0 || std::size_t(layer) >= m.layers.size() || start < 0 || tokens < 2 ||
        tokens > m.chunk || start != int(m.history.size()) || tokens > m.context_size - start)
        throw std::invalid_argument("invalid prefill stage range");
    if (experts.compact_decode() || m.prefill_predictions.empty() || !m.owns(layer) ||
        !experts.host_policy_filled() || !experts.prefill_layer_ram_covered(layer))
        return;
    m.context.bind_to_current_thread();
    m.reserve_workspace(tokens);
    m.ensure_pages(start + tokens);
    m.prefetch_wide(layer, true);
}

void Program::set_stage_rows(std::shared_ptr<shifter_native::experts::HostExpertRows> rows) {
    impl_->context.bind_to_current_thread();
    impl_->context.synchronize();
    if (impl_->stage_rows != rows) impl_->clear_graphs();
    impl_->stage_rows = std::move(rows);
}

void Program::set_stage_prefill_prediction(bool enabled) {
    impl_->stage_prefill_prediction = enabled;
}

std::vector<float> Program::execute_staged(std::span<const int> ids, int start, std::span<const int> outputs, int first, int last,
                                           std::ptrdiff_t in_offset, std::ptrdiff_t out_offset) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    auto& m = *impl_;
    const int layer_count = int(m.layers.size());
    const std::size_t row_bytes = std::size_t(m.geometry.full_width()) * 2;
    // Allow synchronous one-row exports for host-mediated split decode. An unscored
    // export cannot reuse a graph captured for a full-model scored step.
    const bool invalid_export = ids.size() == 1 && (!outputs.empty() || last == layer_count ||
        m.split_first_layer || m.verification_start >= 0);
    if (ids.empty() || invalid_export || (m.mtp_depth && last != layer_count && !m.tuning.external_drafter) || !m.stage_rows || first < 0 || first >= last || last > layer_count ||
        (first > 0 && first <= m.geometry.ple_layer) ||
        (first > 0 && (in_offset < 0 || std::size_t(in_offset) + ids.size() * row_bytes > m.stage_rows->bytes)) ||
        (last < layer_count && (out_offset < 0 || std::size_t(out_offset) + ids.size() * row_bytes > m.stage_rows->bytes)))
        throw std::invalid_argument("invalid staged prefill block");
    Impl::StageScope guard(m.stage, first, last, in_offset, out_offset);
    return m.execute(ids, start, outputs);
}

void Program::verify_stage_batch(std::span<const int> slots, std::span<const int> ids, int width, int first, int last, std::span<const std::uint32_t> trees) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    auto& m = *impl_;
    const std::size_t row_bytes = std::size_t(m.geometry.full_width()) * 2;
    // Whoever proposes the tokens is outside this stage: a drafter of its own, or the prompt lookup alone (no draft depth then).
    const bool proposed_outside = m.tuning.external_drafter || (!m.mtp_depth && m.tuning.supplied_rows);
    if (!proposed_outside || !m.stage_rows || first < 0 || first >= last || last >= int(m.layers.size()) ||
        (first > 0 && first <= m.geometry.ple_layer) || ids.size() * row_bytes > m.stage_rows->bytes)
        throw std::invalid_argument("invalid staged verification block");
    if (width == 1 && slots.size() == 1) {      // as in a stage with the head, one row alone takes the single-sequence verifier
        if (ids.size() != 1) throw std::invalid_argument("invalid staged verification block");
        m.select(slots[0]);
        Impl::StageScope guard(m.stage, first, last, 0, 0);
        m.verify(ids, nullptr);
        return;
    }
    Impl::StageScope guard(m.stage, first, last, 0, 0);
    m.verify_batch(slots, ids, width, nullptr, nullptr, trees);
}

void Program::execute_stage_batch(std::span<const int> slots, std::span<const int> tokens, int first, int last) {
    AllocationBudgetScope scope(resources_); impl_->settle();
    auto& m = *impl_;
    if (!m.stage_rows || first < 0 || first >= last || last >= int(m.layers.size()) || (first > 0 && first <= m.geometry.ple_layer) ||
        tokens.size() * std::size_t(m.geometry.full_width()) * 2 > m.stage_rows->bytes)
        throw std::invalid_argument("invalid staged decode batch");
    Impl::StageScope guard(m.stage, first, last, 0, 0);
    m.execute_decode_batch(slots, tokens, nullptr, {});
}

int Program::execute_argmax(std::span<const int> ids, int start, int output) { AllocationBudgetScope scope(resources_); impl_->settle();
    int token = 0;
    impl_->execute(ids, start, std::span<const int>(&output, 1), &token);
    return token;
}

} // namespace shifter_native::models::qwen4_moe
