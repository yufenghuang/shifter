#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

auto Program::Impl::raw_layout(std::size_t columns, void* host) const -> RawLayout {
    const GatheredRows tokens(*token_bank, int(columns), host);
    const auto lex_offset = (raw_bytes(tokens) + 255) & ~std::size_t(255);
    const GatheredRows lex(*shards.front(), int(columns * vocab_offsets.size()),
                           host ? static_cast<unsigned char*>(host) + lex_offset : nullptr);
    return {tokens, lex, lex_offset, lex_offset + raw_bytes(lex)};
}

void Program::Impl::setup_resident_rows() {
    const auto& g = geometry;
    if (!mtp_depth || sequences < 2 || !raw_rows ||
        int(vocab_offsets.size()) > kMaxEngramHeads || g.ngrams > kMaxNgrams || shards.size() > 1024) return;
    const auto dev = context.device();
    int can_map = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev.index()));
    if (!can_map) return;
    try {
        map_resident_rows();
    } catch (const std::runtime_error& error) {
        report(tuning.diagnostics, LogLevel::Warning, "Qwen4 input residency unavailable, using staged host rows: %s\n", error.what());
        static_cast<void>(cudaGetLastError());
        row_tables = {};
        row_arrays = {};
        engram_pins.clear();
        token_device = {};
    }
}

void Program::Impl::map_resident_rows() {
    const auto& g = geometry;
    const auto dev = context.device();
    const auto up = [](std::size_t x) { return (x + 255) & ~std::size_t(255); };
    const GatheredRows tokens(*token_bank, token_bank->rows, nullptr);
    const std::size_t code = std::size_t(token_bank->rows) * tokens.code_bytes;
    const std::size_t group = std::size_t(token_bank->rows) * tokens.group_bytes;
    const std::size_t scale = std::size_t(token_bank->rows) * 2;
    token_device = DeviceBuffer(dev, up(code) + up(group) + up(scale));
    token_device.copy_from_host(token_planes.codes, code, 0);
    if (group) token_device.copy_from_host(token_planes.groups, group, up(code));
    token_device.copy_from_host(token_planes.scales, scale, up(code) + up(group));
    const auto* base = static_cast<const std::uint8_t*>(token_device.data());
    row_tables.token_codes = base;
    row_tables.token_groups = group ? base + up(code) : nullptr;
    row_tables.token_scales = reinterpret_cast<const std::uint16_t*>(base + up(code) + up(group));
    row_tables.token_code_bytes = tokens.code_bytes;
    row_tables.token_group_bytes = tokens.group_bytes;
    // Engram planes stay where they were loaded, pinned and mapped for device reads.
    const auto pin = [&](const Bank& bank, std::string_view name) -> std::uint64_t {
        const auto found = bank.fields.find(name);
        if (found == bank.fields.end() || !found->second.host.size()) return 0;
        engram_pins.emplace_back(found->second.host.span(), dev, found->second.host.sealed());
        return reinterpret_cast<std::uint64_t>(engram_pins.back().view().device_address);
    };
    const int count = int(shards.size());
    std::vector<std::uint64_t> pointers(3 * std::size_t(count));
    for (int s = 0; s < count; ++s) {
        pointers[s] = pin(*shards[s], "q");
        pointers[count + s] = pin(*shards[s], "r");
        pointers[2 * count + s] = pin(*shards[s], "co");
        if (!pointers[s] || !pointers[2 * count + s]) throw std::runtime_error("invalid Qwen4 Engram shard planes");
    }
    const GatheredRows lex(*shards.front(), 1, nullptr);
    const std::size_t pointer_bytes = pointers.size() * 8, offset_bytes = shard_offsets.size() * 8;
    const std::size_t id_bytes = proposal_ids.size() * 4;
    row_arrays = DeviceBuffer(dev, up(pointer_bytes) + up(offset_bytes) + up(std::max<std::size_t>(id_bytes, 4)));
    row_arrays.copy_from_host(pointers.data(), pointer_bytes, 0);
    row_arrays.copy_from_host(shard_offsets.data(), offset_bytes, up(pointer_bytes));
    if (id_bytes) row_arrays.copy_from_host(proposal_ids.data(), id_bytes, up(pointer_bytes) + up(offset_bytes));
    const auto* arrays = static_cast<const unsigned char*>(row_arrays.data());
    row_tables.shard_codes = reinterpret_cast<const std::uint8_t* const*>(arrays);
    row_tables.shard_groups = lex.group_bytes ? reinterpret_cast<const std::uint8_t* const*>(arrays + count * 8) : nullptr;
    row_tables.shard_scales = reinterpret_cast<const std::uint16_t* const*>(arrays + 2 * count * 8);
    row_tables.shard_offsets = reinterpret_cast<const std::int64_t*>(arrays + up(pointer_bytes));
    row_tables.shards = count;
    row_tables.lex_code_bytes = lex.code_bytes;
    row_tables.lex_group_bytes = lex.group_bytes;
    row_tables.heads = int(vocab_offsets.size());
    row_tables.ngrams = g.ngrams;
    row_tables.ngram_heads = g.ngram_heads;
    row_tables.eos = g.eos;
    for (int h = 0; h < row_tables.heads; ++h) {
        row_tables.vocab_offsets[h] = vocab_offsets[h];
        row_tables.vocab_sizes[h] = vocab_sizes[h];
    }
    for (int n = 0; n < g.ngrams; ++n) row_tables.mult[n] = mult[n];
    row_tables.proposal_ids = id_bytes
        ? reinterpret_cast<const std::int32_t*>(arrays + up(pointer_bytes) + up(offset_bytes)) : nullptr;
    resident_rows = true;
}

auto Program::Impl::resident_layout() const -> ResidentLayout {
    const std::size_t S = sequences, D = mtp_depth;
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const auto here = at; at += (bytes + 255) & ~std::size_t(255); return here; };
    ResidentLayout l{};
    l.pending = take(S * 4); l.history = take(2 * S * 4); l.sizes = take(S * 4); l.draft_pos = take(D * S * 4);
    l.verify_pos = take((D + 1) * S * 4); l.catch_up = take(D * S * 4); l.offsets = take(S * 8); l.drafts = take(D * S * 4);
    l.bytes = at;
    return l;
}

void Program::Impl::gather_batch_column(int slot, std::span<const int> ids, std::size_t b, int t, int width, std::size_t columns,
                         bool raw, bool prefetch) {
    const auto& g = geometry;
    auto* packed = static_cast<std::uint16_t*>(batch_staging.data());
    auto* lex = packed + columns * g.width;
    const int heads = int(vocab_offsets.size());
    const int per = g.engram_dim / heads;
    const auto& previous = history_of(slot);
    const std::size_t column = b * width + t;
    const int id = ids[t];
    const auto layout = raw_layout(raw ? columns : 0, batch_staging.data());
    if (prefetch && !raw) return;
    if (prefetch) layout.tokens.prefetch(token_planes, id);
    else if (raw) layout.tokens.copy(token_planes, id, int(column));
    else token_bank->host_row(id, packed + column * g.width);
    std::array<int, 3> recent{id, g.eos, g.eos};
    for (int n = 1; n < g.ngrams; ++n) {
        const int index = t - n;
        if (index < -int(previous.size())) break;
        const int token = index >= 0 ? ids[index] : previous[previous.size() + index];
        if (token == g.eos) break;
        recent[n] = token;
    }
    std::uint64_t hash = std::uint64_t(recent[0]) * std::uint64_t(mult[0]);
    for (int n = 1; n < g.ngrams; ++n) {
        hash ^= std::uint64_t(recent[n]) * std::uint64_t(mult[n]);
        for (int head = 0; head < g.ngram_heads; ++head) {
            const int h = (n - 1) * g.ngram_heads + head;
            auto offset = std::bit_cast<std::int64_t>(hash) % vocab_sizes[h];
            if (offset < 0) offset += vocab_sizes[h];
            const auto source = vocab_offsets[h] + offset;
            const auto shard = std::upper_bound(shard_offsets.begin(), shard_offsets.end(), source) -
                               shard_offsets.begin() - 1;
            if (prefetch) layout.lex.prefetch(shard_planes[shard], int(source - shard_offsets[shard]));
            else if (raw) layout.lex.copy(shard_planes[shard], int(source - shard_offsets[shard]), int(column) * heads + h);
            else shards[shard]->host_row(int(source - shard_offsets[shard]), lex + column * g.engram_dim + h * per);
        }
    }
}

unsigned char* Program::Impl::prepare_batch_embeddings(std::span<const BatchRow> rows, int width, Tensor& input, Tensor& ngrams,
                                        bool raw) {
    const auto& g = geometry;
    const std::size_t columns = rows.size() * width;
    auto& staged = batch_staged;
    bool reuse = staged.width == width && staged.raw == raw && staged.slots.size() == rows.size() &&
        batch_staging.size() >= columns * (g.width + g.engram_dim) * sizeof(std::uint16_t);
    for (std::size_t b = 0; reuse && b < rows.size(); ++b)
        reuse = staged.slots[b] == rows[b].slot && staged.histories[b] == int(history_of(rows[b].slot).size());
    reserve_batch_staging(columns);
    for (const bool prefetch : {true, false})
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const auto& row = rows[b];
            bool same = reuse;
            for (int t = 0; t < width; ++t) {
                same = same && t < int(staged.ids[b].size()) && staged.ids[b][t] == row.ids[t];
                if (!same) gather_batch_column(row.slot, row.ids, b, t, width, columns, raw, prefetch);
            }
        }
    staged = {};
    host_timing.lap("embeddings gather");
    if (raw) {
        const auto bytes = raw_layout(columns, nullptr).bytes;
        auto* device = static_cast<unsigned char*>(work.alloc_bytes(bytes).data);
        CUDA_CHECK(cudaMemcpyAsync(device, batch_staging.data(), bytes, cudaMemcpyHostToDevice, context.stream()));
        return device;
    }
    auto* packed = static_cast<std::uint16_t*>(batch_staging.data());
    upload(input, packed);
    upload(ngrams, packed + columns * g.width);
    return nullptr;
}

void Program::Impl::ple_batch(Tensor& residual, const Tensor& ngrams, const std::string& base,
               std::span<const BatchRow> rows, int width, bool record) {
    ComponentRange range("qwen4.engram");
    const auto& g = geometry;
    auto scope = work.scope();
    const int columns = residual.ne[1];
    binding_observations.record(FusedPath::EngramBatch);
    auto key = project(ngrams, base + "key_proj.weight");
    auto value = project(ngrams, base + "value_proj.weight");
    auto nk = normalize_streams(key, base + "norm_key.weight");
    auto nq = normalize_streams(residual, base + "norm_query.weight");
    auto gate = alloc(g.full_width(), columns);
    add_ple(nk, nq, value, gate, columns, exec());
    auto norm = normalize_streams(gate, base + "norm_conv.weight");
    auto convolution = bf_weight(base + "conv1d.weight", {g.ple_taps, g.full_width()});
    const int previous = (g.ple_taps - 1) * g.ngrams;
    auto update = alloc(g.full_width(), columns);
    auto next = alloc(g.full_width(), previous);
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Tensor state(ple_state_of(rows[b].slot).span(), DType::BF16, {g.full_width(), previous});
        if (record) {
            auto& prefixes = ple_prefixes_of(rows[b].slot);
            auto source = state;
            for (int t = 0; t < width; ++t) {
                auto destination = prefix_slot(prefixes, state, t);
                auto output = update.slice(1, int(b) * width + t, 1);
                dilated_silu(norm.slice(1, int(b) * width + t, 1), convolution, source, destination, output, g.ngrams, exec());
                source = destination;
            }
        } else {
            auto output = update.slice(1, int(b) * width, width);
            dilated_silu(norm.slice(1, int(b) * width, width), convolution, state, next, output, g.ngrams, exec());
            copy_device(state.data, next.data, next.bytes());
        }
    }
    add_rows(gate, update, exec());
    add_rows(residual, gate, exec());
}

void Program::Impl::attention_batch(const Tensor& x, const std::string& base, LayerState& state, const Tensor& pos,
                     std::span<const BatchRow> rows, Tensor& out, bool state_only,
                     bool stationary) {
    const auto& g = geometry;
    const int columns = x.ne[1], q_width = g.attn_heads * g.attn_dim;
    auto scope = work.scope();
    Tensor qkv;
    if (!a8_decode && state.attention_output) {
        qkv = alloc(state.attention_input.view.n, columns);
        ops::detail::pquant_linear(x, state.attention_input.view, qkv, &work, context.stream(), columns > 4);
    }
    auto index = project(x, base + "indexer.index_qk_proj.weight");
    auto attended = alloc(q_width, columns);
    const int dense_end = g.selection_budget + g.compression - 1;
    const int restore = active;
    // Each row reads only its own slot's caches, so the row chains are independent. Run them
    // on separate streams (one launch wave instead of eight serial chains) with disjoint
    // scratch: every row's arena high-water mark stays reserved until the join.
    // A shared cache slot must survive until its reader finishes. The fused rows path resolves
    // all rows together. Independent row chains must stay ordered when they can borrow slots.
    const bool concurrent = !kv_shared_owner.size() && rows.size() > 1 && protected_kv && protected_index &&
        can_use_compact_decode(1, std::max(1, shared_blocks), g.compression, g.selection_budget);
    const cudaStream_t main = context.stream();
    if (concurrent) {
        while (row_streams.size() < rows.size()) row_streams.push_back(std::make_unique<CudaStream>(context));
        while (row_events.size() < rows.size() + 1) {
            cudaEvent_t event;
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            row_events.push_back(event);
        }
        CUDA_CHECK(cudaEventRecord(row_events.back(), main));
    }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto& row = rows[r];
        select(row.slot);
        if (concurrent) {
            const auto stream = row_streams[r]->stream();
            CUDA_CHECK(cudaStreamWaitEvent(stream, row_events.back(), 0));
            context.exchange_stream(stream);
            // Remember the high-water mark so an enclosing side stream can still reserve it.
            arena_high = std::max(arena_high, work.peak_used());
            work.reset_peak();
        }
        const int first = row.first, width = row.valid;
        const auto column = [&](const Tensor& t, int i, int n) { return t.data ? t.slice(1, first + i, n) : Tensor{}; };
        if (state_only || shared_blocks || width == 1 || row.start + width <= dense_end || row.start >= dense_end) {
            attention(x.slice(1, first, width), base, state, pos.slice(0, first, width), row.start, stationary, {},
                      state_only, column(qkv, 0, width), attended.slice(1, first, width), column(index, 0, width));
        } else {
            for (int i = 0; i < width; ++i)
                attention(x.slice(1, first + i, 1), base, state, pos.slice(0, first + i, 1), row.start + i, false, {},
                          state_only, column(qkv, i, 1), attended.slice(1, first + i, 1), column(index, i, 1));
        }
        if (concurrent) {
            static_cast<void>(work.alloc_bytes(work.peak_used() - work.used(), 1));
            CUDA_CHECK(cudaEventRecord(row_events[r], context.stream()));
            context.exchange_stream(main);
        }
    }
    if (concurrent)
        for (std::size_t r = 0; r < rows.size(); ++r) CUDA_CHECK(cudaStreamWaitEvent(main, row_events[r], 0));
    select(restore);
    if (state_only) return;
    if (state.attention_output) ops::detail::pquant_linear(attended, *state.attention_output, out, &work, context.stream(),
                                                           columns > 4);
    else linear(attended, weights.at(base + "o_proj.weight"), out);
}

Tensor Program::Impl::forward_batch(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos,
                     std::span<const BatchRow> rows, int width, const GdnReplayRecords* records,
                     const Tensor& offsets, const Tensor& valid, bool stationary,
                     const Tensor* catch_up_positions,
                     const CudaCompletionEvent* engram_ready) {
    const auto& g = geometry;
    BatchModeScope scope_mode(this);
    const int columns = embedding.ne[1];
    auto residual = alloc(g.full_width(), columns);
    stream_expand(embedding, residual, g.streams, exec());
    StreamUpdate update{alloc(g.width, columns), alloc(g.streams, columns), false};
    const GdnBatch gdn_batch{offsets, valid, int(rows.size()), width, records};
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        auto& state = layers[layer];
        const auto base = prefix(layer);
        if (int(layer) == g.ple_layer) {
            if (update.pending) {
                stream_inject(residual, update.value, update.gates, exec());
                update.pending = false;
            }
            if (engram_ready) engram_ready->wait(context.stream());
            ple_batch(residual, ngrams, base + "ple.", rows, width, records != nullptr);
        }
        {
            auto scope = work.scope();
            auto injection = update.gates;
            auto x = mix(residual, base + "attn_hyper_connection.", &injection, &update);
            if (state.compact >= 0) gdn(x, base + "linear_attn.", state, update.value, 0, &gdn_batch);
            else attention_batch(x, base + "self_attn.", state, pos, rows, update.value, false, stationary);
            update.pending = true;
        }
        {
            auto scope = work.scope();
            auto injection = update.gates;
            auto x = mix(residual, base + "mlp_hyper_connection.", &injection, &update);
            moe(x, base + "mlp.", state, update.value);
            update.pending = true;
        }
    }
    auto hidden = mix(residual, kText + "hyper_connection_mixer.", nullptr, &update);
    if (catch_up_positions) catch_up_batch(embedding, residual, *catch_up_positions, rows, width, stationary);
    if (mtp_depth) {
        const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
        for (const auto& row : rows)
            copy_device(static_cast<std::byte*>(taps_of(row.slot).data()) + row_bytes,
                        static_cast<const std::byte*>(residual.data) + std::size_t(row.first) * row_bytes,
                        std::size_t(row.valid) * row_bytes);
    }
    ComponentRange score_range("qwen4.score");
    auto scores = project(hidden, "lm_head.weight");
    if (catch_up_positions) CUDA_CHECK(cudaStreamWaitEvent(context.stream(), catch_up_done, 0));
    return scores;
}

void Program::Impl::catch_up_batch(const Tensor& embedding, const Tensor& residual, const Tensor& pos,
                    std::span<const BatchRow> rows, int width, bool stationary) {
    const auto& g = geometry;
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2, embedding_bytes = std::size_t(g.width) * 2;
    binding_observations.record(FusedPath::MtpCatchUp);
    const int span = width - 1, total = int(rows.size()) * span;
    if (!catch_up_ready) {
        CUDA_CHECK(cudaEventCreateWithFlags(&catch_up_ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&catch_up_done, cudaEventDisableTiming));
    }
    const cudaStream_t main = context.stream(), side = catch_up_stream.stream();
    CUDA_CHECK(cudaEventRecord(catch_up_ready, main));
    CUDA_CHECK(cudaStreamWaitEvent(side, catch_up_ready, 0));
    context.exchange_stream(side);
    work.reset_peak();
    arena_high = 0;
    auto inputs = alloc(g.width, total);
    auto prior = alloc(g.full_width(), total);
    std::vector<BatchRow> windows;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& row = rows[b];
        windows.push_back({row.slot, row.start, span, int(b) * span, {}});
        copy_device(static_cast<std::byte*>(inputs.data) + b * span * embedding_bytes,
                    static_cast<const std::byte*>(embedding.data) + std::size_t(row.first + 1) * embedding_bytes,
                    std::size_t(span) * embedding_bytes);
        copy_device(static_cast<std::byte*>(prior.data) + b * span * row_bytes,
                    static_cast<const std::byte*>(residual.data) + std::size_t(row.first) * row_bytes,
                    std::size_t(span) * row_bytes);
    }
    mtp_block_batch(inputs, prior, pos, windows, true, {}, stationary);
    // Keep the side stream's scratch reserved while the main stream carries on. Released
    // scratch counts too: its kernels may still be running.
    if (const auto high = std::max(arena_high, work.peak_used()); high > work.used())
        static_cast<void>(work.alloc_bytes(high - work.used(), 1));
    CUDA_CHECK(cudaEventRecord(catch_up_done, side));
    context.exchange_stream(main);
}

Tensor Program::Impl::upload_offsets(std::span<const BatchRow> rows, Tensor& valid, bool ragged) {
    std::vector<std::int64_t> offsets;
    std::vector<std::int32_t> extents;
    for (const auto& row : rows) { offsets.push_back(gdn_offset(row.slot)); extents.push_back(row.valid); }
    auto device = work.alloc(DType::I64, {int(rows.size())});
    upload(device, offsets.data());
    if (ragged) {
        valid = work.alloc(DType::I32, {int(rows.size())});
        upload(valid, extents.data());
    }
    return device;
}

void Program::Impl::execute_decode_batch(std::span<const int> slot_ids, std::span<const int> tokens, void* device_scores) {
    const auto& g = geometry;
    if (slot_ids.empty() || slot_ids.size() != tokens.size() || slot_ids.size() > std::size_t(sequences))
        throw std::invalid_argument("invalid Qwen4 decode batch");
    context.bind_to_current_thread();
    reserve_workspace(int(slot_ids.size()));
    std::vector<BatchRow> rows;
    for (std::size_t b = 0; b < slot_ids.size(); ++b) {
        select(slot_ids[b]);
        if (failed || verification_start >= 0 || drafting || tokens[b] < 0 || tokens[b] >= g.vocab ||
            history.size() + 1 > std::size_t(context_size))
            throw std::invalid_argument("invalid Qwen4 decode batch row");
        ensure_pages(int(history.size()) + 1);
        state_dirty = true;
        index_extent = std::max(index_extent, int(history.size()) + 1);
        rows.push_back({slot_ids[b], int(history.size()), 1, int(b), {tokens[b]}});
    }
    work.reset();
    if (prefill_queued) { embedding_uploaded.synchronize(); prefill_queued = false; }
    const int columns = int(rows.size());
    auto embedding = alloc(g.width, columns);
    auto ngrams = alloc(g.engram_dim, columns);
    prepare_batch_embeddings(rows, 1, embedding, ngrams);
    auto pos = work.alloc(DType::I32, {columns});
    std::vector<int> positions;
    for (const auto& row : rows) positions.push_back(row.start);
    upload(pos, positions.data());
    Tensor valid;
    auto offsets = upload_offsets(rows, valid, false);
    auto scores = forward_batch(embedding, ngrams, pos, rows, 1, nullptr, offsets, valid);
    copy_device(device_scores, scores.data, scores.bytes());
    for (const auto& row : rows) {
        select(row.slot);
        history.push_back(row.ids[0]);
        write_committed_pages(row.start, row.start + 1);
    }
    context.synchronize();
}

} // namespace shifter_native::models::qwen4_moe
