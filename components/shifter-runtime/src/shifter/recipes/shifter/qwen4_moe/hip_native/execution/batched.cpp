#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"
#include "shifter/native/host/window_tree.h"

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
    CUDA_CHECK(hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, dev.index()));
    if (!can_map) return;
    try {
        map_resident_rows();
    } catch (const std::runtime_error& error) {
        report(tuning.diagnostics, LogLevel::Warning, "Qwen4 input residency unavailable, using staged host rows: %s\n", error.what());
        static_cast<void>(hipGetLastError());
        row_tables = {};
        row_arrays = {};
        engram_pins.clear();
        token_device = {};
    }
}

// The embedding's planes in RAM where the card reads them, pinned once for every reader.
ops::PackedRows Program::Impl::mapped_tokens() {
    const char* const names[] = {"q", "r", "co"};
    const void* planes[3] = {};
    const bool pinned = !token_pins.empty();
    std::vector<CudaHostRegistration> pins(3);
    for (int i = 0; i < 3; ++i) {
        const auto found = token_bank->fields.find(names[i]);
        if (found == token_bank->fields.end() || !found->second.host.size()) continue;
        const auto& host = found->second.host;
        if (!pinned) pins[i] = CudaHostRegistration(host.span(), context.device(), host.sealed());
        planes[i] = (pinned ? token_pins : pins)[i].view().device_address;
    }
    if (!pinned) token_pins = std::move(pins);
    ops::PackedRows rows{};
    rows.codes = static_cast<const std::uint8_t*>(planes[0]);
    rows.groups = static_cast<const std::uint8_t*>(planes[1]);
    rows.scales = planes[2];
    return rows;
}

void Program::Impl::map_resident_rows(bool device_inputs, bool host_tokens) {
    const auto& g = geometry;
    const auto dev = context.device();
    const auto up = [](std::size_t x) { return (x + 255) & ~std::size_t(255); };
    const GatheredRows tokens(*token_bank, token_bank->rows, nullptr);
    const std::size_t code = std::size_t(token_bank->rows) * tokens.code_bytes;
    const std::size_t group = std::size_t(token_bank->rows) * tokens.group_bytes;
    const std::size_t scale = std::size_t(token_bank->rows) * 2;
    if (host_tokens) {
        const auto rows = mapped_tokens();
        if (!rows.codes || !rows.scales || (group && !rows.groups)) throw std::runtime_error("invalid Qwen4 embedding planes");
        row_tables.token_codes = rows.codes;
        row_tables.token_groups = group ? rows.groups : nullptr;
        row_tables.token_scales = static_cast<const std::uint16_t*>(rows.scales);
    } else {
        token_device = DeviceBuffer(dev, up(code) + up(group) + up(scale));
        token_device.copy_from_host(token_planes.codes, code, 0);
        if (group) token_device.copy_from_host(token_planes.groups, group, up(code));
        token_device.copy_from_host(token_planes.scales, scale, up(code) + up(group));
        const auto* base = static_cast<const std::uint8_t*>(token_device.data());
        row_tables.token_codes = base;
        row_tables.token_groups = group ? base + up(code) : nullptr;
        row_tables.token_scales = reinterpret_cast<const std::uint16_t*>(base + up(code) + up(group));
    }
    row_tables.token_code_bytes = tokens.code_bytes;
    row_tables.token_group_bytes = tokens.group_bytes;
    // Batched MTP maps the host planes. Fully resident decode keeps device copies.
    std::size_t registered = 0, huge = 0;
    const auto pin = [&](const Bank& bank, std::string_view name) -> std::uint64_t {
        const auto found = bank.fields.find(name);
        if (found == bank.fields.end() || !found->second.host.size()) return 0;
        if (device_inputs) {
            const auto& storage = found->second.host;
            auto& copy = device_shards.emplace_back(dev, storage.size());
            copy.copy_from_host(storage.data(), storage.size(), 0);
            return reinterpret_cast<std::uint64_t>(copy.data());
        }
        registered += found->second.host.size();
        huge += found->second.host.huge_bytes();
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
    if (!device_inputs)
        report(tuning.diagnostics, LogLevel::Info, "Engram rows the card reads in RAM: %zu MiB, %zu MiB of it in huge pages\n",
               registered >> 20, huge >> 20);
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
    if (prefetch && !raw) return expect_engram_rows(ids, previous, std::size_t(t), std::size_t(t) + 1);
    if (prefetch) layout.tokens.prefetch(token_planes, id);
    else if (raw) layout.tokens.copy(token_planes, id, int(column));
    else token_bank->host_row(id, packed + column * g.width);
    const auto gather = [&] {
        each_engram_row(ids, previous, std::size_t(t), [&](int h, std::size_t shard, int row) {
            if (prefetch) layout.lex.prefetch(shard_planes[shard], row);
            else if (raw) layout.lex.copy(shard_planes[shard], row, int(column) * heads + h);
            else shards[shard]->host_row(row, lex + column * g.engram_dim + h * per);
        });
    };
    if (raw) gather();
    else slow_rows.gather(std::size_t(heads), gather);
}

unsigned char* Program::Impl::prepare_batch_embeddings(std::span<const BatchRow> rows, int width, Tensor& input, Tensor& ngrams,
                                        bool raw) {
    const auto& g = geometry;
    const std::size_t columns = rows.size() * width;
    auto& staged = batch_staged;
    bool reuse = staged.width == width && staged.raw == raw && staged.slots.size() == rows.size() &&
        batch_staging.size() >= columns * (g.width + g.engram_dim) * sizeof(std::uint16_t);
    for (std::size_t b = 0; reuse && b < rows.size(); ++b)
        reuse = !rows[b].tree && staged.slots[b] == rows[b].slot && staged.histories[b] == int(history_of(rows[b].slot).size());
    reserve_batch_staging(columns);
    for (const bool prefetch : {true, false})
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const auto& row = rows[b];
            if (const auto tree = row.tree) {       // a row's n-grams are those of its path
                for (int t = 0; t < width; ++t) {
                    const int depth = int(shifter::window_tree::depth(tree, t));
                    const auto path = shifter::window_tree::path(tree, t);
                    std::array<int, shifter::window_tree::kRows> behind{};
                    for (int d = 0; d <= depth; ++d) behind[d] = row.ids[shifter::window_tree::on_path(path, d)];
                    gather_batch_column(row.slot, std::span<const int>(behind).first(depth + 1), b * width + std::size_t(t - depth), depth, 1, columns, raw, prefetch);
                }
                continue;
            }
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
        CUDA_CHECK(hipMemcpyAsync(device, batch_staging.data(), bytes, hipMemcpyHostToDevice, context.stream()));
        batch_staging_read.record(context.stream());
        return device;
    }
    auto* packed = static_cast<std::uint16_t*>(batch_staging.data());
    upload(input, packed);
    upload(ngrams, packed + columns * g.width);
    batch_staging_read.record(context.stream());
    return nullptr;
}

// The Engram projections read only the tokens. Launched before a graph they run while the driver still submits it.
auto Program::Impl::engram_ahead(const Tensor& ngrams, bool batched) -> EngramWindow {
    const auto layer = std::size_t(geometry.ple_layer);
    const auto first = std::size_t(stage.active ? stage.first : split_first_layer);
    if (ngrams.ne[1] > kExactWide || first > layer || (stage.active && std::size_t(stage.last) <= layer) || !owns(layer)) return {};
    const auto base = prefix(geometry.ple_layer) + "ple.";
    for (const auto* name : {"key_proj.weight", "value_proj.weight"})
        if (weights.at(base + name).host_resident) return {};
    if (!batched && consistent_decode) return project_engram_window(ngrams, exec());
    // As in the pass that reads them: outside it, more than eight rows would go through BLAS, whose last bits differ.
    std::optional<BatchModeScope> scope_mode;
    if (batched) scope_mode.emplace(this);
    const auto run = [&](const char* name) { return batched ? project_index(ngrams, base + name) : project(ngrams, base + name); };
    auto key = run("key_proj.weight");
    return {key, run("value_proj.weight")};
}

bool Program::Impl::engram_step(Tensor& residual, const Tensor& key, const Tensor& value, const std::string& base,
                                std::span<const Tensor> histories, std::span<void* const> records) {
    const auto& g = geometry;
    const auto gain = [&](const char* name) { return raw(base + name, {g.full_width()}); };
    EngramStep step{key, value, residual, gain("norm_key.weight"), gain("norm_query.weight"), gain("norm_conv.weight"),
                    bf_weight(base + "conv1d.weight", {g.ple_taps, g.full_width()}), {}, {}, histories, records, g.ngrams, g.eps};
    if (!engram_step_supported(step)) {
        if (ahead.shape) throw std::logic_error("this Engram step takes no draft tree");
        return false;
    }
    step.tree = ahead.shape;
    step.gate = alloc(g.full_width(), residual.ne[1]);
    step.norm = alloc(g.full_width(), residual.ne[1]);
    launch_engram_step(step, exec());
    return true;
}

void Program::Impl::ple_batch(Tensor& residual, const Tensor& ngrams, const std::string& base,
               std::span<const BatchRow> rows, int width, bool record, const EngramWindow& window) {
    ComponentRange range("qwen4.engram");
    const KernelRegion scope_of(region, "Engram");
    const auto& g = geometry;
    auto scope = work.scope();
    const int columns = residual.ne[1];
    binding_observations.record(FusedPath::EngramBatch);
    auto key = window.key.data ? window.key : project_index(ngrams, base + "key_proj.weight");
    auto value = window.value.data ? window.value : project_index(ngrams, base + "value_proj.weight");
    {
        std::vector<Tensor> histories;
        std::vector<void*> records;
        for (const auto& row : rows) {
            histories.push_back(Tensor(ple_state_of(row.slot).span(), DType::BF16, {g.full_width(), (g.ple_taps - 1) * g.ngrams}));
            if (record) records.push_back(ple_prefixes_of(row.slot).data());
        }
        if (engram_step(residual, key, value, base, histories, records)) return;
    }
    if (ahead.shape) throw std::logic_error("a draft tree has no kernel for this Engram layer");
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
    if (!state_only && pass_attention_window(x, base, state, pos, rows, out, stationary)) return;
    if (ahead.shape) throw std::logic_error("a draft tree has no kernel for this attention layer");
    auto scope = work.scope();
    // A shared cache slot must survive until its reader finishes. The fused rows path resolves
    // all rows together. Independent row chains must stay ordered when they can borrow slots.
    // Where one queue runs everything the chains follow each other on it: on a queue each, 2, 4 and 8 rows
    // past the dense attention's reach took 11.6, 20.6 and 55.8 ms a step, in turn 9.4, 13.3 and 19.6.
    // The draft layer runs outside the chain; its rows follow each other as well (a round of eight sequences: 46 ms with a queue each).
    const bool concurrent = !one_stream() && tuning.narrow_pass <= 1 && !kv_blocks.shared() && rows.size() > 1 && protected_kv && protected_index &&
        can_use_compact_decode(1, std::max(1, shared_blocks), g.compression, g.selection_budget);
    index_beside = !concurrent && !state_only && columns <= 16 && rows.size() == 1 && !one_stream();
    struct Reset { bool& flag; ~Reset() { flag = false; } } reset{index_beside};
    if (index_beside) {
        fork_beside();
        mark_scratch();
    }
    Tensor index;
    {
        const auto main_stream = index_beside ? context.exchange_stream(expert_stream.stream()) : nullptr;
        index = project_index(x, base + "indexer.index_qk_proj.weight");
        if (index_beside) context.exchange_stream(main_stream);
    }
    if (index_beside) keep_scratch();
    auto attended = alloc(q_width, columns);
    Tensor qkv;
    const int group = exact_groups(columns, kExactWide) ? kExactWide : columns;
    const auto projection = [&](const Tensor& input, const Weight& weight, Tensor& output) {
        column_groups(columns, group, [&](int first, int n) {
            auto part = output.slice(1, first, n);
            ops::detail::pquant_linear(input.slice(1, first, n), weight, part, &work, context.stream(), columns > 4);
        });
    };
    if (!a8_decode && state.attention_output) {
        qkv = alloc(state.attention_input.view.n, columns);
        projection(x, state.attention_input.view, qkv);
    }
    if (index_beside) keep_scratch();
    const int dense_end = g.selection_budget + g.compression - 1;
    const int restore = active;
    // Each row reads only its own slot's caches, so the row chains are independent. Run them
    // on separate streams (one launch wave instead of eight serial chains) with disjoint
    // scratch: every row's arena high-water mark stays reserved until the join.
    const hipStream_t main = context.stream();
    if (concurrent) {
        while (row_streams.size() < rows.size()) row_streams.push_back(std::make_unique<CudaStream>(context));
        while (row_events.size() < rows.size() + 1) {
            hipEvent_t event;
            CUDA_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
            row_events.push_back(event);
        }
        CUDA_CHECK(hipEventRecord(row_events.back(), main));
    }
    // The next group of a window writes its index work into the scratch that the group before it still reads on the main stream.
    const auto next_group = [&](int i) { if (i && index_beside) fork_beside(); };
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto& row = rows[r];
        select(row.slot);
        if (concurrent) {
            const auto stream = row_streams[r]->stream();
            CUDA_CHECK(hipStreamWaitEvent(stream, row_events.back(), 0));
            context.exchange_stream(stream);
            // Remember the high-water mark so an enclosing side stream can still reserve it.
            arena_high = std::max(arena_high, work.peak_used());
            work.reset_peak();
        }
        const int first = row.first, width = row.valid;
        const auto column = [&](const Tensor& t, int i, int n) { return t.data ? t.slice(1, first + i, n) : Tensor{}; };
        if (consistent_decode && !state_only && row.start >= dense_end) {
            // The compact shortlist treats every row on its own. Past its reach a row runs as a step of one token does.
            const bool compact = protected_kv && protected_index && can_use_compact_decode(width,
                std::max(shared_blocks, index_block_capacity(row.start + width)), g.compression, g.selection_budget);
            column_groups(width, compact ? kExactWide : 1, [&](int i, int n) {
                next_group(i);
                attention(x.slice(1, first + i, n), base, state, pos.slice(0, first + i, n), row.start + i, stationary, {},
                          false, column(qkv, i, n), attended.slice(1, first + i, n), column(index, i, n));
            });
        } else if (state_only || (shared_blocks && !consistent_decode) || width == 1 || row.start + width <= dense_end || row.start >= dense_end) {
            attention(x.slice(1, first, width), base, state, pos.slice(0, first, width), row.start, stationary, {},
                      state_only, column(qkv, 0, width), attended.slice(1, first, width), column(index, 0, width));
        } else {
            for (int i = 0; i < width; ++i) {
                next_group(i);
                attention(x.slice(1, first + i, 1), base, state, pos.slice(0, first + i, 1), row.start + i, false, {},
                          state_only, column(qkv, i, 1), attended.slice(1, first + i, 1), column(index, i, 1));
            }
        }
        if (concurrent) {
            static_cast<void>(work.alloc_bytes(work.peak_used() - work.used(), 1));
            CUDA_CHECK(hipEventRecord(row_events[r], context.stream()));
            context.exchange_stream(main);
        }
    }
    if (concurrent)
        for (std::size_t r = 0; r < rows.size(); ++r) CUDA_CHECK(hipStreamWaitEvent(main, row_events[r], 0));
    join_kv_persist();
    select(restore);
    if (state_only) return;
    if (state.attention_output) projection(attended, *state.attention_output, out);
    else linear(attended, weights.at(base + "o_proj.weight"), out);
}

void Program::Impl::trace_layer(std::size_t layer, int point, const Tensor& rows) {
    if (!layer_trace.size() || rows.ne[1] > kTracedRows) return;
    const std::size_t row = std::size_t(geometry.full_width()) * 2, bytes = std::size_t(rows.ne[0]) * 2;
    auto* to = static_cast<std::byte*>(layer_trace.data()) + (layer * kTracedPoints + point) * kTracedRows * row;
    for (int t = 0; t < rows.ne[1]; ++t) copy_device(to + t * row, rows.slice(1, t, 1).data, bytes);
}

Tensor Program::Impl::forward_batch(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos,
                     std::span<const BatchRow> rows, int width, const GdnReplayRecords* records,
                     const Tensor& offsets, const Tensor& valid, bool stationary,
                     const Tensor* catch_up_positions,
                     const CudaCompletionEvent* engram_ready, const EngramWindow* engram) {
    const auto& g = geometry;
    BatchModeScope scope_mode(this);
    const int columns = embedding.ne[1];
    const PassGroupScope grouped(this, columns, width);
    const pdl::chain::Scope chain(context.stream(), chained(columns));
    window_chains = 0;
    auto residual = alloc(g.full_width(), columns);
    const std::size_t first_layer = std::size_t(stage.active ? stage.first : split_first_layer);
    const std::size_t last_layer = stage.active ? std::size_t(stage.last) : layers.size();
    if (staged_entry(columns)) {
        CUDA_CHECK(hipMemcpyAsync(residual.data, static_cast<const char*>(stage_rows->data) + stage.in_offset,
                                   residual.bytes(), hipMemcpyHostToDevice, context.stream()));
    } else if (first_layer) {
        if (split_input_bytes != residual.bytes() || (width != 1 && !records))
            throw std::invalid_argument("invalid packed layer split residual");
        copy_device(residual.data, split_input.data(), residual.bytes());
    } else {
        stream_expand(embedding, residual, g.streams, exec());
    }
    StreamUpdate update{alloc(g.width, columns), alloc(g.streams, columns), false};
    const GdnBatch gdn_batch{offsets, valid, int(rows.size()), width, records};
    for (std::size_t layer = first_layer; layer < last_layer; ++layer) {
        if (!owns(layer)) continue;     // another stage's layer: the warm-up runs before the split is set
        auto& state = layers[layer];
        const auto base = prefix(layer);
        if (int(layer) == g.ple_layer) {
            if (update.pending) {
                stream_inject(residual, update.value, update.gates, exec());
                update.pending = false;
            }
            if (engram_ready) engram_ready->wait(context.stream());
            const auto window = ahead.rows_here ? ahead.rows_here() : engram ? *engram : EngramWindow{};
            ple_batch(residual, ngrams, base + "ple.", rows, width, records != nullptr, window);
        }
        {
            auto scope = work.scope();
            auto injection = update.gates;
            if (columns == ops::pass::kRows && narrow_pass_window(columns)) CUDA_CHECK(ops::pass::sample_chain(int(layer), context.stream()));
            auto x = mix(residual, base + "attn_hyper_connection.", &injection, &update);
            trace_layer(layer, 0, x);
            if (features.ring)
                if (const int tap = features.index(int(layer)); tap >= 0) {
                    TapColumns slots;
                    slots.width = width;
                    slots.taps = int(features.layers.size());
                    for (std::size_t r = 0; r < rows.size() && r < 32; ++r) slots.slot[r] = rows[r].slot;
                    if (rows.size() == 1 && x.is_contiguous() && narrow_pass_window(columns))
                        CUDA_CHECK(ops::pass::tap(x.data, pos.data, features.ring, (std::int64_t(slots.slot[0]) * slots.taps + tap) * 4096,
                                                  4096, columns, context.stream()));
                    else record_taps_batch(x, pos, features.ring, tap, 4096, slots, exec());
                }
            if (state.compact >= 0) gdn(x, base + "linear_attn.", state, update.value, 0, &gdn_batch);
            else attention_batch(x, base + "self_attn.", state, pos, rows, update.value, false, stationary);
            trace_layer(layer, 1, update.value);
            update.pending = true;
        }
        {
            auto scope = work.scope();
            auto injection = update.gates;
            auto x = mix(residual, base + "mlp_hyper_connection.", &injection, &update);
            trace_layer(layer, 2, x);
            if (state.compact < 0 && state.pass_experts.tables && narrow_window(columns) && consistent_decode)
                CUDA_CHECK(ops::pass::read_ahead(state.ahead_mid, context.stream()));
            if (pass_experts(x, state, injection, residual)) update.pending = false;
            else {
                moe(x, base + "mlp.", state, update.value);
                update.pending = true;
            }
            trace_layer(layer, 3, residual);
        }
    }
    if (staged_exit(columns)) {
        // Another stage runs the rest: leave the residual streams of all rows, with the pending update folded in.
        if (update.pending) stream_inject(residual, update.value, update.gates, exec());
        CUDA_CHECK(hipMemcpyAsync(static_cast<char*>(stage_rows->data) + stage.out_offset, residual.data, residual.bytes(),
                                   hipMemcpyDeviceToHost, context.stream()));
        return {};
    }
    auto hidden = mix(residual, kText + "hyper_connection_mixer.", nullptr, &update);
    if (catch_up_positions) catch_up_batch(embedding, residual, *catch_up_positions, rows, width, stationary);
    if (features.final_rows) {
        const std::size_t row_bytes = std::size_t(g.full_width()) * 2;
        for (const auto& row : rows)
            copy_device(static_cast<std::byte*>(taps_of(row.slot).data()) + row_bytes,
                        static_cast<const std::byte*>(residual.data) + std::size_t(row.first) * row_bytes,
                        std::size_t(row.valid) * row_bytes);
    }
    ComponentRange score_range("qwen4.score");
    Tensor scores;
    if (pass_groups) {
        scores = alloc(weights.at("lm_head.weight").rows, columns);
        column_groups(columns, pass_group_rows(), [&](int first, int n) {
            auto part_scope = work.scope();
            const auto part = project(hidden.slice(1, first, n), "lm_head.weight");
            copy_device(scores.slice(1, first, n).data, part.data, part.bytes());
        });
    } else scores = project(hidden, "lm_head.weight");
    if (catch_up_positions) CUDA_CHECK(hipStreamWaitEvent(context.stream(), catch_up_done, 0));
    return scores;
}

void Program::Impl::catch_up_batch(const Tensor& embedding, const Tensor& residual, const Tensor& pos,
                    std::span<const BatchRow> rows, int width, bool stationary) {
    const auto& g = geometry;
    const std::size_t row_bytes = std::size_t(g.full_width()) * 2, embedding_bytes = std::size_t(g.width) * 2;
    binding_observations.record(FusedPath::MtpCatchUp);
    // Position p of the draft layer reads the token at p + 1 and the target's rows at p. The first draft step ran the pending token already;
    // in a round without a draft (one row) that token is all there is to run, from the rows of the last committed position.
    const bool undrafted = width == 1;
    const int span = undrafted ? 1 : width - 1, total = int(rows.size()) * span;
    if (!catch_up_ready) {
        CUDA_CHECK(hipEventCreateWithFlags(&catch_up_ready, hipEventDisableTiming));
        CUDA_CHECK(hipEventCreateWithFlags(&catch_up_done, hipEventDisableTiming));
    }
    const hipStream_t main = context.stream(), side = catch_up_stream.stream();
    CUDA_CHECK(hipEventRecord(catch_up_ready, main));
    CUDA_CHECK(hipStreamWaitEvent(side, catch_up_ready, 0));
    context.exchange_stream(side);
    work.reset_peak();
    arena_high = 0;
    auto inputs = alloc(g.width, total);
    auto prior = alloc(g.full_width(), total);
    std::vector<BatchRow> windows;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& row = rows[b];
        windows.push_back({row.slot, undrafted ? row.start - 1 : row.start, span, int(b) * span, {}});
        copy_device(static_cast<std::byte*>(inputs.data) + b * span * embedding_bytes,
                    static_cast<const std::byte*>(embedding.data) + std::size_t(undrafted ? row.first : row.first + 1) * embedding_bytes,
                    std::size_t(span) * embedding_bytes);
        copy_device(static_cast<std::byte*>(prior.data) + b * span * row_bytes,
                    undrafted ? static_cast<const std::byte*>(taps_of(row.slot).data())
                              : static_cast<const std::byte*>(residual.data) + std::size_t(row.first) * row_bytes,
                    std::size_t(span) * row_bytes);
    }
    // In groups of whole windows that the narrow kernels take: a wider pass falls to general ones, whose time grows with rows times windows.
    const int together = tuning.narrow_pass > 1 ? std::max(1, ops::pass::kRows / span) : int(windows.size());
    for (int first = 0; first < int(windows.size()); first += together) {
        const int count = std::min(together, int(windows.size()) - first);
        std::vector<BatchRow> group(windows.begin() + first, windows.begin() + first + count);
        for (auto& window : group) window.first -= first * span;
        mtp_block_batch(inputs.slice(1, first * span, count * span), prior.slice(1, first * span, count * span),
                        pos.slice(0, first * span, count * span), group, true, {}, stationary);
    }
    // Keep the side stream's scratch reserved while the main stream carries on. Released
    // scratch counts too: its kernels may still be running.
    if (const auto high = std::max(arena_high, work.peak_used()); high > work.used())
        static_cast<void>(work.alloc_bytes(high - work.used(), 1));
    CUDA_CHECK(hipEventRecord(catch_up_done, side));
    context.exchange_stream(main);
}

void Program::Impl::execute_decode_batch(std::span<const int> slot_ids, std::span<const int> tokens,
                                         void* device_scores, std::span<int> greedy_tokens) {
    const auto& g = geometry;
    if (slot_ids.empty() || slot_ids.size() != tokens.size() || slot_ids.size() > std::size_t(sequences))
        throw std::invalid_argument("invalid Qwen4 decode batch");
    const bool exported = staged_exit(int(tokens.size()));      // an earlier stage leaves hidden rows instead of scores
    if (!exported && !device_scores && greedy_tokens.size() != tokens.size())
        throw std::invalid_argument("missing Qwen4 decode batch output");
    context.bind_to_current_thread();
    ++begun;
    runs.begin(KernelRuns::Decode);
    host_timing.phase = "";
    host_timing.lap("gap step->step");
    host_timing.phase = "step ";
    // A single-row step may have left staging room for one row only.
    if (weights.residency().compact_decode() &&
        weights.residency().set_compact_decode(false, context.stream(), retain_wide_expert_staging))
        clear_graphs();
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
    host_timing.lap("rows");
    work.reset();
    if (prefill_queued) { embedding_uploaded.synchronize(); prefill_queued = false; }
    const int columns = int(rows.size());
    auto embedding = alloc(g.width, columns);
    auto ngrams = alloc(g.engram_dim, columns);
    // As in verify_batch: packed rows, and arrays from pinned memory. An upload from pageable memory waits for the stream.
    const auto* staged_rows = split_first_layer <= g.ple_layer && !staged_entry(columns)
        ? prepare_batch_embeddings(rows, 1, embedding, ngrams, raw_rows) : nullptr;
    std::vector<int> positions;
    std::vector<std::int64_t> state_offsets;
    for (const auto& row : rows) { positions.push_back(row.start); state_offsets.push_back(gdn_offset(row.slot)); }
    auto pos = work.alloc(DType::I32, {columns});
    upload_control(pos.data, positions, kVerifyPositions, context.stream());
    Tensor valid;
    auto offsets = work.alloc(DType::I64, {columns});
    upload_control(offsets.data, state_offsets, kVerifyOffsets, context.stream());
    materialize_staged(staged_rows, columns, embedding, ngrams);
    host_timing.lap("inputs");
    const PassGroupScope grouped(this, columns, 1);
    const auto& residency = weights.residency();
    const bool capture = graph_enabled && protected_kv && protected_index
        && !residency.direct_expert_slots() && !residency.experts_tiered() && !kv_stream && !stage.active;
    // The input rows are refreshed before replay. A graph belongs to its
    // ordered sequence slots and the attention capacity of the batch.
    const auto scores = [&] {
        if (!capture)
            return forward_batch(embedding, ngrams, pos, rows, 1, nullptr, offsets, valid);
        SharedShape shape(this, rows, 1);
        std::vector<int> key{8};
        add_shape(key);
        key.insert(key.end(), slot_ids.begin(), slot_ids.end());
        return replay_or_run(batch_replay(shape_graphs() && !chained(int(rows.size())), key), [&] {
            return forward_batch(embedding, ngrams, pos, rows, 1, nullptr, offsets, valid, true);
        });
    }();
    if (device_scores) {
        copy_device(device_scores, scores.data, scores.bytes());
    } else if (!exported) {
        auto winners = work.alloc(DType::I32, {columns});
        ops::argmax(scores, winners, g.vocab, exec());
        CUDA_CHECK(hipMemcpyAsync(greedy_tokens.data(), winners.data, winners.bytes(),
                                   hipMemcpyDeviceToHost, context.stream()));
    }
    host_timing.lap("queued");
    for (const auto& row : rows) {
        select(row.slot);
        history.push_back(row.ids[0]);
        write_committed_pages(row.start, row.start + 1);
    }
    context.synchronize();
    host_timing.lap("wait");
    if (replay_policy == 5) host_policy_boundary(1, columns);
}

} // namespace shifter_native::models::qwen4_moe
