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

void Program::Impl::map_resident_rows(bool device_inputs) {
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
    // Batched MTP maps the host planes. Fully resident decode keeps device copies.
    const auto pin = [&](const Bank& bank, std::string_view name) -> std::uint64_t {
        const auto found = bank.fields.find(name);
        if (found == bank.fields.end() || !found->second.host.size()) return 0;
        if (device_inputs) {
            const auto& storage = found->second.host;
            auto& copy = device_shards.emplace_back(dev, storage.size());
            copy.copy_from_host(storage.data(), storage.size(), 0);
            return reinterpret_cast<std::uint64_t>(copy.data());
        }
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

// While a block is drafted, everything the next round does with its input rows is queued on the card: the copy, their decoding, the
// Engram projections and the positions, for the most columns a round has. A gate in host memory holds it back. Once the proposals
// are known the host gathers their rows, opens the gate and launches the pass, which takes the first columns.
void Program::Impl::setup_round_ahead() {
    if (ahead || !raw_rows || stage.active || split_first_layer || !consistent_decode || !graph_enabled) return;
    ahead = std::make_unique<RoundAhead>(context, round_ahead_bytes(), raw_layout(RoundAhead::kColumns, nullptr).bytes);
}

std::size_t Program::Impl::round_ahead_bytes() const {
    if (!raw_rows) return 0;
    const std::size_t columns = RoundAhead::kColumns;
    // The rows, both projections with their scratch, and the control words.
    return raw_layout(columns, nullptr).bytes + columns * (geometry.width + geometry.engram_dim) * 2 +
           columns * std::size_t(geometry.full_width()) * 2 * 4 + (std::size_t(1) << 20);
}

bool Program::Impl::queue_round_ahead(int slot, int pending) {
    if (!ahead || switches.value("ROUND_AHEAD", 1) == 0) return false;
    const auto& g = geometry;
    constexpr int columns = RoundAhead::kColumns;
    context.bind_to_current_thread();
    ++begun;
    select(slot);
    const int start = int(history.size());
    if (start < 1 || pending < 0 || pending >= g.vocab || start + columns > context_size) return false;
    auto& a = *ahead;
    a.ready.synchronize();
    auto& c = *static_cast<RoundAhead::Control*>(a.host.data());
    for (int t = 0; t < columns; ++t) c.positions[t] = start + t;
    c.offset = gdn_offset(slot);
    // The projections allocate in the step's arena and launch on the step's stream: both are this round's own meanwhile.
    struct Own {
        Impl& m;
        cudaStream_t main;
        explicit Own(Impl& impl) : m(impl), main(impl.context.exchange_stream(impl.ahead->stream.stream())) { std::swap(m.work, m.ahead->work); }
        ~Own() { std::swap(m.work, m.ahead->work); m.context.exchange_stream(main); }
    } own(*this);
    const auto stream = context.stream();
    work.reset();
    a.embedding = alloc(g.width, columns);
    a.ngrams = alloc(g.engram_dim, columns);
    a.positions = work.alloc(DType::I32, {columns});
    a.offsets = work.alloc(DType::I64, {1});
    auto* staging = static_cast<unsigned char*>(work.alloc_bytes(a.rows.size()).data);
    CUDA_CHECK(cudaMemcpyAsync(a.positions.data, c.positions, sizeof(c.positions), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(a.offsets.data, &c.offset, sizeof(c.offset), cudaMemcpyHostToDevice, stream));
    // The first use loads kernels and may allocate, which can wait for the card: it runs through, and its round is prepared as before.
    const bool rehearsal = !std::exchange(a.rehearsed, true);
    if (!rehearsal) a.close(stream);
    a.set_projected(stream, false);       // the pass that read it last has ended: the rows of this round came from its tokens
    CUDA_CHECK(cudaMemcpyAsync(staging, a.rows.data(), a.rows.size(), cudaMemcpyHostToDevice, stream));
    materialize_staged(staging, columns, a.embedding, a.ngrams);
    // The pass starts with the rows. Its first layers run beside the projections, and the Engram step waits for their word.
    const bool beside = geometry.ple_layer > 0 && switches.value("ENGRAM_BESIDE", 1);
    if (beside) a.inputs.record(stream);
    a.engram = engram_ahead(a.ngrams, true);
    a.set_projected(stream, true);
    a.engram.ready = beside && a.engram.key.data ? static_cast<const std::uint32_t*>(a.projected.data()) : nullptr;
    if (!a.engram.ready) a.inputs.record(stream);
    a.ready.record(stream);
    if (rehearsal) return false;
    a.slot = slot;
    a.start = start;
    return true;
}

void Program::Impl::gather_round_ahead(std::span<const int> ids, int column, int row) {
    // The gather writes `batch_staging`; the queued copy reads this round's own rows.
    struct Lent {
        PinnedHostBuffer &a, &b;
        Lent(PinnedHostBuffer& x, PinnedHostBuffer& y) : a(x), b(y) { std::swap(a, b); }
        ~Lent() { std::swap(a, b); }
    } lent(batch_staging, ahead->rows);
    for (const bool prefetch : {true, false}) {
        if (row < 0) gather_batch_column(ahead->slot, ids, 0, column, RoundAhead::kColumns, RoundAhead::kColumns, true, prefetch);
        else gather_batch_column(ahead->slot, ids, std::size_t(row - column), column, 1, RoundAhead::kColumns, true, prefetch);     // column (row - column) * 1 + column
    }
}

void Program::Impl::open_round_ahead(std::span<const int> window) {
    ahead->ids.assign(window.begin(), window.end());
    ahead->open();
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
        reuse = staged.slots[b] == rows[b].slot && staged.histories[b] == int(history_of(rows[b].slot).size());
    reserve_batch_staging(columns);
    for (const bool prefetch : {true, false})
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const auto& row = rows[b];
            bool same = reuse && !row.tree;
            for (int t = 0; t < width; ++t) {
                if (row.tree) {             // the n-grams of a row in a draft tree end in its own ancestors
                    const int depth = int(window_tree::depth(row.tree, t));
                    const auto path = window_tree::path(row.tree, t);
                    std::array<int, window_tree::kRows> text{};
                    for (int d = 0; d <= depth; ++d) text[d] = row.ids[window_tree::on_path(path, d)];
                    gather_batch_column(row.slot, std::span<const int>(text).first(depth + 1), b * width + t - depth, depth, 1, columns, raw, prefetch);
                    continue;
                }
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
                                std::span<const Tensor> histories, std::span<void* const> records, const std::uint32_t* ready) {
    const auto& g = geometry;
    const auto gain = [&](const char* name) { return raw(base + name, {g.full_width()}); };
    EngramStep step{key, value, residual, gain("norm_key.weight"), gain("norm_query.weight"), gain("norm_conv.weight"),
                    bf_weight(base + "conv1d.weight", {g.ple_taps, g.full_width()}), {}, {}, histories, records, g.ngrams, g.eps, ready};
    if (!engram_step_supported(step)) {
        if (tree_pass) throw std::logic_error("this Engram step takes no draft tree");
        return false;
    }
    step.tree = tree_pass;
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
        if (engram_step(residual, key, value, base, histories, records, window.ready)) return;
    }
    if (window.ready) await_word(window.ready, exec());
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
                     bool stationary, const HalfRotation* half) {
    const auto& g = geometry;
    const int columns = x.ne[1], q_width = g.attn_heads * g.attn_dim;
    auto scope = work.scope();
    // A shared cache slot must survive until its reader finishes. The fused rows path resolves
    // all rows together. Independent row chains must stay ordered when they can borrow slots.
    const bool concurrent = !kv_blocks.shared() && rows.size() > 1 && protected_kv && protected_index &&
        can_use_compact_decode(1, std::max(1, shared_blocks), g.compression, g.selection_budget);
    index_beside = !concurrent && !state_only && columns <= 16 && rows.size() == 1;
    struct Reset { bool& flag; ~Reset() { flag = false; } } reset{index_beside};
    if (index_beside) {
        fork_index();
        mark_scratch();
    }
    struct NoTree { const WindowTreeRows*& window; ~NoTree() { window = nullptr; } } no_tree{tree_here};
    // Rows that see their whole prefix never read the index queries. The keys are kept for the rows after them.
    const std::string index_bank = base + "indexer.index_qk_proj.weight";
    const bool keys_only = !state_only && !shared_blocks && std::all_of(rows.begin(), rows.end(), [&](const BatchRow& row) {
        return row.start + row.valid <= g.selection_budget + g.compression - 1; });
    const auto main_stream = index_beside ? context.exchange_stream(expert_stream.stream()) : nullptr;
    auto index = project_index(x, index_bank, keys_only ? weights.at(index_bank).rows - g.index_dim : 0);
    if (index_beside) context.exchange_stream(main_stream);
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
        auto joined = state.attention_input.view;
        if (half && half->written) joined.half_rotated_input = static_cast<const float*>(half->values.data);     // one group of columns
        projection(x, joined, qkv);
    }
    if (index_beside) keep_scratch();
    const int dense_end = g.selection_budget + g.compression - 1;
    const int restore = active;
    // Each row reads only its own slot's caches, so the row chains are independent. Run them
    // on separate streams (one launch wave instead of eight serial chains) with disjoint
    // scratch: every row's arena high-water mark stays reserved until the join.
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
    // The next group of a window writes its index work into the scratch that the group before it still reads on the main stream.
    const auto next_group = [&](int i) { if (i && index_beside) fork_index(); };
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
        // A window across the dense limit runs row by row and is a line (tree_side_depth).
        tree_here = tree_pass && (row.start + width <= dense_end || row.start >= dense_end) ? tree_pass + r : nullptr;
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
            CUDA_CHECK(cudaEventRecord(row_events[r], context.stream()));
            context.exchange_stream(main);
        }
    }
    if (concurrent)
        for (std::size_t r = 0; r < rows.size(); ++r) CUDA_CHECK(cudaStreamWaitEvent(main, row_events[r], 0));
    join_kv_persist();
    select(restore);
    if (state_only) return;
    if (state.attention_output) projection(attended, *state.attention_output, out);
    else linear(attended, weights.at(base + "o_proj.weight"), out);
}

Tensor Program::Impl::forward_batch(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos,
                     std::span<const BatchRow> rows, int width, const GdnReplayRecords* records,
                     const Tensor& offsets, const Tensor& valid, bool stationary,
                     const Tensor* catch_up_positions,
                     const CudaCompletionEvent* engram_ready, const EngramWindow* engram) {
    const auto& g = geometry;
    BatchModeScope scope_mode(this);
    const int columns = embedding.ne[1];
    window_chains = 0;
    auto residual = alloc(g.full_width(), columns);
    const std::size_t first_layer = std::size_t(stage.active ? stage.first : split_first_layer);
    const std::size_t last_layer = stage.active ? std::size_t(stage.last) : layers.size();
    if (staged_entry(columns)) {
        CUDA_CHECK(cudaMemcpyAsync(residual.data, static_cast<const char*>(stage_rows->data) + stage.in_offset,
                                   residual.bytes(), cudaMemcpyHostToDevice, context.stream()));
    } else if (first_layer) {
        if (split_input_bytes != residual.bytes() || (width != 1 && !records))
            throw std::invalid_argument("invalid packed layer split residual");
        copy_device(residual.data, split_input.data(), residual.bytes());
    } else {
        stream_expand(embedding, residual, g.streams, exec());
    }
    StreamUpdate update{alloc(g.width, columns), alloc(g.streams, columns), false};
    const GdnBatch gdn_batch{offsets, valid, int(rows.size()), width, records, tree_pass};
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
            ple_batch(residual, ngrams, base + "ple.", rows, width, records != nullptr, engram ? *engram : EngramWindow{});
        }
        {
            auto scope = work.scope();
            auto injection = update.gates;
            // The mixer starts the rotation of attention's joined input, and the projection finishes it.
            HalfRotation half;
            if (state.compact < 0 && consistent_decode && !a8_decode && state.attention_output && switches.value("HALF_ROTATION", 1) &&
                ops::detail::takes_half_rotated_input(state.attention_input.view, columns)) {
                half.signs = state.attention_input.view.rotation_signs;
                half.values = work.alloc(DType::FP32, {g.width, columns});
            }
            auto x = mix(residual, base + "attn_hyper_connection.", &injection, &update, {}, {}, &half);
            if (features.ring)
                if (const int tap = features.index(int(layer)); tap >= 0) {
                    TapColumns slots;
                    slots.width = width;
                    slots.taps = int(features.layers.size());
                    for (std::size_t r = 0; r < rows.size() && r < 32; ++r) slots.slot[r] = rows[r].slot;
                    record_taps_batch(x, pos, features.ring, tap, 4096, slots, exec());
                }
            if (state.compact >= 0) gdn(x, base + "linear_attn.", state, update.value, 0, &gdn_batch);
            else attention_batch(x, base + "self_attn.", state, pos, rows, update.value, false, stationary, &half);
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
    if (staged_exit(columns)) {
        // Another stage runs the rest: leave the residual streams of all rows, with the pending update folded in.
        if (update.pending) stream_inject(residual, update.value, update.gates, exec());
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(stage_rows->data) + stage.out_offset, residual.data, residual.bytes(),
                                   cudaMemcpyDeviceToHost, context.stream()));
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
    auto scores = project(hidden, "lm_head.weight");
    if (catch_up_positions) CUDA_CHECK(cudaStreamWaitEvent(context.stream(), catch_up_done, 0));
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
        windows.push_back({row.slot, undrafted ? row.start - 1 : row.start, span, int(b) * span, {}});
        copy_device(static_cast<std::byte*>(inputs.data) + b * span * embedding_bytes,
                    static_cast<const std::byte*>(embedding.data) + std::size_t(undrafted ? row.first : row.first + 1) * embedding_bytes,
                    std::size_t(span) * embedding_bytes);
        copy_device(static_cast<std::byte*>(prior.data) + b * span * row_bytes,
                    undrafted ? static_cast<const std::byte*>(taps_of(row.slot).data())
                              : static_cast<const std::byte*>(residual.data) + std::size_t(row.first) * row_bytes,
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
    work.reset();
    if (prefill_queued) { embedding_uploaded.synchronize(); prefill_queued = false; }
    const int columns = int(rows.size());
    auto embedding = alloc(g.width, columns);
    auto ngrams = alloc(g.engram_dim, columns);
    if (split_first_layer <= g.ple_layer) prepare_batch_embeddings(rows, 1, embedding, ngrams);
    auto pos = work.alloc(DType::I32, {columns});
    std::vector<int> positions;
    for (const auto& row : rows) positions.push_back(row.start);
    upload(pos, positions.data());
    Tensor valid;
    auto offsets = upload_offsets(rows, valid, false);
    const auto& residency = weights.residency();
    const bool capture = graph_enabled && protected_kv && protected_index
        && !residency.direct_expert_slots() && !residency.experts_tiered() && !kv_stream;
    // The input rows are refreshed before replay. A graph belongs to its
    // ordered sequence slots and the attention capacity of the batch.
    const auto scores = [&] {
        if (!capture)
            return forward_batch(embedding, ngrams, pos, rows, 1, nullptr, offsets, valid);
        SharedShape shape(this, rows, 1);
        std::vector<int> key{8};
        add_shape(key);
        key.insert(key.end(), slot_ids.begin(), slot_ids.end());
        if (stage.active) key.insert(key.end(), {stage.first, stage.last});
        return replay_or_run(batch_replay(shape_graphs(), key), [&] {
            return forward_batch(embedding, ngrams, pos, rows, 1, nullptr, offsets, valid, true);
        });
    }();
    if (device_scores) {
        copy_device(device_scores, scores.data, scores.bytes());
    } else if (!exported) {
        auto winners = work.alloc(DType::I32, {columns});
        ops::argmax(scores, winners, g.vocab, exec());
        CUDA_CHECK(cudaMemcpyAsync(greedy_tokens.data(), winners.data, winners.bytes(),
                                   cudaMemcpyDeviceToHost, context.stream()));
    }
    for (const auto& row : rows) {
        select(row.slot);
        history.push_back(row.ids[0]);
        write_committed_pages(row.start, row.start + 1);
    }
    context.synchronize();
    if (replay_policy == 5) host_policy_boundary(1, columns);
}

} // namespace shifter_native::models::qwen4_moe
