// A greedy window whose best tokens are taken on the card, and the drafter's next block queued behind it (kernels/hip/pass/round.h), in the
// order of the experiment's issue_block_drafter: target pass, argmax, acceptance, copy of the tokens, context pass, draft block. The host
// waits for the tokens alone; the runtime decides and commits, and the block counts only if its decision is the card's.
#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/pass/round.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter/native/host/draft_tree.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"

#include <algorithm>

namespace shifter_native::models::qwen4_moe {

namespace { constexpr int kRoundWinners = 512; }

void Program::Impl::finish_greedy_window(const Tensor& scores, std::span<const int> ids, int width) {
    auto& r = greedy_round;
    const auto stream = context.stream();
    auto* winners = static_cast<std::int32_t*>(r.winners.data()) + record_side * kRoundWinners;
    auto* host = static_cast<std::int32_t*>(r.host.data()) + record_side * kRoundWinners;
    const int rows = int(ids.size()), stride = int(scores.ne[0]);
    CUDA_CHECK(ops::pass::best_tokens(scores.data, rows, stride, std::min(stride, geometry.vocab), winners, stream));
    const bool drafts = r.drafter && width <= ops::pass::kRoundRows;
    if (drafts) {
        ops::pass::RoundWindow window{};
        std::copy(ids.begin(), ids.end(), window.token);
        window.rows = width;
        window.start = verification_start;
        window.round = ++r.count;
        window.limit = context_size;
        window.tree = verified_tree;
        auto* record = r.drafter->record(r.sequence);
        CUDA_CHECK(ops::pass::accept_window(window, winners, record, stream));
        if (verified_tree) { settle_path(r.sequence, record); path_settled = true; }
    }
    CUDA_CHECK(hipMemcpyAsync(host, winners, std::size_t(rows) * 4, hipMemcpyDeviceToHost, stream));
    r.read[record_side].record(stream);
    if (drafts) queue_draft(width);
}

// A window of up to `width` rows is open and accepted on the card: the block behind it, which proposes the window of the next pass. That one may be
// a draft tree wherever it can lie.
void Program::Impl::queue_draft(int width) {
    auto& r = greedy_round;
    const int end = verification_start + width + ops::pass::kRoundRows;
    r.drafter->limit_tree(r.sequence, r.next_rows ? r.next_rows : ops::pass::kRoundRows, tree_keys(end));
    r.drafter->draft_behind(r.sequence, r.first, context.stream());
}

const char* Program::Impl::tree_refusal() const {
    constexpr const char* no_kernels = "its layers have no kernels for them";
    if (kv_stream) return "the KV cache is streamed from RAM";
    if (!exact_recurrence() || !(tuning.pass_row_scales & 1)) return "the pass for few rows is off, or not made for this arithmetic";
    if (!aql::owns(context.stream())) return "the pass is not submitted to the queue directly";
    int attending = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].indexed < 0 || !owns(i)) continue;            // a stage of a split settles and verifies its own layers
        if (!pass_attention_takes(layers[i], ops::pass::kRoundRows)) return no_kernels;
        ++attending;
    }
    return attending <= ops::pass::SettledCaches::kLayers ? "" : no_kernels;
}

int Program::Impl::tree_keys(int end) const {
    return takes_trees() && end <= context_size && (end <= ops::pass::kEveryKey || pass_chooses()) ? ops::pass::kEveryKey : 0;
}

std::shared_ptr<CudaCompletionEvent> Program::rows_moved() const { return impl_->rows_moved; }
bool Program::takes_trees() const { return impl_->takes_trees(); }
const char* Program::tree_refusal() const { return impl_->tree_refusal(); }
int Program::tree_side_depth(int start, int rows) const {
    const int every = impl_->tree_keys(start + rows);
    return every ? shifter::draft_tree::side_depth(start, rows, every, impl_->geometry.compression) : 0;
}

void Program::limit_tree(ops::BlockDrafter& drafter, int slot, int rows) {
    rows = std::clamp(rows, 1, ops::pass::kRoundRows);
    drafter.limit_tree(slot, rows, impl_->tree_keys(int(impl_->history_of(slot).size()) + rows));
}

// What a pass issued ahead finds in the drafter's record and follow_window's places, for every window of a batch.
void Program::Impl::shape_windows(std::span<const BatchRow> rows, int width) {
    if (!window_shapes.size()) window_shapes = DeviceBuffer(context.device(), sizeof(WindowShapes));
    std::vector<WindowShapes> shapes(1);
    auto& to = shapes[0];
    for (const auto& window : rows) {
        const auto tree = window.tree;
        shifter::window_tree::Walk walk{ops::pass::kLineOrder};
        if (tree && !shifter::window_tree::walk(tree, std::uint32_t(width), walk)) throw std::invalid_argument("invalid draft tree of a Qwen4 verification window");
        if (tree) for (int row = width; row < ops::pass::kRoundRows; ++row) walk.order |= std::uint32_t(row | 8) << (4 * row);
        const std::uint32_t words[5] = {tree, 0, walk.order, walk.save, walk.restore};
        std::copy(words, words + 5, to.word[window.window]);
        for (int row = 0; row < width; ++row) to.depth[window.window * width + row] = window.start + int(shifter::window_tree::depth(tree, row));
    }
    upload_control(window_shapes.data(), shapes, kVerifyTree, context.stream());
    auto* device = static_cast<WindowShapes*>(window_shapes.data());
    ahead.shape = device->word[0];
    ahead.depths = device->depth;
}

void Program::Impl::settle_paths(std::span<const int> slot_ids, std::span<const int> counts, std::span<const std::uint32_t> paths) {
    std::vector<ops::pass::RoundRecord> records(slot_ids.size());
    std::vector<int> moved;
    for (std::size_t b = 0; b < slot_ids.size(); ++b) {
        select(slot_ids[b]);
        records[b].path = paths[b];
        records[b].committed = counts[b];
        records[b].end = verification_start + counts[b];
        const int last = counts[b] - 1;
        if (!path_settled && last > 0 && int(shifter::window_tree::on_path(paths[b], last)) != last) moved.push_back(int(b));
    }
    if (moved.empty()) return;
    if (!settle_records.size()) settle_records = DeviceBuffer(context.device(), kShapedWindows * sizeof(ops::pass::RoundRecord));
    upload_control(settle_records.data(), records, kSettledPaths, context.stream());
    for (const int b : moved) settle_path(slot_ids[b], static_cast<const ops::pass::RoundRecord*>(settle_records.data()) + b);
    rows_moved->record(context.stream());
}

std::uint32_t Program::Impl::stays() const {
    const auto* winners = static_cast<const std::int32_t*>(greedy_round.host.data()) + record_side * kRoundWinners;
    return shifter::draft_tree::accepted(verified_tree, verified.data(), winners, int(verified.size())).path;
}

void Program::Impl::settle_path(int slot, const ops::pass::RoundRecord* record) {
    ops::pass::SettledCaches caches{};
    const int before = active;
    select(slot);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& layer = layers[i];
        if (layer.indexed < 0 || !owns(i)) continue;
        auto cache = kv->execution_view(active).layer_view(layer.indexed);
        caches.layer[caches.layers++] = {static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data), cache.k_pages.data(), cache.v_pages.data(),
            cache.k_scale_pages.data(), cache.v_scale_pages.data(), layer.index_keys.span().data, layer.index_blocks.span().data,
            layer.index_scales.span().data, layer.pass_attention.index_k_gain};
    }
    select(before);
    if (features.ring) {
        caches.taps = static_cast<std::byte*>(features.ring) + std::size_t(slot) * features.ring_bytes;
        caches.tapped = int(features.layers.size());
    }
    caches.ring = index_ring;
    caches.eps = geometry.eps;
    caches.theta = geometry.theta;
    if (settled.empty()) settled.resize(sequences);
    auto& r = settled[slot];
    if (!r.caches.size()) {
        r.caches = DeviceBuffer(context.device(), sizeof(caches));
        r.host = PinnedHostBuffer(sizeof(caches));
        std::memset(r.host.data(), 0, sizeof(caches));
    }
    if (std::memcmp(r.host.data(), &caches, sizeof(caches))) {                 // the first time, or the caches have moved: seldom
        CUDA_CHECK(hipStreamSynchronize(context.stream()));                    // the copy before may still read the host's
        std::memcpy(r.host.data(), &caches, sizeof(caches));
        CUDA_CHECK(hipMemcpyAsync(r.caches.data(), r.host.data(), sizeof(caches), hipMemcpyHostToDevice, context.stream()));
    }
    CUDA_CHECK(ops::pass::settle_window(record, caches, static_cast<const ops::pass::SettledCaches*>(r.caches.data()), context.stream()));
}

std::vector<int> Program::verify_greedy(std::span<const int> slots, std::span<const int> ids, int width, ops::BlockDrafter* drafter, int first, int next_rows,
                                        std::span<const std::uint32_t> trees) {
    AllocationBudgetScope scope(resources_);
    auto& m = *impl_;
    m.settle_fold();
    if (int(ids.size()) > kRoundWinners) throw std::invalid_argument("too many rows in a greedy window");
    auto& r = m.greedy_round;
    if (!r.winners.size()) {
        r.winners = DeviceBuffer(m.context.device(), 2 * kRoundWinners * 4);
        r.host = PinnedHostBuffer(2 * kRoundWinners * 4);
    }
    r.drafter = slots.size() == 1 && drafter && drafter->follows() ? drafter : nullptr;
    r.sequence = slots.empty() ? 0 : slots[0];
    r.first = first;
    const std::uint32_t tree = slots.size() == 1 && !trees.empty() ? trees[0] : 0;
    r.decided = slots.size() == 1;
    const bool taken = slots.size() == 1 && m.take_ahead(slots[0], ids, tree);
    if (!next_rows && (width == ops::pass::kRoundRows || (r.drafter && r.drafter->cuts(r.sequence)))) next_rows = ops::pass::kRoundRows;
    r.next_rows = std::min(next_rows, ops::pass::kRoundRows);
    if (!taken) m.settle();
    m.supply_proposals(slots, ids, width);
    if (taken) {
        // The pass runs already: open its window as verify_batch does, and queue the next draft behind it.
        m.context.bind_to_current_thread();
        m.select(slots[0]);
        m.verification_start = int(m.history.size());
        m.verified.assign(ids.begin(), ids.end());
        m.verified_tree = tree;
        m.path_settled = true;      // issue_ahead settled it behind the acceptance
        m.state_dirty = true;
        m.index_extent = std::max(m.index_extent, m.verification_start + width);
        m.history.insert(m.history.end(), ids.begin(), ids.end());
        m.record_row[slots[0]] = 0;
        m.record_width = m.ahead.rows;      // the pass ran whole, whatever of it is verified
        m.record_rows = 1;
        if (r.drafter) m.queue_draft(width);
    } else {
        r.open = m.greedy_scores = true;
        try { m.verify_batch(slots, ids, width, nullptr, trees); }
        catch (...) { r.open = m.greedy_scores = false; r.drafter = nullptr; throw; }
        r.open = m.greedy_scores = false;
    }
    const int side = m.record_side;
    if (r.drafter && next_rows > 1 && next_rows <= ops::pass::kRoundRows) m.issue_ahead(slots[0], next_rows);
    r.drafter = nullptr;
    r.read[side].synchronize();
    const auto* winners = static_cast<const std::int32_t*>(r.host.data()) + side * kRoundWinners;
    return {winners, winners + ids.size()};
}

void Program::Impl::prepare_ahead() {
    if (sequences != 1 || !narrow_pass_window(ops::pass::kRoundRows) || !raw_rows || kv_stream || stage.active || split_first_layer ||
        int(vocab_offsets.size()) > kMaxEngramHeads || geometry.ngrams > kMaxNgrams || shards.size() > 1024 || ahead.possible) return;
    const auto dev = context.device();
    for (const auto& layer : layers) if (layer.compact >= 0 && !layer.pass_gdn.input) return;
    try {
        map_resident_rows(false, true);
        resident_rows = false;                  // the MTP head's own path stays as it was
        row_tables.proposal_ids = nullptr;      // the drafter's proposals are tokens
        ahead.offsets = DeviceBuffer(dev, 2 * sizeof(std::int64_t));
        const std::int64_t offsets[2] = {0, std::int64_t(gdn_image.image_bytes)};
        ahead.offsets.copy_from_host(offsets, sizeof(offsets));
        ahead.controls = DeviceBuffer(dev, 128);
        ahead.staging = DeviceBuffer(dev, raw_layout(ops::pass::kRoundRows, nullptr).bytes);
        ahead.ple_state = DeviceBuffer(dev, ple_state.size());
        ahead.ple_prefixes = DeviceBuffer(dev, ple_prefixes.size());
        ahead.replay = DeviceBuffer(dev, 2 * layers.size() * ops::pass::gdn_replay_bytes());
        ahead.record = PinnedHostBuffer(sizeof(ops::pass::RoundRecord));
        ahead.possible = true;
    } catch (const std::runtime_error& error) {
        report(tuning.diagnostics, LogLevel::Warning, "Qwen4 rounds wait for the host: %s\n", error.what());
        static_cast<void>(hipGetLastError());
    }
}

// Queues a target pass of `width` rows behind the open window of `slot`, up to its best tokens and their acceptance (Engine::issue_ahead).
void Program::Impl::issue_ahead(int slot, int width) {
    const int open = int(verified.size());          // rows of the window in front
    auto& r = greedy_round;
    auto& a = ahead;
    const auto& g = geometry;
    // The host knows the pass's start to within a window: every place it may have must fit the cache. Rows that choose their keys take their
    // positions from the card in the pass alone.
    const int end = verification_start + open + width;
    if (!a.possible || !narrow_pass_window(width) || open < 2 || open > ops::pass::kRoundRows || end > context_size ||
        (end > g.selection_budget + g.compression - 1 && !(pass_chooses() && std::ranges::all_of(layers, [&](const LayerState& layer) {
            return layer.indexed < 0 || pass_attention_takes(layer, width); })))) return;
    select(slot);
    ensure_pages(end);
    index_extent = std::max(index_extent, end);
    const auto main = context.stream();
    auto* record = r.drafter->record(r.sequence);

    // The pass's recurrent layers fold the window's accepted rows from the committed image into the other one.
    const int next = a.away ? 0 : 1;
    const Tensor images(a.offsets.span(), DType::I64, {2});
    auto& state = next ? a.ple_state : ple_state;
    CUDA_CHECK(ops::pass::keep_prefix(record, ple_prefixes_open(slot).data(), ple_state.size(), state.data(), main));

    ops::pass::RoundInputs inputs{};
    std::copy(verified.begin(), verified.end(), inputs.token);
    inputs.before = verification_start ? history[verification_start - 1] : g.eos;
    auto* positions = static_cast<std::int32_t*>(a.controls.data());
    auto* before = positions + ops::pass::kRoundRows;           // the kernel writes a position for every row a window may have
    // The pass's own window may be a tree if the drafter was asked for one (queue_draft). Behind one, it folds the path that stays in any case.
    const bool trees = r.drafter->tree(r.sequence) && tree_keys(end), shaped = trees || verified_tree;
    auto* depths = trees ? positions + 2 * ops::pass::kRoundRows : nullptr;
    CUDA_CHECK(ops::pass::follow_window(inputs, record, positions, before, depths, main));
    work.reset();
    auto embedding = alloc(g.width, width), ngrams = alloc(g.engram_dim, width);
    auto* staged = static_cast<unsigned char*>(a.staging.data());
    const auto layout = raw_layout(width, nullptr);
    // With the pass's launches on Shifter's own queue the Engram rows are read and projected in front of their layer, on the same queue, as
    // the experiment does: a second queue's kernels do not start before the chain's first run ends. Behind HIP they go beside the first layers.
    const bool inline_rows = aql::owns(main);
    const auto side = inline_rows ? main : fold_stream.stream();
    if (!inline_rows) {
        a.inputs.record(main);
        a.inputs.wait(side);
    }
    const RowBatch lex{record->token, record->token + 1, before, &record->end, 1, 1, width, 0, nullptr, staged + layout.lex_offset,
                       shaped ? &record->tree : nullptr};
    const auto read_rows = [&] {
        CUDA_CHECK(gather_packed_columns(row_tables, lex, side));
        materialize_rows(layout.lex, staged + layout.lex_offset, ngrams.data, side);
        struct Back { DeviceContext& context; hipStream_t stream; ~Back() { context.exchange_stream(stream); } }
            back{context, context.exchange_stream(side)};
        return engram_ahead(ngrams, true);
    };
    EngramWindow engram;
    if (inline_rows) a.rows_here = read_rows;
    else engram = read_rows();
    // The host's copy of the record: beside the pass, and before anything of the pass that writes it (behind the wait for `engram`).
    CUDA_CHECK(hipMemcpyAsync(a.record.data(), record, sizeof(*record), hipMemcpyDeviceToHost, side));
    a.record_read.record(side);
    if (!inline_rows) a.engram.record(side);
    const RowBatch tokens{record->token, record->token + 1, nullptr, nullptr, 1, 1, width, 0, staged, nullptr};
    CUDA_CHECK(gather_packed_columns(row_tables, tokens, main));
    materialize_rows(layout.tokens, staged, embedding.data, main);

    record_side ^= 1;
    const bool other_state = next, other_prefixes = record_side;
    const auto exchange = [&] {
        if (other_state) std::swap(ple_state, a.ple_state);
        if (other_prefixes) std::swap(ple_prefixes, a.ple_prefixes);
    };
    a.accepted = &record->committed;
    a.accepted_rows = record_width;
    a.live = &record->live;
    a.shape = shaped ? &record->tree : nullptr;
    a.depths = depths;
    a.source = static_cast<const std::int64_t*>(a.offsets.data()) + (1 - next);
    exchange();
    greedy_scores = true;
    try {
        const std::vector<BatchRow> rows{{slot, verification_start + open, width, 0, {}}};
        SharedShape shape(this, rows, width);
        const auto& set = records_for(width);
        const Tensor pos(a.controls.span().subspan(0, width * sizeof(std::int32_t)), DType::I32, {width});
        const auto scores = forward_batch(embedding, ngrams, pos, rows, width, &set.records, images.slice(0, next, 1), {}, shape_graphs(),
                                          nullptr, inline_rows ? nullptr : &a.engram, &engram);
        greedy_scores = false;
        a.rows_here = nullptr;
        const int stride = int(scores.ne[0]);
        auto* winners = static_cast<std::int32_t*>(r.winners.data()) + record_side * kRoundWinners;
        CUDA_CHECK(ops::pass::best_tokens(scores.data, width, stride, std::min(stride, g.vocab), winners, main));
        ops::pass::RoundWindow window{};
        window.rows = width;
        window.from_record = 1;
        window.round = ++r.count;
        window.limit = context_size;
        CUDA_CHECK(ops::pass::accept_window(window, winners, record, main));
        if (trees) settle_path(slot, record);
        CUDA_CHECK(hipMemcpyAsync(static_cast<std::int32_t*>(r.host.data()) + record_side * kRoundWinners, winners, width * 4,
                                  hipMemcpyDeviceToHost, main));
        r.read[record_side].record(main);
    } catch (...) { greedy_scores = false; a.rows_here = nullptr; a.accepted = nullptr; a.live = nullptr; a.shape = nullptr; a.depths = nullptr; exchange(); record_side ^= 1; throw; }
    a.accepted = nullptr;
    a.live = nullptr;
    a.shape = nullptr;
    a.depths = nullptr;
    exchange();
    record_side ^= 1;
    a.open = true;
    a.committed = false;
    a.slot = slot;
    a.rows = width;
}

// Whether the runtime's decision for the open window is the one the pass behind it was issued with. If not, that pass is dropped.
bool Program::Impl::commit_ahead(int slot, int count) {
    if (!ahead.open) {
        if (ahead.away) drop_ahead();       // no pass behind this window: its rows fold in the sequence's own image
        return false;
    }
    const auto* winners = static_cast<const std::int32_t*>(greedy_round.host.data()) + record_side * kRoundWinners;
    const int accepted = shifter::draft_tree::accepted(verified_tree, verified.data(), winners, int(verified.size())).count;
    if (slot != ahead.slot || ahead.committed || count != accepted) {
        drop_ahead();
        return false;
    }
    ahead.away = !ahead.away;
    ahead.committed = true;
    return true;
}

bool Program::Impl::take_ahead(int slot, std::span<const int> ids, std::uint32_t tree) {
    if (!ahead.open || !ahead.committed || slot != ahead.slot || int(ids.size()) > ahead.rows) return false;
    ahead.record_read.synchronize();
    const auto& record = *static_cast<const ops::pass::RoundRecord*>(ahead.record.data());
    if (int(ids.size()) != std::min(ahead.rows, record.live) || record.end != int(history_of(slot).size()) || !std::equal(ids.begin(), ids.end(), record.token) || record.tree != tree) return false;
    ahead.open = false;
    record_side ^= 1;
    if (++ahead.taken % 100 == 0)
        report(tuning.diagnostics, LogLevel::Info, "narrow pass: issued ahead: %d taken, %d dropped\n", ahead.taken, ahead.dropped);
    return true;
}

// The committed state goes back to the sequence's own image. The dropped pass wrote nothing of it, and what follows it on the stream
// writes over the cache rows it left.
void Program::Impl::drop_ahead() {
    context.bind_to_current_thread();
    ahead.dropped += ahead.open;
    ahead.open = ahead.committed = false;
    if (!ahead.away) return;
    ahead.away = false;
    auto* arena = static_cast<std::byte*>(gdn_arena.data());
    copy_device(arena, arena + gdn_image.image_bytes, gdn_image.image_bytes);
    copy_device(ple_state.data(), ahead.ple_state.data(), ple_state.size());
}

// The embedding planes where the drafter's first kernel can read the row of a token the host has not seen.
void Program::Impl::map_draft_tokens(ops::BlockDrafterSetup& setup) {
    if (!setup.chained || !raw_rows) return;
    prepare_ahead();
    const auto encoding = token_bank->encoding;
    if (encoding != ops::PackedRowEncoding::SQ4 && encoding != ops::PackedRowEncoding::SQ5 && encoding != ops::PackedRowEncoding::SQ6 &&
        encoding != ops::PackedRowEncoding::SQ8) return;
    if (token_bank->width != 2048 || token_bank->rows < geometry.vocab) return;
    try {
        const auto rows = mapped_tokens();
        setup.tokens.codes = rows.codes;
        setup.tokens.groups = rows.groups;
        setup.tokens.scales = rows.scales;
        setup.token_encoding = encoding;
    } catch (const std::runtime_error& error) {
        report(tuning.diagnostics, LogLevel::Warning, "Qwen4 drafter: embedding rows are not mapped, drafts wait for the host: %s\n", error.what());
        static_cast<void>(hipGetLastError());
        setup.tokens = {};
    }
    if (!setup.tokens.codes || !setup.tokens.scales || (ops::grouped_encoding(encoding) && !setup.tokens.groups)) setup.tokens = {};
}

} // namespace shifter_native::models::qwen4_moe
