#pragma once
// The block index of the sparse attention: pooled keys, pending rows, scores and the chosen blocks.
#include "operands.h"
#include "shifter/recipes/types/sycl/intel/native/pass/collect.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace shifter_sycl::engine {

class QsaIndexState {
public:
    friend class WeightStore;
    // The shortlists of the rows of one decode step in ONE buffer: row r at r * (stride + 1) words.
    struct SelectionArena {
        ScratchView scratch;
    };
    struct Selection {
        View view{};
        uint32_t stride{}, capacity{};
        std::shared_ptr<SelectionArena> arena;   // set when `view` is a row of a shared arena
        uint32_t row{};
    };
    QsaIndexState(Device& device, uint32_t capacity,
                  uint32_t ratio, uint32_t budget, uint32_t rotary, float theta, float epsilon,
                  std::span<const float> query_gain, std::span<const float> key_gain)
        : device_(device), capacity_(capacity), ratio_(ratio), budget_(budget), rotary_(rotary),
          theta_(theta), epsilon_(epsilon) {
        if (!capacity || capacity > 262144 || !ratio || budget < ratio || budget % ratio ||
            budget / ratio > 512 || rotary == 0 || rotary > 128 || rotary % 2 ||
            !(theta > 0) || !std::isfinite(theta) || !(epsilon > 0) || !std::isfinite(epsilon) ||
            query_gain.size() != 128 || key_gain.size() != 128)
            throw std::invalid_argument("invalid QSA index geometry");
        ring_rows_ = std::min(capacity, 8192u + ratio);
        const auto blocks = std::max(1u, capacity / ratio);
        ring_ = storage(uint64_t(ring_rows_) * 256, false);
        keys_ = storage(uint64_t(blocks) * 128, false);
        scales_ = storage(uint64_t((blocks + 1) / 2) * 4, false);
        q_gain_ = storage(128 * sizeof(float), true);
        k_gain_ = storage(128 * sizeof(uint16_t), true);
        std::memcpy(q_gain_.buffer->mapped, query_gain.data(), q_gain_.view.range);
        auto* packed = static_cast<uint16_t*>(k_gain_.buffer->mapped);
        for (size_t i = 0; i < key_gain.size(); ++i) {
            const auto bits = std::bit_cast<uint32_t>(key_gain[i] - 1.0f);
            packed[i] = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
        }
        prepare_ = kernel_set("prepareQsaRows", sizeof(Prepare));
        commit_ = kernel_set("commitQsaKeys", sizeof(Commit));
        slot_commit_ = std::make_unique<KernelSet>(device_);
        slot_commit_->operand_slots(1);
        slot_commit_->project = slot_commit_->build("commitQsaSlot", "commitQsaKeys");
        pack_ = kernel_set("packQsaQueries", sizeof(uint32_t));
        score_ = kernel_set("scoreQsa", sizeof(Score));
        select_ = kernel_set("selectQsaBlocks", sizeof(Select));
        // The SYCL engine has no mirror of selectQsaPool: contexts past the dense limit select with selectQsaBlocks / selectQsaRank.

        select_rank_ = kernel_set("selectQsaRank", sizeof(Select), true);
        // Prefill chunks (the wmma sparse attention is the only consumer of their lists) select with the narrowest kernel that
        // covers the pass: the same kept set as selectQsaBlocksFast in ascending block order, 1.4-6x faster.
        // The tiled scorer works on 16-row query tiles: chunks of fewer rows keep the per-row scorer.
        {
            score_matrix_ = std::make_unique<KernelSet>(device_);
            score_matrix_->operand_slots(1);
            const char* kernel = "scoreQsaTiles_m8_direct";
            score_matrix_->project = score_matrix_->build(kernel, "scoreQsaTiles");
        }
    }

    std::vector<uint32_t> advance(std::span<const float> projected) {
        return advance_impl(projected, true);
    }

    void advance_device(std::span<const float> projected) {
        advance_impl(projected, false);
    }

    // A native prefill process writes the projected rows (fp32 [row][640]) straight into this device buffer (opaque fd export);
    // advance_staged then runs the same update as advance_device over rows [first, first + count) of it. Returns
    // (address, bytes).
    MemoryRange prefill_stage(uint32_t rows) {
        const std::lock_guard lock(device_.execution);
        if (!rows || rows > capacity_) throw std::invalid_argument("invalid QSA stage size");
        if (!stage_->rows.buffer || stage_->count < rows) {
            stage_->rows = storage(uint64_t(rows) * 640 * sizeof(float), false);
            stage_->count = rows;
        }
        return memory_of(*stage_->rows.buffer);
    }
    // Only the prompt chunk that runs uses the stage, and one runs at a time: the slots of a layer have one between them.
    void share_stage(const QsaIndexState& other) {
        const std::lock_guard lock(device_.execution);
        stage_ = other.stage_;
    }

    // The raw keys of `count` positions from `from` on take the places from `to` on: rows of an accepted path of a draft tree.
    void record_move(uint32_t from, uint32_t to, uint32_t count) {
        if (to + count > from || from + count - to > ring_rows_) throw std::invalid_argument("invalid index positions");
        for (uint32_t done = 0, n; done < count; done += n) {        // a piece ends where either end meets the end of the ring
            const uint32_t a = (from + done) % ring_rows_, b = (to + done) % ring_rows_;
            n = std::min({count - done, ring_rows_ - a, ring_rows_ - b});
            record_history_copy(device_, ring_.view.base, ring_.view.offset + uint64_t(a) * 256, ring_.view.base, ring_.view.offset + uint64_t(b) * 256, uint64_t(n) * 256);
        }
    }
    // The keys of the blocks that are whole at `last` and hold a position from `first` on, made again: their rows have changed.
    void record_blocks(uint32_t first, uint32_t last) {
        const uint32_t from = first / ratio_, blocks = last / ratio_;
        if (blocks <= from) return;
        const auto& other = keys_.view;
        commit_->bind({ring_.view, k_gain_.view, keys_.view, scales_.view, other, other, other, other, other});
        commit_->record(device_.commands, 0, commit_->project, Commit{from, blocks - from, ring_rows_, ratio_, rotary_, theta_, epsilon_}, blocks - from, 1);
    }

    void advance_staged(uint32_t first, uint32_t count) {
        const std::lock_guard lock(device_.execution);
        if (!stage_->rows.buffer || uint64_t(first) + count > stage_->count) throw std::invalid_argument("invalid QSA stage rows");
        validate(count);
        View view = stage_->rows.view;
        view.offset = uint64_t(first) * 640 * sizeof(float);
        view.range = uint64_t(count) * 640 * sizeof(float);
        // The rows were attended by the native prefill: adopting them only brings the ring and the compressed block keys up to date.
        // The per-row selection (pack, score, select over every earlier block) is never read: each decode step selects for itself.
        run(view, count, false, false, false);
    }

    // The projected index rows already live on the device. Queue the update with the
    // rest of the batch; the caller holds the device lock.
    void advance_resident(View projected, uint32_t tokens) {
        validate(tokens);
        run(projected, tokens, false, true);
    }

    // `window` tokens of each of several sequences that all still attend densely: the raw keys of all, then the block keys that became whole.
    // False, having recorded nothing, where one of them needs a shortlist or the positions have three axes.
    static bool advance_dense(const std::vector<QsaIndexState*>& states, View rows, uint32_t window) {
        auto& device = states.front()->device_;
        for (const auto* state : states)
            if (&state->device_ != &device || state->needs_selection(window)) return false;
        if (device.rope_axes.base) return false;
        for (const auto* state : states) state->validate(window);
        device.begin();
        const uint64_t bytes = uint64_t(window) * 640 * sizeof(float);
        for (size_t i = 0; i < states.size(); ++i) {
            auto& s = *states[i];
            const View input{rows.base, rows.offset + i * bytes, bytes};
            s.prepare_->bind({input, s.q_gain_.view, s.ring_.view, input, input, input, input, input, input});
            s.prepare_->record(device.commands, 0, s.prepare_->project, Prepare{window, s.frontier_, s.ring_rows_, s.rotary_, s.theta_, s.epsilon_, device.group_tree(i)}, 1, window);
        }
        states.front()->barrier();
        for (auto* state : states) {
            auto& s = *state;
            const uint32_t old_blocks = s.frontier_ / s.ratio_, blocks = (s.frontier_ + window) / s.ratio_;
            if (blocks > old_blocks) {
                const auto& input = rows;
                s.commit_->bind({s.ring_.view, s.k_gain_.view, s.keys_.view, s.scales_.view, input, input, input, input, input});
                s.commit_->record(device.commands, 0, s.commit_->project,
                                  Commit{old_blocks, blocks - old_blocks, s.ring_rows_, s.ratio_, s.rotary_, s.theta_, s.epsilon_}, blocks - old_blocks, 1);
            }
            s.selection_frontier_ = s.frontier_;
            s.frontier_ += window;
            s.selection_ = {};
            s.selection_arena_.reset();
            s.shared_.reset();
        }
        states.front()->barrier();
        device.end_region();
        return true;
    }

    // One token whose shortlist goes to row `row` of a shared arena (when the row is sparse).
    // A window's rows take the rows from `row` on.
    void advance_resident_shared(View projected, std::shared_ptr<SelectionArena> arena, uint32_t row, uint32_t window = 1, uint32_t tree = 0) {
        validate(window);
        shared_ = std::move(arena);
        shared_row_ = row;
        run(projected, window, false, true, true, tree);
    }

    // The native attention half layer on this index's own memory (native/pass/attention.h). The caller holds the device's lock. `frontier` is where the
    // window starts, also when the present path has already taken the index over the window. Null: another frontier, a failed state.
    void native_state(uint32_t frontier, uint32_t rows, shifter_sycl::native::pass::CollectedAttention& a, bool& ok) const {
        ok = !failed_ && (frontier_ == frontier || (frontier_ == frontier + rows && selection_frontier_ == frontier));
        if (!ok) return;
        const auto at = [](const Storage& s) { return s.buffer->handle + s.view.offset; };
        a.ring = at(ring_);
        a.keys = at(keys_);
        a.key_scales = reinterpret_cast<uint32_t*>(at(scales_));
        a.index_q_gain = reinterpret_cast<const float*>(at(q_gain_));
        a.index_k_gain = at(k_gain_);
        a.ring_rows = ring_rows_;
        a.index_rotary = rotary_;
        a.index_theta = theta_;
        a.index_epsilon = epsilon_;
        a.ratio = ratio_;
        a.budget = budget_;
    }
    uint32_t native_capacity() const { return capacity_; }

    // Whether the next token needs a sparse selection (a shortlist) rather than dense attention.
    bool next_is_sparse() const { return needs_selection(1); }
    bool needs_selection(uint32_t window) const { return frontier_ + window > budget_ + ratio_ - 1; }
    uint32_t selection_stride() const { return budget_ + ratio_; }

    Selection selection_view(const Device& device, uint32_t start, uint32_t count) const {
        if (&device_ != &device || failed_ || selection_frontier_ != start || frontier_ - start != count)
            throw std::invalid_argument("QSA selection does not match the attention chunk");
        const auto capacity = budget_ + ratio_ - 1;
        if (selection_arena_) return {selection_view_, capacity + 1, capacity, selection_arena_, selection_row_};
        if (!selection_.buffer) return {};
        return {selection_.view, capacity + 1, capacity};
    }

    void reset() {
        const std::lock_guard lock(device_.execution);
        selection_ = {};
        selection_arena_.reset();
        shared_.reset();
        selection_frontier_ = 0;
        frontier_ = 0;
        failed_ = false;
    }

    // Speculative rollback (mtp): rows past the frontier are rewritten when the positions are advanced again, and the
    // compressed block keys are committed again when the frontier recrosses a block boundary.
    void set_frontier(uint32_t frontier) {
        const std::lock_guard lock(device_.execution);
        if (frontier > capacity_) throw std::invalid_argument("QSA frontier exceeds the capacity");
        selection_ = {};
        selection_arena_.reset();
        shared_.reset();
        selection_frontier_ = frontier;
        frontier_ = frontier;
        failed_ = false;
    }
    std::vector<uint64_t> test_digests() {      // the ring and the index as a whole, and the frontier
        const std::lock_guard lock(device_.execution);
        std::vector<uint64_t> out{frontier_};
        for (const auto* store : {&ring_, &keys_, &scales_})
            out.push_back(digest_of(device_, store->view.base, store->view.offset, store->view.range));
        return out;
    }

private:
    void validate(size_t tokens) const {
        if (failed_) throw std::runtime_error("QSA state requires reset after failure");
        if (!tokens || tokens > 8192 || tokens > capacity_ - frontier_)
            throw std::invalid_argument("invalid QSA index chunk");
    }

    std::vector<uint32_t> advance_impl(std::span<const float> projected, bool copy_selection) {
        const std::lock_guard lock(device_.execution);
        if (projected.size() % 640) throw std::invalid_argument("invalid QSA index chunk");
        validate(projected.size() / 640);
        const auto input = storage(projected.size() * sizeof(float), true);
        std::memcpy(input.buffer->mapped, projected.data(), input.view.range);
        return run(input.view, static_cast<uint32_t>(projected.size() / 640), copy_selection, false);
    }

    std::vector<uint32_t> run(const View& input_view, uint32_t count, bool copy_selection, bool defer, bool select = true, uint32_t tree = 0) {
        const uint32_t last = frontier_ + count;
        const uint32_t old_blocks = frontier_ / ratio_, blocks = last / ratio_;
        const auto stride = budget_ + ratio_ - 1;
        const bool sparse = last > stride && select;
        // Only the selection reads the queries and the positions. Without it the SYCL kernel writes the raw keys alone.
        const bool key_only = !sparse;
        struct InputAlias { View view; } input{input_view};
        ScratchView norm, positions;
        norm.view = positions.view = input.view;
        if (!key_only) {
            norm = scratch_view(device_, uint64_t(count) * 4 * 256);
            positions = scratch_view(device_, uint64_t(count) * 4);
        }
        const bool turned = device_.rope_axes.base;
        const auto axes = turned ? device_.rope_axes : input.view;
        if (turned && !prepare_->find("prepareQsaRows_axes")) {
            prepare_->build_alias("prepareQsaRows_axes", "prepareQsaRows");
            commit_->build_alias("commitQsaKeys_axes", "commitQsaKeys");
        }
        prepare_->bind({input.view, q_gain_.view, ring_.view, norm.view, positions.view,
                        input.view, input.view, input.view, axes});
        if (blocks > old_blocks)
            commit_->bind({ring_.view, k_gain_.view, keys_.view, scales_.view, input.view,
                           input.view, input.view, input.view, axes});
        uint32_t score_stride = blocks;
        if (!select_ladder_.empty()) {
            score_stride = static_cast<uint32_t>(aligned(score_stride, 32));
            if (score_stride % 1024 == 0) score_stride += 32;
        } else if (score_matrix_) score_stride = static_cast<uint32_t>(aligned(score_stride, 2));
        ScratchView q, meta, scores, selection;
        // The score matrix is rows x blocks fp32: 1 GiB for a 4096-row chunk at 256K of history. A scratch buffer of that size
        // no longer fits next to the weights and the KV cache and ends up in system memory (measured: 41 ms per layer for score
        // + select instead of 6), so the rows are scored and selected in passes that reuse ONE scratch of fixed size.
        uint32_t pass_rows = std::min(count, qsa_pass_rows_);
        // Up to 32 rows of consistent decoding keep the scorer and the selector of a single row: the bulk kernels pick other positions
        // among equal scores, so a row would depend on the rows beside it.
        const bool one_arithmetic = device_.consistent_attention && count <= 32;
        const bool ladder = !select_ladder_.empty() && !copy_selection && count >= 16 && !one_arithmetic;
        if (sparse) {
            q = scratch_view(device_, uint64_t(count) * 4 * 128);
            meta = scratch_view(device_, uint64_t(count) * 4 * 3 * sizeof(float));
            uint32_t score_stride_capacity = capacity_ / ratio_ + 1;
            if (!select_ladder_.empty()) {
                score_stride_capacity = static_cast<uint32_t>(aligned(score_stride_capacity, 32));
                if (score_stride_capacity % 1024 == 0) score_stride_capacity += 32;
            }
            const uint64_t score_elements = uint64_t(pass_rows) * std::max(score_stride, score_stride_capacity);
            if (ladder) {
                // A pass of 1024 rows cannot fill the GPU while the history is short: score and select more rows per pass
                // out of the same scratch (4096 rows up to ~16K tokens of history; the rows are independent).
                const uint64_t fit = uint64_t(qsa_pass_rows_) * score_stride_capacity / std::max(score_stride, 1u);
                pass_rows = static_cast<uint32_t>(std::min<uint64_t>(count, std::max<uint64_t>(qsa_pass_rows_, fit & ~uint64_t(63))));
            }
            scores = scratch_view(device_, std::max(score_elements, uint64_t(pass_rows) * score_stride) * sizeof(float));
            if (shared_ && !copy_selection) {
                const uint64_t row_bytes = uint64_t(stride + 1) * sizeof(uint32_t);
                selection.view = {shared_->scratch.view.base, shared_->scratch.view.offset + shared_row_ * row_bytes, count * row_bytes};
            } else {
                selection = scratch_view(device_, uint64_t(count) * (stride + 1) * sizeof(uint32_t), copy_selection);
            }
            pack_->bind({norm.view, q.view, meta.view, input.view, input.view,
                         input.view, input.view, input.view, input.view});
        }
        device_.begin();
        const Prepare prep{count, frontier_, ring_rows_, rotary_, theta_, epsilon_, tree ? tree : count <= shifter::window_tree::kRows ? device_.window_tree : 0u};
        prepare_->record(device_.commands, 0, turned ? prepare_->find("prepareQsaRows_axes") : prepare_->project, prep, key_only ? 1 : 5, count);
        barrier();
        if (blocks > old_blocks) {
            const Commit commit{old_blocks, blocks - old_blocks, ring_rows_, ratio_, rotary_, theta_, epsilon_};
            commit_->record(device_.commands, 0, turned ? commit_->find("commitQsaKeys_axes") : commit_->project, commit,
                            blocks - old_blocks, 1);
        }
        if (sparse) {
            pack_->record(device_.commands, 0, pack_->project, count * 4, count, 1);
            barrier();
            for (uint32_t row0 = 0; row0 < count; row0 += pass_rows) {
                const uint32_t rows = std::min(pass_rows, count - row0);
                // views of the rows of this pass (the ranges run to the end of the buffers: the tiled scorer reads a 16-row window)
                const auto rows_of = [&](const View& whole, uint64_t row_bytes) {
                    View part = whole;
                    part.offset += row_bytes * row0;
                    part.range -= row_bytes * row0;
                    return part;
                };
                const auto q_pass = rows_of(q.view, 4 * 128);
                const auto meta_pass = rows_of(meta.view, 4 * 3 * sizeof(float));
                const auto positions_pass = rows_of(positions.view, sizeof(uint32_t));
                const auto selection_pass = rows_of(selection.view, (stride + 1) * sizeof(uint32_t));
                const auto first = meta_pass;
                const auto second = scales_.view;
                const bool matrix = score_matrix_ && rows >= 16 && !one_arithmetic;
                auto& scorer = matrix ? score_matrix_ : score_;
                scorer->bind({q_pass, keys_.view, first, second, scores.view, input.view, input.view, input.view, input.view});

                auto* selector = select_.get();
                if (ladder) {
                    const uint32_t pass_blocks = (frontier_ + row0 + rows) / ratio_;   // the largest `complete` of the pass
                    for (const auto& [capacity, rung] : select_ladder_)
                        if (capacity >= pass_blocks) {
                            selector = rung.get();
                            break;
                        }
                }
                const bool rank = select_rank_ && count == 1 && blocks <= 1024;
                if (rank) selector = select_rank_.get();
                selector->bind({scores.view, positions_pass, selection_pass, input.view, input.view,
                                input.view, input.view, input.view, input.view});
                const Score score{rows, blocks, score_stride};
                if (matrix) {
                    const MatrixScore matrix_score{rows, blocks, score_stride, frontier_ + row0, ratio_, budget_ / ratio_};
                    scorer->record(device_.commands, 0, scorer->project, matrix_score, (blocks + 1023) / 1024, (rows + 15) / 16);
                } else score_->record(device_.commands, 0, score_->project, score, (blocks + 3) / 4, rows);
                barrier();
                const Select select{rows, score_stride, blocks, ratio_, budget_, 0};
                selector->record(device_.commands, 0, selector->project, select, rank ? (blocks + 3) / 4 : rows, 1);
                if (row0 + rows < count) barrier();
            }
        }
        device_.order();
        failed_ = true;
        if (defer) device_.end_region();
        else device_.submit();
        selection_frontier_ = frontier_;
        frontier_ = last;
        failed_ = false;
        selection_arena_.reset();
        if (sparse && shared_ && !copy_selection) {
            selection_arena_ = std::move(shared_);
            selection_row_ = shared_row_;
            selection_view_ = selection.view;
            selection = {};
        }
        shared_.reset();
        selection_ = copy_selection ? ScratchView{} : std::move(selection);
        if (!copy_selection) return {};
        if (!sparse) return {};
        std::vector<uint32_t> output(size_t(count) * stride);
        const auto* mapped = static_cast<const uint32_t*>(selection.buffer->mapped);
        for (uint32_t row = 0; row < count; ++row)
            std::copy_n(mapped + size_t(row) * (stride + 1), stride, output.data() + size_t(row) * stride);
        return output;
    }

    struct Prepare { uint32_t rows, frontier, ring, rotary; float theta, epsilon; uint32_t tree = 0; };
    struct Commit { uint32_t first, count, ring, ratio, rotary; float theta, epsilon; };
    struct Score { uint32_t rows, blocks, stride; };
    struct MatrixScore { uint32_t rows, blocks, stride, frontier, ratio, budget_blocks; };
    struct Select { uint32_t rows, stride, blocks, ratio, budget, limit; };
    struct Storage {
        std::unique_ptr<Buffer> buffer;
        View view{};
    };

    Storage storage(uint64_t bytes, bool host) const {
        const shifter_native::RegionScope region(device_.regions.state.id());
        auto buffer = storage_buffer(device_, bytes, host);
        const View view{buffer->handle, 0, bytes};
        return {std::move(buffer), view};
    }

    std::unique_ptr<KernelSet> kernel_set(const char* entry, uint32_t push,
                                                 bool require_wave32 = false) {
        auto result = std::make_unique<KernelSet>(device_);
        result->operand_slots(1);
        result->project = result->build(std::string(entry), entry);
        return result;
    }

    void barrier() {
        device_.order();
    }

    Device& device_;
    uint32_t capacity_, ratio_, budget_, rotary_, ring_rows_{}, frontier_{}, selection_frontier_{};
    uint32_t qsa_pass_rows_ = 1024u;
    float theta_, epsilon_;
    Storage ring_, keys_, scales_, q_gain_, k_gain_;
    struct Stage { Storage rows; uint32_t count{}; };
    std::shared_ptr<Stage> stage_ = std::make_shared<Stage>();      // see prefill_stage
    ScratchView selection_;
    std::shared_ptr<SelectionArena> shared_, selection_arena_;   // destination of the next run / arena of the last selection
    uint32_t shared_row_{}, selection_row_{};
    View selection_view_{};
    std::unique_ptr<KernelSet> prepare_, commit_, slot_commit_, pack_, score_, score_tiled_, score_matrix_, select_;
    std::unique_ptr<KernelSet> select_pool_, select_rank_;
    std::vector<std::pair<uint32_t, std::unique_ptr<KernelSet>>> select_ladder_;
    bool failed_{};
};

}  // namespace shifter_sycl::engine
