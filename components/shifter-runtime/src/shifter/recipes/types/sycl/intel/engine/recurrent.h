#pragma once
// The recurrent state of the linear attention layers, with the checkpoints that a speculative round returns to.
#include "operands.h"
#include "shifter/recipes/types/sycl/intel/native/pass/collect.h"
#include "shifter/recipes/types/sycl/intel/kernel_table.h"
#include "shifter/recipes/types/sycl/intel/native/pass/gdn_state.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace shifter_sycl::engine {

class GdnState {
public:
    GdnState(const std::string& uuid, uint32_t qk_heads,
             uint32_t value_heads, uint32_t value_width, float query_scale, float epsilon)
        : GdnState(uuid, qk_heads, value_heads, value_width, query_scale, epsilon, nullptr) {}

    GdnState(const std::string& uuid, uint32_t qk_heads,
             uint32_t value_heads, uint32_t value_width, float query_scale, float epsilon, Device* device,
             uint32_t slots = 1)
        : device_(device ? *device : owned_device_),
          geometry_{qk_heads, value_heads, value_width, 0, query_scale, epsilon}, slots_(slots) {
        if (!slots || slots > 64) throw std::invalid_argument("invalid GDN slot count");
        if (!qk_heads || !value_heads || !value_width || value_heads % qk_heads ||
            !std::isfinite(query_scale) || !(epsilon > 0) || !std::isfinite(epsilon))
            throw std::invalid_argument("invalid GDN geometry");
        if (!device) device_.open(uuid);
        const auto rows = uint64_t(value_heads) * value_width;
        const auto channels = uint64_t(256) * qk_heads + rows;
        const auto max_groups = max_groups_x;
        if (rows > max_groups || (channels + 127) / 128 > max_groups ||
            rows * 128 * sizeof(float) > max_operand)
            throw std::invalid_argument("GDN state exceeds device limits");
        rows_ = static_cast<uint32_t>(rows);
        channels_ = static_cast<uint32_t>(channels);
        const shifter_native::RegionScope region(device_.regions.state.id());
        make_room(device_, state_bytes() * slots_);
        state_ = std::make_unique<Buffer>(device_, state_bytes() * slots_, Place::card);
        history_ = scratch(history_bytes() * slots_);
        positions_.assign(slots_, 0);
        projected_.assign(slots_, false);
        lazy_.assign(slots_, {});
        dispatch_ = std::make_unique<KernelSet>(device_);
        dispatch_->operand_slots(1);
        const char* recurrence = "gdn_recurrent_wave32";
        dispatch_->project = dispatch_->build(std::string(recurrence), recurrence);
        {
            const auto kernel = "gdn_recurrent_slots_quad";
            dispatch_->probe = dispatch_->build(kernel, "gdn_recurrent_slots_wave32");
        }
        if (value_width % 4 == 0)
            dispatch_->build_extra("gdn_recurrent_four_rows", "gdn_recurrent_four_rows");
        if (qk_heads == 16 && value_heads == 32 && value_width == 128) {
            const std::lock_guard lock(device_.execution);
            for (const char* entry : {"prepareDelta32", "walkDelta32"})
                dispatch_->build_extra(entry, entry);
        }
        ingress_ = std::make_unique<KernelSet>(device_);
        ingress_->operand_slots(2);
        if (value_heads == 32) {
            slot_ingress_ = std::make_unique<KernelSet>(device_);
            slot_ingress_->operand_slots(1);
            slot_ingress_->project = slot_ingress_->build("gdn_ingress_control", "gdn_ingress_slots");
        }
        ingress_->swiglu = ingress_->build("gdn_ingress_slots", "gdn_ingress_slots");
        ingress_->project = ingress_->build("gdn_ingress", "gdn_ingress");
        ingress_->prepare = ingress_->build("gdn_controls", "gdn_controls");
        ingress_->select = ingress_->build("gdn_ingress_parallel", "gdn_ingress_parallel");
        ingress_->narrow = ingress_->build("gdn_history_commit", "gdn_history_commit");
        norm_ = std::make_unique<KernelSet>(device_);
        norm_->operand_slots(1);
        const char* norm = "gdn_output_wave32";
        if (value_width == 128 && shifter_sycl::kernel_known("gdn_output_fast"))
            norm = "gdn_output_fast";
        if (value_width == 128 && value_heads == 32)
            norm_->build_extra("gdn_output_rotate", "gdn_output_fast");
        norm_->project = norm_->build(std::string(norm), norm);
        reset();
    }

    FloatOutput advance(std::span<const float> q, std::span<const float> k,
                               std::span<const float> v, std::span<const float> decay,
                               std::span<const float> beta) {
        const std::lock_guard lock(device_.execution);
        if (failed_) throw std::runtime_error("GDN state requires reset after failure");
        if (projected_[0]) throw std::runtime_error("reset GDN state before advancing with prepared inputs");
        const auto tokens = v.size() / rows_;
        const auto expected_qk = tokens * geometry_.qk_heads * size_t(128);
        if (!tokens || tokens > UINT32_MAX || v.size() % rows_ || q.size() != expected_qk ||
            k.size() != q.size() || decay.size() != tokens * geometry_.value_heads || beta.size() != decay.size())
            throw std::invalid_argument("GDN operands do not form complete tokens");
        auto shape = geometry_;
        shape.tokens = static_cast<uint32_t>(tokens);
        const std::array<std::span<const float>, 5> inputs{q, k, v, decay, beta};
        std::array<ScratchPool::Lease, 6> buffers;
        std::array<View, 9> views;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const uint64_t bytes = inputs[i].size() * sizeof(float);
            buffers[i] = scratch_buffer(device_, bytes, true);
            std::memcpy(buffers[i]->mapped, inputs[i].data(), bytes);
            views[i] = {buffers[i]->handle, 0, bytes};
        }
        buffers[5] = scratch_buffer(device_, v.size() * sizeof(float), true);
        views[5] = {state_->handle, 0, state_bytes()};
        views[6] = {buffers[5]->handle, 0, v.size() * sizeof(float)};
        views[7] = views[6];
        views[8] = views[6];
        dispatch_->bind(views);
        device_.begin();
        record_flush(0);
        record_recurrence(shape);
        finish(shape.tokens);
        const auto* output = static_cast<const float*>(buffers[5]->mapped);
        return {output, output + v.size()};
    }

    void reset() {
        const std::lock_guard lock(device_.execution);
        device_.begin();
        device_.commands->fill(state_->handle, state_bytes() * slots_);
        device_.commands->fill(history_->handle, history_bytes() * slots_);
        device_.order();
        failed_ = true;
        device_.submit();
        positions_.assign(slots_, 0);
        projected_.assign(slots_, false);
        lazy_.assign(slots_, {});
        failed_ = false;
    }

    // The recurrent state and the history of a slot, which a native prefill writes directly: (address, bytes; for a part of a buffer also its offset and size).
    std::vector<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>> prefill_buffers(uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_) throw std::invalid_argument("invalid SYCL GDN slot");
        flush_lazy(slot);               // the windows the other slots keep may still be rolled back
        std::vector<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>> out;
        for (const auto& [buffer, bytes] : {std::pair{state_.get(), state_bytes()}, std::pair{history_.get(), history_bytes()}})
            out.emplace_back(uint64_t(reinterpret_cast<std::uintptr_t>(buffer->handle)), uint64_t(buffer->allocated),
                             uint64_t(slot * bytes), uint64_t(bytes));
        return out;
    }
    // What one sequence's state and history take. Asking changes nothing: a rollback may still be due.
    uint64_t sequence_bytes() const { return state_bytes() + history_bytes(); }

    void adopt_prefill(uint32_t n, uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_ || !n) throw std::invalid_argument("invalid SYCL GDN state");
        positions_[slot] = n;
        projected_[slot] = true;
        lazy_[slot] = {};
    }

    void rewind_recording(uint32_t slot, uint64_t position) {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_ || position > positions_[slot])
            throw std::invalid_argument("invalid recorded state frontier");
        positions_[slot] = position;
        projected_[slot] = position != 0;
    }

    void reset_slot(uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_) throw std::invalid_argument("GDN slot outside the arena");
        device_.begin();
        device_.commands->fill(state_->handle + slot * state_bytes(), state_bytes());
        device_.commands->fill(history_->handle + slot * history_bytes(), history_bytes());
        device_.order();
        failed_ = true;
        device_.end_region();
        positions_[slot] = 0;
        projected_[slot] = false;
        lazy_[slot] = {};
        failed_ = false;
    }

    uint64_t position() {
        const std::lock_guard lock(device_.execution);
        return positions_[0];
    }

    uint64_t slot_position(uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        return slot < slots_ ? positions_[slot] : 0;
    }

    // Speculative verification (mtp): a checkpoint of the recurrent state and `slots` snapshots of the convolution history.
    // A decode-width step of one sequence (at most `slots` tokens) copies the state it starts from into the checkpoint while
    // it runs, writes history snapshot n = the convolution history after its first n tokens (n = 0 .. tokens - 1) and keeps
    // the per-token inputs of the recurrence; a rollback to a prefix of n tokens copies the history snapshot and replays the
    // recurrence over the first n tokens from the checkpoint (see gdn_recurrence_ckpt).
    void enable_snapshots(uint32_t slots) {
        const std::lock_guard lock(device_.execution);
        flush_lazy();                   // the stored inputs go away with their buffer
        lazy_.assign(slots_, {});
        marked_ = {};
        repeat_ = false;
        snapshots_.reset();
        replay_inputs_.reset();
        snapshot_slots_ = slots;
        snapshot_armed_ = false;
        if (!slots) return;
        replay_q_ = uint64_t(slots) * geometry_.qk_heads * 128 * sizeof(float);
        replay_v_ = uint64_t(slots) * rows_ * sizeof(float);
        replay_c_ = uint64_t(slots) * geometry_.value_heads * sizeof(float);
        if (!snapshot_dispatch_) {
            const bool grouped = geometry_.value_width % 4 == 0 &&
                (device_.optimized_verification);
            snapshot_rows_ = grouped ? 4 : 1;
            snapshot_norms_ = grouped && channels_ % 128 == 0 &&
                (device_.optimized_verification);
            const bool wide = snapshot_norms_ && rows_ % 16 == 0 &&
                (device_.optimized_verification);
            const bool shared_reduction = wide && (device_.optimized_verification);
            if (wide) snapshot_rows_ = 16;
            snapshot_dispatch_ = std::make_unique<KernelSet>(device_);
            snapshot_dispatch_->operand_slots(1);
            const char* forward = shared_reduction ? "gdn_recurrent_ckpt_lds" :
                                  wide ? "gdn_recurrent_ckpt_norms_wg4" :
                                  snapshot_norms_ ? "gdn_recurrent_ckpt_norms" :
                                  grouped ? "gdn_recurrent_ckpt_rows4" : "gdn_recurrent_ckpt_wave32";
            snapshot_dispatch_->project = snapshot_dispatch_->build(forward, "gdn_recurrent_ckpt_wave32");
            ingress_->probe = ingress_->build((snapshot_norms_ ? "gdn_ingress_snap_norms" : "gdn_ingress_snap"), "gdn_ingress_snap");
            replay_dispatch_ = std::make_unique<KernelSet>(device_);
            replay_dispatch_->operand_slots(1);
            const char* replay = shared_reduction ? "gdn_replay_lds" :
                                 wide ? "gdn_replay_norms_wg4" :
                                 snapshot_norms_ ? "gdn_replay_norms" :
                                 grouped ? "gdn_replay_rows4" : "gdn_replay_wave32";
            replay_dispatch_->project = replay_dispatch_->build(replay, "gdn_replay_wave32");
            const char* lazy = sycl_options.sycl_gdn_lazy.get();        // 0: windows write state and checkpoint
            // Same token ids as with 0: MTP3, DFlash2, and 2 and 4 sequences verifying together (tools/intel/b70_check/lazy_check.py).
            if (shared_reduction && (!lazy || std::atoi(lazy) != 0))
                lazy_kernel_ = snapshot_dispatch_->build_alias("gdn_recurrent_lazy_lds", "gdn_recurrent_ckpt_wave32");
            history_snapshot_ = std::make_unique<KernelSet>(device_);
            history_snapshot_->operand_slots(1);
            history_snapshot_->project = history_snapshot_->build("mtp_history_snapshots", "mtp_history_snapshots");
        }
        repeat_ = allow_repeat_ && device_.repeat_windows && lazy_kernel_;
        snapshots_ = scratch(slots_ * (state_bytes() + history_bytes() * snapshot_places()));
        const uint64_t norms = snapshot_norms_ ? uint64_t(slots) * 2 * geometry_.qk_heads * sizeof(float) : 0;
        replay_stride_ = 2 * replay_q_ + replay_v_ + 2 * replay_c_ + norms;
        replay_inputs_ = scratch(slots_ * (lazy_kernel_ ? 2 : 1) * replay_stride_);
    }
    void arm_snapshots(bool armed) { snapshot_armed_ = armed && snapshots_; }

    // Verification passes that can be run again from their first launch, whatever part of them has already run: with this, a lazy window
    // changes nothing that it or a repetition of it reads. The state lives in a double buffer (state_, and the checkpoint, which a lazy
    // window has no other use for): the accepted rows of the window before are applied from one half into the other, and the host
    // changes over (LazyWindow::half). The new convolution history becomes snapshot `tokens` (one more place per slot); a restore
    // copies it to history_, or settle_histories does when every row was kept. Takes effect with the next enable_snapshots.
    void allow_repeat(bool allow) { allow_repeat_ = allow; }
    // Measurement: windows from here on write in place, as without allow_repeat. The histories must be settled before the first one.
    void in_place(bool on) { in_place_ = on; }
    bool repeatable() const { return repeat_; }
    // Before a repeatable pass: the histories that windows kept as a whole left in their snapshots. True if there was one.
    static bool settle_histories(const std::vector<GdnState*>& states) {
        if (states.empty()) return false;
        auto& device = states.front()->device_;
        const std::lock_guard lock(device.execution);
        bool any = false;
        for (const auto* state : states) {
            if (&state->device_ != &device) throw std::invalid_argument("GDN states of several devices");
            for (const auto& window : state->lazy_) any |= window.tail != 0;
        }
        if (!any) return false;
        device.begin();
        device.order();
        for (auto* state : states)
            for (uint32_t slot = 0; slot < state->slots_; ++slot)
                if (auto& window = state->lazy_[slot]; window.tail) {
                    const Region copy{state->history_snapshot_offset(window.tail, slot), slot * state->history_bytes(), state->history_bytes()};
                    device.commands->copy(state->history_->handle, state->snapshots_->handle, &copy, 1);
                    window.tail = 0;
                }
        device.order();
        device.end_region();
        return true;
    }
    // The host's side of a repetition: what the host knew when the pass began.
    static void arm_all(const std::vector<GdnState*>& states, bool armed) { for (auto* state : states) state->arm_snapshots(armed); }
    static void mark_all(const std::vector<GdnState*>& states) { for (auto* state : states) state->mark_pass(); }
    void mark_pass() { marked_ = {positions_, projected_, lazy_}; }
    void return_to_mark() {
        const std::lock_guard lock(device_.execution);
        if (marked_.lazy.size() != slots_) throw std::logic_error("no GDN pass to repeat");
        positions_ = marked_.positions;
        projected_ = marked_.projected;
        lazy_ = marked_.lazy;
        failed_ = false;
    }
    // Per slot, as the next window reads them and without changing anything: the state, the history, the rows still to be applied.
    std::vector<uint64_t> test_digests() {
        const std::lock_guard lock(device_.execution);
        std::vector<uint64_t> out;
        for (uint32_t slot = 0; slot < slots_; ++slot) {
            const auto& window = lazy_[slot];
            const auto state = state_half(slot, window.half);
            out.push_back(digest_of(device_, state.base, state.offset, window.fp16 ? state.range / 2 : state.range));
            out.push_back(window.tail ? digest_of(device_, snapshots_->handle, history_snapshot_offset(window.tail, slot), history_bytes())
                                      : digest_of(device_, history_->handle, slot * history_bytes(), history_bytes()));
            const uint32_t rows = window.window && window.window != kFlushed ? window.pending : 0;
            out.push_back(rows);
            if (!rows) continue;
            for (uint32_t i = 0; i < 5; ++i) {
                const auto view = replay_view(i, slot);
                out.push_back(digest_of(device_, view.base, view.offset, view.range / snapshot_slots_ * rows));
            }
            const auto norms = snapshot_norm_view(slot);
            out.push_back(digest_of(device_, norms.base, norms.offset, norms.range / snapshot_slots_ * rows));
        }
        return out;
    }
    // The native verification pass (sycl/intel/native/pass/gdn_state.h) on this state's own memory. Both paths keep the same five numbers a slot, so either
    // can take the next window; restore_snapshots, settle_histories, mark_pass and return_to_mark serve both.
    struct NativeState {
        shifter_sycl::native::pass::GdnPlaces places;
        shifter_sycl::native::pass::GdnFrontier frontier;
        const float *taps{}, *control_gain{}, *gain{};
        float query_scale{}, epsilon{};
    };
    // Null: this window belongs to the present path (which also uploads the small operands with its first call). Changes nothing.
    std::optional<NativeState> native_state(uint32_t slot) const {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_ || failed_ || !repeat_ || lazy_[slot].fp16 || !snapshot_armed_ || !snapshot_norms_ || !filter_ || !control_ || !gain_ || device_.capturing() ||
            geometry_.qk_heads != shifter_sycl::native::pass::kGdnKeyHeads || geometry_.value_heads != shifter_sycl::native::pass::kGdnHeads ||
            geometry_.value_width != shifter_sycl::native::pass::kGdnHeadWidth || (positions_[slot] && !projected_[slot])) return std::nullopt;
        const auto at = [&](const Buffer& buffer, uint64_t offset) { return reinterpret_cast<float*>(buffer.handle + offset); };
        NativeState s;
        s.places.state[0] = at(*state_, slot * state_bytes());
        s.places.state[1] = at(*snapshots_, snapshot_offset(slot));
        s.places.history = at(*history_, slot * history_bytes());
        s.places.snapshots = at(*snapshots_, history_snapshot_offset(0, slot));
        for (uint32_t bank = 0; bank < 2; ++bank) s.places.records[bank] = at(*replay_inputs_, (uint64_t(slot) * 2 + bank) * replay_stride_);
        s.places.rows_max = snapshot_slots_;
        const auto& f = lazy_[slot];
        s.frontier = {f.window, f.pending, f.bank, f.half, f.tail, f.path};
        s.taps = at(*filter_, 0);
        s.control_gain = at(*control_, 0);
        s.gain = at(*gain_, 0);
        s.query_scale = geometry_.query_scale;
        s.epsilon = geometry_.epsilon;
        return s;
    }

    // Applies lazy windows now, in a submission of its own (before a recording that may be discarded).
    void settle() {
        const std::lock_guard lock(device_.execution);
        flush_lazy();
    }

    // Rolls the sequence slot back to the state after the first `n` tokens of the latest snapshotting step.
    void restore_snapshot(uint32_t n, uint32_t slot, uint64_t position, uint32_t path = 0) {
        restore_snapshots({this}, n, slot, position, path);
    }

    // The same rollback of several states (all on one device) in one region: the states are independent, so their copies and
    // replays share one barrier at each end instead of one per state.
    // `path`: the rows of the n accepted tokens, four bits each (window_tree.h), where they are not the first n of the window.
    static void restore_snapshots(const std::vector<GdnState*>& states, uint32_t n, uint32_t slot, uint64_t position, uint32_t path = 0) {
        if (states.empty()) return;
        auto& device = states.front()->device_;
        const std::lock_guard lock(device.execution);
        for (const auto* state : states) {
            if (&state->device_ != &device || !state->snapshots_ || n >= state->snapshot_places() || slot >= state->slots_)
                throw std::invalid_argument("invalid GDN snapshot");
            const auto window = state->lazy_[slot].window;
            if (window == kFlushed || (window && n > window))
                throw std::runtime_error("GDN lazy window can no longer be restored");
            if (path && (!state->repeat_ || !window || !n || n > shifter::window_tree::kRows || shifter::window_tree::path_rows(path, n) > window)) throw std::invalid_argument("invalid path of a GDN window");
        }
        device.begin();
        device.order();
        // D78: every layer's copies first, then the replays back to back. The SYCL port runs a series of consecutive copies as one
        // kernel and consecutive dispatches of one kernel as one launch per four; a copy between two replays ended both series, so each
        // of the 30 layers cost two launches (the restore took 0.49 ms of GPU time, now 0.36 ms).
        for (auto* state : states) state->record_restore_copies(path ? shifter::window_tree::on_path(path, n - 1) + 1 : n, slot);
        for (auto* state : states) state->record_restore_replay(n, slot, path);
        device.order();
        device.end_region();
        for (auto* state : states) {
            state->positions_[slot] = position;
            state->projected_[slot] = position != 0;
            state->failed_ = false;
        }
    }

private:
    friend class WeightStore;

    struct SnapshotRecurrence {
        uint32_t qk_heads, value_heads, value_width, tokens;
        float query_scale, epsilon;
        uint32_t snapshot_stride, reserved;
        uint32_t tree = 0, walk = 0, marks = 0, path = 0;            // gdn_rec_esimd.h: Geometry
    };
    struct HistorySnapshotGeometry {
        uint32_t channels, tokens, depth;
        float unused;
        uint32_t row_stride, round_input, snapshot_stride, reserved;
    };
    // The step's stored recurrence inputs: 0 queries, 1 keys, 2 values, 3 decay logs, 4 betas (rows of the step, in token order).
    uint64_t snapshot_offset(uint32_t slot) const {
        return slot * (state_bytes() + history_bytes() * snapshot_places());
    }
    uint32_t snapshot_places() const { return snapshot_slots_ + (repeat_ ? 1 : 0); }
    uint64_t history_snapshot_offset(uint32_t n, uint32_t slot) const { return snapshot_offset(slot) + state_bytes() + n * history_bytes(); }
    // The two places of the recurrent state (LazyWindow::half): 0 state_, 1 the checkpoint.
    View state_half(uint32_t slot, uint32_t half) const {
        return half ? View{snapshots_->handle, snapshot_offset(slot), state_bytes()}
                    : View{state_->handle, slot * state_bytes(), state_bytes()};
    }
    View replay_view(uint32_t index, uint32_t slot) const {
        const uint64_t offsets[5] = {0, replay_q_, 2 * replay_q_, 2 * replay_q_ + replay_v_, 2 * replay_q_ + replay_v_ + replay_c_};
        const uint64_t sizes[5] = {replay_q_, replay_q_, replay_v_, replay_c_, replay_c_};
        return {replay_inputs_->handle, replay_base(slot) + offsets[index], sizes[index]};
    }
    uint64_t replay_base(uint32_t slot) const {
        return (lazy_kernel_ ? uint64_t(slot) * 2 + lazy_[slot].bank : uint64_t(slot)) * replay_stride_;
    }

    struct ProjectedBindings {
        View qkv, a, b, z, filter, control_gain, norm_gain, output;
        View rotation_signs{};
    };

    // `bf16_interfaces` (fused path only): the qkv and z projections are bf16 [tokens][rows], the normalised output is
    // written as bf16 [tokens][4096] for the out projection's rotation.
    std::array<ScratchView, 7> record_projected(uint32_t tokens, bool sigmoid_gate, float epsilon,
                                               bool scan, const ProjectedBindings& views,
                                               const std::vector<uint32_t>* slot_list = nullptr, uint32_t slot = 0,
                                               bool bf16_interfaces = false,
                                               View* scan_output = nullptr,
                                               const std::function<void()>& before_output = {}) {
        if (failed_) throw std::runtime_error("GDN state requires reset after failure");
        // Armed snapshots mean verification windows, also when each has one row: a rejected row must be undone.
        if (snapshot_armed_ && slot_list) {
            // Verification windows of several sequences: the projections ran once for all rows, and each causal recurrence
            // runs on its own contiguous slice, with the snapshots of its physical slot.
            if (slot_list->empty() || tokens > 32 || tokens % slot_list->size() || bf16_interfaces || views.rotation_signs.base || before_output)
                throw std::invalid_argument("invalid GDN verification windows");
            const auto width = tokens / uint32_t(slot_list->size());
            if (lazy_kernel_ && snapshot_norms_ && width <= snapshot_slots_ && !device_.capturing())
                return record_windows(width, sigmoid_gate, epsilon, views, *slot_list);
            std::array<ScratchView, 7> work{};
            for (uint32_t i = 0; i < slot_list->size(); ++i) {
                auto window = views;
                const auto slice = [&](View& v, uint32_t columns) {
                    const auto bytes = uint64_t(width) * columns * sizeof(float);
                    if (bytes * (i + 1) > v.range) throw std::invalid_argument("short GDN projection");
                    v.offset += i * bytes;
                    v.range = bytes;
                };
                slice(window.qkv, channels_);
                slice(window.a, geometry_.value_heads);
                slice(window.b, geometry_.value_heads);
                slice(window.z, rows_);
                slice(window.output, rows_);
                work = record_projected(width, sigmoid_gate, epsilon, false, window, nullptr, slot_list->at(i));
                // the next window may take the same scratch
                device_.order();
            }
            return work;
        }
        if (slot_list) {
            if (slot_list->size() != tokens || tokens > 16 || !dispatch_->probe)
                throw std::invalid_argument("invalid GDN slot batch");
            for (const auto id : *slot_list)
                if (id >= slots_) throw std::invalid_argument("GDN slot outside the arena");
        } else if (slot >= slots_) {
            throw std::invalid_argument("GDN slot outside the arena");
        }
        if (!slot_list && positions_[slot] && !projected_[slot])
            throw std::runtime_error("reset GDN state before advancing with projected inputs");
        // hc-gdn lazy windows: a verification window writes no state; every other use first applies what the last one kept
        const bool lazy = lazy_kernel_ && snapshot_armed_ && !slot_list && tokens <= snapshot_slots_ && tokens < 128 &&
                          !device_.capturing();
        const uint32_t tree = snapshot_armed_ && !slot_list ? device_.window_tree : 0u;       // gdn_rec_esimd.h: Geometry
        shifter::window_tree::Walk walk;
        if (tree && !shifter::window_tree::walk(tree, tokens, walk)) throw std::invalid_argument("not a draft tree of this width");
        if (tree && !(lazy && repeat_ && !in_place_ && snapshot_norms_)) throw std::logic_error("a draft tree needs the recurrence that leaves its state alone");
        uint32_t lazy_pending = 0, lazy_path = 0;
        int32_t lazy_back = 0;               // floats from this window's stored inputs to the previous window's
        if (lazy) {
            auto& window = lazy_[slot];
            lazy_pending = window.window && window.window != kFlushed ? window.pending : 0;
            lazy_path = lazy_pending ? window.path : 0;
            lazy_back = int32_t(replay_stride_ / sizeof(float)) * (window.bank ? 1 : -1);
            window.bank ^= 1;
            record_settle(slot);
        } else if (slot_list) {
            for (const auto id : *slot_list) record_flush(id);
        } else {
            record_flush(slot);
        }
        // Preserve the portable recurrence for the final incomplete tile. Padding
        // it changes rounding at the last scored position of long prompts.
        if (bf16_interfaces) throw std::logic_error("GDN bf16 interfaces need the fused prefill path");
        auto shape = geometry_;
        shape.tokens = tokens;
        const auto heads = shape.value_heads;
        const GdnNormGeometry norm_shape{heads, shape.value_width, tokens, uint32_t(sigmoid_gate), epsilon};
        const uint64_t qk_bytes = uint64_t(tokens) * shape.qk_heads * 128 * sizeof(float);
        const uint64_t value_bytes = uint64_t(tokens) * rows_ * sizeof(float);
        const uint64_t control_bytes = uint64_t(tokens) * heads * sizeof(float);
        std::array<ScratchView, 7> work{scratch_view(device_, qk_bytes), scratch_view(device_, qk_bytes),
                                      scratch_view(device_, value_bytes), scratch_view(device_, control_bytes),
                                      scratch_view(device_, control_bytes), scratch_view(device_, value_bytes), {}};
        const bool snapshot = snapshot_armed_ && !slot_list;
        if (snapshot && (tokens > snapshot_slots_ || tokens >= 128))
            throw std::invalid_argument("too many tokens for the GDN state snapshots");
        // a snapshotting step keeps the recurrence inputs until its rollback (the first `tokens` rows of the stored views)
        const auto stored = [&](uint32_t index, const ScratchView& fresh, uint64_t bytes) {
            if (!snapshot) return fresh.view;
            auto view = replay_view(index, slot);
            view.range = bytes;
            return view;
        };
        const auto q = stored(0, work[0], qk_bytes), k = stored(1, work[1], qk_bytes), v = stored(2, work[2], value_bytes);
        const auto decay = stored(3, work[3], control_bytes), beta = stored(4, work[4], control_bytes), y = work[5].view;
        const View history_view = slot_list
            ? View{history_->handle, 0, history_bytes() * slots_}
            : View{history_->handle, slot * history_bytes(), history_bytes()};
        const View state_view = slot_list
            ? View{state_->handle, 0, state_bytes() * slots_}
            : state_half(slot, lazy_[slot].half);     // half 0 unless this is a lazy window
        // a snapshotting step: gdn_ingress_snap also writes the convolution history after every prefix (binding 7)
        const View history_snapshots = snapshot
            ? View{snapshots_->handle, snapshot_offset(slot) + state_bytes(), history_bytes() * snapshot_slots_} : decay;
        const bool repeat = lazy && repeat_ && !in_place_;             // the window leaves state and history as they are (allow_repeat)
        const View history_after = repeat
            ? View{snapshots_->handle, history_snapshot_offset(tokens, slot), history_bytes()} : views.control_gain;
        ingress_->bind({views.qkv, views.filter, history_view,
                        q, k, v, history_after, history_snapshots,
                        snapshot && snapshot_norms_ ? snapshot_norm_view(slot) : beta}, 0);
        ingress_->bind({views.a, views.b, views.a, q, k, v, views.control_gain, decay, beta}, 1);
        const auto out = views.output;
        const bool rotate = views.rotation_signs.base != nullptr;
        norm_->bind({y, views.z, views.norm_gain, out, rotate ? views.rotation_signs : out, out, out, out, out});
        const auto channel_groups = (channels_ + 127) / 128;
        SlotGeometry slot_shape{};
        const bool inline_controls = slot_list && tokens == 1 && slot_ingress_;
        if (slot_list) {
            std::copy(slot_list->begin(), slot_list->end(), slot_shape.slots);
            slot_shape.qk_heads = shape.qk_heads;
            slot_shape.value_heads = shape.value_heads;
            slot_shape.value_width = shape.value_width;
            slot_shape.tokens = tokens;
            slot_shape.query_scale = shape.query_scale;
            slot_shape.epsilon = shape.epsilon;
            slot_shape.history_stride = uint32_t(history_bytes() / sizeof(float));
            slot_shape.state_stride = uint32_t(state_bytes() / sizeof(float));
            if (inline_controls) {
                slot_ingress_->bind12({views.qkv, views.filter, history_view, q, k, v, views.control_gain,
                                       decay, beta, views.a, views.b});
                slot_ingress_->record(device_.commands, 0, slot_ingress_->project, slot_shape, channel_groups + 1, 1);
            } else {
                ingress_->record(device_.commands, 0, ingress_->swiglu, slot_shape, channel_groups, 1);
            }
        } else if (tokens >= 128) {
            const auto roll = ingress_->find("gdn_ingress_roll");
            ingress_->record(device_.commands, 0, roll ? roll : ingress_->select, shape, channel_groups,
                             roll ? (tokens + 7) / 8 : tokens);
            device_.order();
            ingress_->record(device_.commands, 0, ingress_->narrow, shape, channel_groups, 1);
        } else {
            IngressTreeGeometry ingress_shape{shape};
            ingress_shape.tree = tree;                        // gdn_ingress.cpp: ingress_snap_item
            ingress_->record(device_.commands, 0, snapshot ? ingress_->probe : ingress_->project, ingress_shape, channel_groups, 1);
        }
        if (!inline_controls)
            ingress_->record(device_.commands, 1, ingress_->prepare, shape, (tokens * heads + 127) / 128, 1);
        compute_visibility();
        std::array<View, 9> operands{q, k, v, decay, beta, state_view, y, y, y};
        if (slot_list) {
            dispatch_->bind(operands);
            // value rows per wave of gdn_recurrent_slots_wave32; the kernel is built with the same ROWS (CMakeLists.txt)
            static const uint32_t gdn_rows = 4u;
            dispatch_->record(device_.commands, 0, dispatch_->probe, slot_shape, rows_ / gdn_rows, 1);
            compute_visibility();
            norm_->record(device_.commands, 0, rotate ? norm_->find("gdn_output_rotate") : norm_->project,
                          norm_shape, rotate ? heads / 4 : heads, tokens);
            return work;
        }
        const auto delta = scan && !snapshot && tokens >= 128 &&
                           tokens <= 8192 && dispatch_->find("walkDelta32") &&
                           uint64_t(tokens & ~31u) * 7232 * sizeof(uint32_t) <= max_operand;
        if (const auto prefix = delta ? tokens & ~31u : 0u) {
            // 32 heads per 32-token chunk, 7232 words per head.
            work[6] = scratch_view(device_, uint64_t(prefix) * 7232 * sizeof(uint32_t));
            operands[7] = work[6].view;
            dispatch_->bind(operands);
            auto chunk = shape;
            chunk.tokens = prefix;
            dispatch_->record(device_.commands, 0, dispatch_->find("prepareDelta32"), chunk, prefix / 32, 32);
            compute_visibility();
            dispatch_->record(device_.commands, 0, dispatch_->find("walkDelta32"), chunk, 8, 32);
            operands[7] = y;
            compute_visibility();
            const auto shift = [](View& view, uint64_t amount) {
                view.offset += amount;
                view.range -= amount;
            };
            if (prefix != tokens) {
                const auto qk_shift = uint64_t(prefix) * shape.qk_heads * 128 * sizeof(float);
                const auto value_shift = uint64_t(prefix) * rows_ * sizeof(float);
                const auto control_shift = uint64_t(prefix) * heads * sizeof(float);
                shift(operands[0], qk_shift);
                shift(operands[1], qk_shift);
                shift(operands[2], value_shift);
                shift(operands[3], control_shift);
                shift(operands[4], control_shift);
                shift(operands[6], value_shift);
            }
            shape.tokens -= prefix;
        }
        if (shape.tokens) {
            if (snapshot) {
                // the checkpoint; of a lazy window, where the state with the pending rows goes
                auto& window = lazy_[slot];
                operands[7] = !lazy ? state_half(slot, 1) : repeat ? state_half(slot, window.half ^ 1) : state_view;
                if (snapshot_norms_) operands[8] = snapshot_norm_view(slot);
                snapshot_dispatch_->bind(operands);
                const bool store_half = lazy && (repeat ? state_fp16_ && snapshot_norms_ : window.fp16);      // in place the form stays
                const uint32_t state_form = lazy ? (window.fp16 ? kLoadHalf : 0u) | (store_half ? kStoreHalf : 0u) : 0u;
                const SnapshotRecurrence push{shape.qk_heads, shape.value_heads, shape.value_width, shape.tokens,
                                              shape.query_scale, shape.epsilon, lazy_pending | state_form, uint32_t(lazy_back), tree, walk.order, walk.save | walk.restore << 8, lazy_path};
                snapshot_dispatch_->record(device_.commands, 0, lazy ? lazy_kernel_ : snapshot_dispatch_->project, push,
                                           rows_ / snapshot_rows_, 1);
                window.window = window.pending = lazy ? shape.tokens : 0;
                window.path = 0;
                if (repeat) {
                    if (lazy_pending) window.half ^= 1, window.fp16 = store_half;
                    window.tail = shape.tokens;
                }
            } else {
                dispatch_->bind(operands);
                record_recurrence(shape);
            }
        }
        // The compact prefill epilogue normalizes the tail together with the scan.
        if (before_output) before_output();
        compute_visibility();
        norm_->record(device_.commands, 0, rotate ? norm_->find("gdn_output_rotate") : norm_->project, norm_shape,
                      rotate ? heads / 4 : heads, tokens);
        return work;
    }

    // Lazy verification windows of several sequences, stage by stage: the windows do not depend on each other, so each stage records all of
    // them without a barrier between, and the port runs up to four of a stage as one launch (kernel.h: SHIFTER_SYCL_MULTI). What a window
    // reads and leaves is what the lazy branch of record_projected reads and leaves.
    std::array<ScratchView, 7> record_windows(uint32_t width, bool sigmoid_gate, float epsilon, const ProjectedBindings& views, const std::vector<uint32_t>& slot_list) {
        const auto count = uint32_t(slot_list.size());
        for (uint32_t i = 0; i < count; ++i) {
            const auto slot = slot_list[i];
            if (slot >= slots_ || std::find(slot_list.begin(), slot_list.begin() + i, slot) != slot_list.begin() + i)
                throw std::invalid_argument("invalid GDN verification windows");
            if (positions_[slot] && !projected_[slot]) throw std::runtime_error("reset GDN state before advancing with projected inputs");
        }
        auto shape = geometry_;
        shape.tokens = width;
        const auto heads = shape.value_heads;
        const auto slice = [&](View v, uint32_t columns, uint32_t i) {
            const auto bytes = uint64_t(width) * columns * sizeof(float);
            if (bytes * (i + 1) > v.range) throw std::invalid_argument("short GDN projection");
            v.offset += i * bytes;
            v.range = bytes;
            return v;
        };
        struct Window { uint32_t pending, path, tree; int32_t back; shifter::window_tree::Walk walk; std::array<View, 5> stored; View history, state, norms; };
        std::vector<Window> windows(count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto tree = windows[i].tree = device_.group_tree(i);
            if (tree && !shifter::window_tree::walk(tree, width, windows[i].walk)) throw std::invalid_argument("not a draft tree of this width");
            if (tree && !(repeat_ && !in_place_)) throw std::logic_error("a draft tree needs the recurrence that leaves its state alone");
        }
        bool settled = false;
        for (uint32_t i = 0; i < count; ++i) {
            auto& window = lazy_[slot_list[i]];
            windows[i].pending = window.window && window.window != kFlushed ? window.pending : 0;
            windows[i].path = windows[i].pending ? window.path : 0;
            windows[i].back = int32_t(replay_stride_ / sizeof(float)) * (window.bank ? 1 : -1);
            window.bank ^= 1;
            settled |= window.tail != 0;
            record_settle(slot_list[i]);
        }
        if (settled)
            device_.order();
        const bool repeat = repeat_ && !in_place_;
        std::array<ScratchView, 7> work{};
        work[5] = scratch_view(device_, uint64_t(width) * count * rows_ * sizeof(float));
        const uint64_t sizes[5] = {uint64_t(width) * shape.qk_heads * 128 * sizeof(float), uint64_t(width) * shape.qk_heads * 128 * sizeof(float),
                                       uint64_t(width) * rows_ * sizeof(float), uint64_t(width) * heads * sizeof(float), uint64_t(width) * heads * sizeof(float)};
        const auto channel_groups = (channels_ + 127) / 128;
        for (uint32_t i = 0; i < count; ++i) {
            const auto slot = slot_list[i];
            auto& w = windows[i];
            for (uint32_t k = 0; k < 5; ++k) { w.stored[k] = replay_view(k, slot); w.stored[k].range = sizes[k]; }
            w.history = {history_->handle, slot * history_bytes(), history_bytes()};
            w.state = state_half(slot, lazy_[slot].half);
            w.norms = snapshot_norm_view(slot);
            const View snapshots{snapshots_->handle, snapshot_offset(slot) + state_bytes(), history_bytes() * snapshot_slots_};
            const View after = repeat ? View{snapshots_->handle, history_snapshot_offset(width, slot), history_bytes()} : views.control_gain;
            ingress_->bind({slice(views.qkv, channels_, i), views.filter, w.history, w.stored[0], w.stored[1], w.stored[2], after, snapshots, w.norms}, 0);
            IngressTreeGeometry ingress_shape{shape};
            ingress_shape.tree = w.tree;
            ingress_->record(device_.commands, 0, ingress_->probe, ingress_shape, channel_groups, 1);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto& s = windows[i].stored;
            const auto a = slice(views.a, heads, i);
            ingress_->bind({a, slice(views.b, heads, i), a, s[0], s[1], s[2], views.control_gain, s[3], s[4]}, 1);
            ingress_->record(device_.commands, 1, ingress_->prepare, shape, (width * heads + 127) / 128, 1);
        }
        compute_visibility();
        for (uint32_t i = 0; i < count; ++i) {
            const auto slot = slot_list[i];
            const auto& w = windows[i];
            auto& window = lazy_[slot];
            const bool store_half = repeat ? state_fp16_ && snapshot_norms_ : window.fp16;
            const uint32_t form = (window.fp16 ? kLoadHalf : 0u) | (store_half ? kStoreHalf : 0u);
            snapshot_dispatch_->bind({w.stored[0], w.stored[1], w.stored[2], w.stored[3], w.stored[4], w.state, slice(work[5].view, rows_, i),
                                      repeat ? state_half(slot, window.half ^ 1) : w.state, w.norms});
            const SnapshotRecurrence push{shape.qk_heads, heads, shape.value_width, width, shape.query_scale, shape.epsilon, w.pending | form, uint32_t(w.back),
                                          w.tree, w.walk.order, w.walk.save | w.walk.restore << 8, w.path};
            snapshot_dispatch_->record(device_.commands, 0, lazy_kernel_, push, rows_ / snapshot_rows_, 1);
            window.window = window.pending = width;
            window.path = 0;
            if (repeat) {
                if (w.pending) window.half ^= 1, window.fp16 = store_half;
                window.tail = width;
            }
        }
        compute_visibility();
        // the norm works row by row: one launch over all windows
        const GdnNormGeometry norm_shape{heads, shape.value_width, width * count, uint32_t(sigmoid_gate), epsilon};
        const auto out = views.output;
        norm_->bind({work[5].view, views.z, views.norm_gain, out, out, out, out, out, out});
        norm_->record(device_.commands, 0, norm_->project, norm_shape, heads, width * count);
        return work;
    }

    void compute_visibility() {
        device_.order();
    }

    uint64_t state_bytes() const { return uint64_t(rows_) * 128 * sizeof(float); }
    uint64_t history_bytes() const { return uint64_t(channels_) * 3 * sizeof(float); }
    View snapshot_norm_view(uint32_t slot) const {
        return {replay_inputs_->handle, replay_base(slot) + 2 * replay_q_ + replay_v_ + 2 * replay_c_,
                uint64_t(snapshot_slots_) * 2 * geometry_.qk_heads * sizeof(float)};
    }

    // Records the restore of `restore_snapshots` (no barriers) in two parts, so that a caller can record the copies of every layer
    // before the replays of every layer: the convolution history after n tokens is copied back (record_restore_copies), the
    // recurrent state is the checkpoint (n = 0, also a copy) or the recurrence over the step's first n tokens from the checkpoint
    // (record_restore_replay).
    void record_restore_copies(uint32_t n, uint32_t slot) {
        const uint32_t window = lazy_[slot].window;       // lazy: no history snapshot of the whole window (unless repeatable), and no checkpoint
        if (!window || n < window || lazy_[slot].tail) {
            const Region history{history_snapshot_offset(n, slot), slot * history_bytes(), history_bytes()};
            device_.commands->copy(history_->handle, snapshots_->handle, &history, 1);
        }
        lazy_[slot].tail = 0;
        if (!window && n == 0) {
            const Region matrix{snapshot_offset(slot), slot * state_bytes(), state_bytes()};
            device_.commands->copy(state_->handle, snapshots_->handle, &matrix, 1);
        }
    }
    void record_restore_replay(uint32_t n, uint32_t slot, uint32_t path = 0) {
        if (lazy_[slot].window) {                        // nothing was written: the next window applies the first n tokens
            lazy_[slot].pending = n;
            lazy_[slot].path = path;
            return;
        }
        if (n != 0) record_replay(n, slot, false);
    }
    // The recurrence over the first n stored inputs of the slot, from the checkpoint or (a lazy window) from the state itself.
    void record_replay(uint32_t n, uint32_t slot, bool in_place) {
        const View state_view{state_->handle, slot * state_bytes(), state_bytes()};
        const View checkpoint = in_place ? state_view
            : View{snapshots_->handle, snapshot_offset(slot), state_bytes()};
        replay_dispatch_->bind({replay_view(0, slot), replay_view(1, slot), replay_view(2, slot), replay_view(3, slot), replay_view(4, slot),
                                state_view, state_view, checkpoint, snapshot_norms_ ? snapshot_norm_view(slot) : state_view});
        const SnapshotRecurrence push{geometry_.qk_heads, geometry_.value_heads, geometry_.value_width, n,
                                      geometry_.query_scale, geometry_.epsilon, 0, 0};
        replay_dispatch_->record(device_.commands, 0, replay_dispatch_->project, push, rows_ / snapshot_rows_, 1);
    }
    // hc-gdn: apply what a lazy window kept, before anything else reads or writes the slot's state.
    void record_flush(uint32_t slot) {
        auto& window = lazy_[slot];
        if (!window.window) return;
        record_settle(slot);
        const bool pending = window.window != kFlushed && window.pending;
        if ((pending || window.half || window.fp16) && device_.capturing()) throw std::logic_error("GDN lazy window inside a graph capture");
        if (window.fp16 || (pending && window.path)) {               // a window of no tokens: the pending ones applied, the state into the other half in FP32
            const uint32_t to = window.half ^ 1;
            const auto from = state_half(slot, window.half);
            snapshot_dispatch_->bind({replay_view(0, slot), replay_view(1, slot), replay_view(2, slot), replay_view(3, slot), replay_view(4, slot),
                                      from, from, state_half(slot, to), snapshot_norm_view(slot)});
            const SnapshotRecurrence push{geometry_.qk_heads, geometry_.value_heads, geometry_.value_width, 0, geometry_.query_scale, geometry_.epsilon,
                                          (pending ? window.pending : 0) | (window.fp16 ? kLoadHalf : 0u) | kStoreState, 0, 0, 0, 0, pending ? window.path : 0u};
            compute_visibility();
            snapshot_dispatch_->record(device_.commands, 0, lazy_kernel_, push, rows_ / snapshot_rows_, 1);
            compute_visibility();
            if (to) record_history_copy(device_, snapshots_->handle, snapshot_offset(slot), state_->handle, slot * state_bytes(), state_bytes());
            window.fp16 = false;
        } else if (pending) {
            compute_visibility();
            record_replay(window.pending, slot, !window.half);       // from the current half into state_
            compute_visibility();
        } else if (window.half) {
            record_history_copy(device_, snapshots_->handle, snapshot_offset(slot), state_->handle, slot * state_bytes(), state_bytes());
        }
        window.window = kFlushed;
        window.pending = window.half = window.path = 0;
    }
    void record_settle(uint32_t slot) {
        auto& window = lazy_[slot];
        if (!window.tail) return;
        if (device_.capturing()) throw std::logic_error("GDN lazy window inside a graph capture");
        record_history_copy(device_, snapshots_->handle, history_snapshot_offset(window.tail, slot), history_->handle, slot * history_bytes(), history_bytes());
        window.tail = 0;
    }
    // The same for every slot, or for one, in a submission of its own.
    void flush_lazy(uint32_t only = UINT32_MAX) {
        const uint32_t first = only == UINT32_MAX ? 0 : only, last = only == UINT32_MAX ? slots_ : only + 1;
        bool pending = false;
        for (uint32_t slot = first; slot < last; ++slot) {
            const auto& window = lazy_[slot];
            pending |= (window.window && window.window != kFlushed && window.pending) || window.half || window.tail || window.fp16;
        }
        if (!pending) return;
        device_.begin();
        for (uint32_t slot = first; slot < last; ++slot) record_flush(slot);
        device_.submit();
    }

    void record_recurrence(const RecurrenceGeometry& shape) {
        const auto four_rows = shape.tokens >= 128 ? dispatch_->find("gdn_recurrent_four_rows") : KernelRef{};
        dispatch_->record(device_.commands, 0, four_rows ? four_rows : dispatch_->project, shape, four_rows ? rows_ / 4 : rows_, 1);
    }

    void finish(uint32_t tokens, bool defer = false, const std::vector<uint32_t>* slot_list = nullptr,
                uint32_t slot = 0) {
        device_.order();
        failed_ = true;
        if (defer) device_.end_region();
        else device_.submit();
        if (slot_list) {
            for (const auto id : *slot_list) {
                positions_[id] += tokens / slot_list->size();
                projected_[id] = true;
            }
        } else {
            positions_[slot] += tokens;
        }
        failed_ = false;
    }

    std::unique_ptr<Buffer> scratch(uint64_t bytes) const {
        if (bytes > max_operand)
            throw std::invalid_argument("GDN operand exceeds the storage-buffer limit");
        const shifter_native::RegionScope region(device_.regions.state.id());
        return storage_buffer(device_, bytes, false);
    }

    Device owned_device_;
    Device& device_;
    RecurrenceGeometry geometry_;
    uint32_t rows_{}, channels_{};
    std::unique_ptr<Buffer> state_;
    std::unique_ptr<Buffer> history_;
    std::unique_ptr<Buffer> filter_, control_, gain_;
    std::array<std::unique_ptr<Buffer>, 5> maps_;
    std::array<uint32_t, 5> map_rows_{};
    std::array<uint64_t, 5> map_bytes_{};
    std::unique_ptr<KernelSet> dispatch_, ingress_, slot_ingress_, norm_;
    std::unique_ptr<KernelSet> snapshot_dispatch_, history_snapshot_, replay_dispatch_;
    std::unique_ptr<Buffer> snapshots_, replay_inputs_;
    uint64_t replay_q_{}, replay_v_{}, replay_c_{}, replay_stride_{};
    uint32_t snapshot_slots_{};
    uint32_t snapshot_rows_{1};
    bool snapshot_norms_{};
    bool snapshot_armed_{};
    // hc-gdn (SYCL engine, off with SHIFTER_GDN_LAZY=0): a verification window leaves the recurrent state as it found it. `window` is the
    // number of tokens of the last such window (0: none, the checkpoint holds the state before the last window), `pending` how
    // many of them the host keeps (all, until a restore says fewer). The next window's kernel applies those, or record_flush
    // does before anything else uses the state. The stored inputs of the last two windows are in two banks.
    // Repeatable passes (allow_repeat): `half` is where the state is (0 state_, 1 the checkpoint), `tail` the snapshot that holds the
    // history after the window until it is copied to history_ (0: history_ is current).
    // fp16: the state in `half` lies in FP16. Only repeatable windows write it so (gdn_rec_esimd.h); record_flush brings it back to FP32 before
    // anything else reads the state.
    struct LazyWindow { uint32_t window{}, pending{}, bank{}, half{}, tail{}; bool fp16{}; uint32_t path{}; };    // path: the pending rows' places in the window (window_tree.h)
    static constexpr uint32_t kLoadHalf = 1u << 16, kStoreHalf = 1u << 17, kStoreState = 1u << 18;      // beside the pending tokens, as in gdn_rec_esimd.h
    bool state_fp16_ = [] {                                         // the SYCL engine's ESIMD recurrence knows the FP16 form, no other does
        const char *fp16 = sycl_options.sycl_gdn_state_fp16.get(), *esimd = nullptr;
        return fp16 && std::atoi(fp16) != 0 && (!esimd || std::atoi(esimd) != 0);
    }();
    static constexpr uint32_t kFlushed = UINT32_MAX;     // applied to the state: nothing is left to restore from
    KernelRef lazy_kernel_{};
    std::vector<LazyWindow> lazy_;
    bool allow_repeat_ = verify_repeat_default(), repeat_{}, in_place_{};
    struct { std::vector<uint64_t> positions; std::vector<bool> projected; std::vector<LazyWindow> lazy; } marked_;

    uint32_t slots_{1};
    std::vector<uint64_t> positions_;
    std::vector<bool> projected_;
    bool failed_{};
};

}  // namespace shifter_sycl::engine
