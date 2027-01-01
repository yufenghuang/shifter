#pragma once
// The Engram update: its rows on the card, the convolution history and the gate of every sequence.
#include "operands.h"
#include "shifter/recipes/types/sycl/intel/native/pass/collect.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace shifter_sycl::engine {

struct DeviceRows {
    Device* owner;
    std::unique_ptr<Buffer> buffer;
    bool bf16{};   // a HyperConnection residual stored as bf16 bit patterns (prefill chunks)
    // Pending-update rows of a block: producers may store the update as bf16 ([tokens][width] uint16 in the first half of the
    // buffer) when the HyperConnection chain reads it; `update_bf16` says which format the last producer wrote.
    bool update_bf16_ok{};
    bool update_bf16{};
};

class PleState {
    friend class WeightStore;
public:
    PleState(const std::string& uuid, uint32_t width, uint32_t streams,
             uint32_t taps, uint32_t dilation, float epsilon, std::span<const float> filter,
             const std::array<std::vector<float>, 3>& gains)
        : PleState(uuid, width, streams, taps, dilation, epsilon, filter, gains, nullptr, 1) {}

    // `slots` independent convolution histories share one set of weights: the history of slot s lives at
    // s * history_bytes_ of one arena.
    PleState(const std::string& uuid, uint32_t width, uint32_t streams,
             uint32_t taps, uint32_t dilation, float epsilon, std::span<const float> filter,
             const std::array<std::vector<float>, 3>& gains, Device* device, uint32_t slots)
        : device_(device ? *device : owned_device_),
          shape_{width, streams, 0, taps, dilation, epsilon}, slots_(slots) {
        if (!width || width > 32768 || !streams || streams > 16 || taps < 2 || taps > 32 ||
            !dilation || dilation > 32 || !(epsilon > 0) || !std::isfinite(epsilon) || !slots || slots > 256)
            throw std::invalid_argument("invalid Engram geometry");
        channels_ = width * streams;
        if (filter.size() != size_t(channels_) * taps ||
            std::any_of(gains.begin(), gains.end(), [&](const auto& gain) { return gain.size() != channels_; }))
            throw std::invalid_argument("Engram weights do not match the geometry");
        if (!device) device_.open(uuid);
        taps_ = upload(filter);
        for (size_t i = 0; i < gains.size(); ++i) gains_[i] = upload(gains[i]);
        history_bytes_ = uint64_t(channels_) * (taps - 1) * dilation * sizeof(float);
        const shifter_native::RegionScope region(device_.regions.state.id());
        history_ = storage_buffer(device_, history_bytes_ * slots_, false);
        positions_.assign(slots_, 0);
        tail_.assign(slots_, 0);
        dispatch_ = std::make_unique<KernelSet>(device_);
        dispatch_->operand_slots(2);
        dispatch_->prepare = dispatch_->build("ple_prepare", "ple_prepare");
        dispatch_->project = dispatch_->build("ple_convolve", "ple_convolve");
        dispatch_->build_extra("ple_convolve_tiled", "ple_convolve_tiled");
        dispatch_->build_extra("ple_history", "ple_history");
        // One dispatch per kernel for every slot of a decode step (wave32, width 2048, 4 taps, dilation 3).
        if (width == 2048 && taps == 4 && dilation == 3) {
            // ple_prepare_fast reduces with 32-lane butterflies: where the driver may pick another subgroup size (Xe2 compiles a
            // 128-thread group as SIMD16) the kernel must require 32, or the normalizations of every decode step are wrong.
            dispatch_->build_extra("ple_prepare_fast", "ple_prepare_fast");
            slots_dispatch_ = std::make_unique<KernelSet>(device_);
            slots_dispatch_->operand_slots(1);
            slots_dispatch_->project = slots_dispatch_->build("ple_convolve_slots", "ple_convolve_slots");
        }
        reset();
    }

    FloatOutput advance(std::span<const float> residual, std::span<const float> key,
                               std::span<const float> value) {
        const std::lock_guard lock(device_.execution);
        if (failed_) throw std::runtime_error("Engram state requires reset after failure");
        const auto tokens = residual.size() / channels_;
        if (!tokens || tokens > max_groups ||
            residual.size() % channels_ || key.size() != residual.size() || value.size() != tokens * shape_.width)
            throw std::invalid_argument("invalid Engram chunk operands");
        auto shape = shape_;
        shape.tokens = static_cast<uint32_t>(tokens);
        const auto hidden_bytes = uint64_t(residual.size()) * sizeof(float);
        const auto gain_bytes = uint64_t(channels_) * sizeof(float);
        const auto input = [&](std::span<const float> data) {
            const auto bytes = uint64_t(data.size()) * sizeof(float);
            auto result = scratch_buffer(device_, bytes, true);
            std::memcpy(result->mapped, data.data(), bytes);
            return result;
        };
        const auto a = input(residual), k = input(key), v = input(value);
        const auto gated = scratch_buffer(device_, hidden_bytes);
        const auto normalized = scratch_buffer(device_, hidden_bytes);
        std::array<View, 9> views{View{a->handle, 0, hidden_bytes},
            {k->handle, 0, hidden_bytes}, {v->handle, 0, value.size() * sizeof(float)},
            {gains_[0]->handle, 0, gain_bytes}, {gains_[1]->handle, 0, gain_bytes}, {gains_[2]->handle, 0, gain_bytes},
            {gated->handle, 0, hidden_bytes}, {normalized->handle, 0, hidden_bytes}, {history_->handle, 0, history_bytes_}};
        dispatch_->bind(views, 0);
        views[1] = {taps_->handle, 0, gain_bytes * shape.taps};
        dispatch_->bind(views, 1);
        device_.begin();
        record_settle(0);
        dispatch_->record(device_.commands, 0, dispatch_->prepare, shape, shape.streams, shape.tokens);
        device_.order();
        dispatch_->record(device_.commands, 1, dispatch_->project, shape, (channels_ + 127) / 128, 1);
        device_.order();
        failed_ = true;
        device_.submit();
        positions_[0] += tokens;
        failed_ = false;
        const auto* output = static_cast<const float*>(a->mapped);
        return {output, output + residual.size()};
    }

    // Same step on device-resident rows: the residual is updated in place, key and value are
    // the projected Engram rows. Nothing is read back; the region joins the open batch.
    void advance_resident(DeviceRows& residual, const DeviceRows& key, const DeviceRows& value, uint32_t tokens,
                          uint32_t first_row = 0, uint32_t slot = 0) {
        const std::lock_guard lock(device_.execution);
        if (failed_) throw std::runtime_error("Engram state requires reset after failure");
        const auto hidden_bytes = uint64_t(tokens) * channels_ * sizeof(float);
        const auto value_bytes = uint64_t(tokens) * shape_.width * sizeof(float);
        const auto hidden_offset = uint64_t(first_row) * channels_ * sizeof(float);
        const auto value_offset = uint64_t(first_row) * shape_.width * sizeof(float);
        if (!tokens || tokens > max_groups || slot >= slots_ ||
            residual.owner != &device_ || key.owner != &device_ || value.owner != &device_ ||
            residual.buffer->capacity < hidden_offset + hidden_bytes || key.buffer->capacity < hidden_offset + hidden_bytes ||
            value.buffer->capacity < value_offset + value_bytes)
            throw std::invalid_argument("invalid Engram resident operands");
        auto shape = shape_;
        shape.tokens = tokens;
        if (device_.native_engram) device_.native_engram(*this, residual, tokens, first_row, slot);
        const auto gain_bytes = uint64_t(channels_) * sizeof(float);
        const auto gated = scratch_buffer(device_, hidden_bytes);
        const auto normalized = scratch_buffer(device_, hidden_bytes);
        const View history{history_->handle, slot * history_bytes_, history_bytes_};
        std::array<View, 9> views{View{residual.buffer->handle, hidden_offset, hidden_bytes},
            {key.buffer->handle, hidden_offset, hidden_bytes}, {value.buffer->handle, value_offset, value_bytes},
            {gains_[0]->handle, 0, gain_bytes}, {gains_[1]->handle, 0, gain_bytes}, {gains_[2]->handle, 0, gain_bytes},
            {gated->handle, 0, hidden_bytes}, {normalized->handle, 0, hidden_bytes}, history};
        dispatch_->bind(views, 0);
        views[1] = {taps_->handle, 0, gain_bytes * shape.taps};
        // A verification pass that can be repeated leaves the history as it is: the new one becomes snapshot `tokens`.
        const bool repeat = repeat_ && !in_place_ && snapshot_armed_ && !device_.capturing();
        if (repeat && tokens <= snapshot_slots_) views[3] = {snapshots_->handle, snapshot_offset(tokens, slot), history_bytes_};
        dispatch_->bind(views, 1);
        device_.begin();
        record_settle(slot);
        device_.order();
        dispatch_->record(device_.commands, 0, dispatch_->prepare, shape, shape.streams, shape.tokens);
        device_.order();
        const uint32_t depth = (shape.taps - 1) * shape.dilation;
        const uint32_t tree = snapshot_armed_ ? device_.window_tree : 0u;       // dflash_mtp.cpp: mtp_history_snapshots; hcdense_ple.cpp
        if (tree && !repeat) throw std::logic_error("a draft tree needs an Engram history that it leaves alone");
        if (snapshot_armed_) {
            if (tokens > snapshot_slots_) throw std::invalid_argument("too many tokens for the Engram history snapshots");
            const View present{normalized->handle, 0, hidden_bytes};
            const View past{snapshots_->handle, snapshot_offset(0, slot), history_bytes_ * snapshot_slots_};
            history_snapshot_->bind({history, present, past, present, present, present, present, present, present});
            const HistorySnapshotGeometry push{channels_, tokens, depth, 0.0f, 0, 0, uint32_t(history_bytes_ / sizeof(float)), tree};
            history_snapshot_->record(device_.commands, 0, history_snapshot_->project, push, (channels_ + 127) / 128, 1);
            device_.order();
        }
        const auto tiled = dispatch_->find("ple_convolve_tiled"), history_update = dispatch_->find("ple_history");
        if (tiled && history_update && tokens >= 256 && tokens >= depth) {
            constexpr uint32_t tile = 32;
            dispatch_->record(device_.commands, 1, tiled, shape, (channels_ + 127) / 128, (tokens + tile - 1) / tile);
            device_.order();
            dispatch_->record(device_.commands, 1, history_update, shape, (channels_ + 127) / 128, depth);
        } else {
            shape.tree = tree;
            dispatch_->record(device_.commands, 1, dispatch_->project, shape, (channels_ + 127) / 128, 1);
        }
        device_.end_region();
        if (repeat) tail_[slot] = tokens;
        positions_[slot] += tokens;
    }

    // Verification windows of several sequences: rows [i * window, (i + 1) * window) belong to slot ids[i]. The steps of advance_resident, each
    // recorded for all windows before the next barrier.
    void advance_resident_windows(DeviceRows& residual, const DeviceRows& key, const DeviceRows& value, uint32_t window, const std::vector<uint32_t>& ids) {
        const auto count = uint32_t(ids.size()), tokens = window * count;
        std::unique_lock lock(device_.execution);
        if (count < 2 || !snapshot_armed_ || device_.capturing() || device_.native_engram) {
            lock.unlock();
            for (uint32_t i = 0; i < count; ++i) advance_resident(residual, key, value, window, i * window, ids[i]);
            return;
        }
        if (failed_) throw std::runtime_error("Engram state requires reset after failure");
        const auto hidden_bytes = uint64_t(tokens) * channels_ * sizeof(float), value_bytes = uint64_t(tokens) * shape_.width * sizeof(float);
        if (!window || window > snapshot_slots_ || residual.owner != &device_ || key.owner != &device_ || value.owner != &device_ ||
            residual.buffer->capacity < hidden_bytes || key.buffer->capacity < hidden_bytes || value.buffer->capacity < value_bytes)
            throw std::invalid_argument("invalid Engram resident operands");
        for (uint32_t i = 0; i < count; ++i)
            if (ids[i] >= slots_ || std::find(ids.begin(), ids.begin() + i, ids[i]) != ids.begin() + i) throw std::invalid_argument("invalid Engram windows");
        auto shape = shape_;
        shape.tokens = tokens;
        const auto gain_bytes = uint64_t(channels_) * sizeof(float), part = uint64_t(window) * channels_ * sizeof(float);
        const auto gated = scratch_buffer(device_, hidden_bytes);
        const auto normalized = scratch_buffer(device_, hidden_bytes);
        dispatch_->bind({View{residual.buffer->handle, 0, hidden_bytes},
            {key.buffer->handle, 0, hidden_bytes}, {value.buffer->handle, 0, value_bytes},
            {gains_[0]->handle, 0, gain_bytes}, {gains_[1]->handle, 0, gain_bytes}, {gains_[2]->handle, 0, gain_bytes},
            {gated->handle, 0, hidden_bytes}, {normalized->handle, 0, hidden_bytes}, {history_->handle, 0, history_bytes_}}, 0);
        const bool repeat = repeat_ && !in_place_;
        for (uint32_t i = 0; i < count; ++i)
            if (device_.group_tree(i) && !repeat) throw std::logic_error("a draft tree needs an Engram history that it leaves alone");
        const auto visible = [&] {
            device_.order();
        };
        device_.begin();
        for (const auto id : ids) record_settle(id);
        visible();
        dispatch_->record(device_.commands, 0, dispatch_->prepare, shape, shape.streams, tokens);
        visible();
        shape.tokens = window;
        const uint32_t depth = (shape.taps - 1) * shape.dilation;
        for (uint32_t i = 0; i < count; ++i) {
            const View history{history_->handle, ids[i] * history_bytes_, history_bytes_}, present{normalized->handle, i * part, part};
            const View past{snapshots_->handle, snapshot_offset(0, ids[i]), history_bytes_ * snapshot_slots_};
            history_snapshot_->bind({history, present, past, present, present, present, present, present, present});
            const HistorySnapshotGeometry push{channels_, window, depth, 0.0f, 0, 0, uint32_t(history_bytes_ / sizeof(float)), device_.group_tree(i)};
            history_snapshot_->record(device_.commands, 0, history_snapshot_->project, push, (channels_ + 127) / 128, 1);
        }
        visible();
        for (uint32_t i = 0; i < count; ++i) {
            shape.tree = device_.group_tree(i);
            const View history{history_->handle, ids[i] * history_bytes_, history_bytes_};
            const View after = repeat ? View{snapshots_->handle, snapshot_offset(window, ids[i]), history_bytes_}
                                                        : View{gains_[0]->handle, 0, gain_bytes};
            dispatch_->bind({View{residual.buffer->handle, i * part, part}, {taps_->handle, 0, gain_bytes * shape.taps},
                {value.buffer->handle, 0, value_bytes}, after, {gains_[1]->handle, 0, gain_bytes}, {gains_[2]->handle, 0, gain_bytes},
                {gated->handle, i * part, part}, {normalized->handle, i * part, part}, history}, 1);
            dispatch_->record(device_.commands, 1, dispatch_->project, shape, (channels_ + 127) / 128, 1);
        }
        device_.end_region();
        for (const auto id : ids) {
            if (repeat) tail_[id] = window;
            positions_[id] += window;
        }
    }

    // One decode step of several sequences: row r of residual / key / value belongs to slot ids[r] and holds one token.
    // Two dispatches for all of them (bit-identical to the per-slot calls); other geometries run the per-slot path.
    void advance_resident_slots(DeviceRows& residual, const DeviceRows& key, const DeviceRows& value,
                                const std::vector<uint32_t>& ids) {
        const auto rows = static_cast<uint32_t>(ids.size());
        bool batched = slots_dispatch_ && dispatch_->find("ple_prepare_fast") && rows >= 1 && rows <= 16;
        for (uint32_t i = 0; batched && i < rows; ++i) {
            batched = ids[i] < slots_ && ids[i] < 256;
            for (uint32_t j = 0; batched && j < i; ++j) batched = ids[j] != ids[i];
        }
        if (!batched) {
            for (uint32_t row = 0; row < rows; ++row) advance_resident(residual, key, value, 1, row, ids.at(row));
            return;
        }
        const std::lock_guard lock(device_.execution);
        if (failed_) throw std::runtime_error("Engram state requires reset after failure");
        const auto hidden_bytes = uint64_t(rows) * channels_ * sizeof(float);
        const auto value_bytes = uint64_t(rows) * shape_.width * sizeof(float);
        if (residual.owner != &device_ || key.owner != &device_ || value.owner != &device_ ||
            residual.buffer->capacity < hidden_bytes || key.buffer->capacity < hidden_bytes ||
            value.buffer->capacity < value_bytes)
            throw std::invalid_argument("invalid Engram resident operands");
        auto shape = shape_;
        shape.tokens = rows;
        const auto gain_bytes = uint64_t(channels_) * sizeof(float);
        const auto gated = scratch_buffer(device_, hidden_bytes);
        const auto normalized = scratch_buffer(device_, hidden_bytes);
        const View hidden{residual.buffer->handle, 0, hidden_bytes};
        const View arena{history_->handle, 0, history_bytes_ * slots_};
        std::array<View, 9> views{hidden,
            {key.buffer->handle, 0, hidden_bytes}, {value.buffer->handle, 0, value_bytes},
            {gains_[0]->handle, 0, gain_bytes}, {gains_[1]->handle, 0, gain_bytes}, {gains_[2]->handle, 0, gain_bytes},
            {gated->handle, 0, hidden_bytes}, {normalized->handle, 0, hidden_bytes},
            {history_->handle, 0, history_bytes_}};
        dispatch_->bind(views, 0);
        const View taps{taps_->handle, 0, gain_bytes * shape.taps};
        slots_dispatch_->bind({hidden, taps, hidden, hidden, hidden, hidden,
                               {gated->handle, 0, hidden_bytes}, {normalized->handle, 0, hidden_bytes}, arena}, 0);
        SlotGeometry geometry{};
        for (uint32_t row = 0; row < rows; ++row) geometry.packed[row >> 2] |= ids[row] << (8 * (row & 3));
        geometry.width = shape.width; geometry.streams = shape.streams; geometry.tokens = rows;
        geometry.taps = shape.taps; geometry.dilation = shape.dilation; geometry.epsilon = shape.epsilon;
        geometry.history_stride = static_cast<uint32_t>(history_bytes_ / sizeof(float));
        device_.begin();
        for (const auto id : ids) record_settle(id);
        device_.order();
        dispatch_->record(device_.commands, 0, dispatch_->find("ple_prepare_fast"), shape, shape.streams, rows);
        device_.order();
        slots_dispatch_->record(device_.commands, 0, slots_dispatch_->project, geometry, (channels_ + 127) / 128, rows);
        device_.end_region();
        for (const auto id : ids) positions_[id] += 1;
    }

    // Clears the histories of every slot (or of one slot) and rewinds the position.
    void reset() {
        const std::lock_guard lock(device_.execution);
        device_.begin();
        device_.commands->fill(history_->handle, history_bytes_ * slots_);
        device_.order();
        failed_ = true;
        device_.submit();
        std::fill(positions_.begin(), positions_.end(), 0);
        tail_.assign(slots_, 0);
        failed_ = false;
    }

    void rewind_recording(uint32_t slot, uint64_t position) {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_ || position > positions_[slot])
            throw std::invalid_argument("invalid recorded state frontier");
        positions_[slot] = position;
    }

    void reset_slot(uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (slot >= slots_) throw std::invalid_argument("invalid Engram slot");
        device_.begin();
        device_.commands->fill(history_->handle + slot * history_bytes_, history_bytes_);
        device_.order();
        failed_ = true;
        device_.submit();
        positions_[slot] = 0;
        tail_[slot] = 0;
        failed_ = false;
    }

    uint64_t position(uint32_t slot = 0) {
        const std::lock_guard lock(device_.execution);
        return slot < slots_ ? positions_[slot] : 0;
    }

    // Speculative verification (mtp): snapshot n of a decode-width step is the convolution history after its first n tokens.
    void enable_snapshots(uint32_t snapshots) {
        const std::lock_guard lock(device_.execution);
        if (std::any_of(tail_.begin(), tail_.end(), [](uint32_t n) { return n != 0; })) {
            device_.begin();
            for (uint32_t slot = 0; slot < slots_; ++slot) record_settle(slot);
            device_.submit();
        }
        snapshots_.reset();
        snapshot_slots_ = snapshots;
        snapshot_armed_ = false;
        repeat_ = snapshots && allow_repeat_ && device_.repeat_windows;
        if (!snapshots) return;
        const shifter_native::RegionScope region(device_.regions.state.id());
        snapshots_ = storage_buffer(device_, history_bytes_ * snapshot_places() * slots_, false);
        if (!history_snapshot_) {
            history_snapshot_ = std::make_unique<KernelSet>(device_);
            history_snapshot_->operand_slots(1);
            history_snapshot_->project = history_snapshot_->build("mtp_history_snapshots", "mtp_history_snapshots");
        }
    }
    void arm_snapshots(bool armed) { snapshot_armed_ = armed && snapshots_; }
    // Verification passes that can be run again (GdnState::allow_repeat): takes effect with the next enable_snapshots.
    void allow_repeat(bool allow) { allow_repeat_ = allow; }
    // Measurement: windows from here on write in place, as without allow_repeat. The histories must be settled before the first one.
    void in_place(bool on) { in_place_ = on; }
    bool settle_history() {
        const std::lock_guard lock(device_.execution);
        if (std::none_of(tail_.begin(), tail_.end(), [](uint32_t n) { return n != 0; })) return false;
        device_.begin();
        for (uint32_t slot = 0; slot < slots_; ++slot) record_settle(slot);
        device_.end_region();
        return true;
    }
    void mark_pass() { marked_ = {positions_, tail_}; }
    void return_to_mark() {
        const std::lock_guard lock(device_.execution);
        if (marked_.first.size() != slots_) throw std::logic_error("no Engram pass to repeat");
        std::tie(positions_, tail_) = marked_;
        failed_ = false;
    }
    std::vector<uint64_t> test_digests() {      // the history as the next step reads it
        const std::lock_guard lock(device_.execution);
        std::vector<uint64_t> out;
        for (uint32_t slot = 0; slot < slots_; ++slot)
            out.push_back(tail_[slot] ? digest_of(device_, snapshots_->handle, snapshot_offset(tail_[slot], slot), history_bytes_)
                                      : digest_of(device_, history_->handle, slot * history_bytes_, history_bytes_));
        return out;
    }

    // The native Engram layer on this state's own memory (native/pass/head.h), for a window that can be repeated: the history stays, the new one goes to
    // place `rows`. The caller holds the device's lock. False: such a window cannot run now (no snapshots armed, a history that is not settled).
    bool native_state(uint32_t slot, uint32_t rows, shifter_sycl::native::pass::CollectedEngram& e) const {
        if (failed_ || slot >= slots_ || !repeat_ || !snapshot_armed_ || device_.capturing() || !rows || rows > snapshot_slots_ || tail_[slot] || shape_.streams != 4) return false;
        const auto at = [](const Buffer& buffer, uint64_t offset) { return reinterpret_cast<float*>(buffer.handle + offset); };
        e.taps = shape_.taps;
        e.dilation = shape_.dilation;
        e.epsilon = shape_.epsilon;
        e.tree = device_.window_tree;
        e.key_gain = at(*gains_[0], 0);
        e.query_gain = at(*gains_[1], 0);
        e.conv_gain = at(*gains_[2], 0);
        e.filter = at(*taps_, 0);
        e.history = at(*history_, slot * history_bytes_);
        e.snapshots = at(*snapshots_, snapshot_offset(0, slot));
        e.history_after = at(*snapshots_, snapshot_offset(rows, slot));
        return true;
    }

    void restore_snapshot(uint32_t n, uint32_t slot, uint64_t position) {
        const std::lock_guard lock(device_.execution);
        if (!snapshots_ || n >= snapshot_places() || slot >= slots_) throw std::invalid_argument("invalid Engram snapshot");
        device_.begin();
        device_.order();
        const Region copy{snapshot_offset(n, slot), slot * history_bytes_, history_bytes_};
        device_.commands->copy(history_->handle, snapshots_->handle, &copy, 1);
        device_.order();
        device_.end_region();
        positions_[slot] = position;
        tail_[slot] = 0;
        failed_ = false;
    }

private:
    uint32_t snapshot_places() const { return snapshot_slots_ + (repeat_ ? 1 : 0); }
    uint64_t snapshot_offset(uint32_t n, uint32_t slot) const { return (uint64_t(slot) * snapshot_places() + n) * history_bytes_; }
    // The history that a repeatable pass left in snapshot `tail_` (all its rows kept, no restore) becomes the slot's history.
    void record_settle(uint32_t slot) {
        if (!tail_[slot]) return;
        record_history_copy(device_, snapshots_->handle, snapshot_offset(tail_[slot], slot), history_->handle, slot * history_bytes_, history_bytes_);
        tail_[slot] = 0;
    }
    struct HistorySnapshotGeometry {
        uint32_t channels, tokens, depth;
        float unused;
        uint32_t row_stride, round_input, snapshot_stride, reserved;
    };
    struct Geometry { uint32_t width, streams, tokens, taps, dilation; float epsilon; uint32_t tree = 0; };
    struct SlotGeometry {
        uint32_t packed[4];                 // slot id of row r in byte r & 3 of word r >> 2
        uint32_t width, streams, tokens, taps, dilation;
        float epsilon;
        uint32_t history_stride;            // floats per slot history
    };

    std::unique_ptr<Buffer> upload(std::span<const float> data) const {
        const auto bytes = uint64_t(data.size()) * sizeof(float);
        auto result = storage_buffer(device_, bytes, true);
        std::memcpy(result->mapped, data.data(), bytes);
        return result;
    }

    Device owned_device_;
    Device& device_;
    Geometry shape_;
    uint32_t slots_{1};
    uint32_t channels_{};
    uint64_t history_bytes_{};
    std::unique_ptr<Buffer> taps_, history_;
    std::array<std::unique_ptr<Buffer>, 3> gains_;
    std::unique_ptr<KernelSet> dispatch_, slots_dispatch_, history_snapshot_;
    std::unique_ptr<Buffer> snapshots_;
    uint32_t snapshot_slots_{};
    bool snapshot_armed_{};
    bool allow_repeat_ = verify_repeat_default(), repeat_{}, in_place_{};
    std::vector<uint32_t> tail_;                  // per slot: the snapshot that holds the current history (0: history_ does)
    std::pair<std::vector<uint64_t>, std::vector<uint32_t>> marked_;
    std::vector<uint64_t> positions_;
    bool failed_{};

};

}  // namespace shifter_sycl::engine
