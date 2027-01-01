#pragma once
// The opened card as the engine uses it: buffers under its budgets, the ring of recordings that one step goes through, the copy lane beside it, the
// scratch pool and the kernels with their operands.
#include "shifter/native/host/window_tree.h"
#include "shifter/recipes/shared/native/common/byte_budget.h"
#include "shifter/recipes/shared/native/common/region_charge.h"
#include "shifter/recipes/types/sycl/intel/gpu/gpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace shifter_sycl::engine {

using gpu::KernelRef;
using gpu::Recording;
using gpu::Region;

// What one operand and one launch may measure. Kernels take offsets and counts of 32 bits.
inline constexpr uint64_t max_operand = 4294967295;
inline constexpr uint32_t max_groups_x = 2147483647, max_groups = 65535;       // of the first dimension, of the others
inline constexpr uint64_t operand_alignment = 4;

inline uint64_t aligned(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

class PleState;
struct DeviceRows;
class ScratchPool;

using DeviceBufferBudget = shifter_native::ProgramBudget;

// The memory regions of a store. Every buffer belongs to one: that of the RegionScope it is made in, else the workspace. A scratch
// buffer that nothing uses is `idle`: only those can be given back.
struct DeviceRegions {
    shifter_native::MemoryRegion weights, state, experts, history, workspace, idle;
};

// What the pass that is being recorded for replay holds so far. A graph holds only launches; uploads and readbacks stay outside.
struct DecodeInventory {
    Recording* commands{};
    uint32_t dispatches{}, barriers{}, emitted{}, slots{};
    uint32_t last_sync{~0u};
    bool compact{}, overlap{};
    uint32_t independent{};
};

// The copy engine: it uploads the expert banks of a prefill while the compute lane runs the previous layer. Two timelines order the lanes: a compute
// submission that reads a bank waits for that bank's upload, and an upload into a bank waits until compute has read the layer staged there before.
class UploadLane {
public:
    void open(gpu::Gpu& gpu);
    void close() noexcept;                                          // all uploads have ended (Gpu::wait_idle)
    bool enabled() const { return gpu_ != nullptr; }

    // For the next compute submission: wait for an upload, say that earlier reads are complete.
    void schedule_compute(uint64_t wait_upload, uint64_t signal_compute) {
        wait_upload_ = std::max(wait_upload_, wait_upload);
        signal_compute_ = std::max(signal_compute_, signal_compute);
    }
    bool compute_pending() const { return wait_upload_ || signal_compute_; }
    struct Points { gpu::Point wait, raise; };
    Points take();                                                  // the two of schedule_compute; they are then given out

    Recording* begin();
    uint64_t submit(uint64_t after_compute);                        // behind that value of compute (0: no wait); returns the upload's value
    void drain();                                                   // before the host rewrites a source or frees a bank
    uint64_t next_compute_value() { return ++compute_value_; }
    uint64_t submissions() const { return submissions_; }

private:
    static constexpr uint32_t ring = 8;
    gpu::Gpu* gpu_{};
    std::array<std::unique_ptr<Recording>, ring> buffers_;
    std::array<gpu::Done, ring> done_;
    std::array<bool, ring> busy_{};
    uint32_t slot_{};
    std::unique_ptr<gpu::Timeline> uploads_, computes_;
    uint64_t upload_value_{}, compute_value_{};
    uint64_t wait_upload_{}, signal_compute_{};
    uint64_t submissions_{};
};

struct Device {
    Device();
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void open(const std::string& requested_uuid);

    std::shared_ptr<gpu::Gpu> gpu;
    std::string uuid;
    const gpu::Card& card() const { return gpu->card(); }
    mutable std::mutex execution;

    bool optimized_verification = false;
    bool wide_decode = false;            // the current step is a decode step of nine to thirty-two rows
    bool repeat_windows = true;          // verification passes may be made repeatable (WeightStore::set_repeatable_windows)
    std::vector<uint32_t> group_trees;   // the same for each window of the next pass over several sequences, in their order; empty: all are lines
    uint32_t group_tree(size_t window) const { return window < group_trees.size() ? group_trees[window] : 0u; }
    uint32_t window_tree = 0;            // the rows of the next single-sequence window as a draft tree (shifter/native/host/window_tree.h); 0: a line
    bool consistent_attention = false;   // split attention adds up its positions in one order at every row count

    // ---- memory ----
    std::shared_ptr<shifter_native::SharedHostBudget> host_budget;
    std::shared_ptr<shifter_native::SharedByteBudget> device_ledger;
    std::shared_ptr<DeviceBufferBudget> buffer_budget;
    std::shared_ptr<shifter_native::RegionLedger> region_ledger;
    DeviceRegions regions;
    void open_regions();                 // once the ledger and the budget are set
    shifter_native::RegionLedger::Id region() const noexcept {
        const auto id = shifter_native::current_region();
        return id ? id : regions.workspace.id();
    }
    shifter_native::ChargeAccounts accounts() const { return {buffer_budget, device_ledger, region_ledger, this}; }
    // Rises when a buffer is freed: recordings that may name it are then void.
    std::shared_ptr<std::atomic<uint64_t>> buffer_epoch = std::make_shared<std::atomic<uint64_t>>(0);
    std::unique_ptr<ScratchPool> scratch;
    // Scratch that the launches of one region use together (activation codes, for example): out of circulation until the region has ended.
    std::vector<std::shared_ptr<void>> region_scratch;
    // Partial softmax states of the split attention (one buffer for every layer: the layers run one after the other).
    std::shared_ptr<void> attention_partials;
    uint64_t attention_partials_bytes{};
    void release_held_scratch();

    // ---- the step that is being recorded ----
    // A step of one row takes about 21 short submissions; with a ring of this size the host records ahead and never waits for an old one.
    static constexpr uint32_t command_ring = 32;
    std::array<std::unique_ptr<Recording>, command_ring> command_buffers;
    std::array<gpu::Done, command_ring> done;
    std::array<bool, command_ring> in_flight{};
    uint32_t slot{};
    Recording* commands{};
    // recording: `commands` is open. batching: regions leave their work queued (end_region) and share one recording until the next submit().
    bool recording{}, batching{}, batch_started{};
    Recording* graph_primary{};          // the step's own recording while `commands` is a graph
    bool capturing() const { return graph_primary != nullptr; }
    DecodeInventory inventory;
    // Rotary positions of the prompt whose chunk is being recorded (create_rope_axes), if it holds images; else null.
    View rope_axes{};
    // While a native list is filled (WeightStore::native_note_*): called in front of the present Engram layer, under the lock.
    std::function<void(PleState&, const DeviceRows&, uint32_t rows, uint32_t first_row, uint32_t slot)> native_engram;

    void begin();                        // outside a batch a fresh recording, inside one the open recording goes on
    void kick(uint64_t publish = 0);     // hands the open recording to the card without waiting; publish: raises the route timeline to it
    void submit();                       // everything recorded so far, and waits: only then may the host read results
    void end_region();                   // outside a batch: submit(). In one the work stays queued, and what follows runs behind it
    bool begin_batch();
    void end_batch(bool abort = false);
    std::function<void()> on_first_kick;
    void order();                        // what follows depends on what is recorded so far
    // Records into a recording of its own, submits it and waits. The open recording, its batch and the region scratch are not touched: first-use work
    // in the middle of a region (a constant upload) must not flush the region, which would hand its scratch out again while later launches read it.
    void run_isolated(const std::function<void(Recording*)>& record);
    void copy_isolated(const std::byte* source, std::byte* destination, uint64_t size);
    void copy(const std::byte* source, std::byte* destination, uint64_t source_offset, uint64_t destination_offset, uint64_t size);     // and waits

    // Result words the next submit() spins on (armed with 0xffffffff, overwritten by the last launch of the step).
    volatile uint32_t* poll_words = nullptr;
    uint32_t poll_count = 0;
    static void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }

    // ---- work recorded before its input is known ----
    uint32_t unfilled{};                 // recorded uploads whose host rows are still to come: nothing may be submitted
    struct SealedBuffer { uint32_t index; bool last; };          // a part may span several recordings; `last`: the end of one
    std::deque<SealedBuffer> sealed;     // of the open batch, oldest first
    void seal(bool last = true);
    void split_commands();               // goes on in another recording; the present one is submitted now, or with its part if recorded ahead
    uint32_t submit_sealed();            // the oldest part, its input in place; returns its last recording for wait_for
    void wait_for(uint32_t index);

    // ---- the copy lane and the host's expert work ----
    UploadLane upload;
    void signal_compute(uint64_t value);     // `value`: all compute submitted so far has finished (prefill bank reuse)
    // Odd values: the routes of a layer are known. The worker raises the even value behind it once the host's experts are done.
    std::unique_ptr<gpu::Timeline> route_timeline;
    uint64_t route_serial{}, join_after{};
    void ensure_route_timeline() { if (!route_timeline) route_timeline = std::make_unique<gpu::Timeline>(); }

    // ---- recorded regions that are played again ----
    std::unordered_map<std::string, std::unique_ptr<Recording>> replay;
    uint64_t replay_epoch{};
    uint32_t parts_played{};             // in the open recording
    void retire_recordings();
    // Only regions of launches that depend on nothing but `params`. Returns the recording that ran, or null if the work went into the open one.
    template<class F, class... P>
    Recording* replay_region(bool eligible, F record, const P&... params) {
        if (capturing() || !eligible || !batching) { record(); return nullptr; }
        if (parts_played >= 8) {         // two layers a submission, so that the card starts early
            split_commands();
            begin();
        }
        if (replay.empty()) replay_epoch = buffer_epoch->load();
        if (replay_epoch != buffer_epoch->load()) { record(); return nullptr; }
        std::string key;
        key.reserve(2048);
        (key.append(reinterpret_cast<const char*>(&params), sizeof(params)), ...);
        auto found = replay.find(key);
        if (found == replay.end()) {
            if (replay.size() >= 512) { record(); return nullptr; }
            auto part = std::make_unique<Recording>(*gpu);
            auto* const open = commands;
            commands = part.get();
            try { record(); } catch (...) { commands = open; throw; }
            commands = open;
            found = replay.emplace(std::move(key), std::move(part)).first;
        }
        ++parts_played;
        commands->play(*found->second);
        return found->second.get();
    }

    double host_wait_ns{};               // the host waited for the card
    uint64_t host_wait_count{}, queue_submissions{};

private:
    void submit_buffer(uint32_t index, gpu::Point wait = {}, gpu::Point raise = {});
    void wait_for_words();
    void first_kick();
    void finish_batch();
    void require_recording() const;
};

// The free memory of a card in bytes.
uint64_t device_room(const std::string& uuid);

enum class Place : uint8_t { card, host };      // host: pinned system memory, which the card reads and writes over PCIe

struct Buffer {
    Buffer(const Device& device, uint64_t bytes, Place place);
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    std::byte* handle{};
    void* mapped{};                      // the same address where the host can use it
    uint64_t capacity{}, allocated{};
    shifter_native::RegionCharge charge;     // empty for host memory

private:
    std::shared_ptr<gpu::Gpu> gpu_;
    std::shared_ptr<std::atomic<uint64_t>> epoch_;
    std::shared_ptr<shifter_native::SharedByteBudget> account_;     // of host memory
};

std::unique_ptr<Buffer> storage_buffer(Device& device, uint64_t bytes, bool host);

class ScratchPool {
public:
    struct Recycle {
        ScratchPool* pool{};
        void operator()(Buffer* buffer) const noexcept { pool->release(std::unique_ptr<Buffer>(buffer)); }
    };
    using Lease = std::unique_ptr<Buffer, Recycle>;

    // `lasting`: the caller keeps the buffer after this step, so it is a new one. An idle buffer may be part of a recorded step
    // that is replayed later, and the replay would write into it.
    Lease acquire(const Device& device, uint64_t bytes, bool host, bool lasting = false);
    std::array<uint64_t, 3> statistics() const { return {cached_bytes_, allocations_, hits_}; }
    uint64_t device_bytes() const;
    // True when acquire(bytes) would allocate new memory of the card (no cached buffer is close enough in size).
    bool device_misses(uint64_t bytes) const;
    // Buffers that did not fit the cache count too: they wait for queued work to finish, and a drain destroys them.
    bool has_device_cache() const { return !device_local_.empty() || !deferred_.empty(); }
    // The buffers of the card no one holds: their contents mean nothing (the capture's temporaries).
    void capture_idle(gpu::Gpu& gpu) const;
    // Frees the cached memory of the card. Only when no queued work can use it (after a drain): persistent prefill banks take
    // their budget from the scratch the cold prefill left behind.
    void drop_device_cache() noexcept;
    // While a batch is queued, host buffers handed back by finished regions stay out of circulation: the host may rewrite them, and
    // queued work may still read the old contents. The card's own buffers are safe: what follows runs behind what is queued.
    bool hold{};
    shifter_native::RegionLedger::Id idle{};      // the region of what lies here unused
    // Once all queued work has finished: held host buffers return to circulation, and buffers that did not fit the cache are freed.
    void release_held() noexcept;

private:
    void release(std::unique_ptr<Buffer> buffer) noexcept;
    void cache(std::unique_ptr<Buffer> buffer, bool may_destroy) noexcept;
    std::multimap<uint64_t, std::unique_ptr<Buffer>> device_local_, host_;
    std::vector<std::unique_ptr<Buffer>> held_, deferred_;
    uint64_t cached_bytes_{}, allocations_{}, hits_{};
};

struct ScratchView {
    ScratchPool::Lease buffer;
    View view;
};

ScratchPool::Lease scratch_buffer(Device& device, uint64_t bytes, bool host = false, bool lasting = false);
ScratchView scratch_view(Device& device, uint64_t bytes, bool host = false);
ScratchView upload_view(Device& device, std::span<const float> values);
// Gives the idle scratch back to the budget once the queued work has finished. The caller may be in the middle of a region: it keeps the buffers it
// has bound, and an open recording to go on in.
void free_idle_scratch(Device& device);
// Before a buffer of the card: where the budget cannot hold it, the caches of this program give way (region_charge.h).
void make_room(Device& device, uint64_t bytes);
bool over_budget(const Device& device, uint64_t bytes);         // an allocation of `bytes` would pass this engine's limit or the card's
// A small constant operand in the card's memory, uploaded once and owned by its layer state.
std::unique_ptr<Buffer> persistent_upload(Device& device, const void* data, size_t size);
void record_history_copy(Device& device, const std::byte* from, uint64_t from_at, std::byte* to, uint64_t to_at, uint64_t bytes);     // between compute steps
uint64_t digest_of(Device& device, const std::byte* buffer, uint64_t offset, uint64_t bytes);       // for tools/intel/b70_check, not inside a batch

// The kernels of one group of regions and the operands bound for their next launches.
struct KernelSet {
    explicit KernelSet(Device& device) : owner(device) {}
    void operand_slots(uint32_t count) { bound.resize(count); }

    // The kernel registered under `name`, else the one under `family`. `own`: the operands of `name` are known (kernel_table.h).
    static KernelRef build(const std::string& name, const std::string& family, bool own = true);
    KernelRef build_extra(const std::string& name, const std::string& family) { return extra[name] = build(name, family); }
    // A kernel outside the table of operands: every operand it reads counts as written.
    KernelRef build_alias(const std::string& name, const std::string& family) { return extra[name] = build(name, family, false); }
    KernelRef find(const std::string& name) const {
        const auto found = extra.find(name);
        return found == extra.end() ? KernelRef{} : found->second;
    }
    void open_packed();                 // the kernels of packed projections

    void bind(const std::array<View, 9>& views, size_t set = 0) {
        gpu::Operands all{};
        std::copy(views.begin(), views.end(), all.begin());
        all[9] = all[10] = all[11] = views[0];
        bound.at(set) = all;
    }
    void bind12(const gpu::Operands& views, size_t set = 0) { bound.at(set) = views; }

    template<typename Params>
    void record(Recording* commands, size_t set, KernelRef kernel, const Params& params, uint32_t x, uint32_t y, uint32_t z = 1) const {
        if (commands == owner.inventory.commands) ++owner.inventory.dispatches;
        commands->launch(kernel, bound.at(set), &params, sizeof(params), {x, y, z});
    }
    // As many groups as the three words at `counts` say when the launch runs.
    template<typename Params>
    void record_counted(Recording* commands, size_t set, KernelRef kernel, const Params& params, const std::byte* counts) const {
        commands->launch_counted(kernel, bound.at(set), &params, sizeof(params), counts);
    }

    Device& owner;
    std::vector<gpu::Operands> bound;
    KernelRef prepare{}, project{}, swiglu{}, project_wave32{}, probe{}, select{}, narrow{}, tiled{}, routed_tiled{};
    KernelRef prepare_a8{}, routed_a8{}, gemm_i8{}, quantize_i8{}, prepare_i8{}, gemm_f16{}, gemm_bf16{};
    std::map<uint32_t, KernelRef> narrow_by_bits;
    std::map<std::string, KernelRef> extra;
};

}  // namespace shifter_sycl::engine
