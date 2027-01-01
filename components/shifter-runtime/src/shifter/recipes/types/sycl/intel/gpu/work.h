#pragma once
// What the native layer keeps behind gpu.h: recorded work, completion, and the lanes of an opened card.
#include "capture.h"
#include "gpu.h"
#include "lanes.h"

#include "../kernel.h"
#include "../native/core/live.h"
#include "../round_clock.h"

#include <sycl/sycl.hpp>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>

namespace shifter_sycl::gpu {

struct Card::Native {
    sycl::device device;
    sycl::context context;
    std::atomic<std::uint64_t> device_bytes{0}, host_bytes{0};      // of USM that this process holds
};

struct KernelEntry {
    std::string label;                                              // the name, and the family where they differ
    KernelBindings bindings;                                        // not known: every operand it reads counts as written
    Kernel kernel = nullptr, lanes = nullptr;                       // some expert formats exist only as lanes
};

struct Op {
    enum class Kind : std::uint8_t { launch, counted, copy, fill, write, play, order };
    Kind kind{};
    std::int16_t layer = -1;                                        // the target layer it was recorded for (Gpu::capture_layer)
    Groups groups;
    KernelRef entry = nullptr;
    Kernel kernel = nullptr;
    std::uint32_t operands = 0, constants = 0, constant_bytes = 0;  // indices into Work::operands and Work::constants
    std::uint32_t word = 0;                                         // fill
    const std::byte* from = nullptr;                                // copy, write; counted: the counts
    std::byte* to = nullptr;
    std::uint64_t bytes = 0;
    Recording::Work* part = nullptr;                                // play
};

// Pinned memory for the data of Recording::write: it must outlive the copy.
class HostArena {
public:
    explicit HostArena(sycl::context context) : context_(std::move(context)) {}
    ~HostArena() { for (auto& chunk : chunks_) sycl::free(chunk.first, context_); }
    HostArena(const HostArena&) = delete;
    HostArena& operator=(const HostArena&) = delete;
    std::byte* keep(const void* data, std::size_t size);
    void clear();                                                   // the first chunk stays

private:
    sycl::context context_;
    std::vector<std::pair<std::byte*, std::size_t>> chunks_;
    std::size_t used_ = 0;
};

struct Recording::Work {
    explicit Work(Gpu& gpu) : gpu(gpu), kept(gpu.card().native->context) {}
    using Graph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    Gpu& gpu;
    std::vector<Op> ops;
    std::vector<Operands> operands;
    std::vector<std::byte> constants;
    HostArena kept;
    std::uint32_t launches = 0;
    std::uint64_t played = 0;
    std::optional<Graph> graph;                                     // from the second time it is played on
    bool no_graph = false;

    Op& add_launch(Op::Kind kind, KernelRef entry, const Operands& operands, const void* constants, std::uint32_t constant_bytes);
    Dispatch dispatch(const Op& op) const { return {operands[op.operands].data(), constants.data() + op.constants, op.constant_bytes, op.groups}; }
};

inline bool complete(const sycl::event& event) {
    return event.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}
// The last event of a submission and, where its small copies ran on the compute queue, theirs.
struct Ended {
    sycl::event first;
    std::optional<sycl::event> second;
    bool complete() const { return gpu::complete(first) && (!second || gpu::complete(*second)); }
    void wait() { first.wait_and_throw(); if (second) second->wait_and_throw(); }
};

struct Done::State {
    std::mutex mutex;
    std::optional<Ended> ended;
    std::exception_ptr failed;                                      // the submission could not be launched
    bool reached = false;
};

struct Timeline::State {
    std::mutex mutex;
    std::condition_variable changed;
    std::uint64_t value = 0;                                        // reached
    std::deque<std::pair<std::uint64_t, Ended>> coming;             // raised by submissions, in their order
    void look();                                                    // under the mutex: takes over what has completed
};

struct Submission { Recording* work = nullptr; Done* done = nullptr; Point wait, raise; };

struct GatherEntry { std::uint64_t source, destination; std::uint32_t bytes, unused; };
struct SmallCopy { const std::byte* from; std::byte* to; std::uint64_t bytes; };

// One in-order queue and what waits for a point that nothing raises yet.
struct LaneState {
    explicit LaneState(sycl::queue queue) : queue(std::move(queue)) {}
    std::mutex mutex;                                               // held while a submission is executed
    sycl::queue queue;
    std::deque<Submission> deferred;
};

struct Gpu::Native {
    explicit Native(Gpu& gpu);
    ~Native();

    Gpu& gpu;
    Card::Native& card;
    LaneBanks banks;
    LaneState compute, copies;
    LaneState& lane(Lane which) { return which == Lane::compute ? compute : copies; }

    // Large copies out of host memory beside the kernels: behind all that was recorded before the last order(), in front of all behind the next.
    sycl::queue side;
    std::optional<sycl::event> side_after;
    std::vector<sycl::event> side_running;

    // the tables of the small copies (gather)
    static constexpr std::size_t kTables = 16, kEntries = 4096;
    std::array<GatherEntry*, kTables> tables{};
    std::array<std::optional<sycl::event>, kTables> table_busy;
    std::size_t next_table = 0;

    // the chain of the compute lane, under its mutex
    std::atomic<bool> chain_paused{true}, chain_missed{false}, chain_last{false};
    std::unique_ptr<native::Live> live;
    std::unique_ptr<PassRecorder> live_recorder;                    // of the pass that `live` wants recorded

    std::unique_ptr<PassRecorder> capture;                          // between capture_begin and capture_end
    std::atomic<std::int16_t> layer{-1};
    std::unique_ptr<RoundClock> clock;

    struct Cut { bool on = false; long left = -1; int what = 0; std::string names; } cut;

    void flush();                                                   // submits what is deferred and may run
    void execute(Lane which, const Submission& submission, const std::vector<sycl::event>& after);
    std::optional<sycl::event> gather(const std::vector<SmallCopy>& small, const std::vector<sycl::event>& after);
    void wait_deferred(LaneState& lane);
};

}  // namespace shifter_sycl::gpu
