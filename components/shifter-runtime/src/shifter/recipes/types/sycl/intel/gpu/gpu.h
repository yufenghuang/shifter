#pragma once
// An Intel GPU as the engine uses it: its memory, the work recorded for it and its queues. Plain C++; SYCL and Level Zero are in the .cpp files.
//
// Memory is USM: a pointer is an operand. Work is recorded first (Recording: launches of kernels, copies, fills) and submitted afterwards, once or
// many times. A lane runs what it gets in order. Launches recorded with no order() between them do not depend on each other, so they may run as one.
#include "../kernel_table.h"
#include "../view.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shifter_sycl::gpu {

using Operands = std::array<View, 12>;

// ---- cards ----------------------------------------------------------------------------------------------------------

struct Card {
    std::string name;
    std::array<std::uint8_t, 16> uuid{};
    std::array<std::uint32_t, 4> pci{};             // domain, bus, device, function
    std::uint32_t device_id = 0;                    // 0: the driver does not say
    bool discrete = false, matrix = false;          // matrix: it has the 8 x 16 XMX shapes of the kernels
    std::uint64_t vram = 0, system = 0;             // bytes; system: of the host's memory, what a process should take at most
    std::uint32_t local_bytes = 0, group_size = 0;  // of a work-group
    struct Native;
    std::unique_ptr<Native> native;
    Card();
    ~Card();
};
const std::vector<std::unique_ptr<Card>>& cards();  // every Intel GPU of the platform, opened once; throws if there is none

struct Budget { std::uint64_t budget = 0, used = 0; };      // used: by this process; budget: that and most of what is free
Budget device_budget(const Card& card);

// ---- kernels --------------------------------------------------------------------------------------------------------

// A kernel by the name it is registered under (kernel.h), with its twin for expert banks in lanes. It lives as long as the program.
struct KernelEntry;
using KernelRef = const KernelEntry*;
// `family`: the name the kernel is registered under where `name` is not. `own`: kernel_table.h knows the operands of `name`.
KernelRef kernel(const std::string& name, const std::string& family = {}, bool own = true);
const std::string& name_of(KernelRef kernel);

// ---- recorded work --------------------------------------------------------------------------------------------------

struct Region { std::uint64_t from = 0, to = 0, bytes = 0; };       // of a copy: offsets into its two buffers

class Gpu;
class Recording {
public:
    explicit Recording(Gpu& gpu);
    ~Recording();
    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;

    void clear();
    void launch(KernelRef kernel, const Operands& operands, const void* constants, std::uint32_t constant_bytes, Groups groups);
    void launch_counted(KernelRef kernel, const Operands& operands, const void* constants, std::uint32_t constant_bytes,
                        const std::byte* counts);                   // three words that earlier work writes on the card
    void copy(std::byte* to, const std::byte* from, std::uint64_t bytes);
    void copy(std::byte* to, const std::byte* from, const Region* regions, std::size_t count);
    void fill(std::byte* to, std::uint64_t bytes, std::uint32_t word = 0);
    void write(std::byte* to, const void* data, std::uint64_t bytes);    // `data` is kept with the recording
    void order();                                                   // what follows depends on what is recorded so far
    void play(Recording& part);                                     // another recording at this place; from its second time on as one graph
    std::uint32_t launches() const;

    struct Work;
    Work& work() { return *work_; }

private:
    std::unique_ptr<Work> work_;
};

// ---- completion -----------------------------------------------------------------------------------------------------

class Done {                                                        // the end of one submission
public:
    Done();
    ~Done();
    Done(const Done&) = delete;
    Done& operator=(const Done&) = delete;
    void reset();
    bool ready();
    void wait();                                                    // also for one that is still to be submitted; throws what the card reports
    struct State;
    State& state() { return *state_; }

private:
    std::unique_ptr<State> state_;
};

class Timeline {                                                    // a rising number that submissions and the host wait for and raise
public:
    Timeline();
    ~Timeline();
    Timeline(const Timeline&) = delete;
    Timeline& operator=(const Timeline&) = delete;
    void wait(std::uint64_t value);
    struct State;
    State& state() { return *state_; }

private:
    std::unique_ptr<State> state_;
};
struct Point { Timeline* line = nullptr; std::uint64_t value = 0; };        // value 0: none

// ---- the opened card ------------------------------------------------------------------------------------------------

class Gpu {
public:
    explicit Gpu(Card& card);
    ~Gpu();                                                         // waits for all that was submitted
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    Card& card() const { return card_; }

    // Null where the driver has no such memory left. Freed memory takes its lane banks with it.
    std::byte* allocate(std::uint64_t bytes, bool host);
    void free(std::byte* pointer, std::uint64_t bytes, bool host) noexcept;

    enum class Lane : std::uint8_t { compute, copies };             // copies: the card's copy engine; it takes copies only
    // Runs `work` (may be null) behind what the lane has, after `wait`, and raises `raise`. A wait for a value that nothing raises yet keeps this and
    // all later submissions of the lane back until something does.
    void submit(Lane lane, Recording* work, Done* done = nullptr, Point wait = {}, Point raise = {});
    void raise(Point point);                                        // by the host
    void wait_idle();
    void wait_idle(Lane lane);

    // Expert banks in lanes (expert_lanes.h). A launch whose first operand lies in one runs its kernel's lane twin. lane_slots: a bank that is written
    // slot by slot; copies of rows into it, and out of it to memory that is no such bank, convert (whole blocks of 16 rows). `book`: of a format that has one.
    void lane_bank(std::byte* at, std::uint64_t bytes);
    void lane_slots(std::byte* at, std::uint64_t bytes, std::uint32_t bits, std::uint32_t columns, const std::byte* book);

    // A verification pass whose launches run side by side, with the next weights read ahead (native/core/live.h; `form`: its word for how). begin: behind
    // everything submitted before. last: the next submission of the compute lane ends the pass. missed, before a result of the pass is used: true if the
    // pass is void and has to be repeated; the lanes are then empty. pause: no such pass (the default). ran: what the last one was.
    void chain_begin(int rows, const std::string& form);
    void chain_last();
    bool chain_missed();
    void chain_pause(bool on);
    std::string chain_ran();
    // Weights read into the L2 behind every chained pass, while the card waits for the host (live.h): the front of each of `blocks` blocks (a power of two)
    // at `at`, for the first large launch of what follows. No blocks: none.
    void read_behind_passes(const std::byte* at, std::uint32_t blocks, std::uint32_t block_bytes);

    // A test of passes that are left unfinished (tools/intel/b70_check/repeat_check.py): from now on the compute lane launches `launches` more groups of
    // kernels, and everything after them is left out. Negative: all of it. Returns the names of the groups since the last call, one a line. `what` 1: the
    // pass also counts as missed; 2: only the one group is left out, and the pass counts as missed.
    std::string cut(long launches, int what);

    // One pass as the card runs it (captured_pass.h): every launch, copy and fill of the compute lane between begin and end, graphs launch by launch.
    // end(true) runs the list again and says whether every written byte came out the same. Only for passes that overwrite nothing they read.
    // temporary: memory whose contents mean nothing when the pass starts. layer: the target layer of what is recorded from now on.
    void capture_begin(int rows);
    void capture_temporary(std::byte* at, std::uint64_t bytes);
    void capture_layer(int layer);
    std::string capture_end(bool replay);

    // SHIFTER_ROUND_CLOCK (round_clock.h): the host has seen the result words of a step (false), has waited for all it submitted (true).
    void host_waited(bool ended);

    struct Native;
    Native& native() { return *native_; }

private:
    Card& card_;
    std::unique_ptr<Native> native_;
};

}  // namespace shifter_sycl::gpu
