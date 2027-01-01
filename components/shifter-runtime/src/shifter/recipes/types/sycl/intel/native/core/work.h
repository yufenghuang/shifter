#pragma once
// What the scheduler and the weight reader know of a launch: its size on the card, the memory it touches, what its kernel can do.
// Plain data, no SYCL: plans and their tests need no device. Nothing here is decided by a kernel's name.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shifter_sycl::native {

enum class Access : std::uint8_t { read, write, update };
enum class Kind : std::uint8_t {
    weight,         // never written during a pass
    state,          // activations, caches, records: written by some launch
    named,          // weights whose place an earlier launch names (experts): the range is the whole bank, only a part is read
};

struct Range {
    const std::byte* at = nullptr;
    std::uint64_t bytes = 0;
    Access access = Access::update;                 // unknown: update, the careful answer
    Kind kind = Kind::state;
    bool resident = true;                           // false: offloaded, a reader leaves it alone
    std::uint32_t blocks = 0, block_bytes = 0;      // a weight that `blocks` work-groups read side by side, a block each; 0: from front to back
};

// The launch on the card. threads, slm and registers are the kernel's, groups are what it REALLY launches.
struct Shape {
    std::uint32_t groups = 0;                       // 0: not known on the host (counts on the device)
    std::uint32_t threads = 0;                      // hardware threads a group; 0: not known
    std::uint32_t slm = 0;                          // shared local memory a group, bytes
    std::uint32_t registers = 128;                  // 128 or 256 a thread
    bool barrier = true;                            // its groups use a barrier: each then takes one of the core's group slots
};

struct Times { float cold_us = 0, warm_us = 0; };   // measured length with its weights in memory, and in the L2; 0: not measured

struct Work {
    const char* name = "";                          // for logs and stamps
    std::int32_t layer = -1;                        // the same
    Shape shape;
    std::vector<Range> ranges;                      // everything the launch reads or writes
    Times times;
    // What the kernel can do with a link (link.h). A launch that can do neither is an ordinary one.
    std::uint32_t signals = 0;                      // how often it adds 1 to Link::arrived, on every way out; 0: it cannot say that it has ended
    bool waits = false;                             // it waits for Link::target by itself, bounded, before it reads or writes state
    std::uint32_t early_bytes = 0;                  // weights it asks for in front of that wait; 0: it waits only if asked to (wish == Hold::wait)
    std::uint32_t early_chunk = 0;                  // Link::chunk: how much of them a thread asks for there; 0: its whole share; the plan sets its bits
    bool clocked = false;                           // measurement: it can do nothing with a link, but its kernel has a form with clocks (Link::stamps)
    bool complete = true;                           // `ranges` says everything the launch touches; else it runs beside nothing
    std::uint32_t slm_unwaited = 0;                 // shape.slm of this launch if it does not wait (LinkUse::slm_unwaited); 0: as it is
};

// Several dispatches of one kernel in one launch, `of(i)` what dispatch i says of itself (kernel.h: LinkUse): the sum. All zero
// unless EVERY one signals and waits: the kernel then runs its ordinary form for the whole launch, none of it adds to the count, and
// a waiter behind a count of the others would wait for groups that never come.
struct Combined { std::uint32_t signals = 0, early = 0, threads = 0, slm = 0, slm_unwaited = 0; };
template <class Of> Combined combined_use(std::size_t n, const Of& of) {
    Combined c;
    for (std::size_t i = 0; i < n; ++i) {
        const auto use = of(i);
        if (!use.signals || !use.waits) return {};
        c.signals += use.signals;
        c.early += use.early_bytes;
        c.threads = use.threads > c.threads ? use.threads : c.threads;
        c.slm = use.slm > c.slm ? use.slm : c.slm;
        if constexpr (requires { use.slm_unwaited; }) c.slm_unwaited = use.slm_unwaited > c.slm_unwaited ? use.slm_unwaited : c.slm_unwaited;
    }
    return c;
}

// `complete` of a launch of these kernels, in every plan (the engine's chain and the native list): a kernel whose declaration no pass has checked on the
// card (kernel.h: unchecked_access) runs beside nothing.
template <class Kernels, class Set> inline bool complete_with(bool complete, const Kernels& kernels, const Set& unchecked) {
    for (const auto& k : kernels)
        if (unchecked.count(k)) return false;
    return complete;
}

inline bool overlap(const Range& a, const Range& b) { return a.at < b.at + b.bytes && b.at < a.at + a.bytes; }
// Neither writes what the other touches. A launch whose list is empty or not complete is never independent.
inline bool independent(const Work& a, const Work& b) {
    if (a.ranges.empty() || b.ranges.empty() || !a.complete || !b.complete) return false;
    for (const auto& x : a.ranges)
        for (const auto& y : b.ranges)
            if ((x.access != Access::read || y.access != Access::read) && overlap(x, y)) return false;
    return true;
}

// What a launch depends on: everything issued before it, or what the launch in front of it depends on (it runs beside that one).
enum class After : std::uint8_t { issued, frontier };
// How it is held. wait: in the kernel, bounded. edge: an event, or the order of its lane where that is enough. join: behind everything
// issued, and everything issued later is behind it (a change of registers, work of others on the queue, the end of a run).
enum class Hold : std::uint8_t { wait, edge, join };
// Why a launch is not held by its own wait, for a plan's log. lane: the order of its lane is enough. asked: the plan wants an edge, or did not ask for a wait
// that has nothing early. form: its kernel has none, or the plan took it. silent: a launch in front of it does not signal, so no count says that it has
// ended. room: those it would wait for, with any reader beside them, are not sure to be on the card as a whole.
enum class Why : std::uint8_t { waits, lane, registers, asked, form, silent, room };

// What the chain made of a launch (chain.h): for the reader's plan, logs and tests. Launches are numbered from 0 in issue order.
struct Placed {
    std::uint32_t number = 0, lane = 0;
    std::int64_t behind = -1;                       // starts its work only when launches 0 .. behind have ended; -1: at once
    std::int64_t edge = -1;                         // the launch on the other lane whose event holds it; -1: none
    Hold hold = Hold::edge;
    std::uint32_t target = 0;                       // Link::target of a waiting launch
    Why why = Why::lane;
};

}  // namespace shifter_sycl::native
