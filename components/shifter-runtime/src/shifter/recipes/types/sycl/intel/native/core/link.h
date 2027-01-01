#pragma once
// What a chained kernel is told (chain.h of the kernels: publish, enter). No SYCL in this header.
#include <cstdint>

namespace shifter_sycl::chain {
// Kernels take a copy, so every field is an argument of theirs: a new one moves the loads of all arguments (checked in the ISA: loads in flight at the end).
// A launch that may start before the launches it depends on have ended. A null link: an ordinary launch.
struct Link {
    std::uint32_t* arrived = nullptr;       // device word: every group of every link that signals adds 1, once, after its last write
    // Device word, sticky: a kernel's wait ended without its input. It is the word behind `arrived`, and `arrived` is 8-byte aligned:
    // a waiting kernel reads both in one access (linked.h enter), and gives up at once on any other layout.
    std::uint32_t* failed = nullptr;
    std::uint32_t target = 0;               // `arrived` once everything this launch depends on is there (wraps)
    std::uint32_t polls = 0;                // the wait ends after this many looks ...
    std::uint32_t ticks = 0;                // ... or after this many timestamp ticks, whichever comes first
    // When the kernel asks for its weights. Each kernel bounds these by itself and says which values it has.
    std::uint32_t stamp_groups = 0;         // measurement: `stamps` has room for so many groups; one beyond writes nothing
    // Ticks between two looks at `arrived` (linked.h: enter; 0: its default). kThere: whoever launched it has seen to it that the input is there (an edge),
    // so the kernel does not look at all; it still signals.
    std::uint32_t pause = 0;
    static constexpr std::uint32_t kThere = ~0u;
    // Is the launch in the chain's count? Not one that got its link for the clocks alone (`stamps`): it must neither wait nor signal. For the host, in front of
    // the choice of the kernel's form; no launch that is counted has these two values together (chain.h).
    bool counted() const { return !(pause == kThere && polls == 0); }
    // Bytes a thread asks for in front of the wait (or at a time); 0: its whole share. Or, from the plan (Work::early_chunk), these bits:
    std::uint32_t chunk = 0;
    static constexpr std::uint32_t kBehind = 1u << 31;      // nothing in front of the wait: the kernel asks for its weights behind it (comparison)
    static constexpr std::uint32_t kNextAsks = 1u << 30;    // the launch behind this one waits with its weights on their way: nothing to read ahead for it
    // Measurement only, else null: kStampWords words a work-group, written once at its end (linked.h: stamp). Set, the kernel runs in a compiled form
    // of its own; the ordinary linked form has no code for it.
    std::uint64_t* stamps = nullptr;
    // Test of a partial miss: about one in miss_every groups gives up at once, picked by the timestamp (0: off).
    std::uint32_t miss_every = 0;
};
// The card's clock at the first instruction of the group's thread 0, when its wait was over (0: it does not wait, or gave up), when all of its threads
// had passed their last store; 1 << 32 | thread 0's state register (its engine and core).
constexpr std::uint32_t kStampWords = 4;
}  // namespace shifter_sycl::chain
