#pragma once
// One verification pass as the card runs it: every launch, copy and fill in the order issued, with its arguments and the bytes it
// reads and writes. Recorded by the engine (Gpu::capture_begin) so that the native execution core can run the
// same kernels on the same allocations. The host's state does not change when the list is run again: the pass is recorded with
// SHIFTER_VERIFY_REPEAT=1, under which it overwrites nothing that it reads.
#include "kernel.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace shifter_sycl {

struct Range {
    uintptr_t begin = 0, end = 0;
    bool write = false;          // also set where it is not known whether a binding is written
};

struct CapturedOp {
    enum class Kind { launch, copy, fill, barrier, other };
    Kind kind = Kind::launch;
    // launch: exactly one of the three. `pair` takes dispatches[0] and [1], `multi` all of them, else kernels[0] takes dispatches[0].
    std::vector<Kernel> kernels;     // the kernel of every dispatch
    FusedPair pair = nullptr;
    MultiKernel multi = nullptr;
    std::vector<Dispatch> dispatches;    // bindings and push point into the pass's storage; indirect set where the count is on the card
    std::string label;               // the pipelines; for `other`, what it is
    std::vector<Range> ranges;       // of the whole op
    std::vector<std::pair<std::uint32_t, std::uint32_t>> bound;      // of every dispatch: the bindings it may read or write, and those it may write
    bool complete = false;           // `ranges` covers everything the launch touches
    KernelAccess access;             // declared: what its kernels say of themselves (kernel.h); else empty
    bool declared = false;
    int layer = -1;                  // of a launch: the target layer it belongs to, the layer count after the last one, -1 before
    std::string reason;              // why `complete` is false
    const void* source = nullptr;    // copy
    void* destination = nullptr;     // copy, fill
    std::size_t bytes = 0;
    std::uint32_t word = 0;          // fill
};

// The access declarations of a launch's kernels (kernel.h), each with its own dispatch; true when every one is declared. Then `access`
// is the whole truth of the op, and its ranges join `ranges` (what a declaration names outside the bound views belongs there too).
// A count on the card is not declared: the declarations work from the group counts.
inline bool declare(CapturedOp& op) {
    if (op.kernels.empty() || op.kernels.size() != op.dispatches.size()) return false;
    KernelAccess all;
    for (std::size_t i = 0; i < op.kernels.size(); ++i) {
        KernelAccess one;
        if (op.dispatches[i].indirect || !access_of(op.kernels[i], op.dispatches[i], one)) return false;
        if (!i) all.shape = one.shape;
        else {      // several dispatches in one launch: their groups together, each limit the largest
            all.shape.groups += one.shape.groups;
            all.shape.threads = std::max(all.shape.threads, one.shape.threads);
            all.shape.slm = std::max(all.shape.slm, one.shape.slm);
            all.shape.registers = std::max(all.shape.registers, one.shape.registers);
            all.shape.barrier = all.shape.barrier || one.shape.barrier;
        }
        all.ranges.insert(all.ranges.end(), one.ranges.begin(), one.ranges.end());
    }
    for (const auto& r : all.ranges)
        if (r.at && r.bytes) {
            const auto at = reinterpret_cast<std::uintptr_t>(r.at);
            op.ranges.push_back({at, at + std::uintptr_t(r.bytes), r.access != native::Access::read});
        }
    op.access = std::move(all);
    op.declared = op.complete = true;
    op.reason.clear();
    return true;
}

// The experts' scratch is used again by every layer, so after a pass only the last router's record is left. The head of it (words
// 0..511) as each layer's router wrote it: copied behind ops[op] while the pass ran. A replay of a layer's expert launches without
// its router copies `words` back to `scratch` after that op; the whole list needs nothing of this.
struct RouterRecord {
    int layer = 0;                   // the routers of the pass counted from 0
    std::size_t op = 0;              // the router's op; its dispatch holds the layer's banks in bindings 0, 1, 2
    void* scratch = nullptr;
    std::array<std::uint32_t, 512> words{};
};

struct CapturedPass {
    int rows = 0;
    std::vector<CapturedOp> ops;
    std::deque<RouterRecord> routers;            // complete once the engine's queue was waited for
    // what the dispatches point into
    std::deque<std::array<View, 12>> views;
    std::deque<std::vector<std::byte>> payloads;     // constants, inline updates

    const std::byte* keep(const void* data, std::size_t size) {
        const auto* first = static_cast<const std::byte*>(data);
        return payloads.emplace_back(first, first + size).data();
    }
};

// Runs the list on an idle card and returns with every queue it used drained. `engine_queue` is the engine's in-order queue.
using Replayer = void (*)(sycl::queue& engine_queue, const CapturedPass&);

inline Replayer& replayer() {
    static Replayer registered = nullptr;    // none: the list is run as the engine ran it, in order on its queue
    return registered;
}
inline void set_replayer(Replayer r) { replayer() = r; }

}  // namespace shifter_sycl
