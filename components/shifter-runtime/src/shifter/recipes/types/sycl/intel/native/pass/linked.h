#pragma once
// The device side of a link (the struct: core/link.h). A kernel that gets a link does, on every way out:
//
//   consumer   if (!enter(link, thread, slm_at)) { wait for its early loads; skip the body }   // before any read of another
//   producer   ... body ...; publish(link, it) or signal(link, thread);                        // launch's output and any write
//
// A kernel that does both signals also when its wait gave up (the count stays whole; the sticky word, stored in front of the
// count, says that the pass is to be dropped). A null Dispatch::link: the kernel is the ordinary one, compiled without any of this.
//
// The only wait is in enter(): one thread a group looks, at most kMaxPolls times and at most kMaxWaitTicks, with a pause that
// grows with the time waited; the others stand at the group barrier. Link::pause == kThere: no wait and no look. A consumer reads what a linked producer wrote PAST L1: nothing here invalidates.
// Loads in flight: a thread must not end before its loads have written their registers (wait for them on the give-up way).
#include "../core/link.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>

namespace shifter_sycl::chain {

constexpr std::uint32_t kMaxPolls = 128;            // compile-time bound of every loop below
constexpr std::uint32_t kMaxSpins = 4096;
// The longest wait whatever a link asks for: 21.4 us at 2.8 GHz, 50 us at the 1,200 MHz floor. The card's memory path stops for
// about 11 us every 904 ms; a shorter limit gave up there.
constexpr std::uint32_t kMaxWaitTicks = 60000;
// Ticks between two looks. The first kFastLooks come quickly whatever the launch is; then Link::pause, which the chain sets by the number of groups that look
// (pause_of), and never less than 1/32 of the time waited so far: a long wait ends at most about 3 % late, and kMaxPolls looks always outlast
// kMaxWaitTicks (32 looks to 32 x 256 ticks, then 65 at 1/32 more each). The periods follow Radiance's r4d_chain.h (Apache-2.0): fast at first, slower for grids
// that would load the counter's L2 line.
constexpr std::uint32_t kFastLooks = 8, kPauseFast = 128, kPauseUsual = 256, kPauseMost = 2048;
constexpr std::uint32_t kLateShift = 5;

namespace es = sycl::ext::intel::esimd;

// ---- consumer, ESIMD: every thread of the group calls it; all return the same. `slm_at`: 64 bytes of local memory, 64-byte
// aligned, that nothing uses in front of this call; behind it they are free again (two barriers).
// DROP: the polling thread drops its core's L1 once the input is there, in front of the barrier that releases the group: the group's threads are all on that core,
// so they read the producer's output with ordinary loads that share it, as the plain kernel does.
template <bool DROP = false>
SYCL_ESIMD_FUNCTION inline bool enter(const Link& link, std::uint32_t thread, std::uint32_t slm_at) {
    if (link.pause == Link::kThere) return true;               // the same in every thread of the launch
    if (thread == 0) {
        const auto look = [](const std::uint32_t* word) SYCL_ESIMD_FUNCTION {
            const es::simd<std::uint32_t, 1> seen = es::atomic_update<es::atomic_op::load, std::uint32_t, 1>(
                const_cast<std::uint32_t*>(word), es::simd<std::uint32_t, 1>(0u));
            return std::uint32_t(seen[0]);
        };
        // `arrived` (low half) and `failed` (high half) in one access. A producer that gave up has stored failed in front of its
        // fence and its count, so a value that holds that count also holds that store.
        const auto look_both = [](const std::uint32_t* word) SYCL_ESIMD_FUNCTION {
            const es::simd<std::uint64_t, 1> seen = es::atomic_update<es::atomic_op::load, std::uint64_t, 1>(
                reinterpret_cast<std::uint64_t*>(const_cast<std::uint32_t*>(word)), es::simd<std::uint32_t, 1>(0u));
            return std::uint64_t(seen[0]);
        };
        bool ready = false;
        std::uint32_t limit = link.polls < kMaxPolls ? link.polls : kMaxPolls;
        // test only (Link::miss_every). No message here: one more send moves the compiler's tokens under the loads in flight
        // A multiplicative hash and no division: a division is a call, which the check of the loads in flight cannot follow.
        if (link.miss_every &&
            (std::uint64_t(std::uint32_t(es::rdtsc() >> 4) * 2654435761u) * link.miss_every >> 32) == 0u) limit = 0;
        if (link.failed != link.arrived + 1) limit = 0;       // another layout: no look could be trusted
        const std::uint32_t bound = link.ticks < kMaxWaitTicks ? link.ticks : kMaxWaitTicks;
        std::uint32_t usual = link.pause ? link.pause : kPauseUsual;
        if (usual < kPauseFast) usual = kPauseFast;
        if (usual > kPauseMost) usual = kPauseMost;
        const std::uint64_t since = es::rdtsc();
        for (std::uint32_t n = 0; n < limit; ++n) {
            const std::uint64_t waited = es::rdtsc() - since;
            if (waited >= bound) break;
            const std::uint64_t seen = look_both(link.arrived);
            if (std::uint32_t(seen >> 32) != 0u) break;       // a producer gave up: nothing more to wait for
            if (std::int32_t(std::uint32_t(seen) - link.target) >= 0) { ready = true; break; }
            const std::uint32_t so_far = std::uint32_t(waited), left = bound - so_far;       // waited < bound
            std::uint32_t pause = n < kFastLooks ? kPauseFast : usual;
            if (pause < (so_far >> kLateShift)) pause = so_far >> kLateShift;
            if (pause > left) pause = left;
            const std::uint64_t from = es::rdtsc();
            for (std::uint32_t s = 0; s < kMaxSpins && es::rdtsc() - from < pause; ++s) {}
        }
        if (!ready && look(link.failed) == 0u) {
            // No store to host memory and no cache control here: the host copies the sticky word behind the pass.
            es::atomic_update<es::atomic_op::store, std::uint32_t, 1>(link.failed, es::simd<std::uint32_t, 1>(0u),
                                                                      es::simd<std::uint32_t, 1>(link.target | 1u));      // which wait it was
        }
        if constexpr (DROP)
            if (ready) es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
        es::slm_block_store<std::uint32_t, 16>(slm_at, es::simd<std::uint32_t, 16>(ready ? 1u : 0u));
        es::fence<es::memory_kind::local>();
    }
    es::barrier();
    const es::simd<std::uint32_t, 16> verdict = es::slm_block_load<std::uint32_t, 16>(slm_at);
    const std::uint32_t go = verdict[0];
    es::barrier();
    return go != 0u;
}

// enter(), and behind it every thread drops its core's L1, for itself: a linked producer's output may then be read with ordinary (L1-cached) loads, as behind
// enter_items(). What was prefetched into L1 in front of it is gone too: early weights go into registers or L2. The fence has to be waited for in front of the
// first such load; look for that in the machine code of the kernel.
SYCL_ESIMD_FUNCTION inline bool enter_fresh(const Link& link, std::uint32_t thread, std::uint32_t slm_at) {
    if (link.pause == Link::kThere) return true;               // held by an edge: the queue has seen to the caches
    const bool go = enter(link, thread, slm_at);
    es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
    return go;
}

// ---- producer, ESIMD: every thread of the group calls it, behind its last store. Every thread fences global memory, then the
// group barrier, then ONE thread adds (one fence for the group behind the barrier was measured to give stale reads).
// NOT RUN YET for ESIMD: the ISA has to show the fence's commit waited for in front of the barrier.
SYCL_ESIMD_FUNCTION inline void signal(const Link& link, std::uint32_t thread) {
    es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
    es::barrier();
    // A masked message, not a branch: the address is a kernel argument, which is a load too, and a thread that skipped the use of it
    // could end with that load in flight (seen in the ISA of the one-row up-mix).
    es::atomic_update<es::atomic_op::add, std::uint32_t, 1>(link.arrived, es::simd<std::uint32_t, 1>(0u), es::simd<std::uint32_t, 1>(1u),
                                                            es::simd_mask<1>(thread == 0 ? 1 : 0));
}

// ---- producer, SYCL: every work-item calls it, behind its last store (measured form).
// A producer without a clock form of its own (prepare_h512, gdn_output_rotate) gets here with `stamps` in a run with clocks: it writes its end into its own
// line, never behind its last one; the reader leaves out a line without a start. Else the branch is not taken: stamped() gives its kernel a link without
// stamps. It also stays because its look at the last argument is what waits for that argument's load; without it one way out of the prologue ends with the
// load in flight (seen in the ISA).
template<class Item> inline void publish(const Link& link, const Item& it) {
    if (link.stamps && it.get_local_linear_id() == 0 && it.get_group_linear_id() < link.stamp_groups)
        link.stamps[kStampWords * it.get_group_linear_id() + 2] =
            sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
    // Not group_barrier: with it the compiler keeps one global fence of GROUP scope and drops this one.
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    it.barrier(sycl::access::fence_space::local_space);
    if (it.get_local_linear_id() == 0) {
        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>
            arrived(*link.arrived);
        arrived.fetch_add(1u);
    }
}

// ---- consumer, SYCL: enter() for a kernel of work-items. Every item of the group calls it; all return the same. `verdict`: one word of local memory that
// nothing else uses. The bounds, the pauses, the give-up and the order of the two words are those of enter(). Behind it every thread drops its core's L1
// (each thread for itself), so what a linked producer wrote may be read with ordinary loads. NOT RUN YET.
template <class Item, class Local> inline bool enter_items(const Link& link, const Item& it, const Local& verdict) {
    if (link.pause == Link::kThere) return true;               // the same in every item of the launch
    using sycl::access::address_space;
    if (it.get_local_linear_id() == 0) {
        const auto clock = [] { return sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); };
        std::uint32_t limit = link.polls < kMaxPolls ? link.polls : kMaxPolls;
        if (link.miss_every && (std::uint64_t(std::uint32_t(clock() >> 4) * 2654435761u) * link.miss_every >> 32) == 0u) limit = 0;       // test only
        if (link.failed != link.arrived + 1) limit = 0;        // another layout: no look could be trusted
        const std::uint32_t bound = link.ticks < kMaxWaitTicks ? link.ticks : kMaxWaitTicks;
        std::uint32_t usual = link.pause ? link.pause : kPauseUsual;
        if (usual < kPauseFast) usual = kPauseFast;
        if (usual > kPauseMost) usual = kPauseMost;
        sycl::atomic_ref<std::uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device, address_space::global_space>
            both(*reinterpret_cast<std::uint64_t*>(link.arrived));
        bool ready = false;
        const std::uint64_t since = clock();
        for (std::uint32_t n = 0; n < limit; ++n) {
            const std::uint64_t waited = clock() - since;
            if (waited >= bound) break;
            const std::uint64_t seen = both.load();
            if (std::uint32_t(seen >> 32) != 0u) break;        // a producer gave up
            if (std::int32_t(std::uint32_t(seen) - link.target) >= 0) { ready = true; break; }
            const std::uint32_t so_far = std::uint32_t(waited), left = bound - so_far;       // waited < bound
            std::uint32_t pause = n < kFastLooks ? kPauseFast : usual;
            if (pause < (so_far >> kLateShift)) pause = so_far >> kLateShift;
            if (pause > left) pause = left;
            const std::uint64_t from = clock();
            for (std::uint32_t k = 0; k < kMaxSpins && clock() - from < pause; ++k) {}
        }
        if (!ready) {
            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, address_space::global_space> failed(*link.failed);
            if (failed.load() == 0u) failed.store(link.target | 1u);       // which wait it was
        }
        verdict[0] = ready ? 1u : 0u;
    }
    it.barrier(sycl::access::fence_space::local_space);
    const bool go = verdict[0] != 0u;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    return go;
}

// For the way out of a wait that gave up: a load whose value nobody needs there would still be in flight at the thread's end (rule 7; an empty asm statement
// is no use, the ISA showed the load unwaited). So the value is used: a word a sub-group into local memory. at: words 1 .. of `verdict`, 16 in all.
template <class T, class Item, class Local> inline void arrive(const T& value, const Item& it, const Local& verdict) {
    static_assert(sizeof(T) == 4);
    const auto sg = it.get_sub_group();
    const std::uint32_t all = sycl::reduce_over_group(sg, sycl::bit_cast<std::uint32_t>(value), sycl::bit_or<std::uint32_t>());
    if (sg.get_local_linear_id() == 0) verdict[1 + sg.get_group_linear_id() % 15] = all;
}

// ---- measurement (Link::stamps): the last thing every thread of a group does, on every way out, behind a barrier that all its threads reached after
// their last store. Only in kernels compiled for it. A masked message, not a branch, as in signal(): no thread skips the use of an argument.
// Where a thread runs: the first word of the state register, 1 << 32 set. (The runtime's query for it does not compile for this card.)
SYCL_ESIMD_FUNCTION inline std::uint64_t place_esimd() {
    es::simd<std::uint32_t, 1> state(0u);
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("mov (M1, 1) %0 %%sr0(0,0)<0;1,0>" : "=r"(state.data_ref()));
#endif
    return std::uint64_t(1) << 32 | std::uint32_t(state[0]);
}
inline std::uint64_t place_sycl() {
    std::uint32_t state = 0;
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("mov (M1_NM, 1) %0(0,0)<1> %%sr0(0,0)<0;1,0>" : "=rw"(state));
#endif
    return std::uint64_t(1) << 32 | state;
}
// A group's clocks up to there. Off: nothing at all, so that the forms without stamps stay the machine code they were.
template <bool ON> struct Clocked {
    SYCL_ESIMD_FUNCTION void start() {}
    SYCL_ESIMD_FUNCTION void ready() {}
    SYCL_ESIMD_FUNCTION void stamp(const Link&, std::uint32_t, std::uint32_t) const {}
};
template <> struct Clocked<true> {
    std::uint64_t started = 0, waited = 0;
    SYCL_ESIMD_FUNCTION void start() { started = es::rdtsc(); }
    SYCL_ESIMD_FUNCTION void ready() { waited = es::rdtsc(); }
    SYCL_ESIMD_FUNCTION void stamp(const Link& link, std::uint32_t group, std::uint32_t thread) const {
        es::simd<std::uint64_t, kStampWords> line;
        line[0] = started, line[1] = waited, line[2] = es::rdtsc(), line[3] = place_esimd();
        const bool room = group < link.stamp_groups;
        es::block_store<std::uint64_t, kStampWords>(link.stamps + std::size_t(room ? group : 0u) * kStampWords, line, es::simd_mask<1>(thread == 0 && room ? 1 : 0),
                                                    es::properties{es::alignment<8>});
    }
};

template <class Item> inline std::uint64_t now(const Item&) {      // SYCL kernels; the same counter as rdtsc, which the order form of a replay has to show
    return sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
}
// publish() and then the stamp: its barrier is the one a stamp needs. waited: the clock behind the wait; 0: no wait, or it gave up.
template <class Item> inline void stamped(const Link& link, const Item& it, std::uint64_t start, std::uint64_t waited = 0) {
    Link plain = link;
    plain.stamps = nullptr;
    publish(plain, it);
    const std::uint64_t end = now(it), place = place_sycl();
    const std::size_t group = it.get_group_linear_id();
    if (it.get_local_linear_id() == 0 && group < link.stamp_groups) {
        std::uint64_t* line = link.stamps + group * kStampWords;
        line[0] = start, line[1] = waited, line[2] = end, line[3] = place;
    }
}

// Measurement of a SYCL kernel that has nothing to do with a link (Work::clocked): parallel_for(range, timed<STAMPED>(d.link, body)). Off, it is `body` itself.
// Every work-item comes back from the body on every way out, so the barrier here is one that the whole group reaches, behind its last store.
template <class F> struct Timed {
    Link link;
    F body;
    [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<3> it) const {
        const std::uint64_t start = now(it);
        body(it);
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        it.barrier(sycl::access::fence_space::local_space);
        const std::uint64_t end = now(it), place = place_sycl();
        const std::size_t group = it.get_group_linear_id();
        if (it.get_local_linear_id() == 0 && group < link.stamp_groups) {
            std::uint64_t* line = link.stamps + group * kStampWords;
            line[0] = start, line[1] = 0, line[2] = end, line[3] = place;
        }
    }
};
template <bool ON, class F> auto timed(const Link* link, const F& body) {
    if constexpr (ON) return Timed<F>{*link, body};
    else return body;
}

// A kernel of sub-groups of 32 in its plain and its linked form (d.link: LINKED; d.link->stamps: STAMPED too, measurement). body(it): the kernel. Linked: the wait
// comes first; one that gave up skips the body; every group counts itself on every way out. The body may leave early where all items of the group do, or behind
// its last group barrier.
template <bool LINKED, bool STAMPED = false, class Body>
inline void linked_items(sycl::handler& h, const Link* link, const sycl::nd_range<3>& range, const Body& body) {
    if constexpr (LINKED) {
        const Link l = *link;
        sycl::local_accessor<std::uint32_t, 1> verdict(16, h);
        h.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            std::uint64_t started = 0, waited = 0;
            if constexpr (STAMPED) started = now(it);
            if (enter_items(l, it, verdict)) {
                if constexpr (STAMPED) waited = now(it);
                body(it);
            }
            if constexpr (STAMPED) stamped(l, it, started, waited);
            else publish(l, it);
        });
    } else {
        h.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] { body(it); });
    }
}
// The same with weights in front of the wait. early(it): what needs no input, one 4-byte value an item; body(it, weight): weight() is that value, and every item
// asks for it on every way through the body. Plain: weight() loads where the body asks.
template <bool LINKED, bool STAMPED = false, class Early, class Body>
inline void linked_items(sycl::handler& h, const Link* link, const sycl::nd_range<3>& range, const Early& early, const Body& body) {
    if constexpr (LINKED) {
        const Link l = *link;
        sycl::local_accessor<std::uint32_t, 1> verdict(16, h);
        h.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            std::uint64_t started = 0, waited = 0;
            if constexpr (STAMPED) started = now(it);
            auto value = early(it);
            if (enter_items(l, it, verdict)) {
                if constexpr (STAMPED) waited = now(it);
                body(it, [&] { return value; });
            } else arrive(value, it, verdict);
            if constexpr (STAMPED) stamped(l, it, started, waited);
            else publish(l, it);
        });
    } else {
        h.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] { body(it, [&] { return early(it); }); });
    }
}

}  // namespace shifter_sycl::chain
