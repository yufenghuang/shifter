#pragma once
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define EXPERT_FN __host__ __device__ inline
#else
#define EXPERT_FN inline
#endif

namespace shifter_native::expert_policy {
// Pure decisions. The caller owns the directory, barriers and copy engines.
EXPERT_FN bool newer(unsigned long long last, unsigned long long epoch, unsigned window) {
    return !window || (last && epoch >= last && epoch-last <= window);
}
EXPERT_FN unsigned observe(unsigned n, unsigned long long last, unsigned long long epoch, unsigned window) {
    if (last == epoch) return n;
    return newer(last,epoch,window) ? (n >= 8 ? 8 : n+1) : 1;
}
template<class T>
EXPERT_FN bool precedes(const T* counts, int id, int other) {
    return other < 0 || counts[id] > counts[other] || (counts[id] == counts[other] && id < other);
}
EXPERT_FN unsigned required(int policy, unsigned long long bytes) {
    return policy==2 ? 1 : (policy==3 && bytes>1572864 ? 3 : 2);
}
template<class Owners, class Stamps>
EXPERT_FN int victim(const Owners& owners, const Stamps& stamps, int slots,
                     unsigned long long epoch, unsigned long long cost,
                     unsigned long long spent, unsigned long long limit) {
    if (!cost || spent>limit || cost>limit-spent) return -1;
    int best=-1;
    for (int i=0;i<slots;++i) {
        if (owners[i]<0) return i;
        if (stamps[i]!=epoch && (best<0 || stamps[i]<stamps[best])) best=i;
    }
    return best;
}
// Select the lowest logical ID independent of the order of GPU atomics.
template<class Id>
EXPERT_FN int first_miss(const Id* ids, unsigned count, unsigned long long mask) {
    int key=-1;
    for (unsigned i=0;i<count && i<64;++i)
        if ((mask>>i & 1) && (key<0 || int(ids[i])<key)) key=int(ids[i]);
    return key;
}
// The owner of a route: the primary (its resident slots, or a staged copy) or an expert worker by index. Worker 0
// is the CPU worker.
inline constexpr unsigned kMaxWorkers = 4;
enum class Owner : unsigned char { resident, staged, cpu, worker1, worker2, worker3 };
EXPERT_FN Owner worker(unsigned index) { return Owner(unsigned(Owner::cpu) + index); }
EXPERT_FN bool is_worker(Owner owner) { return owner >= Owner::cpu; }
EXPERT_FN unsigned worker_index(Owner owner) { return unsigned(owner) - unsigned(Owner::cpu); }
// A miss goes to `miss_worker` when allowed (and, with `only`, when it is that expert), otherwise it is staged.
EXPERT_FN Owner assign(int slot, int id, bool allow_worker, int only=-1, unsigned miss_worker=0) {
    return slot>=0 ? Owner::resident :
        allow_worker && (only<0 || only==id) ? worker(miss_worker) : Owner::staged;
}
// Up to eight rows with eight routes per row. Duplicate IDs retain distinct
// output positions. The completion owner serializes updates after visibility.
struct Costs {
    unsigned long long launch, queue, project, transfer, resident, stage_join;
    EXPERT_FN bool prefer_cpu() const {
        if (!project || !stage_join || resident >= stage_join) return false;
        auto left=stage_join;
        if (launch>=left) return false;
        left-=launch;
        if (queue>=left) return false;
        left-=queue;
        if (project>=left) return false;
        return transfer < left-project;
    }
};
// The routes of one visit by owner. Every route has exactly one owner and completes once.
struct Window {
    using Mask=unsigned long long;
    Mask generation, active, staged, done;
    Mask workers[kMaxWorkers];
    // `host` misses go to worker 0, the other misses are staged.
    EXPERT_FN static Window partition(Mask seq, unsigned count, Mask misses, Mask host) {
        const Mask one[1]={host};
        return partition(seq,count,misses,one,1);
    }
    // `assigned[w]` misses go to worker w; the remaining misses are staged.
    EXPERT_FN static Window partition(Mask seq, unsigned count, Mask misses, const Mask* assigned, unsigned owners) {
        if (!count || count>64 || owners>kMaxWorkers) return {};
        Window w{seq, ~0ull>>(64-count), misses, 0, {}};
        for (unsigned i=0;i<owners;++i) {
            if ((assigned[i] & ~misses) || (assigned[i] & ~w.staged)) return {};
            w.workers[i]=assigned[i];
            w.staged&=~assigned[i];
        }
        return w;
    }
    EXPERT_FN Mask any_worker() const {
        Mask all=0;
        for (unsigned i=0;i<kMaxWorkers;++i) all|=workers[i];
        return all;
    }
    EXPERT_FN bool valid() const {
        Mask seen=staged;
        for (unsigned i=0;i<kMaxWorkers;++i) {
            if (workers[i] & seen) return false;
            seen|=workers[i];
        }
        return generation && !((seen|done) & ~active);
    }
    EXPERT_FN Mask owned(Owner owner) const {
        if (is_worker(owner)) return worker_index(owner)<kMaxWorkers ? workers[worker_index(owner)] : 0;
        return owner==Owner::staged ? staged : active&~(staged|any_worker());
    }
    EXPERT_FN bool complete(Mask seq, Owner owner, Mask routes) {
        if (!valid() || seq!=generation || !routes || (routes & ~owned(owner)) || (routes & done)) return false;
        done |= routes;
        return true;
    }
    EXPERT_FN bool ready() const { return valid() && active==done; }
};
}
#undef EXPERT_FN
