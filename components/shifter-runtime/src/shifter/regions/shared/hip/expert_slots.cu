#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstdlib>
#include "shifter/kernels/hip/common/wait_limit.cuh"
#include "shifter/recipes/shared/hip/common/expert_policy.h"
#include "shifter/regions/shared/hip/expert_slots.h"
#include "shifter/regions/shared/hip/slot_map.cuh"

namespace shifter_native::cuda_slots {
namespace {

__global__ void count_routes_kernel(const std::int32_t* ids, int n, int experts, std::int32_t* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int e = ids[i];
        if (e >= 0 && e < experts) atomicAdd(counts + e, 1);
    }
}

constexpr int kChunkShift = 21;  // TieredBuffer::kChunk

template<bool Cache>
__global__ __launch_bounds__(256) void stage_routed_kernel(const StageLayer* layers, int layer, const std::int32_t* ids,
                                                           std::int32_t* counts, int experts, bool copies) {
    const StageLayer& l = layers[layer];
    const int i = blockIdx.x, e = ids[i];
    if (counts && blockIdx.y == 0 && threadIdx.x == 0 && e >= 0 && e < experts) atomicAdd(counts + e, 1);
    if (!copies || !l.host_chunks || e < 0 || e >= experts) return;
    const int slots = l.cache_quota ? *l.cache_quota : l.cache_slots;
    const int slot = Cache && slots ? e % slots : -1;
    bool cacheable = slot >= 0;
    for (int j = 0; j < i; ++j) {
        if (ids[j] == e) return;   // the first entry of an expert copies it
        if constexpr (Cache) cacheable &= slot < 0 || ids[j] % slots != slot;
    }
    auto* cached = cacheable ? l.cache + slot * l.cache_rank_stride : nullptr;
    const bool hit = cached && l.cache_keys[slot] == e;
    const long long step = 16LL * blockDim.x * gridDim.y;
    for (int p = 0; p < l.planes; ++p) {
        const StagePlane& plane = l.plane[p];
        const long long begin = e * plane.per_expert, end = begin + plane.per_expert;
        // Chunk by chunk: a resident chunk's part of the expert is skipped whole.
        for (long long first = begin; first < end;) {
            const long long chunk_end = min(end, ((first >> kChunkShift) + 1) << kChunkShift);
            if (!plane.resident[first >> kChunkShift])
                for (long long at = first + 16LL * (blockIdx.y * blockDim.x + threadIdx.x); at < chunk_end; at += step) {
                    const auto cache_at = plane.cache_offset + at - begin;
                    const auto* from = hit ? cached + cache_at : plane.host + at;
                    const auto value = *reinterpret_cast<const uint4*>(from);
                    *reinterpret_cast<uint4*>(plane.view + at) = value;
                    if constexpr (Cache)
                        if (cached && !hit) *reinterpret_cast<uint4*>(cached + cache_at) = value;
                }
            first = chunk_end;
        }
    }
}

__global__ void publish_expert_cache(const StageLayer* layers, int layer, const std::int32_t* ids, int count, int experts) {
    const auto& l = layers[layer];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !l.cache_slots || !l.host_chunks) return;
    const int expert = ids[i];
    if (expert < 0 || expert >= experts) return;
    const int slots = l.cache_quota ? *l.cache_quota : l.cache_slots;
    for (int j = 0; j < i; ++j) if (ids[j] == expert) return;
    unsigned long long host_bytes = 0;
    if (l.cache_stats) {
        for (int p = 0; p < l.planes; ++p) {
            const auto& plane = l.plane[p];
            const auto end = (expert + 1LL) * plane.per_expert;
            for (auto offset = expert * plane.per_expert; offset < end;) {
                const auto next = min(end, ((offset >> kChunkShift) + 1) << kChunkShift);
                if (!plane.resident[offset >> kChunkShift]) host_bytes += next - offset;
                offset = next;
            }
        }
        if (host_bytes) {
            const int previous = atomicExch(l.cache_seen + expert, 1);
            if ((!slots && previous) || previous == 2) atomicAdd(l.cache_stats, host_bytes);
        }
    }
    if (!slots) return;
    const int slot = expert % slots;
    for (int j = 0; j < i; ++j) if (ids[j] % slots == slot) return;
    const int old = l.cache_keys[slot];
    if (l.cache_stats) {
        if (old == expert) atomicAdd(l.cache_stats + 1, host_bytes);
        else if (old >= 0) atomicExch(l.cache_seen + old, 2);
    }
    l.cache_keys[slot] = expert;
}

} // namespace

namespace {
// The planners keep one thread and one shared word per expert, so they are compiled for a capacity: 256, 512 or 1,024
// experts (the most threads a block may have). A layer runs the smallest one that holds it.
template<int N> struct Capacity { static constexpr int value = N; };
template<class Launch>
void with_capacity(int experts, Launch&& launch) {
    if (experts <= 256) launch(Capacity<256>{});
    else if (experts <= 512) launch(Capacity<512>{});
    else launch(Capacity<kMaxSlotExperts>{});
}

// One token has only eight routes. Compact misses in lane order instead
// of initializing and scanning the 256-entry prefill histogram.
#if defined(__HIPCC__)
__global__ void plan_decode_slots(const ExpertSlotLayer* layers, int layer,
                                  const int* ids, int* counts, unsigned window) {
#if SHIFTER_HIP_CUDA_ARCH >= 800
    constexpr unsigned all = 0xffffffffu;
    const int lane = threadIdx.x;
    const auto& c = layers[layer];
    const int id = lane < 8 ? ids[lane] : -1;
    const bool valid = unsigned(id) < 256;
    const auto group = __match_any_sync(all,id);
    const bool first = valid && __ffs(group) == lane+1;
    const auto slot = first ? c.slot_of_expert[id] : -1;
    const unsigned epoch = c.clock[0]+1;
    const auto last = first ? c.heat_epoch[id] : 0;
    const auto prior = first ? unsigned(c.heat[id]) : 0;
    const auto missed = __ballot_sync(all, first && slot < 0);
    const auto hits = __ballot_sync(all, first && slot >= 0);
    const auto n = expert_policy::observe(prior,last,epoch,window);
    if (first) {
        if (counts) atomicAdd(counts+id,__popc(group));
        c.heat[id]=n;
        c.heat_epoch[id]=epoch;
        if (slot >= 0) c.stamp[slot]=epoch;
        else {
            const int rank = __popc(missed & ((1u<<lane)-1));
            c.jobs[1+2*rank]=id;
            c.jobs[2+2*rank]=-1;
        }
    }
    if (!lane) {
        c.clock[0]=epoch;
        c.jobs[0]=__popc(missed);
        if (c.stats) atomicAdd(c.stats,static_cast<unsigned long long>(__popc(hits)));
    }
    if (!missed) {
        if (!lane) c.jobs[17]=-1;
        return;
    }
    const int bytes = __reduce_add_sync(all, lane<c.plane_count && c.planes[lane].stage_plane>=0
        ? int(c.planes[lane].stride) : 0);
    // Same heat and lowest-id tie break as expert_policy::precedes.
    const unsigned best = __reduce_max_sync(all,
        first && slot<0 && n>=expert_policy::required(4,bytes) ? n*256u+255u-id : 0u);
    if (!lane) {
        c.jobs[17]=best ? 255-int(best&255) : -1;
        c.jobs[18]=bytes;
        c.jobs[19]=1;
    }
#endif
}
#endif

// Shared residency already owns cache admission at the token boundary. The
// width-one router emits eight distinct IDs, so the GPU needs only one warp to
// classify hits and form the same lowest-ID host assignment.
__global__ void plan_shared_width_one(const ExpertSlotLayer* layers, int layer, const int* ids,
                                       int experts, int* counts, bool split, bool cpu,
                                       assignment::Calibration cost, unsigned quotas) {
    const auto& cache = layers[layer];
    constexpr unsigned warp = 0xffffffffu;
    const unsigned lane = threadIdx.x;
    const int id = lane < 8 ? ids[lane] : -1;
    if (lane < 8 && experts >= 20) cache.jobs[kWidthOneRouteReport + lane] = id;
    const bool routed = id >= 0 && id < experts;
    const int slot = routed ? cache.slot_of_expert[id] : -1;
    const unsigned missed = __ballot_sync(warp, routed && slot < 0);
    const unsigned hits = __ballot_sync(warp, routed && slot >= 0);
    const int count = __popc(missed);
    int host_count = !cpu ? 0 : split ? int(assignment::cpu_count(cost, count, -1)) : count;
    if (cpu && split && quotas && count)
        host_count = min(count, int((quotas >> (4 * (count - 1))) & 15u));
    unsigned epoch = 0;
    if (!lane) {
        epoch = ++cache.clock[0];
        cache.jobs[0] = count;
        if (cache.stats) {
            if (hits) atomicAdd(cache.stats, static_cast<unsigned long long>(__popc(hits)));
            if (host_count) atomicAdd(cache.stats + 7, static_cast<unsigned long long>(host_count));
        }
    }
    epoch = __shfl_sync(warp, epoch, 0);
    int rank = 0;
    for (auto remaining = missed; remaining; remaining &= remaining - 1) {
        const int other = __shfl_sync(warp, id, __ffs(remaining) - 1);
        rank += other < id;
    }
    if (routed) {
        if (counts) atomicAdd(counts + id, 1);
        if (cache.transient_of_expert) cache.transient_of_expert[id] = -1;
        if (slot >= 0) cache.stamp[slot] = epoch;
        else {
            const int job = __popc(missed & ((1u << lane) - 1u));
            cache.jobs[1 + job * 2] = id;
            cache.jobs[2 + job * 2] = split && rank < host_count ? -2 : -1;
        }
    }
}

__device__ float heat_now(const ExpertSlotLayer& cache, int key, unsigned epoch) {
    namespace shared_rule = shifter_native::experts::policy;
    const auto age = epoch - cache.heat_epoch[key];
    return cache.policy.shared ? float(shared_rule::decayed(shared_rule::Heat(cache.heat[key]), age, cache.policy.rule))
                               : cache.heat[key] * __powf(cache.policy.heat_decay, float(age));
}

template<int N>
__global__ void plan_expert_slots(const ExpertSlotLayer* layers, int layer, const int* ids,
                                  int routes, int experts, int* counts, bool adaptive, int policy, unsigned window, unsigned* history, bool split, bool cpu, assignment::Calibration cost, unsigned quotas) {
    const auto& cache = layers[layer];
    const cuda_slots::Map map{cache.slot_of_expert, cache.expert_of_slot};
    const int tid = threadIdx.x, quota = *cache.quota;
    if (policy == 5 && routes == 8 && tid < 8 && experts >= 20)
        cache.jobs[kWidthOneRouteReport + tid] = ids[tid];
    __shared__ int uses[N], misses[N], empty[N], cold[N], warm[N];
    __shared__ float idle_heat[N];
    __shared__ int miss_count, empty_count, cold_count, warm_count, cpu_routes;
    __shared__ unsigned epoch;
    if (!tid) {
        miss_count = empty_count = cold_count = warm_count = 0;
        epoch = ++cache.clock[0];
        // X1 measured the useful recurrence horizon over four invocations.
        if (!policy && (epoch - 1) % 4 == 0) cache.clock[2] = 0;
    }
    uses[tid] = 0;
    __syncthreads();
    for (int route = tid; route < routes; route += blockDim.x) {
        const int key = ids[route];
        if (key >= 0 && key < experts) atomicAdd(uses + key, 1);
    }
    __syncthreads();
    const bool routed = tid < experts && uses[tid];
    const int unique = __syncthreads_count(routed);
    namespace shared_rule = shifter_native::experts::policy;
    const auto heat = [&](int key) { return heat_now(cache, key, epoch); };
    if (routed) {
        if (cache.transient_of_expert) cache.transient_of_expert[tid] = -1;
        if (counts) atomicAdd(counts + tid, uses[tid]);
        if (policy && policy < 5) {
            // Decode-only heat for the legacy device-side admission rules.
            const auto last = cache.heat_epoch[tid];
            cache.heat[tid] = expert_policy::observe(unsigned(cache.heat[tid]), last, epoch, window);
            cache.heat_epoch[tid] = epoch;
        } else if (!policy && adaptive) {
            // A routed expert needs one transfer regardless of its multiplicity in this call.
            cache.heat[tid] = heat(tid) + (cache.policy.shared ? float(shared_rule::kHeatOne) : 1.f);
            cache.heat_epoch[tid] = epoch;
        }
        const int slot = map.slot_of_key[tid];
        if (slot >= 0) cache.stamp[slot] = epoch;
        else misses[atomicAdd(&miss_count, 1)] = tid;
    }
    __syncthreads();
    if (policy) {
        // The CPU takes the `cpu_routes` lowest missed IDs, the rest stage. With a cost record the count comes from the
        // calibrated costs (assignment_cost.h) of this visit's misses; without one a split sends the lowest ID only.
        if (!tid) {
            cpu_routes = !cpu ? 0 : split ? int(assignment::cpu_count(cost, miss_count, -1)) : miss_count;
            if (cpu && split && quotas && miss_count && miss_count <= 8)
                cpu_routes = min(miss_count, int((quotas >> (4 * (miss_count - 1))) & 15u));
        }
        __syncthreads();
        split = split && cpu_routes > 0;
        cpu = cpu && cpu_routes > 0;
        const auto cpu_rank = [&](int id) {   // position of a missed ID in ascending order, independent of atomic order
            int rank = 0;
            for (int i = 0; i < miss_count; ++i) rank += misses[i] < id;
            return rank;
        };
        if (tid < miss_count) {
            cache.jobs[1 + 2*tid] = misses[tid];
            // -2 is a CPU-only job. The other selected misses use temporary staging alongside the CPU projection.
            cache.jobs[2 + 2*tid] = expert_policy::assign(-1, misses[tid], split && cpu_rank(misses[tid]) < cpu_routes) == expert_policy::Owner::cpu ? -2 : -1;
        }
        if (!tid) {
            cache.jobs[0] = miss_count;
            if (history) *history = unsigned(miss_count);   // the host reads it to open the CPU path next visit
            if (cpu && policy && cache.stats) {
                if (split) atomicAdd(cache.stats+7, static_cast<unsigned long long>(cpu_routes));
                else atomicAdd(cache.stats+7,static_cast<unsigned long long>(miss_count));
            }
            if (cache.stats) atomicAdd(cache.stats, static_cast<unsigned long long>(unique - miss_count));
            // Width one reserves two words beyond the eight route jobs.
            if (policy >= 2 && policy < 5) {
                int key = -1;
                long long bytes = 0;
                for (int i=0; i<cache.plane_count; ++i)
                    if (cache.planes[i].stage_plane >= 0) bytes += cache.planes[i].stride;
                const int threshold = expert_policy::required(policy, bytes);
                for (int i=0; i<miss_count; ++i) {
                    const int id = misses[i];
                    if (cache.heat[id] >= threshold && expert_policy::precedes(cache.heat, id, key)) key = id;
                }
                cache.jobs[17] = key;
                cache.jobs[18] = int(bytes);
                if (policy==4) {
                    cache.jobs[19] = !cpu || (split && !(key >= 0 && cpu_rank(key) < cpu_routes));
                }
            }
        }
        return;
    }
    if (cache.policy.shared && adaptive) {
        // Most layers have no miss and nothing to decide.
        if (!miss_count) {
            if (!tid) {
                cache.jobs[0] = 0;
                if (cache.stats) atomicAdd(cache.stats, static_cast<unsigned long long>(unique));
            }
            return;
        }
        // The shared rule (experts/policy.h): order the misses and the idle slots, then pair them. The ranks do not depend
        // on the order in which the threads arrived. `idle_key` is in shared memory because every thread reads all of it.
        int* const idle_key = warm;
        __shared__ unsigned idle_age[N];
        const bool open = tid < quota && map.key_of_slot[tid] < 0;
        const int owner = tid < quota && !open ? map.key_of_slot[tid] : -1;
        const bool idle = owner >= 0 && !uses[owner];
        if (open) empty[atomicAdd(&empty_count, 1)] = tid;
        if (idle) cold[atomicAdd(&cold_count, 1)] = tid;
        __syncthreads();
        const int key = tid < miss_count ? misses[tid] : -1;
        const int slot = tid < cold_count ? cold[tid] : -1, vacant = tid < empty_count ? empty[tid] : -1;
        if (slot >= 0) {
            idle_key[tid] = map.key_of_slot[slot];
            idle_heat[tid] = heat(idle_key[tid]);
            idle_age[tid] = epoch - cache.heat_epoch[idle_key[tid]];
        }
        __syncthreads();
        int miss_rank = 0, slot_rank = 0, empty_rank = 0;
        if (key >= 0) for (int i = 0; i < miss_count; ++i)
            miss_rank += shared_rule::hotter({shared_rule::Heat(cache.heat[misses[i]]), 0, misses[i]}, {shared_rule::Heat(cache.heat[key]), 0, key});
        if (slot >= 0) for (int i = 0; i < cold_count; ++i)
            slot_rank += shared_rule::colder({shared_rule::Heat(idle_heat[i]), idle_age[i], idle_key[i]},
                                             {shared_rule::Heat(idle_heat[tid]), idle_age[tid], idle_key[tid]});
        if (vacant >= 0) for (int i = 0; i < empty_count; ++i) empty_rank += empty[i] < vacant;
        const float mine = slot >= 0 ? idle_heat[tid] : 0.f;
        __syncthreads();
        if (key >= 0) misses[miss_rank] = key;
        if (slot >= 0) { cold[slot_rank] = slot; idle_heat[slot_rank] = mine; }
        if (vacant >= 0) empty[empty_rank] = vacant;
        __syncthreads();
        if (tid < miss_count) {
            const int in = misses[tid], pair = tid - empty_count, before = map.slot_of_key[in];
            int to = tid < empty_count ? empty[tid] : pair < cold_count ? cold[pair] : -1;
            if (to >= 0 && pair >= 0 && !(cache.staging_lent && *cache.staging_lent) && !shared_rule::admits(shared_rule::Heat(cache.heat[in]), shared_rule::Heat(idle_heat[pair]),
                    shared_rule::Heat(cache.promotion_cost * float(shared_rule::kHeatOne)), cache.policy.rule)) to = -1;
            if (to >= 0) {
                map.retire(to, true);
                map.bind(in, to);
                cache.stamp[to] = epoch;
            }
            cache.jobs[1 + 2 * tid] = in;
            cache.jobs[2 + 2 * tid] = to;
            if (cache.stats && before == cuda_slots::evicted) atomicAdd(cache.stats + 3, 1ull);
        }
        if (!tid) {
            cache.jobs[0] = miss_count;
            if (cache.stats) atomicAdd(cache.stats, static_cast<unsigned long long>(unique - miss_count));
        }
        return;
    }
    if (tid < quota && miss_count) {
        const int slot = (tid + cache.clock[1]) % quota;
        const int key = map.key_of_slot[slot];
        // Protect every hit before assigning a victim. An empty slot is always
        // available; fixed placement only fills empty slots.
        if (key < 0)
            empty[atomicAdd(&empty_count, 1)] = slot;
        else if (adaptive && !uses[key] && epoch - cache.stamp[slot] > 1)
            cold[atomicAdd(&cold_count, 1)] = slot;
        else if (adaptive && !uses[key])
            warm[atomicAdd(&warm_count, 1)] = slot;
    }
    __syncthreads();
    if (tid < miss_count) {
        const int key = misses[tid];
        const int before = map.slot_of_key[key];
        const int after_empty = tid - empty_count;
        int slot = tid < empty_count ? empty[tid] : after_empty < cold_count ? cold[after_empty]
            : after_empty < cold_count + warm_count ? warm[after_empty - cold_count] : -1;
        if (slot >= 0 && tid >= empty_count && !(cache.staging_lent && *cache.staging_lent)) {
            // Misses already owe a host copy. A promotion additionally copies
            // device-resident metadata and gives up the victim's expected reuse.
            const float repeat = cache.heat[key] - 1.f;
            if (repeat <= heat(map.key_of_slot[slot]) + cache.promotion_cost ||
                atomicAdd(cache.clock + 2, 1u) >= cache.policy.replacement_limit) slot = -1;
        }
        if (slot >= 0) {
            map.retire(slot, true);
            map.bind(key, slot);
            cache.stamp[slot] = epoch;
        }
        cache.jobs[1 + 2 * tid] = key;
        cache.jobs[2 + 2 * tid] = slot;
        if (cache.stats && before == cuda_slots::evicted) atomicAdd(cache.stats + 3, 1ull);
    }
    if (!tid) {
        cache.jobs[0] = miss_count;
        if (quota) cache.clock[1] = (cache.clock[1] + miss_count) % quota;
        if (cache.stats) {
            atomicAdd(cache.stats, static_cast<unsigned long long>(unique - miss_count));
        }
    }
}

// One thread's share of a copy from mapped host memory: 16 bytes every `step`, from `first` to `last`. A read over PCIe
// takes about a microsecond, so the reads in flight decide the rate: 1,024 threads with one read each moved a single
// expert at 17 GB/s on a 55 GB/s link. Each thread therefore keeps eight in flight.
__device__ __forceinline__ void copy_host_words(unsigned char* destination, const unsigned char* source,
                                                long long first, long long last, long long step) {
    constexpr int kInFlight = 8;
    auto offset = first;
    for (; offset + (kInFlight - 1) * step < last; offset += kInFlight * step) {
        uint4 words[kInFlight];
#pragma unroll
        for (int i = 0; i < kInFlight; ++i) words[i] = *reinterpret_cast<const uint4*>(source + offset + i * step);
#pragma unroll
        for (int i = 0; i < kInFlight; ++i) *reinterpret_cast<uint4*>(destination + offset + i * step) = words[i];
    }
    for (; offset < last; offset += step)
        *reinterpret_cast<uint4*>(destination + offset) = *reinterpret_cast<const uint4*>(source + offset);
}

__device__ void copy_expert_slot(const ExpertSlotLayer& cache, const StageLayer* stage,
                                 int key, int slot, bool recycle = false) {
    const long long thread = 16LL * (blockIdx.y * blockDim.x + threadIdx.x);
    const long long step = 16LL * blockDim.x * gridDim.y;
    for (int p = 0; p < cache.plane_count; ++p) {
        const auto& operand = cache.planes[p];
        const auto base = key * operand.stride;
        const auto* source = recycle && operand.stage_plane>=0
            ? stage->plane[operand.stage_plane].view+base
            : operand.host_of ? operand.host_of[key] : operand.source+base;
        if (slot >= 0) {
            if (!source) continue;   // an expert without a RAM block is never staged by the device
            if (!thread && cache.stats && operand.stage_plane >= 0)
                atomicAdd(cache.stats + (recycle ? 8 : 4), static_cast<unsigned long long>(operand.stride));
            auto* destination = operand.slots + slot * operand.stride;
            copy_host_words(destination, source, thread, operand.stride, step);
        } else if (stage && operand.stage_plane >= 0) {
            const auto& plane = stage->plane[operand.stage_plane];
            const auto end = base + operand.stride;
            if (plane.host_of) {
                // The RAM-limited store: the expert's block in the pool (null: the host stages it from the file).
                const auto* block = plane.host_of[key];
                if (!block) continue;
                if (!thread && cache.stats) atomicAdd(cache.stats + 5, static_cast<unsigned long long>(operand.stride));
                copy_host_words(plane.view + base, block, thread, operand.stride, step);
                continue;
            }
            for (auto first = base; first < end;) {
                const auto last = min(end, ((first >> kChunkShift) + 1) << kChunkShift);
                if (!thread && cache.stats && !plane.resident[first >> kChunkShift])
                    atomicAdd(cache.stats + 5, static_cast<unsigned long long>(last - first));
                if (!plane.resident[first >> kChunkShift])
                    copy_host_words(plane.view, plane.host, first + thread, last, step);
                first = last;
            }
        }
    }
}

__global__ void fill_expert_slots(const ExpertSlotLayer* layers, const StageLayer* stages, int layer, bool stage_fallbacks) {
    const auto& cache = layers[layer];
    if (blockIdx.x >= cache.jobs[0]) return;
    const int key = cache.jobs[1 + blockIdx.x * 2], slot = cache.jobs[2 + blockIdx.x * 2];
    if (cache.transient_of_expert && slot == -1 && stage_fallbacks) {
        const long long thread = 16LL * (blockIdx.y * blockDim.x + threadIdx.x);
        const long long step = 16LL * blockDim.x * gridDim.y;
        for (int p = 0; p < cache.plane_count; ++p) {
            const auto& plane = cache.planes[p];
            const auto* source = plane.source + key * plane.stride;
            auto* destination = plane.transient + blockIdx.x * plane.stride;
            if (!thread && cache.stats && plane.stage_plane >= 0)
                atomicAdd(cache.stats + 5, static_cast<unsigned long long>(plane.stride));
            copy_host_words(destination, source, thread, plane.stride, step);
        }
        if (!thread) cache.transient_of_expert[key] = int(blockIdx.x);
    } else if (slot >= 0 || (stage_fallbacks && slot != -2))
        copy_expert_slot(cache, stages ? stages + layer : nullptr, key, slot);
    if (cache.stats && !blockIdx.y && !threadIdx.x)
        atomicAdd(cache.stats + (slot >= 0 ? 1 : 2), 1ull);
}

// Build the selection once. All copy CTAs reuse it across the weight planes.
template<int N> struct SelectionWords { unsigned mask[N / 32]; };

template<int N>
__global__ void mark_selected_experts(const int* ids, int routes, int experts, unsigned* selected,
                                      SelectionWords<N> staged) {
    __shared__ unsigned mask[N / 32];
    const int lane = threadIdx.x;
    if (lane < N / 32) mask[lane] = 0;
    __syncthreads();
    for (int i = lane; i < routes; i += blockDim.x) {
        const unsigned id = ids[i];
        if (id < unsigned(experts)) atomicOr(mask + id / 32, 1u << (id % 32));
    }
    __syncthreads();
    if (lane < (experts + 31) / 32) selected[lane] = mask[lane] & ~staged.mask[lane];
}

__global__ void stage_selected_weights(const ExpertSlotLayer* layers, const StageLayer* stages,
                                       int layer, const unsigned* selected) {
    const auto& cache = layers[layer];
    const int id = blockIdx.x;
    if ((selected[id / 32] & (1u << (id % 32))) && cache.slot_of_expert[id] < 0)
        copy_expert_slot(cache, stages + layer, id, -1);
}

template<int N>
__global__ void stage_predicted_weights(const ExpertSlotLayer* layers, const StageLayer* stages,
                                        int layer, SelectionWords<N> selected) {
    const auto& cache = layers[layer];
    const int id = blockIdx.x;
    if ((selected.mask[id / 32] & (1u << (id % 32))) && cache.slot_of_expert[id] < 0)
        copy_expert_slot(cache, stages + layer, id, -1);
}

__global__ void stage_missing_slot_weights(const ExpertSlotLayer* layers, const StageLayer* stages, int layer) {
    const auto& cache = layers[layer];
    if (cache.slot_of_expert[blockIdx.x] < 0)
        copy_expert_slot(cache, stages ? stages + layer : nullptr, blockIdx.x, -1);
}

// The wide path has already staged every nonresident expert. Keep frequent
// prompt experts before this layer's staging pool is reused by the next pair.
template<int N>
__global__ void select_prompt_experts(const ExpertSlotLayer* layers, int layer,
                                      const int* ids, int routes, int experts) {
    const auto& c = layers[layer];
    const int key = threadIdx.x, quota = *c.quota;
    __shared__ int freq[N], targets[N], vacancies[N];
    freq[key] = 0;
    __syncthreads();
    for (int i = key; i < routes; i += N) {
        int id = ids[i];
        if (unsigned(id) < unsigned(experts)) atomicAdd(freq + id, 1);
    }
    __syncthreads();
    if (key < experts) {
        int rank = 0;
        for (int i = 0; i < experts; ++i)
            rank += expert_policy::precedes(freq, i, key);
        targets[rank] = key;
    }
    __syncthreads();
    // One warp leader computes a deterministic list of disjoint replacements.
    if (key == 0) {
        int n = 0, vacancies_count = 0;
        const Map map{c.slot_of_expert, c.expert_of_slot};
        for (int rank = quota; rank < experts; ++rank) {
            const int slot = map.slot_of_key[targets[rank]];
            if (slot >= 0) vacancies[vacancies_count++] = slot;
        }
        for (int slot = 0; slot < quota; ++slot)
            if (map.key_of_slot[slot] < 0) vacancies[vacancies_count++] = slot;
        for (int rank = 0; rank < quota; ++rank) {
            const int id = targets[rank];
            if (!freq[id] || map.slot_of_key[id] >= 0) continue;
            const int slot = vacancies[--vacancies_count];
            map.retire(slot, false);
            map.bind(id, slot);
            c.jobs[1 + 2*n] = id;
            c.jobs[2 + 2*n] = slot;
            ++n;
        }
        c.jobs[0] = n;
    }
}

__global__ void retain_prompt_experts(const ExpertSlotLayer* layers, const StageLayer* stages, int layer) {
    const auto& c = layers[layer];
    if (blockIdx.x >= c.jobs[0]) return;
    const int id = c.jobs[1 + 2*blockIdx.x], slot = c.jobs[2 + 2*blockIdx.x];
    for (int i = 0; i < c.plane_count; ++i) {
        const auto& p = c.planes[i];
        const auto* source = p.stage_plane < 0 ? p.source : stages[layer].plane[p.stage_plane].view;
        for (long long j = 16LL * (blockIdx.y * blockDim.x + threadIdx.x); j < p.stride;
             j += 16LL * blockDim.x * gridDim.y)
            *reinterpret_cast<uint4*>(p.slots + slot * p.stride + j) =
                *reinterpret_cast<const uint4*>(source + id * p.stride + j);
    }
}

__global__ void seed_slot_weights(const ExpertSlotLayer* layers, const StageLayer* stages) {
    const int layer = blockIdx.z, slot = blockIdx.x;
    const auto& cache = layers[layer];
    const int key = cache.expert_of_slot[slot];
    if (key >= 0) copy_expert_slot(cache, stages ? stages + layer : nullptr, key, slot);
}

__global__ void lend_layer_slots(const int* shared, int* live, int layers) {
    for (int layer = threadIdx.x; layer < layers; layer += blockDim.x) live[layer] = shared[layer];
    if (!threadIdx.x) live[3 * layers] = 1;
}

// A layer's hottest experts keep their slots: those in lent slots change places with colder ones in the layer's own.
template<int N>
__global__ void plan_slot_return(const ExpertSlotLayer* layers, int* live, const int* own, const int* shared) {
    const auto& cache = layers[blockIdx.x];
    const int tid = threadIdx.x, mine = own[blockIdx.x], slots = shared[blockIdx.x];
    if (!tid) live[blockIdx.x] = mine;
    if (!tid && !blockIdx.x) live[3 * gridDim.x] = 0;
    if (!cache.plane_count) return;
    const cuda_slots::Map map{cache.slot_of_expert, cache.expert_of_slot};
    __shared__ float heat[N];
    __shared__ unsigned age[N];
    __shared__ bool leaves[N];      // a hot expert in a lent slot, or a colder one in an own slot
    __shared__ int from[N], to[N];
    __shared__ int moves;
    const int key = tid < slots ? map.key_of_slot[tid] : -1;
    heat[tid] = key < 0 ? -1.f : heat_now(cache, key, cache.clock[0]);
    age[tid] = key < 0 ? 0 : cache.clock[0] - cache.heat_epoch[key];
    if (!tid) moves = 0;
    __syncthreads();
    int rank = 0;
    if (tid < slots) for (int i = 0; i < slots; ++i) rank += heat[i] != heat[tid] ? heat[i] > heat[tid] : age[i] != age[tid] ? age[i] < age[tid] : i < tid;
    leaves[tid] = tid < slots && (tid < mine ? rank >= mine : key >= 0 && rank < mine);
    __syncthreads();
    if (leaves[tid]) {
        int place = 0;
        for (int i = tid < mine ? 0 : mine; i < tid; ++i) place += leaves[i];
        (tid < mine ? to : from)[place] = tid;
        if (tid >= mine) atomicAdd(&moves, 1);
    }
    __syncthreads();
    if (tid < moves) {
        const int moved = map.key_of_slot[from[tid]];
        map.retire(to[tid], true);
        map.bind(moved, to[tid]);
        map.key_of_slot[from[tid]] = cuda_slots::missing;
        cache.stamp[to[tid]] = cache.stamp[from[tid]];
        cache.jobs[1 + 2 * tid] = from[tid];
        cache.jobs[2 + 2 * tid] = to[tid];
    }
    if (!tid) cache.jobs[0] = moves;
    __syncthreads();
    if (tid >= mine && tid < slots) {
        map.retire(tid, true);
        map.key_of_slot[tid] = cuda_slots::missing;
    }
}

__global__ void move_slots(const ExpertSlotLayer* layers) {
    const auto& cache = layers[blockIdx.z];
    if (!cache.plane_count || int(blockIdx.x) >= cache.jobs[0]) return;
    const int from = cache.jobs[1 + 2 * blockIdx.x], to = cache.jobs[2 + 2 * blockIdx.x];
    const long long thread = 16LL * (blockIdx.y * blockDim.x + threadIdx.x), step = 16LL * blockDim.x * gridDim.y;
    for (int p = 0; p < cache.plane_count; ++p) {
        const auto& plane = cache.planes[p];
        copy_host_words(plane.slots + to * plane.stride, plane.slots + from * plane.stride, thread, plane.stride, step);
    }
}
}  // namespace

hipError_t lend_slots(int* live, const int* shared, int layers, hipStream_t stream) {
    lend_layer_slots<<<1, 128, 0, stream>>>(shared, live, layers);
    return hipGetLastError();
}

hipError_t take_back_slots(const ExpertSlotLayer* cache, int* live, const int* own, const int* shared, int layers, int experts,
                            int most, hipStream_t stream) {
    if (experts < 1 || experts > kMaxSlotExperts) return hipErrorInvalidValue;
    with_capacity(experts, [&](auto capacity) {
        constexpr int N = decltype(capacity)::value;
        plan_slot_return<N><<<layers, N, 0, stream>>>(cache, live, own, shared);
    });
    if (const auto error = hipGetLastError(); error != hipSuccess || most < 1) return error;
    move_slots<<<dim3(most, 8, layers), 128, 0, stream>>>(cache);
    return hipGetLastError();
}

// The routes among `missed` that the planner gave to the CPU worker (job -2); the lowest missed ID without a planner.
__device__ unsigned cpu_routes_mask(const ExpertSlotLayer* layer, const int* ids, unsigned missed) {
    unsigned mask = 0;
    if (!layer) {
        const int first = expert_policy::first_miss(ids, 8, missed);
        for (int i = 0; i < 8; ++i) if ((missed >> i & 1) && ids[i] == first) mask |= 1u << i;
        return mask;
    }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; (missed >> i & 1) && j < layer->jobs[0]; ++j)
            if (layer->jobs[1 + 2*j] == ids[i] && layer->jobs[2 + 2*j] == -2) mask |= 1u << i;
    return mask;
}

__global__ void write_expert_misses(ExpertMissRequest* request, const int* ids, const int* slots,
                                     const std::uint16_t* activation, ExpertMissRequest* host, bool split, const ExpertSlotLayer* layer) {
    __shared__ unsigned needed;
    if (threadIdx.x == 0) {
        unsigned mask = 0;
        for (unsigned path = 0; path < 8; ++path) {
            const auto expert = ids[path];
            request->routes[path] = expert;
            if (slots[expert] < 0) mask |= 1u << path;
        }
        request->all_misses = mask;
        if (host) host->all_misses = mask;
        if (split && mask) mask = cpu_routes_mask(layer, ids, mask);
        request->mask = mask;
        if (host) {
            host->mask = mask;
            if (mask) for (int i=0; i<8; ++i) host->routes[i] = ids[i];
        }
        needed = mask;
    }
    if (host) {
        __syncthreads();
        if (!needed) return;
        request = host;
    }
    for (unsigned column = threadIdx.x; column < 2048; column += blockDim.x)
        request->activation[column] = activation[column];
}

hipError_t export_expert_misses(ExpertMissRequest* request, const int* ids, const int* slots,
                                 const void* activation, hipStream_t stream, ExpertMissRequest* host, bool split, const ExpertSlotLayer* layer) {
    write_expert_misses<<<1, 128, 0, stream>>>(request, ids, slots,
        static_cast<const std::uint16_t*>(activation), host, split, layer);
    return hipGetLastError();
}

hipError_t resolve_expert_slots(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                                const int* ids, int routes, int experts, int* counts,
                                bool adaptive, hipStream_t stream, bool stage_fallbacks, int policy, unsigned window,
                                unsigned* history, bool split, const assignment::Calibration& cost, bool warp_slots) {
    if (policy >= 2 && (routes != 8 || experts < 10)) return hipErrorInvalidValue;
    if (routes < 1 || experts < 1 || experts > kMaxSlotExperts) return hipErrorInvalidValue;
    if (stage_fallbacks && policy == 4 && experts == 256 && !history && !split && warp_slots)
        plan_decode_slots<<<1,32,0,stream>>>(cache,layer,ids,counts,window);
    else {
        const char* table = split && routes == 8 ? std::getenv("SHIFTER_CUDA_QUOTAS") : nullptr;
        const unsigned quotas = table ? unsigned(std::strtoul(table, nullptr, 10)) : 0;
        if (policy == 5 && routes == 8 && !history &&
            (std::getenv("SHIFTER_CUDA_COMPACT_DECODE") || std::getenv("SHIFTER_CUDA_FAST_WIDTH_ONE")))
            plan_shared_width_one<<<1, 32, 0, stream>>>(cache, layer, ids, experts, counts, split, !stage_fallbacks, cost, quotas);
        else
            with_capacity(experts, [&](auto capacity) {
                constexpr int N = decltype(capacity)::value;
                plan_expert_slots<N><<<1, N, 0, stream>>>(cache, layer, ids, routes, experts, counts, adaptive, policy, window, history, split,
                    !stage_fallbacks, cost, quotas);
            });
    }
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    if (split) return hipSuccess;  // Export the CPU job before staging the remainder.
    // The copy kernel completes before either MoE projection reads the mapping.
    fill_expert_slots<<<dim3(min(routes, experts), 16), 128, 0, stream>>>(cache, stage, layer, stage_fallbacks);
    return hipGetLastError();
}

hipError_t stage_other_misses(const ExpertSlotLayer* cache, const StageLayer* stage, int layer, hipStream_t stream) {
    fill_expert_slots<<<dim3(8,16),128,0,stream>>>(cache,stage,layer,true);
    return hipGetLastError();
}

// Only eager replay uses this side stream. The main stream has finished reading
// this layer, and won't reuse its directory until the token boundary.
__global__ void promote_one(const ExpertSlotLayer* layers, int layer, unsigned budget, const StageLayer* stages) {
    const auto& c = layers[layer];
    const int key = c.jobs[17];
    if (!layer && !threadIdx.x) c.stats[6] = 0;
    if (key < 0) return;
    __shared__ int victim;
    if (!threadIdx.x) {
        victim = expert_policy::victim(c.expert_of_slot, c.stamp,
            *c.quota, c.clock[0], c.jobs[18], c.stats[6], budget);
    }
    __syncthreads();
    if (victim < 0) return;
    copy_expert_slot(c, stages ? stages+layer : nullptr, key, victim, stages && c.jobs[19]);
    __syncthreads();
    if (!threadIdx.x) {
        const Map map{c.slot_of_expert, c.expert_of_slot};
        map.retire(victim, true);
        map.bind(key, victim);
        c.stamp[victim] = c.clock[0];
        c.stats[6] += c.jobs[18];
    }
}

hipError_t promote_after_join(const ExpertSlotLayer* cache, int layer, unsigned budget, hipStream_t stream, const StageLayer* stages) {
    promote_one<<<1,256,0,stream>>>(cache, layer, budget, stages);
    return hipGetLastError();
}

hipError_t stage_selected_slots(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                                 int experts, const int* ids, int routes, unsigned* selected, hipStream_t stream,
                                 const ExpertSelection& staged) {
    if (experts < 1 || experts > kMaxSlotExperts || routes < 1 || !selected) return hipErrorInvalidValue;
    with_capacity(experts, [&](auto capacity) {
        constexpr int N = decltype(capacity)::value;
        SelectionWords<N> words{};
        std::copy_n(staged.begin(), N / 32, words.mask);
        mark_selected_experts<N><<<1, N, 0, stream>>>(ids, routes, experts, selected, words);
    });
    if (auto err = hipGetLastError(); err != hipSuccess) return err;
    stage_selected_weights<<<dim3(experts, 8), 128, 0, stream>>>(cache, stage, layer, selected);
    return hipGetLastError();
}

hipError_t stage_prefill_prediction(const ExpertSlotLayer* cache, const StageLayer* stage, int layer, int experts,
                                    const ExpertSelection& prediction, hipStream_t stream) {
    if (experts < 1 || experts > kMaxSlotExperts) return hipErrorInvalidValue;
    with_capacity(experts, [&](auto capacity) {
        constexpr int N = decltype(capacity)::value;
        SelectionWords<N> words{};
        std::copy_n(prediction.begin(), N / 32, words.mask);
        stage_predicted_weights<N><<<dim3(experts, 8), 128, 0, stream>>>(cache, stage, layer, words);
    });
    return hipGetLastError();
}

hipError_t stage_slot_layer(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                            int experts, hipStream_t stream) {
    stage_missing_slot_weights<<<dim3(experts, 8), 128, 0, stream>>>(cache, stage, layer);
    return hipGetLastError();
}

hipError_t retain_prefill_experts(const ExpertSlotLayer* cache, const StageLayer* stage,
                                  int layer, const int* ids, int routes, int experts, hipStream_t stream) {
    if (!cache || !stage || experts < 1 || experts > kMaxSlotExperts) return hipErrorInvalidValue;
    with_capacity(experts, [&](auto capacity) {
        constexpr int N = decltype(capacity)::value;
        select_prompt_experts<N><<<1,N,0,stream>>>(cache, layer, ids, routes, experts);
    });
    if (auto err = hipGetLastError(); err != hipSuccess) return err;
    retain_prompt_experts<<<dim3(experts, 16),128,0,stream>>>(cache, stage, layer);
    return hipGetLastError();
}

hipError_t seed_slot_layers(const ExpertSlotLayer* cache, const StageLayer* stage,
                             int layers, int quota, hipStream_t stream) {
    if (quota <= 0) return hipSuccess;
    seed_slot_weights<<<dim3(quota, 8, layers), 128, 0, stream>>>(cache, stage);
    return hipGetLastError();
}

hipError_t stage_experts(const StageLayer* layers, int layer, const std::int32_t* ids, int n,
                          hipStream_t stream, std::int32_t* counts, int experts, bool copies, bool persistent) {
    if (n <= 0) return hipSuccess;
    if (persistent && copies) {
        stage_routed_kernel<true><<<dim3(n, 8), 256, 0, stream>>>(layers, layer, ids, counts, experts, true);
        if (const auto error = hipGetLastError(); error != hipSuccess) return error;
        publish_expert_cache<<<(n + 127) / 128, 128, 0, stream>>>(layers, layer, ids, n, experts);
    } else {
        stage_routed_kernel<false><<<dim3(n, copies ? 8 : 1), copies ? 256 : 32, 0, stream>>>(
            layers, layer, ids, counts, experts, copies);
    }
    return hipGetLastError();
}

hipError_t count_routes(const std::int32_t* ids, int n, int experts, std::int32_t* counts, hipStream_t stream) {
    if (n <= 0) return hipSuccess;
    count_routes_kernel<<<(n + 255) / 256, 256, 0, stream>>>(ids, n, experts, counts);
    return hipGetLastError();
}

} // namespace shifter_native::cuda_slots

#include "shifter/regions/shared/hip/expert_notify.h"
namespace shifter_native::cuda_slots {
__global__ void publish_miss(ExpertMissRequest* req, const int* ids, const int* slots,
        const unsigned short* x, Notice* mail, unsigned generation, unsigned long long job, bool split,
        const ExpertSlotLayer* layer) {
    __shared__ unsigned mask;
    if (!threadIdx.x) {
        unsigned m = 0;
        for (int i = 0; i < 8; ++i) if (slots[ids[i]] < 0) m |= 1u << i;
        if (m) mail->request.all_misses = m;
        if (split && m) m = cpu_routes_mask(layer, ids, m);
        mask = m;
        req->mask = m;
    }
    __syncthreads();
    if(!mask) return;
    if(!threadIdx.x) {
        mail->job=job;
        mail->request.mask=mask;
    }
    if(threadIdx.x<8) mail->request.routes[threadIdx.x]=ids[threadIdx.x];
    for(int i=threadIdx.x;i<2048;i+=blockDim.x) mail->request.activation[i]=x[i];
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x) {
        // One outstanding request, ordered by the stream. A captured launch
        // cannot bake a new host serial into each replay.
        if (!generation) {
            generation=*reinterpret_cast<volatile unsigned*>(&mail->done)+1;
            if (!generation) generation=1;
        }
        *reinterpret_cast<volatile unsigned*>(&mail->ready)=generation;
    }
}

template<class Mailbox>
__global__ void consume_miss(const unsigned* mask, Mailbox* mail, unsigned generation) {
    if(!*mask) return;
    ops::common::WaitLimit limit;
    if (!generation) generation=*reinterpret_cast<volatile unsigned*>(&mail->ready);
    while (*reinterpret_cast<volatile unsigned*>(&mail->done)!=generation) {
        // Fail the stream rather than consume stale output on worker failure.
        if(limit.over(200000000ull)) { __builtin_trap(); return; }       // two seconds
        __nanosleep(128);
    }
    __threadfence_system();
}
hipError_t notify_miss(ExpertMissRequest* req, const int* ids,const int* slots,const void* input,
        hipStream_t stream, Notice* mail,unsigned generation,unsigned long long job,bool split,const ExpertSlotLayer* layer) {
    publish_miss<<<1,128,0,stream>>>(req,ids,slots,static_cast<const unsigned short*>(input),mail,generation,job,split,layer);
    return hipGetLastError();
}
hipError_t await_miss(const unsigned* mask, Notice* mail, unsigned generation, hipStream_t stream) {
    consume_miss<Notice><<<1,1,0,stream>>>(mask,mail,generation);
    return hipGetLastError();
}
}
