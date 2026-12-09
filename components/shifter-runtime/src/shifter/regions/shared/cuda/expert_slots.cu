#include "shifter/regions/shared/cuda/expert_slots.h"
#include "shifter/regions/shared/cuda/slot_map.cuh"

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

__global__ __launch_bounds__(256) void stage_all_kernel(const StageLayer* layers, int layer) {
    const StageLayer& l = layers[layer];
    int chunk = blockIdx.x, p = 0;
    while (p < l.planes && chunk >= l.plane[p].chunks) chunk -= l.plane[p++].chunks;
    if (p == l.planes) return;
    const StagePlane& plane = l.plane[p];
    if (plane.resident[chunk]) return;
    const long long begin = (long long)chunk << kChunkShift, end = begin + (1LL << kChunkShift);
    for (long long at = begin + 16LL * (blockIdx.y * blockDim.x + threadIdx.x); at < end; at += 16LL * blockDim.x * gridDim.y)
        *reinterpret_cast<uint4*>(plane.view + at) = *reinterpret_cast<const uint4*>(plane.host + at);
}

} // namespace

namespace {
__global__ void plan_expert_slots(const ExpertSlotLayer* layers, int layer, const int* ids,
                                  int routes, int experts, int* counts, bool adaptive) {
    const auto& cache = layers[layer];
    const cuda_slots::Map map{cache.slot_of_expert, cache.expert_of_slot};
    const int tid = threadIdx.x, quota = *cache.quota;
    __shared__ int uses[256], misses[256], empty[256], cold[256], warm[256];
    __shared__ int miss_count, empty_count, cold_count, warm_count;
    __shared__ unsigned epoch;
    if (!tid) {
        miss_count = empty_count = cold_count = warm_count = 0;
        epoch = ++cache.clock[0];
        // X1 measured the useful recurrence horizon over four invocations.
        if ((epoch - 1) % 4 == 0) cache.clock[2] = 0;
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
    const auto heat = [&](int key) {
        return cache.heat[key] * __powf(cache.policy.heat_decay, float(epoch - cache.heat_epoch[key]));
    };
    if (routed) {
        if (counts) atomicAdd(counts + tid, uses[tid]);
        if (adaptive) {
            // A routed expert needs one transfer regardless of its multiplicity in this call.
            cache.heat[tid] = heat(tid) + 1.f;
            cache.heat_epoch[tid] = epoch;
        }
        const int slot = map.slot_of_key[tid];
        if (slot >= 0) cache.stamp[slot] = epoch;
        else misses[atomicAdd(&miss_count, 1)] = tid;
    }
    __syncthreads();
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
        if (slot >= 0 && tid >= empty_count) {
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

__device__ void copy_expert_slot(const ExpertSlotLayer& cache, const StageLayer* stage,
                                 int key, int slot) {
    const long long thread = 16LL * (blockIdx.y * blockDim.x + threadIdx.x);
    const long long step = 16LL * blockDim.x * gridDim.y;
    for (int p = 0; p < cache.plane_count; ++p) {
        const auto& operand = cache.planes[p];
        const auto base = key * operand.stride;
        const auto* source = operand.source + base;
        if (slot >= 0) {
            auto* destination = operand.slots + slot * operand.stride;
            for (auto offset = thread; offset < operand.stride; offset += step)
                *reinterpret_cast<uint4*>(destination + offset) = *reinterpret_cast<const uint4*>(source + offset);
        } else if (stage && operand.stage_plane >= 0) {
            const auto& plane = stage->plane[operand.stage_plane];
            const auto end = base + operand.stride;
            for (auto first = base; first < end;) {
                const auto last = min(end, ((first >> kChunkShift) + 1) << kChunkShift);
                if (!plane.resident[first >> kChunkShift])
                    for (auto offset = first + thread; offset < last; offset += step)
                        *reinterpret_cast<uint4*>(plane.view + offset) = *reinterpret_cast<const uint4*>(plane.host + offset);
                first = last;
            }
        }
    }
}

__global__ void fill_expert_slots(const ExpertSlotLayer* layers, const StageLayer* stages, int layer) {
    const auto& cache = layers[layer];
    if (blockIdx.x >= cache.jobs[0]) return;
    const int key = cache.jobs[1 + blockIdx.x * 2], slot = cache.jobs[2 + blockIdx.x * 2];
    copy_expert_slot(cache, stages ? stages + layer : nullptr, key, slot);
    if (cache.stats && !blockIdx.y && !threadIdx.x)
        atomicAdd(cache.stats + (slot >= 0 ? 1 : 2), 1ull);
}

__global__ void stage_missing_slot_weights(const ExpertSlotLayer* layers, const StageLayer* stages, int layer) {
    const auto& cache = layers[layer];
    if (cache.slot_of_expert[blockIdx.x] < 0)
        copy_expert_slot(cache, stages ? stages + layer : nullptr, blockIdx.x, -1);
}

__global__ void seed_slot_weights(const ExpertSlotLayer* layers, const StageLayer* stages) {
    const int layer = blockIdx.z, slot = blockIdx.x;
    const auto& cache = layers[layer];
    const int key = cache.expert_of_slot[slot];
    if (key >= 0) copy_expert_slot(cache, stages ? stages + layer : nullptr, key, slot);
}
}  // namespace

cudaError_t resolve_expert_slots(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                                const int* ids, int routes, int experts, int* counts,
                                bool adaptive, cudaStream_t stream) {
    if (routes < 1 || experts < 1 || experts > 256) return cudaErrorInvalidValue;
    plan_expert_slots<<<1, 256, 0, stream>>>(cache, layer, ids, routes, experts, counts, adaptive);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    // The copy kernel completes before either MoE projection reads the mapping.
    fill_expert_slots<<<dim3(min(routes, experts), 8), 128, 0, stream>>>(cache, stage, layer);
    return cudaGetLastError();
}

cudaError_t stage_slot_layer(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                            int experts, cudaStream_t stream) {
    stage_missing_slot_weights<<<dim3(experts, 8), 128, 0, stream>>>(cache, stage, layer);
    return cudaGetLastError();
}

cudaError_t seed_slot_layers(const ExpertSlotLayer* cache, const StageLayer* stage,
                             int layers, int quota, cudaStream_t stream) {
    if (quota <= 0) return cudaSuccess;
    seed_slot_weights<<<dim3(quota, 8, layers), 128, 0, stream>>>(cache, stage);
    return cudaGetLastError();
}

cudaError_t stage_experts(const StageLayer* layers, int layer, const std::int32_t* ids, int n, bool all,
                          cudaStream_t stream, std::int32_t* counts, int experts, bool copies, bool persistent) {
    if (all) {
        // Up to 4 planes of at most 256 chunks each: one block row per chunk.
        stage_all_kernel<<<dim3(kMaxStagePlanes * 256, 4), 256, 0, stream>>>(layers, layer);
    } else {
        if (n <= 0) return cudaSuccess;
        if (persistent && copies) {
            stage_routed_kernel<true><<<dim3(n, 8), 256, 0, stream>>>(layers, layer, ids, counts, experts, true);
            if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
            publish_expert_cache<<<(n + 127) / 128, 128, 0, stream>>>(layers, layer, ids, n, experts);
        } else {
            stage_routed_kernel<false><<<dim3(n, copies ? 8 : 1), copies ? 256 : 32, 0, stream>>>(
                layers, layer, ids, counts, experts, copies);
        }
    }
    return cudaGetLastError();
}

cudaError_t count_routes(const std::int32_t* ids, int n, int experts, std::int32_t* counts, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    count_routes_kernel<<<(n + 255) / 256, 256, 0, stream>>>(ids, n, experts, counts);
    return cudaGetLastError();
}

} // namespace shifter_native::cuda_slots
