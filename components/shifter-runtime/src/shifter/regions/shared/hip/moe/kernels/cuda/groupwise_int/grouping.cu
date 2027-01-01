#include "hip/hip_runtime.h"
#include "direct_job_map.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include <stdexcept>

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
namespace {

__global__ void repack_expert_plane(unsigned char* plane, int row_bytes,
                                    int chunk_bytes, std::uint64_t stride) {
    extern __shared__ unsigned char saved[];
    const int panel_bytes=16*row_bytes;
    auto* panel=plane+std::uint64_t(blockIdx.y)*stride+blockIdx.x*panel_bytes;
    for (int i=threadIdx.x; i<panel_bytes; i+=blockDim.x) saved[i]=panel[i];
    __syncthreads();
    for (int i=threadIdx.x; i<panel_bytes; i+=blockDim.x) {
        const int section=i/chunk_bytes;
        panel[i]=saved[(section%16)*row_bytes+(section/16)*chunk_bytes+i%chunk_bytes];
    }
}


template <class Shape, bool Masked>
__global__ void count_assignments(const int* ids, const int* mask, int member, int* ranks,
                                  int* counts_out, int assignments) {
    constexpr int Tile = 8 * Shape::top_k;
    __shared__ int counts[Shape::experts];
    const int tid = threadIdx.x;
    for (int e = tid; e < Shape::experts; e += blockDim.x) { counts[e] = 0; }
    __syncthreads();
    for (int item = tid; item < Tile; item += blockDim.x) {
        const int assignment = blockIdx.x * Tile + item;
        if (assignment < assignments) {
            const int expert = ids[assignment];
            bool selected    = true;
            if constexpr (Masked) { selected = mask[expert] == member; }
            ranks[assignment] = selected ? atomicAdd(counts + expert, 1) : -1;
        }
    }
    __syncthreads();
    for (int e = tid; e < Shape::experts; e += blockDim.x) {
        counts_out[std::int64_t(blockIdx.x) * Shape::experts + e] = counts[e];
    }
}

// Count, assign packed offsets and publish jobs in one block when the entire
// window fits in one assignment per thread.
template<class Shape>
__global__ void group_narrow(const int* ids, GroupedStorage out, int assignments, int columns,
                             DirectJobMap direct) {
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    __shared__ int counts[Shape::experts];
    __shared__ int2 warp_totals[Shape::experts / 32];
    if (e < direct.counter_count) direct.counters[e] = 0;
    counts[e] = 0;
    __syncthreads();
    const int expert = e < assignments ? ids[e] : 0;
    const int rank = e < assignments ? atomicAdd(counts + expert, 1) : 0;
    __syncthreads();
    const int jobs = (counts[e] + columns - 1) / columns;
    int offset = counts[e], job = jobs;
    for (int stride = 1; stride < 32; stride *= 2) {
        const int earlier_count = __shfl_up_sync(0xffffffffu, offset, stride);
        const int earlier_jobs = __shfl_up_sync(0xffffffffu, job, stride);
        if (lane >= stride) {
            offset += earlier_count;
            job += earlier_jobs;
        }
    }
    if (lane == 31) warp_totals[warp] = make_int2(offset, job);
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        offset += warp_totals[w].x;
        job += warp_totals[w].y;
    }
    const int count = counts[e];
    counts[e] = offset - count;
    out.offsets[e] = counts[e];
    for (int tile = 0; tile < jobs; ++tile) {
        out.job_experts[job - jobs + tile] = e;
        const int column = tile * columns;
        out.job_columns[job - jobs + tile] = column;
        if (direct.jobs)
            direct.jobs[job - jobs + tile] = (counts[e] + column) * 256 + min(columns, count - column);
    }
    if (e == Shape::experts - 1) {
        out.offsets[Shape::experts] = assignments;
        *out.info = {job, 0, 0};
    }
    __syncthreads();
    if (e < assignments) {
        const int slot = counts[expert] + rank;
        out.inverse[e] = slot;
        out.tokens[slot] = e / Shape::top_k;
    }
}

constexpr int ParallelScanTiles = 64;

// Eight adjacent experts per block. Each of the 32 workers for an expert
// scans a contiguous range of tiles, then adds the preceding workers' sums.
template<class Shape>
__global__ void scan_tile_ranges(GroupedStorage out, int tiles) {
    constexpr int experts = 8, workers = 32;
    const int lane = threadIdx.x % experts, worker = threadIdx.x / experts;
    const int e = blockIdx.x * experts + lane;
    const int begin = tiles * worker / workers, end = tiles * (worker+1) / workers;
    __shared__ int totals[experts][workers+1];
    int sum = 0;
    for (int tile = begin; tile < end; ++tile) {
        const int i = tile * Shape::experts + e;
        out.tile_bases[i] = sum;
        sum += out.tile_counts[i];
    }
    totals[lane][worker] = sum;
    __syncthreads();
    const int expert_lane = threadIdx.x / 32, index = threadIdx.x % 32;
    int cumulative = totals[expert_lane][index];
    for (int offset=1; offset<32; offset*=2) {
        const int previous = __shfl_up_sync(0xffffffffu,cumulative,offset);
        if (index >= offset) cumulative += previous;
    }
    __syncthreads();
    totals[expert_lane][index] = cumulative;
    __syncthreads();
    if (!worker) out.tile_counts[e] = totals[lane][workers-1];
    const int prefix = worker ? totals[lane][worker-1] : 0;
    for (int tile = begin; tile < end; ++tile)
        out.tile_bases[tile * Shape::experts + e] += prefix;
}

template <class Shape, bool Parallel>
__global__ void scan_assignments(GroupedStorage out, int tiles, GroupedPlan plan, DirectJobMap direct) {
    __shared__ int scan[Shape::experts];
    const int e = threadIdx.x;
    if (e < direct.counter_count) direct.counters[e] = 0;
    int count   = 0;
    if constexpr (Parallel) count = out.tile_counts[e];
    else for (int tile = 0; tile < tiles; ++tile) {
        count += out.tile_counts[tile * Shape::experts + e];
    }
    scan[e] = count;
    __syncthreads();
#pragma unroll
    for (int d = 1; d < Shape::experts; d <<= 1) {
        const int value = e >= d ? scan[e - d] : 0;
        __syncthreads();
        scan[e] += value;
        __syncthreads();
    }
    const int begin       = e ? scan[e - 1] : 0;
    const int assignments = scan[Shape::experts - 1];
    out.offsets[e]        = begin;
    if (e == Shape::experts - 1) { out.offsets[Shape::experts] = assignments; }
    int cursor = begin;
    if constexpr (!Parallel) for (int tile = 0; tile < tiles; ++tile) {
        const int index       = tile * Shape::experts + e;
        out.tile_bases[index] = cursor;
        cursor += out.tile_counts[index];
    }
    __syncthreads();
    const int jobs = (count + plan.columns - 1) / plan.columns;
    scan[e]        = jobs;
    __syncthreads();
#pragma unroll
    for (int d = 1; d < Shape::experts; d <<= 1) {
        const int value = e >= d ? scan[e - d] : 0;
        __syncthreads();
        scan[e] += value;
        __syncthreads();
    }
    const int active = __syncthreads_count(count > 0);
    const int first  = e ? scan[e - 1] : 0;
    for (int job = 0; job < jobs; ++job) {
        out.job_experts[first + job] = e;
        const int column = job * plan.columns;
        out.job_columns[first + job] = column;
        if (direct.jobs)
            direct.jobs[first + job] = (begin + column) * 256 + min(plan.columns, count - column);
    }
    if (e == Shape::experts - 1) {
        const int total = scan[e];
        *out.info       = {total,
                           int(plan.adaptive &&
                         total * plan.direct_denominator > plan.direct_numerator * assignments),
                           int(total * plan.spread_denominator < plan.spread_numerator * active)};
    }
}

template <class Shape>
__global__ void index_assignments(const int* ids, GroupedStorage out, int assignments) {
    if (out.info->direct) { return; }
    const int assignment = blockIdx.x * blockDim.x + threadIdx.x;
    if (assignment >= assignments) { return; }
    const int local = out.local_ranks[assignment];
    if (local < 0) {
        out.inverse[assignment] = -1;
        return;
    }
    const int expert        = ids[assignment];
    const int tile          = assignment / (8 * Shape::top_k);
    const bool relative = (assignments + 8 * Shape::top_k - 1) / (8 * Shape::top_k) >= ParallelScanTiles;
    const int packed = (relative ? out.offsets[expert] : 0) + out.tile_bases[tile * Shape::experts + expert] + local;
    out.inverse[assignment] = packed;
    out.tokens[packed]      = assignment / Shape::top_k;
}
} // namespace

void launch_group_narrow(const ExpertRoutes& routes, int columns, const GroupedStorage& storage,
                         CudaExecutionView execution) {
    launch_group_narrow(routes, columns, storage, execution, {});
}

void launch_group_narrow(const ExpertRoutes& routes, int columns, const GroupedStorage& storage,
                         CudaExecutionView execution, DirectJobMap direct) {
    using S = SwiGLUH2048I512E256K8;
    group_narrow<S><<<1, S::experts, 0, execution.stream()>>>(
        static_cast<const int*>(routes.ids.data), storage, routes.ids.ne[1] * S::top_k, columns, direct);
    CUDA_CHECK(hipGetLastError());
}

void launch_group_count(const ExpertRoutes& routes, ExpertSubset subset,
                        const GroupedStorage& storage, CudaExecutionView execution) {
    using S          = SwiGLUH2048I512E256K8;
    const int count  = routes.ids.ne[1] * S::top_k;
    const int tiles  = (count + 8 * S::top_k - 1) / (8 * S::top_k);
    const auto* ids  = static_cast<const int*>(routes.ids.data);
    const auto* mask = static_cast<const int*>(subset.mask.data);
    if (subset.kind == ExpertSubsetKind::All) {
        count_assignments<S, false><<<tiles, S::experts, 0, execution.stream()>>>(
            ids, nullptr, 0, storage.local_ranks, storage.tile_counts, count);
    } else {
        count_assignments<S, true><<<tiles, S::experts, 0, execution.stream()>>>(
            ids, mask, subset.kind == ExpertSubsetKind::MaskOnes ? 1 : 0, storage.local_ranks,
            storage.tile_counts, count);
    }
    CUDA_CHECK(hipGetLastError());
}

void launch_group_scan(const ExpertRoutes& routes, const GroupedPlan& plan,
                       const GroupedStorage& storage, CudaExecutionView execution) {
    launch_group_scan(routes, plan, storage, execution, {});
}

void launch_group_scan(const ExpertRoutes& routes, const GroupedPlan& plan, const GroupedStorage& storage,
                       CudaExecutionView execution, DirectJobMap direct) {
    using S = SwiGLUH2048I512E256K8;
    const int tiles = (routes.ids.ne[1] + 7) / 8;
    if (tiles >= ParallelScanTiles) {
        scan_tile_ranges<S><<<S::experts/8,256,0,execution.stream()>>>(storage, tiles);
        scan_assignments<S,true><<<1,S::experts,0,execution.stream()>>>(storage,tiles,plan,direct);
    } else {
        scan_assignments<S,false><<<1,S::experts,0,execution.stream()>>>(storage,tiles,plan,direct);
    }
    CUDA_CHECK(hipGetLastError());
}

void launch_group_index(const ExpertRoutes& routes, const GroupedStorage& storage,
                        CudaExecutionView execution) {
    using S         = SwiGLUH2048I512E256K8;
    const int count = S::top_k * routes.ids.ne[1];
    index_assignments<S><<<(count + 255) / 256, 256, 0, execution.stream()>>>(
        static_cast<const int*>(routes.ids.data), storage, count);
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
bool prepare_expert_tiles(ExpertMatrixDeviceView& w, int count, int rows, int k,
                          CudaExecutionView execution) {
    if (execution.capabilities().capability < 80) return false;
    const auto stream = execution.stream();
    constexpr int tile_columns = 128;
    int bits=0;
    switch(w.format) {
        case QType::PQ_INT4_G8_A1S1_BF16: bits=4; break;
        case QType::PQ_INT5_G8_A1S1_BF16: bits=5; break;
        case QType::PQ_INT6_G8_A1S1_BF16: bits=6; break;
        default: return false;
    }
    if (!w.codes || !w.high || w.offsets || w.tile_columns || count <= 0 || count > 65535 ||
        rows <= 0 || rows % 16 || k <= 0 || k % tile_columns || 16 * std::int64_t(k) * bits / 8 > 48 * 1024 ||
        w.code_stride<std::uint64_t(rows)*k*bits/8 ||
        w.high_stride<std::uint64_t(rows)*k/32)
        return false;
    const dim3 grid(rows/16,count);
    auto* codes=reinterpret_cast<unsigned char*>(const_cast<std::byte*>(w.codes));
    auto* states=reinterpret_cast<unsigned char*>(const_cast<std::byte*>(w.high));
    repack_expert_plane<<<grid,256,16*k*bits/8,stream>>>(codes,k*bits/8,tile_columns*bits/8,w.code_stride);
    repack_expert_plane<<<grid,256,16*k/32,stream>>>(states,k/32,tile_columns/32,w.high_stride);
    CUDA_CHECK(hipGetLastError());
    w.tile_columns=tile_columns;
    return true;
}
}
