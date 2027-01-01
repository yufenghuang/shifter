#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/common/cuda/reduce.cuh"

namespace shifter_native::ops::detail {

// Keep scratch local to each translation unit. Externally linked template
// shared variables share nvlink's module-wide allocation and can push a tiny
// reduction past the static shared-memory limit of an otherwise valid kernel.
template <int BlockSize>
static __device__ __forceinline__ float logprob_block_max(float value) {
    constexpr int Warps = BlockSize / common::kWarpSize;
    static_assert(BlockSize >= 32 && BlockSize <= 1024 && (BlockSize & (BlockSize - 1)) == 0);
    __shared__ float maxima[Warps];
    __shared__ float result;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    value = common::warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = common::warp_max(lane < Warps ? maxima[lane] : -HIP_INF_F);
        if (lane == 0) result = value;
    }
    __syncthreads();
    return result;
}

} // namespace shifter_native::ops::detail
