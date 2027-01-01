#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/hip/common/cuda/reduce.cuh"

namespace shifter_native::ops::detail {
// Remove the largest rotated component before computing the query scale.
// Its residual is added back to QK using the cached key scale.
__device__ __forceinline__ void remove_query_peak(float (&q_values)[8], int lane,
        float& peak, int& outlier_dim, float& outlier) {
    constexpr unsigned FullMask = 0xffffffffu;
    const float maximum = common::warp_max(peak, FullMask);
    const int owner = __ffs(__ballot_sync(FullMask, peak == maximum)) - 1;
    int slot = 0;
    #pragma unroll
    for (int r = 1; r < 8; ++r)
        if (fabsf(q_values[r]) > fabsf(q_values[slot])) slot = r;
    const int owner_slot = __shfl_sync(FullMask, slot, owner);
    outlier_dim = owner + 32 * owner_slot;
    outlier = __shfl_sync(FullMask, q_values[owner_slot], owner);
    if (lane == owner) {
        peak = 0.0f;
    #pragma unroll
        for (int r = 0; r < 8; ++r)
            if (r != owner_slot) peak = fmaxf(peak, fabsf(q_values[r]));
    }
}
} // namespace shifter_native::ops::detail
