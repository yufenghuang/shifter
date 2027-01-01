#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/common/cuda/reduce.cuh"

#include <hip/hip_bf16.h>

namespace shifter_native::ops::detail {

// Two adjacent BF16 values share a 32-bit word. Expand exactly to FP32.
__device__ __forceinline__ float bf16_pair_dot(unsigned weights, unsigned input, float sum) {
    const float lower_w = __uint_as_float(weights << 16);
    const float lower_x = __uint_as_float(input << 16);
    const float upper_w = __uint_as_float(weights & 0xffff0000u);
    const float upper_x = __uint_as_float(input & 0xffff0000u);
    return fmaf(upper_w, upper_x, fmaf(lower_w, lower_x, sum));
}

template<int Threads>
__global__ void bf16_narrow_gemv(const __hip_bfloat16* weights, const __hip_bfloat16* input,
                                  float* output, int columns, int rows = 0) {
    const int row = blockIdx.x;
    const int vectors = columns / 8;
    const auto* row_weights =
        reinterpret_cast<const uint4*>(weights) + std::int64_t(row) * vectors;
    const auto* input_vectors = reinterpret_cast<const uint4*>(input) + std::int64_t(blockIdx.y) * vectors;
    float sums[4]{};
    for (int i = threadIdx.x; i < vectors; i += Threads) {
        const auto w = row_weights[i];
        const auto x = input_vectors[i];
        sums[0] = bf16_pair_dot(w.x, x.x, sums[0]);
        sums[1] = bf16_pair_dot(w.y, x.y, sums[1]);
        sums[2] = bf16_pair_dot(w.z, x.z, sums[2]);
        sums[3] = bf16_pair_dot(w.w, x.w, sums[3]);
    }
    __shared__ float partials[Threads / 32];
    const float dot = common::block_reduce_sum<Threads>(
        (sums[0] + sums[1]) + (sums[2] + sums[3]), partials);
    if (threadIdx.x == 0) output[std::int64_t(blockIdx.y) * rows + row] = dot;
}

} // namespace shifter_native::ops::detail
