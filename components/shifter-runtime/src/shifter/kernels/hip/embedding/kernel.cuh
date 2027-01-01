#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/common/numeric/math.h"

#include <hip/hip_bf16.h>

#include <cstdint>

namespace shifter_native::ops::detail::embedding {
__global__ void embed_gather_dense_kernel(const std::int32_t* ids, const __hip_bfloat16* table,
                                          __hip_bfloat16* out, std::int32_t d, std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(d) * T;
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t = static_cast<std::int32_t>(i / d);
        const std::int32_t k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        out[i]               = table[static_cast<std::int64_t>(ids[t]) * d + k];
    }
}

template <int Blocks, int Threads>
__launch_bounds__(Threads) __global__
    void embed_gather_bf16_d2560_kernel(const std::int32_t* ids, const uint4* table,
                                        uint4* output) {
    constexpr int Vectors = 2560 / 8, Tile = Vectors / Blocks;
    static_assert(Vectors % Blocks == 0);
    const auto token = blockIdx.x / Blocks, split = blockIdx.x % Blocks;
    const auto row = std::int64_t(ids[token]);
    for (int i = threadIdx.x; i < Tile; i += Threads) {
        const auto vector                              = split * Tile + i;
        output[std::int64_t(token) * Vectors + vector] = table[row * Vectors + vector];
    }
}
} // namespace shifter_native::ops::detail::embedding
