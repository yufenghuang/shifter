#include "hip/hip_runtime.h"
#pragma once
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include <hip/hip_bf16.h>
#include <cstdint>

namespace shifter_native::ops::detail {

// rotate_h512_bf16 (shifter_quant's packed_a8_prepare.cuh) as a link of a chain: the same arithmetic in the
// same order, with the signs read before the wait for the activations' producer. One block rotates one
// H512 block of one token; blockIdx.x is the block, blockIdx.y the token.
__global__ void rotate_h512_bf16_link(const __hip_bfloat16* x, const __hip_bfloat16* signs, __hip_bfloat16* out,
                                      int k, shifter_native::pdl::ChainToken chain) {
    __shared__ float exchange[512];
    const int j = threadIdx.x, col = blockIdx.x * 512 + j;
    const float sign = __bfloat162float(signs[col]);
    shifter_native::pdl::chain_wait(chain);
    float v = __bfloat162float(x[std::int64_t(blockIdx.y) * k + col]) * sign;
    for (int stride = 1; stride < 32; stride *= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (j & stride) ? other - v : v + other;
    }
    for (int stride = 32; stride < 512; stride *= 2) {
        exchange[j] = v;
        __syncthreads();
        const float other = exchange[j ^ stride];
        v = (j & stride) ? other - v : v + other;
        __syncthreads();
    }
    out[std::int64_t(blockIdx.y) * k + col] = __float2bfloat16_rn(v * 0.04419417382415922f);
    shifter_native::pdl::chain_signal(chain);
}

} // namespace shifter_native::ops::detail
