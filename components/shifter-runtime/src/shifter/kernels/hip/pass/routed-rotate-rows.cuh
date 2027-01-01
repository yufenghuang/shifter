// Signed-H512 rotation of whole rows into a prepared bf16 buffer, for the routed projections at 2..15 tokens.
// One wave rotates one 512-wide group of one row with the same butterfly and the same bf16 narrowing as the
// projection kernels do inside every block, so a projection that reads the prepared row computes the same
// values as one that rotates its own copy. Doing it once a row instead of once a block is what makes the
// routed gate/up (2048-wide, 8192 blocks at 8 tokens) and down (512-wide, 64 routes) launches stream.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include "shifter_quant/hip/hadamard.cuh"
#include "r4d_chain.h"

namespace routed_prepare {
template<class Chain>
__global__ __launch_bounds__(32) void rotate_rows(const __hip_bfloat16* input, const int8_t* signs,
                                                  __hip_bfloat16* prepared, int columns, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    const int lane = threadIdx.x, base = blockIdx.x * 512;
    const size_t row = blockIdx.y;
    const __hip_bfloat16* x = input + row * columns;
    float values[16];
    shifter_native::ops::detail::signed_h512_warp<512>(
        [&](int col) { return __bfloat162float(x[base + col]); }, signs + base, values);
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        prepared[row * columns + base + i * 32 + lane] = __float2bfloat16_rn(values[i]);
    if constexpr (Chain::on) r4d_chain_done();
}
}  // namespace routed_prepare
