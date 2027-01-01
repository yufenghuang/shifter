#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include "shifter_quant/hip/hadamard.cuh"

// Both dispatches consume the same BF16 head row and retain the original
// per-weight rounding, lane FMA order and wave reduction.
__device__ __forceinline__ void gdn_ab_a16_rows(
    const __hip_bfloat16* input, const int8_t* codes, const __hip_bfloat16* scales,
    const int8_t* signs, __hip_bfloat16* output, int tile) {
    constexpr int Width = 2048;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int row = tile * 4 + wave, group = wave * 512;
    const float weight_scale = __bfloat162float(scales[row]);
    __shared__ alignas(16) __hip_bfloat16 rotated[Width];
    float values[16];
    shifter_native::ops::detail::signed_h512_warp<512>(
        [&](int i) { return __bfloat162float(input[group + i]); }, signs + group, values);
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        rotated[group + i * 32 + lane] = __float2bfloat16_rn(values[i]);
    __syncthreads();
    float sum = 0.f;
    #pragma unroll 2
    for (int col = lane * 8; col < Width; col += 256) {
        const auto x = *reinterpret_cast<const uint4*>(rotated + col);
        const auto w = *reinterpret_cast<const uint2*>(codes + row * Width + col);
        const auto* bv = reinterpret_cast<const __hip_bfloat16*>(&x);
        const auto* q = reinterpret_cast<const int8_t*>(&w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float weight = __bfloat162float(__float2bfloat16_rn(float(q[i]) * weight_scale));
            sum = fmaf(weight, __bfloat162float(bv[i]), sum);
        }
    }
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) sum += __shfl_down_sync(0xffffffffu, sum, shift);
    if (lane == 0) output[row] = __float2bfloat16_rn(sum);
}
