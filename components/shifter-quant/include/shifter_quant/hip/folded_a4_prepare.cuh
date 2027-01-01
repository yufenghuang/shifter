#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter_quant/hip/hadamard.cuh"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shifter_native::ops::detail::folded_a4 {

using bf = __hip_bfloat16;

template<int K> inline constexpr int warp_count = K == 5120 ? 10 : 17;
template<int K> inline constexpr int items = ((K / 512 + warp_count<K> - 1) / warp_count<K>) * 16;

template<int K>
__device__ inline int column(int item) {
    return (threadIdx.x / 32 + (item / 16) * warp_count<K>) * 512 +
           (item % 16) * 32 + (threadIdx.x & 31);
}

// Keep the normalized H512 result in FP32, including the split gate/up path.
template<int K>
__device__ inline void rotate(const bf* input, const bf* signs, float (&rotated)[items<K>]) {
    #pragma unroll
    for (int i = 0; i < items<K>; i += 16) {
        const int base = column<K>(i) & ~511;
        float values[16]{};
        if (base < K) {
            signed_h512_warp<512>([&](int j) { return __bfloat162float(input[base+j]); },
                                  signs+base, values);
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) rotated[i+j] = values[j];
    }
}

template<bool Max>
__device__ inline float combine(float a, float b) {
    if constexpr (Max) return fmaxf(a, b);
    return a + b;
}

template<bool Max>
__device__ inline float warp_reduce(float value) {
    #pragma unroll
    for (int stride = 16; stride; stride /= 2)
        value = combine<Max>(value, __shfl_down_sync(0xffffffffu, value, stride));
    return value;
}

template<int Warps, bool Max, int Count>
__device__ inline void block_reduce(float (&values)[Count], float* buffer) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const float value = warp_reduce<Max>(values[i]);
        if (!lane) buffer[i*32 + warp] = value;
    }
    __syncthreads();
    if (warp < Count) {
        const float value = warp_reduce<Max>(lane < Warps ? buffer[warp*32 + lane] : 0.f);
        if (!lane) buffer[warp*32 + 31] = value;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Count; ++i) values[i] = buffer[i*32 + 31];
    __syncthreads();
}

template<bool Dynamic>
__device__ inline int quantize(float value, float scale) {
    const float ratio = Dynamic ? __fdividef(value, scale) : __fdiv_rn(value, scale);
    return max(-7, min(7, __float2int_rn(ratio)));
}

__device__ inline unsigned encode(int q) {
    return unsigned(abs(q)) | (q < 0 ? 8u : 0u);
}

template<int K, bool Dynamic>
__device__ inline void pack(const float (&rotated)[items<K>], const bf* channel,
                            unsigned char* packed, float* scales, float* alpha,
                            float clip, int token, int tokens, float* reduce) {
    constexpr int group = Dynamic ? 4 : 8;
    constexpr int padded_groups = ((K / group + 255) / 256) * 256;
    constexpr int row_bytes = (K + padded_groups) / 2;
    const int lane = threadIdx.x & 31;
    auto* row = packed + std::int64_t(token) * row_bytes;

    float values[items<K>];
    float peak[1]{};
    #pragma unroll
    for (int i = 0; i < items<K>; ++i) {
        const int col = column<K>(i);
        const float value = col < K ? rotated[i] * __bfloat162float(channel[col]) : 0.f;
        values[i] = value;
        peak[0] = fmaxf(peak[0], fabsf(value));
    }
    block_reduce<warp_count<K>, true>(peak, reduce);

    float step;
    if constexpr (Dynamic) {
        float losses[5]{};
        float candidates[5];
        #pragma unroll
        for (int trial = 0; trial < 5; ++trial) {
            const float factor = .5f + .125f * trial;
            candidates[trial] = fmaxf(peak[0] * factor * (1.f / 7.f), 1.e-30f);
            const float inverse = __fdividef(1.f, candidates[trial]);
            #pragma unroll
            for (int i = 0; i < items<K>; ++i) {
                const float value = fabsf(values[i]);
                const float q = fminf(7.f, nearbyintf(value * inverse));
                const float diff = __fsub_rn(value, q * candidates[trial]);
                losses[trial] = fmaf(diff, diff, losses[trial]);
            }
        }
        block_reduce<warp_count<K>, false>(losses, reduce);
        float best = losses[0];
        step = candidates[0];
        clip = .5f;
        #pragma unroll
        for (int trial = 1; trial < 5; ++trial) {
            if (losses[trial] < best) {
                best = losses[trial];
                step = candidates[trial];
                clip = .5f + .125f * trial;
            }
        }
    } else {
        step = fmaxf(peak[0] * clip * (1.f / 7.f), 1.e-30f);
    }

    float sum_peak[1]{};
    #pragma unroll
    for (int i = 0; i < items<K>; ++i) {
        const int col = column<K>(i);
        int sum = quantize<Dynamic>(values[i], step);
        const unsigned low = encode(sum);
        const unsigned high = __shfl_xor_sync(0xffffffffu, low, 1);
        if (!(lane & 1) && col < K) row[col/2] = low | (high << 4);
        #pragma unroll
        for (int stride = 1; stride < group; stride *= 2)
            sum += __shfl_xor_sync(0xffffffffu, sum, stride);
        values[i] = sum * step;
        sum_peak[0] = fmaxf(sum_peak[0], fabsf(values[i]));
    }
    block_reduce<warp_count<K>, true>(sum_peak, reduce);
    const float group_step = fmaxf(sum_peak[0] * (1.f / 7.f), 1.e-30f);
    #pragma unroll
    for (int i = 0; i < items<K>; ++i) {
        const int col = column<K>(i);
        unsigned nibble = encode(quantize<Dynamic>(values[i], group_step));
        unsigned high = __shfl_xor_sync(0xffffffffu, nibble, group);
        if (!(lane % (2 * group)) && col < K)
            row[K / 2 + col / (2 * group)] = nibble | (high << 4);
    }
    if constexpr (!Dynamic)
        for (int pad = K / group / 2 + threadIdx.x; pad < padded_groups / 2; pad += blockDim.x)
            row[K / 2 + pad] = 0;
    if (!threadIdx.x) {
        scales[token] = step * (Dynamic ? 4.f : 16.f);
        scales[tokens + token] = group_step;
        if (alpha) alpha[token] = clip;
    }
}

template<int K, bool Dynamic>
__global__ __maxnreg__((Dynamic && K == 17408) ? 56 : 255)
void prepare(const bf* input, const bf* signs, const bf* channel, unsigned char* codes,
             float* scales, float* alpha, float clip, int tokens) {
    __shared__ float reduce[(Dynamic ? 5 : 1) * 32];
    const int row = blockIdx.x;
    float rotated[items<K>];
    rotate<K>(input + std::int64_t(row) * K, signs, rotated);
    pack<K, Dynamic>(rotated, channel, codes, scales, alpha, clip, row, tokens, reduce);
}

template<bool Dynamic, bool Split>
__global__ void prepare_pair(const bf* input, const bf* signs, const bf* channel0,
                                    const bf* channel1, unsigned char* codes, float* scales,
                                    float* alpha, float clip0, float clip1, int tokens) {
    constexpr int K = 5120;
    constexpr int group = Dynamic ? 4 : 8;
    constexpr int row_bytes = (K + ((K / group + 255) / 256) * 256) / 2;
    __shared__ float reduce[(Dynamic ? 5 : 1) * 32];
    const int row = blockIdx.x;
    float rotated[items<K>];
    rotate<K>(input + std::int64_t(row) * K, signs, rotated);
    #pragma unroll
    for (int i = 0; i < (Split ? 1 : 2); ++i) {
        const int domain = Split ? blockIdx.y : i;
        pack<K, Dynamic>(rotated, domain ? channel1 : channel0,
                       codes + std::int64_t(domain) * tokens * row_bytes,
                       scales + domain * 2 * tokens, domain ? alpha : nullptr,
                       domain ? clip1 : clip0, row, tokens, reduce);
    }
}

} // namespace shifter_native::ops::detail::folded_a4
