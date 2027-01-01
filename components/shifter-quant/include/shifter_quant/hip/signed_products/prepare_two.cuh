#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Use the balanced SHI4 vector reads and guarded reciprocal with SHI2's
// sequential G8 sum, signed range, and two-product scaling.
__device__ int quant_with_inverse(float value, float scale, float inverse) {
    const float quotient = value * inverse;
    int code = __float2int_rn(quotient);
    if (!(fabsf(quotient) <= 16.f && fabsf(quotient - float(code)) < 0.49998f))
        code = __float2int_rn(value / scale);
    return max(minimum_a4, min(7, code));
}

template<int K>
__global__ __launch_bounds__(two_threads<K>)
void prepare_two_vectorized(const bf* input, const bf* signs, const bf* pre, const bf* sc,
                         unsigned char* packed, float* ratios, int t, int kc, int panel_stride, float clip) {
    constexpr int G = K / 8, block = two_threads<K>, Groups = (G + block - 1) / block;
    const int j = threadIdx.x, token = blockIdx.x, domain = blockIdx.y;
    const auto* local_pre = pre + long(domain) * panel_stride * K;
    const auto* ci = sc + long(domain) * panel_stride * (128 + K) + 128;
    auto* dst = packed + (long(domain) * t + token) * ((K + kc) / 2);
    __shared__ __align__(16) bf rotated[K];
    __shared__ float2 max_warps[16];
    __shared__ float sums[G];
    const int warp = j / 32, lane = j % 32;
    for (int base = warp * 512; base < K; base += block / 32 * 512) {
        float v[16];
        signed_h512_warp<512>([&](int c) {
            return __bfloat162float(input[long(token) * K + base + c]) * __bfloat162float(local_pre[base + c]);
        }, signs + base, v);
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            rotated[base + i * 32 + lane] = __float2bfloat16_rn(v[i]);
    }
    __syncthreads();

    float peak = 0, sum_peak = 0;
    float values[Groups][8];
    #pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const int g = i * block + j;
        if (g >= G) continue;
        const auto a = *reinterpret_cast<const uint4*>(rotated + g * 8);
        const auto b = *reinterpret_cast<const uint4*>(ci + g * 8);
        const unsigned aa[4] = {a.x,a.y,a.z,a.w}, bb[4] = {b.x,b.y,b.z,b.w};
        float sum = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const auto x = common::bf16x2_bits_to_float2(aa[k]);
            const auto y = common::bf16x2_bits_to_float2(bb[k]);
            float lo = x.x * y.x, hi = x.y * y.y;
            values[i][2*k] = lo;
            values[i][2*k+1] = hi;
            sum += lo;
            sum += hi;
            peak = fmaxf(peak, fabsf(lo));
            peak = fmaxf(peak, fabsf(hi));
        }
        sums[g] = sum;
        sum_peak = fmaxf(sum_peak, fabsf(sum));
    }
    const auto reduce_pair = [](float2 v) {
        #pragma unroll
        for (int offset = 16; offset; offset /= 2) {
            v.x = fmaxf(v.x, __shfl_down_sync(0xffffffffu, v.x, offset));
            v.y = fmaxf(v.y, __shfl_down_sync(0xffffffffu, v.y, offset));
        }
        return v;
    };
    const auto local = reduce_pair(make_float2(peak, sum_peak));
    if (lane == 0) max_warps[warp] = local;
    __syncthreads();
    const float2 totals = reduce_pair(lane < block / 32 ? max_warps[lane] : make_float2(0, 0));
    peak = __shfl_sync(0xffffffffu, totals.x, 0);
    sum_peak = __shfl_sync(0xffffffffu, totals.y, 0);
    const float step = fmaxf(peak * clip / 7.f, 1.e-30f);
    const float sum_step = fmaxf(sum_peak / 7, 1.e-30f);
    const float inverse = balanced_three::fit_reciprocal(step);
    const float sum_inverse = balanced_three::fit_reciprocal(sum_step);
    #pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const int g = i * block + j;
        if (g >= G) continue;
        unsigned word = 0;
        #pragma unroll
        for (int col = 0; col < 8; ++col)
            word |= enc(quant_with_inverse(values[i][col], step, inverse)) << (4 * col);
        reinterpret_cast<unsigned*>(dst)[g] = word;
    }
    for (int at = j; at < kc / 2; at += block) {
        unsigned code = 0;
        if (at < G / 2)
            code = enc(quant_with_inverse(sums[2*at], sum_step, sum_inverse)) |
                  (enc(quant_with_inverse(sums[2*at+1], sum_step, sum_inverse)) << 4);
        dst[K / 2 + at] = code;
    }
    if (!j) {
        ratios[(2 * domain) * t + token] = 8 * step / sum_step;
        ratios[(2 * domain + 1) * t + token] = sum_step;
    }
}
