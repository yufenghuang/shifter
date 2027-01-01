// SPDX-License-Identifier: Apache-2.0
// Fused hyperconnection down projection for gfx12. One INT8 WMMA GEMM (256 weight rows x K) whose epilogue applies the
// token scale, the channel scale and the hyperconnection's scale-SiLU, then quantizes each token's 256 results to INT8
// with a per-token scale. It replaces hipBLASLt's INT32 product, the flat finish pass and the separate per-token
// encoder, so neither the INT32 tile nor the BF16 low-rank vector reaches memory.
//
// Weights are the WMMA A operand (rows x K, K-major) and activation codes the B operand (tokens x K, K-major). A CTA
// owns 64 tokens and all 256 rows, so a token's whole result vector lives in one CTA and its peak is one LDS exchange
// between the four row waves. Each lane of the 16x16 INT32 result holds one token and eight consecutive rows. The
// epilogue repeats the finish and encoder arithmetic operation for operation (token scale, channel scale, scale-SiLU,
// BF16 rounding, peak / 127, rint) and publishes identical codes and scales.
//
// CTAs start their K loop at different offsets: the activation rows have an 8 KiB pitch, so CTAs that read the same K
// column at the same time camp on one memory channel. INT32 accumulation makes the K order irrelevant.
#pragma once
#if !SHIFTER_NATIVE_HAS_TMA
namespace shifter_native::ops::detail {
namespace {
struct HcDownShape {
    static constexpr int kRows = 256, kTokens = 64, kBlockK = 64, kThreads = 256;
    static constexpr int kWavesRows = 4, kWaveTokenTiles = 2, kWaveRowTiles = kRows / (16 * kWavesRows);   // 64 x 32 per wave
};

__device__ __forceinline__ unsigned hc_down_chunk(int row, int chunk) {
    return unsigned(row * HcDownShape::kBlockK + ((chunk ^ ((row >> 1) & 3)) << 4));
}

template<int K>
__global__ __launch_bounds__(HcDownShape::kThreads, 2)
void hc_down_igemm(const signed char* __restrict__ weights, const __hip_bfloat16* __restrict__ channel_scales,
                   const signed char* __restrict__ activations, const float* __restrict__ token_scales, int tokens,
                   signed char* __restrict__ out_codes, float* __restrict__ out_scales) {
    using S = HcDownShape;
    constexpr int BT = S::kTokens, BR = S::kRows, BK = S::kBlockK, threads = S::kThreads;
    constexpr int WTM = S::kWaveTokenTiles, WTN = S::kWaveRowTiles, WR = S::kWavesRows;
    constexpr int steps = K / BK, copies = (BT + BR) * (BK / 16) / threads;
    static_assert(K % BK == 0 && (BT + BR) * (BK / 16) % threads == 0 && steps % 2 == 0 && steps >= 4);
    __shared__ __align__(16) unsigned char smem[2][(BT + BR) * BK];
    __shared__ float peaks[WR][BT];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, rho = lane & 15, half = lane >> 4;
    const int wn = wave % WR, wm = wave / WR;
    const int token_begin = blockIdx.x * BT;
    const int rotate = (blockIdx.x * 7) % steps;

    uint4 staged_a[copies], staged_b[copies];
    const auto fetch = [&](int tile, uint4 (&regs)[copies]) {
        const int k0 = ((tile + rotate) % steps) * BK;
        #pragma unroll
        for (int i = 0; i < copies; ++i) {
            const int c = tid + i * threads;
            if (c < BR * 4) {
                regs[i] = *reinterpret_cast<const uint4*>(weights + std::int64_t(c >> 2) * K + k0 + (c & 3) * 16);
            } else {
                const int token = token_begin + ((c - BR * 4) >> 2);
                regs[i] = token < tokens ? *reinterpret_cast<const uint4*>(
                              activations + std::int64_t(token) * K + k0 + (c & 3) * 16) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    const auto commit = [&](int stage, const uint4 (&regs)[copies]) {
        #pragma unroll
        for (int i = 0; i < copies; ++i) {
            const int c = tid + i * threads;
            const bool token_side = c >= BR * 4;
            const int row = (token_side ? c - BR * 4 : c) >> 2;
            *reinterpret_cast<uint4*>(smem[stage] + (token_side ? BR * BK : 0) + hc_down_chunk(row, c & 3)) = regs[i];
        }
    };
    typedef int int2v __attribute__((ext_vector_type(2)));
    typedef int int8v __attribute__((ext_vector_type(8)));
    int8v acc[WTM][WTN];
    #pragma unroll
    for (int m = 0; m < WTM; ++m)
        #pragma unroll
        for (int n = 0; n < WTN; ++n) acc[m][n] = int8v{0, 0, 0, 0, 0, 0, 0, 0};
    const auto compute = [&](int stage) {
        const unsigned char* weight_tile = smem[stage];
        const unsigned char* token_tile = weight_tile + BR * BK;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint4 wf[WTN], tf[WTM];
            #pragma unroll
            for (int n = 0; n < WTN; ++n)
                wf[n] = *reinterpret_cast<const uint4*>(weight_tile + hc_down_chunk(wn * 16 * WTN + 16 * n + rho, 2 * q + half));
            #pragma unroll
            for (int m = 0; m < WTM; ++m)
                tf[m] = *reinterpret_cast<const uint4*>(token_tile + hc_down_chunk(wm * 16 * WTM + 16 * m + rho, 2 * q + half));
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int m = 0; m < WTM; ++m)
                    #pragma unroll
                    for (int n = 0; n < WTN; ++n) {
                        const int2v wv = j ? int2v{int(wf[n].z), int(wf[n].w)} : int2v{int(wf[n].x), int(wf[n].y)};
                        const int2v tv = j ? int2v{int(tf[m].z), int(tf[m].w)} : int2v{int(tf[m].x), int(tf[m].y)};
                        acc[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, wv, true, tv, acc[m][n], false);
                    }
        }
    };

    // Tile t is computed from stage t & 1. Its global loads are issued two steps ahead through two register sets:
    // tile t + 1 waits in `staged_a` while tile t computes, tile t + 2 loads into `staged_b`.
    fetch(0, staged_a);
    commit(0, staged_a);
    fetch(1, staged_a);
    for (int step = 0; step < steps; step += 2) {
        __syncthreads();
        if (step + 2 < steps) fetch(step + 2, staged_b);
        __builtin_amdgcn_sched_barrier(0);
        compute(0);
        __builtin_amdgcn_sched_barrier(0);
        commit(1, staged_a);
        __syncthreads();
        if (step + 3 < steps) fetch(step + 3, staged_a);
        __builtin_amdgcn_sched_barrier(0);
        compute(1);
        __builtin_amdgcn_sched_barrier(0);
        if (step + 2 < steps) commit(0, staged_b);
    }

    // Epilogue. The finish's arithmetic: INT32 -> float, token scale, channel scale, scale-SiLU, BF16 rounding.
    float values[WTM][WTN][8];
    #pragma unroll
    for (int m = 0; m < WTM; ++m) {
        const int local = wm * 16 * WTM + 16 * m + rho, token = token_begin + local;
        const float token_scale = token < tokens ? token_scales[token] : 0.f;
        float peak = 0.f;
        #pragma unroll
        for (int n = 0; n < WTN; ++n) {
            const int row = wn * 16 * WTN + 16 * n + 8 * half;
            const uint4 c = *reinterpret_cast<const uint4*>(channel_scales + std::int64_t(row / 128) * (128 + K) + row % 128);
            const unsigned packed_scales[4] = {c.x, c.y, c.z, c.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float co = __uint_as_float(h ? (packed_scales[j] & 0xffff0000u) : (packed_scales[j] << 16));
                    const float scaled = __fmul_rn(float(acc[m][n][2 * j + h]), token_scale) * co;
                    const float rounded = __bfloat162float(__float2bfloat16_rn(scaled));
                    const float a = __bfloat162float(__float2bfloat16_rn(rounded * 0.25f));
                    const float low = __bfloat162float(__float2bfloat16_rn(a * (1.0f / (1.0f + expf(-a)))));
                    values[m][n][2 * j + h] = low;
                    peak = fmaxf(peak, fabsf(low));
                }
            }
        }
        peak = fmaxf(peak, __shfl_xor(peak, 16));
        if (!half) peaks[wn][local] = peak;
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < WTM; ++m) {
        const int local = wm * 16 * WTM + 16 * m + rho, token = token_begin + local;
        float peak = peaks[0][local];
        #pragma unroll
        for (int w = 1; w < WR; ++w) peak = fmaxf(peak, peaks[w][local]);
        const float scale = peak > 0.f ? peak / 127.f : 0.f, inverse = scale > 0.f ? 1.f / scale : 0.f;
        if (token >= tokens) continue;
        #pragma unroll
        for (int n = 0; n < WTN; ++n) {
            unsigned packed[2] = {};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                packed[i / 4] |= unsigned(int(fminf(fmaxf(rintf(values[m][n][i] * inverse), -127.f), 127.f)) & 255) << (8 * (i % 4));
            const int row = wn * 16 * WTN + 16 * n + 8 * half;
            *reinterpret_cast<uint2*>(out_codes + std::int64_t(token) * BR + row) = make_uint2(packed[0], packed[1]);
        }
        if (!half && !wn) out_scales[token] = scale;
    }
}
} // namespace
} // namespace shifter_native::ops::detail
#endif
