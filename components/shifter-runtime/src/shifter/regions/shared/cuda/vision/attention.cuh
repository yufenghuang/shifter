#pragma once
// Attention of a vision block without a mask: online softmax over tiles of 64 keys, in one kernel. The method and the
// row layouts are those of Basalt's flash attention (MIT; see kernels.h); the tile is ours. A warp takes QW queries, so that a
// key or value fragment read from shared memory serves QW / 16 products, and the next keys arrive while a tile is computed.
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/cuda/pipeline.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace shifter_native::vision {

__device__ __forceinline__ float power_of_two(float x) {        // without the instructions exp2f spends on results below 2^-126
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// HD: the width of a head; HDP: its row padded to whole 16-wide steps.
template <int HD, int HDP, int QW, int WARPS, int STAGES>
struct AttentionTile {
    static constexpr int BK = 64, BQ = QW * WARPS;                          // keys and queries of a tile
    // Strides of the shared rows that keep the eight rows of an ldmatrix in different banks.
    static constexpr int DS = HDP + 8;
    static constexpr int kQueries = BQ * DS * 2, kKeys = STAGES * BK * DS * 2;
    static constexpr int kBytes = 2 * kKeys > kQueries ? 2 * kKeys : kQueries;
    static_assert(DS % 16 == 8);
};

// Q, K, V: [heads][n][HDP] with zeros past HD; O: [n][heads * HD].
template <int HD, int HDP, int QW, int WARPS, int STAGES>
__global__ __launch_bounds__(WARPS * 32) void attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                          const __half* __restrict__ V, __half* __restrict__ O, int n, int heads,
                                                          float scale_log2) {
    namespace c = ops::common;
    using Tile = AttentionTile<HD, HDP, QW, WARPS, STAGES>;
    constexpr int BK = Tile::BK, DS = Tile::DS, BQ = Tile::BQ, M = QW / 16, THREADS = WARPS * 32;
    constexpr int EL = 8, KC = HDP / EL,              // an MMA step takes two pieces of 16 bytes of a row
                  KS = KC / 2, NT = HD / 8, VC = HD / 8, KT = BK / 8;
    extern __shared__ __align__(16) unsigned char raw[];
    auto* sq = reinterpret_cast<__half*>(raw);
    auto* sk = reinterpret_cast<__half*>(raw);
    auto* sv = reinterpret_cast<__half*>(raw + Tile::kKeys);
    const int h = blockIdx.y, q0 = blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half *Qh = Q + (std::size_t) h * n * HDP, *Kh = K + (std::size_t) h * n * HDP;
    const __half* Vh = V + (std::size_t) h * n * HDP;
    for (int i = tid; i < BQ * KC; i += THREADS) {
        const int r = i / KC, col = i % KC * EL, row = q0 + r;
        *reinterpret_cast<uint4*>(&sq[r * DS + col]) =
            row < n ? *reinterpret_cast<const uint4*>(Qh + (std::size_t) row * HDP + col) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    unsigned qa[M][KS][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const int r = warp * QW + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            c::ldmatrix_x4(qa[m][kk][0], qa[m][kk][1], qa[m][kk][2], qa[m][kk][3],
                           c::smem_addr(&sq[r * DS + (2 * kk + (lane >> 4)) * EL]));
        }
    __syncthreads();
    const auto load = [&](int k0) {
        const int stage = k0 / BK % STAGES;
        for (int i = tid; i < BK * KC; i += THREADS) {
            const int r = i / KC, col = i % KC * EL, row = k0 + r;
            c::cp_async_zfill<16, ops::Cache::cg>(&sk[(stage * BK + r) * DS + col], Kh + (std::size_t) (row < n ? row : 0) * HDP + col, row < n ? 16 : 0);
        }
        for (int i = tid; i < BK * VC; i += THREADS) {
            const int r = i / VC, col = i % VC * 8, row = k0 + r;
            c::cp_async_zfill<16, ops::Cache::cg>(&sv[(stage * BK + r) * DS + col], Vh + (std::size_t) (row < n ? row : 0) * HDP + col, row < n ? 16 : 0);
        }
        c::cp_commit();
    };
    float o[M][NT][4] = {};
    float most[M][2], total[M][2] = {};
#pragma unroll
    for (int m = 0; m < M; ++m) most[m][0] = most[m][1] = -INFINITY;
#pragma unroll
    for (int stage = 0; stage < STAGES - 1; ++stage) load(stage * BK);

    for (int k0 = 0; k0 < n; k0 += BK) {
        load(k0 + (STAGES - 1) * BK);           // past the end: zeros nobody reads
        c::cp_wait<STAGES - 1>();
        __syncthreads();
        const __half* tk = sk + k0 / BK % STAGES * BK * DS;
        const __half* tv = sv + k0 / BK % STAGES * BK * DS;
        float dot[M][KT][4] = {};
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < KT; ++nt) {
                unsigned b0, b1;
                c::ldmatrix_x2(b0, b1, c::smem_addr(&tk[(nt * 8 + (lane & 7)) * DS + (2 * kk + ((lane >> 3) & 1)) * EL]));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    auto& d = dot[m][nt];
                    const auto& a = qa[m][kk];
                    c::mma_f16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
                }
            }
        const bool partial = k0 + BK > n;
        unsigned p[M][KT][2];
        float s[M][KT][4];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int half = 0; half < 2; ++half) {      // query rows gq and gq + 8 of the 16
                float top = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < KT; ++nt)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float& v = s[m][nt][2 * half + e];
                        v = dot[m][nt][2 * half + e] * scale_log2;
                        if (partial && k0 + nt * 8 + tg * 2 + e >= n) v = -INFINITY;
                        top = fmaxf(top, v);
                    }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
                top = fmaxf(top, most[m][half]);
                const float fade = power_of_two(most[m][half] - top);
                most[m][half] = top;
                float sum = 0;
#pragma unroll
                for (int nt = 0; nt < KT; ++nt) {
                    const float a = power_of_two(s[m][nt][2 * half] - top), b = power_of_two(s[m][nt][2 * half + 1] - top);
                    sum += a + b;
                    const __half2 pair = __floats2half2_rn(a, b);
                    p[m][nt][half] = *reinterpret_cast<const unsigned*>(&pair);
                }
                total[m][half] = total[m][half] * fade + sum;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) { o[m][dt][2 * half] *= fade; o[m][dt][2 * half + 1] *= fade; }
            }
#pragma unroll
        for (int kt = 0; kt < KT / 2; ++kt)
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                unsigned b0, b1;
                c::ldmatrix_x2_t(b0, b1, c::smem_addr(&tv[(kt * 16 + (lane & 15)) * DS + dt * 8]));
#pragma unroll
                for (int m = 0; m < M; ++m)
                    c::mma_f16(o[m][dt][0], o[m][dt][1], o[m][dt][2], o[m][dt][3], p[m][2 * kt][0], p[m][2 * kt][1],
                               p[m][2 * kt + 1][0], p[m][2 * kt + 1][1], b0, b1);
            }
        __syncthreads();                        // the next load overwrites this tile
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float sum = total[m][half];
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            const float inverse = 1.0f / sum;
            const int row = q0 + warp * QW + m * 16 + gq + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<__half2*>(&O[(std::size_t) row * heads * HD + h * HD + dt * 8 + tg * 2]) =
                    __floats2half2_rn(o[m][dt][2 * half] * inverse, o[m][dt][2 * half + 1] * inverse);
        }
}

template <int HD, int HDP, int QW = 32, int WARPS = 4, int STAGES = 2>
void launch_attention(const __half* q, const __half* k, const __half* v, __half* out, int n, int heads, cudaStream_t stream) {
    using Tile = AttentionTile<HD, HDP, QW, WARPS, STAGES>;
    constexpr auto kernel = attention_k<HD, HDP, QW, WARPS, STAGES>;
    const int bytes = ops::common::prepare_shared<Tile::kBytes, kernel, true>();
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    kernel<<<dim3((n + Tile::BQ - 1) / Tile::BQ, heads), WARPS * 32, bytes, stream>>>(q, k, v, out, n, heads, scale);
}

} // namespace shifter_native::vision
