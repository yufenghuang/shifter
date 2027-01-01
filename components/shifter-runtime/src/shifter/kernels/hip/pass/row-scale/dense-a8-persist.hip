// SQ8 signed-H512 dense projections for 2..8 rows (a decode step of a few sequences): one launch, int8 activations.
//
// The launch is what the dense ops of the 2..8-row path were three of: a rotate launch (signed H512 of every row), a
// contraction launch and the chain link between them. Here every block rotates and quantises the (at most eight) rows
// itself into LDS (prepare-v.cuh: signed H512, int8 codes, one scale a row) while
// its first weight strip is already in flight, then eight waves stream the weight rows with dp4a:
//
//   a wave takes R adjacent rows (R chosen so a lane holds eight 16-byte weight strips: K 2048 -> R 2, 4096 -> 1,
//   512 -> 8), loads the strips of its next row group while it computes this one, and covers a row in 512-column steps
//   of 16 bytes a lane, all of them summed in INT32. A reduce-scatter over the lanes leaves one finished
//   (row, token) sum on one lane (or two), which applies both scales and stores one bf16.
//
//   arithmetic: row-int8.cuh. The whole sum is exact, so a row's result does not depend on how many other rows were
//   in the launch. Changed for Shifter: the experiment had an activation scale per 128 columns and summed in FP32.
//
// Weights are constants of the model, so the first strips are requested before the wait on the launch in front.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include "prepare-v.cuh"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"

namespace dense_a8 {
namespace row_scale {}
using namespace row_scale;
namespace row_scale {
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
using Bf = __hip_bfloat16;
#ifndef DENSE_A8_WAVES
#define DENSE_A8_WAVES 16
#endif
constexpr int kWaves = DENSE_A8_WAVES, kStep = 512;
// DENSE_A8_AHEAD=1: the second row group's weights are requested with the first, before the wait on the launch in front.
#ifndef DENSE_A8_AHEAD
#define DENSE_A8_AHEAD 0
#endif

__device__ __forceinline__ float bf16_to_float(unsigned bits) { return __uint_as_float(bits << 16); }

// Glu: the weights are a gate projection's n rows followed by an up projection's n. A wave takes gate row p and up row p, whose sums
// for one token end up on lanes that differ in bit 4, and stores bf16(silu(gate) * up) of the two bf16 values as [token][n]: the
// gated quantiser's product (r4dchain_gated_quant) without a launch of its own.
template <class Chain, int K, int R, int MR, int W, bool Glu = false>
__global__ __launch_bounds__(W * 32) void dense_a8(
    const std::uint16_t* __restrict__ x, const std::int8_t* __restrict__ signs, const std::int8_t* __restrict__ weights,
    const std::uint16_t* __restrict__ row_scale, std::uint16_t* __restrict__ out, int rows, int n, int pairs, R4dTail) {
    constexpr int S = K / kStep, V = R * MR, Own = V >= 32 ? V / 32 : 1;
    static_assert(S * R == 8, "eight 16-byte strips a lane in flight");
    static_assert((V & (V - 1)) == 0 && V >= 2, "power-of-two value count");
    __shared__ __attribute__((aligned(16))) std::int8_t s_codes[MR][K];
    __shared__ float s_scales[MR], s_peaks[MR][S];
    static_assert(W % S == 0 && shifter_row_int8::kFitsInt32<K>);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int stride = gridDim.x * W;
    int pair = blockIdx.x * W + wave;

    // Which (row, token) values this lane finishes, and whether it writes them (replicas: the lowest lane).
    int own_index[Own];
    #pragma unroll
    for (int j = 0; j < Own; ++j) {
        if constexpr (V >= 32) own_index[j] = lane * Own + j;
        else {
            constexpr int shift = V == 2 ? 4 : V == 4 ? 3 : V == 8 ? 2 : V == 16 ? 1 : 0;
            own_index[j] = lane >> shift;
        }
    }
    const bool writes = V >= 32 || (lane & ((32 / (V < 32 ? V : 32)) - 1)) == 0;
    const int own_row = own_index[0] / MR;      // all of a lane's values share a row when MR >= Own
    const auto row_of = [&](int p, int r) { return Glu ? p + r * n : p * R + r; };

    const auto load = [&](u32x4 (&dst)[R][S], int p) {
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int s = 0; s < S; ++s)
                dst[r][s] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(
                    weights + static_cast<std::size_t>(row_of(p, r)) * K + s * kStep) + lane);
    };
    u32x4 cur[R][S], nxt[R][S];
    float cur_scale = 0.f, nxt_scale = 0.f;
    bool ahead = false;
    if (pair < pairs) {
        load(cur, pair);
        cur_scale = bf16_to_float(row_scale[row_of(pair, own_row)]);
        if (DENSE_A8_AHEAD && pair + stride < pairs) {
            load(nxt, pair + stride);
            nxt_scale = bf16_to_float(row_scale[row_of(pair + stride, own_row)]);
            ahead = true;
        }
    }
    if constexpr (Chain::on) r4d_chain_wait();

    // The rows' rotation and quantisation, redundantly in every block: a wave takes group wave % S of rows wave / S,
    // wave / S + W / S, ...: the same sign strip for all of them, and the loads of its rows in flight together.
    // At most two rows at once: a wave holds their rotated values beside its weights until the rows' peaks are known.
    constexpr int kTasks = (MR * S + W - 1) / W, kAtOnce = kTasks < 2 ? kTasks : 2, kRowStep = W / S;
    static_assert(kTasks % kAtOnce == 0);
    #pragma unroll
    for (int i = 0; i < kTasks; i += kAtOnce)
        shifter_gdn_out_a8::prepare_rows<kAtOnce, K>(x, K, signs, s_codes[0], s_scales, s_peaks, wave / S + i * kRowStep, kRowStep, wave % S, rows);
    __syncthreads();

    for (; pair < pairs; pair += stride) {
        const int next = pair + stride;
        if (next < pairs && !ahead) {
            load(nxt, next);
            nxt_scale = bf16_to_float(row_scale[row_of(next, own_row)]);
        }
        ahead = false;
        int acc[V];
        #pragma unroll
        for (int i = 0; i < V; ++i) acc[i] = 0;
        // One token at a time: the barrier keeps the scheduler from reading every token's codes ahead of the first dot
        // (8 tokens x 8 steps of 16 bytes is 256 registers).
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                const u32x4 a = *reinterpret_cast<const u32x4*>(&s_codes[m][s * kStep + lane * 16]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int& p = acc[r * MR + m];
                    p = __dp4a(static_cast<int>(cur[r][s].x), static_cast<int>(a.x), p);
                    p = __dp4a(static_cast<int>(cur[r][s].y), static_cast<int>(a.y), p);
                    p = __dp4a(static_cast<int>(cur[r][s].z), static_cast<int>(a.z), p);
                    p = __dp4a(static_cast<int>(cur[r][s].w), static_cast<int>(a.w), p);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) asm volatile("" : "+v"(acc[r * MR + m]));   // summed before the next token's codes are read
        }
        shifter_row_int8::scatter_steps<V, V, 16>(acc, lane);
        if constexpr (Glu) {
            static_assert(R == 2 && V < 32, "the pair's sums for a token are on lanes l and l ^ 16");
            const auto rounded = [](float f) { const unsigned u = __float_as_uint(f); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; };
            const int m = own_index[0] % MR;
            const float mine = bf16_to_float(rounded(shifter_row_int8::scaled_dot(acc[0], s_scales[m], cur_scale)));
            const float other = r4d_xor_lane<16>(mine);
            if (writes && lane < 16 && m < rows)
                out[static_cast<std::size_t>(m) * n + pair] = static_cast<std::uint16_t>(rounded((mine / (1.0f + expf(-mine))) * other));
        } else if (writes) {
            #pragma unroll
            for (int j = 0; j < Own; ++j) {
                const int m = own_index[j] % MR;
                if (m < rows)
                    out[static_cast<std::size_t>(m) * n + pair * R + own_row] =
                        __bfloat16_as_ushort(__float2bfloat16(shifter_row_int8::scaled_dot(acc[j], s_scales[m], cur_scale)));
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int s = 0; s < S; ++s) cur[r][s] = nxt[r][s];
        cur_scale = nxt_scale;
    }
    if constexpr (Chain::on) r4d_chain_done();
}
}  // namespace row_scale
}  // namespace dense_a8

namespace row_scale {}
using namespace row_scale;
namespace row_scale {

// rows 2..16; k in {512, 2048, 4096}; n a multiple of the rows a wave takes (8, 2, 1). `block_waves` is the waves of a block: 16 (the
// default) or 4, whose blocks fit beside a fat persistent kernel (a quarter of a CU's registers and a sixteenth of its waves).
inline int emit_dense_a8(RadStream stream, bool chain, int rows, int n, int k, const __hip_bfloat16* x,
                         const std::int8_t* signs, const std::int8_t* weights, const __hip_bfloat16* row_scale,
                         __hip_bfloat16* out, int block_waves = dense_a8::kWaves) {
    if (rows < 1 || rows > 16) return RAD_E_SHAPE;
    if (block_waves != dense_a8::kWaves && block_waves != 4) return RAD_E_SHAPE;
    const int per_wave = k == 512 ? 8 : k == 2048 ? 2 : k == 4096 ? 1 : 0;
    if (!per_wave || n % per_wave || (k == 4096 && rows > 8)) return RAD_E_SHAPE;     // sixteen rows of 4,096 codes exceed a block's shared memory
    const int pairs = n / per_wave;
    const int waves = pairs < 1024 ? pairs : 1024;
    // Every block resident at once: a block holds the rows' int8 codes and scales in LDS (128 KB a WGP, 32 WGPs), and
    // a second round of blocks would start its weight strips only when the first round is done.
    const int padded = rows <= 2 ? 2 : rows <= 4 ? 4 : rows <= 8 ? 8 : 16;
    const int lds = padded * k + padded * (k / dense_a8::kStep + 1) * 4;
    constexpr int wgp_lds = 128 * 1024;
    const int per_wgp = wgp_lds / lds < 4 ? wgp_lds / lds : 4;
    const int resident = 32 * (per_wgp > 0 ? per_wgp : 1);
    const int wanted = (waves + block_waves - 1) / block_waves;
    const dim3 grid(wanted < resident ? wanted : resident), block(block_waves * 32);
    const auto* xs = reinterpret_cast<const std::uint16_t*>(x);
    const auto* rs = reinterpret_cast<const std::uint16_t*>(row_scale);
    auto* os = reinterpret_cast<std::uint16_t*>(out);
#define DENSE_A8_EMIT(C, KK, RR, MM, WW) R4D_EMIT(stream, (dense_a8::dense_a8<C, KK, RR, MM, WW>), grid, block, 0, xs, signs, \
                                            weights, rs, os, rows, n, pairs)
#define DENSE_A8_BY_ROWS(C, KK, RR, WW)                                                                       \
    (rows <= 2 ? DENSE_A8_EMIT(C, KK, RR, 2, WW) : rows <= 4 ? DENSE_A8_EMIT(C, KK, RR, 4, WW) : rows <= 8 ? DENSE_A8_EMIT(C, KK, RR, 8, WW) \
     : DENSE_A8_EMIT(C, KK, RR, (KK == 4096 ? 8 : 16), WW))
    if (block_waves == 4) {
        if (k != 2048) return RAD_E_SHAPE;
        return chain ? DENSE_A8_BY_ROWS(r4dchain, 2048, 2, 4) : DENSE_A8_BY_ROWS(R4dUnchained, 2048, 2, 4);
    }
    if (chain) {
        if (k == 512) return DENSE_A8_BY_ROWS(r4dchain, 512, 8, dense_a8::kWaves);
        if (k == 2048) return DENSE_A8_BY_ROWS(r4dchain, 2048, 2, dense_a8::kWaves);
        return DENSE_A8_BY_ROWS(r4dchain, 4096, 1, dense_a8::kWaves);
    }
    if (k == 512) return DENSE_A8_BY_ROWS(R4dUnchained, 512, 8, dense_a8::kWaves);
    if (k == 2048) return DENSE_A8_BY_ROWS(R4dUnchained, 2048, 2, dense_a8::kWaves);
    return DENSE_A8_BY_ROWS(R4dUnchained, 4096, 1, dense_a8::kWaves);
#undef DENSE_A8_BY_ROWS
#undef DENSE_A8_EMIT
}

// The shared expert's gate/up (N = 1024, K = 2048) for rows 2..8 with the SwiGLU product as its output, [rows][512]: 512 waves, a gate row
// and its up row each.
inline int emit_dense_a8_glu(RadStream stream, bool chain, int rows, const __hip_bfloat16* x, const std::int8_t* signs,
                             const std::int8_t* weights, const __hip_bfloat16* row_scale, __hip_bfloat16* out) {
    if (rows < 1 || rows > 8) return RAD_E_SHAPE;
    constexpr int n = 512, W = dense_a8::kWaves;
    const auto* xs = reinterpret_cast<const std::uint16_t*>(x);
    const auto* rs = reinterpret_cast<const std::uint16_t*>(row_scale);
    auto* os = reinterpret_cast<std::uint16_t*>(out);
#define DENSE_A8_GLU(C, MM) R4D_EMIT(stream, (dense_a8::dense_a8<C, 2048, 2, MM, W, true>), dim3(n / W), dim3(W * 32), 0, xs, signs, weights, \
                                     rs, os, rows, n, n)
    if (chain) return rows <= 2 ? DENSE_A8_GLU(r4dchain, 2) : rows <= 4 ? DENSE_A8_GLU(r4dchain, 4) : DENSE_A8_GLU(r4dchain, 8);
    return rows <= 2 ? DENSE_A8_GLU(R4dUnchained, 2) : rows <= 4 ? DENSE_A8_GLU(R4dUnchained, 4) : DENSE_A8_GLU(R4dUnchained, 8);
#undef DENSE_A8_GLU
}
}  // namespace row_scale
