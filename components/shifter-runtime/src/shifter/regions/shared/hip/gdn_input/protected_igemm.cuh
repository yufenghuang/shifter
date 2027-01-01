// SPDX-License-Identifier: Apache-2.0
// Fused protected INT8 projection for gfx12: one INT8 WMMA GEMM whose epilogue applies the token scale, the
// outlier corrections and the channel scale, then stores BF16. It replaces hipBLASLt's INT32 product plus the
// separate flat finish pass, so the INT32 tile never reaches memory.
//
// Weights are the WMMA A operand (rows x K, K-major) and activation codes the B operand (tokens x K, K-major).
// Each lane of the 16x16 INT32 result holds one token and eight consecutive rows, which is the vector the finish
// stores, so the epilogue below repeats the finish arithmetic operation for operation (INT32 -> float, token scale,
// slot-ordered fmaf corrections, channel scale, one BF16 pack) and publishes identical results.
#pragma once
#include <type_traits>
#if !SHIFTER_NATIVE_HAS_TMA
#include "shifter_quant/hip/packed_blas.cuh"
#endif
namespace shifter_native::ops::detail {
namespace {
struct ProtectedIgemmShape {
    static constexpr int kTokens = 256, kRows = 128, kBlockK = 64, kThreads = 256;
    static constexpr int kWaveTokenTiles = 4, kWaveRowTiles = 4;   // 16-wide WMMA tiles per wave: 64 x 64
    static constexpr int kWavesRows = kRows / (16 * kWaveRowTiles);
    static constexpr int kSharedBytes = 2 * (kTokens + kRows) * kBlockK;
};

struct ProtectedIgemmWideShape : ProtectedIgemmShape {
    static constexpr int kTokens = 128;
    static constexpr int kWaveRowTiles = 2;
    static constexpr int kWavesRows = kRows / (16 * kWaveRowTiles);
};

struct ProtectedIgemmSharedDownShape : ProtectedIgemmShape {
    static constexpr int kRows = 64, kWaveRowTiles = 2;
    static constexpr int kWavesRows = kRows / (16 * kWaveRowTiles);
    static constexpr int kSharedBytes = 2 * (kTokens + kRows) * kBlockK;
};

struct ProtectedIgemmSwigluOutput {
    static constexpr int width = 512;
    __hip_bfloat16* output;

    static __device__ __forceinline__ int weight_row(int row) { return row / 2 + (row & 1) * width; }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        struct alignas(8) Pack { __hip_bfloat16 data[4]; };
        Pack result;
        const unsigned* pairs = reinterpret_cast<const unsigned*>(&values);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float gate = __bfloat162float(__ushort_as_bfloat16(pairs[i] & 0xffffu));
            const float up = __bfloat162float(__ushort_as_bfloat16(pairs[i] >> 16));
            const float sigmoid = 1.f / (1.f + expf(-gate));
            const float activated = __bfloat162float(__float2bfloat16_rn(gate * sigmoid));
            result.data[i] = __float2bfloat16_rn(activated * up);
        }
        *reinterpret_cast<Pack*>(output + std::int64_t(token) * width + row / 2) = result;
    }
};

// Sixty-four-byte rows hold four 16-byte chunks; XOR with row/2 spreads the eight rows of one LDS phase over
// distinct bank groups. Activations and weights use the same K permutation, so the products are unchanged.
__device__ __forceinline__ unsigned igemm_chunk(int row, int chunk) {
    return unsigned(row * ProtectedIgemmShape::kBlockK + ((chunk ^ ((row >> 1) & 3)) << 4));
}

template<int K, class S = ProtectedIgemmShape, class Output, bool QuerySuffix = false, bool Tiled = false>
__global__ __launch_bounds__(S::kThreads, 2)
void protected_gdn_igemm(PquantOperands p, PquantA8Workspace a, Output output, int group_rows, int skipped_query_tiles = 0) {
    constexpr int BT = S::kTokens, BR = S::kRows, BK = S::kBlockK, threads = S::kThreads;
    constexpr int WTM = S::kWaveTokenTiles, WTN = S::kWaveRowTiles;
    constexpr bool paired = std::is_same_v<Output, ProtectedIgemmSwigluOutput>;
    constexpr int wave_tokens = 16 * WTM;
    constexpr int steps = K / BK, copies = (BT + BR) * (BK / 16) / threads;
    static_assert(K % BK == 0 && (BT + BR) * (BK / 16) % threads == 0);
    __shared__ __align__(16) unsigned char smem[2][(BT + BR) * BK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, rho = lane & 15, half = lane >> 4;
    const int wn = wave % S::kWavesRows, wm = wave / S::kWavesRows;

    // Row tiles run in groups so the CTAs resident together share activation tiles in L2.
    const int tiles_rows = p.rows / BR, tiles_tokens = (p.tokens + BT - 1) / BT;
    const int per_group = group_rows * tiles_tokens;
    int job = blockIdx.x;
    if constexpr (QuerySuffix) {
        constexpr int query_tiles = 8192 / BR;
        const int query_tokens = tiles_tokens - skipped_query_tiles;
        const int query_jobs = query_tiles * query_tokens;
        // Restore the full-grid job coordinate. Every key and value tile still runs.
        if (job < query_jobs) {
            const int query_group = group_rows * query_tokens;
            job = (job / query_group) * per_group + skipped_query_tiles * group_rows + job % query_group;
        } else {
            job += query_tiles * skipped_query_tiles;
        }
    }
    const int group = job / per_group, within = job % per_group;
    const int in_group = min(group_rows, tiles_rows - group * group_rows);
    const int row_begin = (group * group_rows + within % in_group) * BR, token_begin = within / in_group * BT;

    const auto weight_row = [](int row) {
        if constexpr (paired)
            return ProtectedIgemmSwigluOutput::weight_row(row);
        else return row;
    };
    const auto* weights = reinterpret_cast<const unsigned char*>(p.codes);
    const auto* codes = reinterpret_cast<const unsigned char*>(a.codes);
    uint4 staged[copies];
    const auto fetch = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < copies; ++i) {
            const int c = tid + i * threads;
            if (c < BR * 4) {
                const auto row = weight_row(row_begin + (c >> 2));
                staged[i] = *reinterpret_cast<const uint4*>(weights + channel_code_offset<Tiled>(row, k0 + (c & 3) * 16, K));
            } else {
                const int t = ((c - BR * 4) >> 2), token = token_begin + t;
                staged[i] = token < p.tokens ? *reinterpret_cast<const uint4*>(
                                codes + std::int64_t(token) * K + k0 + (c & 3) * 16) : make_uint4(0, 0, 0, 0);
            }
        }
    };
    const auto commit = [&](int stage) {
        #pragma unroll
        for (int i = 0; i < copies; ++i) {
            const int c = tid + i * threads;
            const bool token_side = c >= BR * 4;
            const int row = (token_side ? c - BR * 4 : c) >> 2;
            unsigned char* base = smem[stage] + (token_side ? BR * BK : 0);
            *reinterpret_cast<uint4*>(base + igemm_chunk(row, c & 3)) =
                make_uint4(staged[i].x, staged[i].y, staged[i].z, staged[i].w);
        }
    };
    typedef int int2v __attribute__((ext_vector_type(2)));
    typedef int int8v __attribute__((ext_vector_type(8)));
    int8v acc[WTM][WTN];
    #pragma unroll
    for (int m = 0; m < WTM; ++m)
        #pragma unroll
        for (int n = 0; n < WTN; ++n) acc[m][n] = int8v{0, 0, 0, 0, 0, 0, 0, 0};

    fetch(0);
    commit(0);
    for (int step = 0; step < steps; ++step) {
        __syncthreads();
        if (step + 1 < steps) fetch((step + 1) * BK);
        __builtin_amdgcn_sched_barrier(0);
        const unsigned char* weight_tile = smem[step & 1];
        const unsigned char* token_tile = weight_tile + BR * BK;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint4 wf[WTN], tf[WTM];
            #pragma unroll
            for (int n = 0; n < WTN; ++n)
                wf[n] = *reinterpret_cast<const uint4*>(
                    weight_tile + igemm_chunk(wn * 16 * WTN + 16 * n + rho, 2 * q + half));
            #pragma unroll
            for (int m = 0; m < WTM; ++m)
                tf[m] = *reinterpret_cast<const uint4*>(
                    token_tile + igemm_chunk(wm * 16 * WTM + 16 * m + rho, 2 * q + half));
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
        __builtin_amdgcn_sched_barrier(0);
        if (step + 1 < steps) commit((step + 1) & 1);
    }

    // Epilogue. Lane (rho, half) holds token rho of a tile and rows 8*half .. 8*half+7 of each 16-row tile.
    #pragma unroll
    for (int m = 0; m < WTM; ++m) {
        const int token = token_begin + wm * wave_tokens + 16 * m + rho;
        if (token >= p.tokens) continue;
        const float token_scale = a.scales[token];
        float corr[WTN][8] = {};
        const int count = a.outliers.counts[token];
        for (int slot = 0; slot < count; ++slot) {
            const int pos = token * kPquantOutlierSlots + slot, column = a.outliers.columns[pos];
            const float value = a.outliers.values[pos];
            #pragma unroll
            for (int n = 0; n < WTN; ++n) {
                const int row = row_begin + wn * 16 * WTN + 16 * n + 8 * half;
                #pragma unroll
                for (int b = 0; b < 8; ++b)
                    corr[n][b] = fmaf(float(reinterpret_cast<const signed char*>(p.codes)
                                            [channel_code_offset<Tiled>(weight_row(row + b), column, K)]), value, corr[n][b]);
            }
        }
        #pragma unroll
        for (int n = 0; n < WTN; ++n) {
            const int row = row_begin + wn * 16 * WTN + 16 * n + 8 * half;
            const auto* scales = p.scales + std::int64_t(row / 128) * (128 + K) + row % 128;
            unsigned packed[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto convert = [&](int b) {
                    float scale;
                    if constexpr (paired) {
                        const int channel = weight_row(row + b);
                        scale = float(p.scales[std::int64_t(channel / 128) * (128 + K) + channel % 128]);
                    } else scale = float(scales[b]);
                    return __fadd_rn(__fmul_rn(float(acc[m][n][b]), token_scale), corr[n][b]) * float(scale);
                };
                packed[j] = common::pack_bf16x2(convert(2 * j), convert(2 * j + 1));
            }
            output.store_vector(row, token, make_uint4(packed[0], packed[1], packed[2], packed[3]));
        }
    }
}
} // namespace
} // namespace shifter_native::ops::detail
