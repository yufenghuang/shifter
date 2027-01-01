// SPDX-License-Identifier: Apache-2.0
#pragma once
// INT8 projection y[M][N] = epilogue(act[M] * scale[N] * (x[M] W[N]^T) + bias[N]) in one kernel, the whole sum in INT32.
//
// The tile and its staging are those of pquant_a8_mma_kernel (shifter_quant/cuda/packed_a8.cuh): weight rows are the m16 side
// of m16n8k32 MMAs. Here rows and columns need not be whole tiles, SQ4-G4A1S1 weights stay packed and are expanded in shared
// memory, and the epilogue receives the values of a whole tile.
//
// Both operands have rows of `stride` columns, a multiple of 128, zero past the real ones.
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/cuda/pipeline.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace shifter_native::ops::detail {


struct FusedA8Operands {
    const signed char* activation;      // [tokens][stride]
    const float* act;                   // [tokens]
    const unsigned char* codes;         // INT8 [rows][stride], or packed 4-bit bases [rows][stride / 2]
    const unsigned char* states;        // two bits for four weights [rows][stride / 16]; null for INT8 codes
    const float *scale, *bias;          // [rows]
    int tokens, rows, stride;
};

__device__ __forceinline__ int fused_swizzle(int row, int col) { return col ^ ((row & 3) << 4); }

// Four codes ((2 * base + append) << shift) from four two's-complement nibbles, one in each byte.
__device__ __forceinline__ unsigned sq4_g4a1s1_four(unsigned bases, unsigned state) {
    const unsigned shift = (state >> 1) & 1u;
    const unsigned raised = ((((bases ^ 0x08080808u) << 1) | ((state & 1u) * 0x01010101u)) << shift);       // code + (16 << shift)
    return (raised + (shift ? 0x60606060u : 0x70707070u)) ^ 0x80808080u;
}

// `Epilogue::operator()(float (&v)[G][J], const FusedTile&)`: v[i][j] is the scaled product with its bias of row
// tile.row(i, j) and token tile.token(j). A warp holds 16 G rows and 2 J tokens of its
// block's tile; entries outside the matrix must be skipped.
struct FusedTile {
    int first_row, first_token, lane, rows, tokens;
    unsigned char* scratch;                         // the block's shared memory, free after a __syncthreads()
    __device__ __forceinline__ int row(int i, int j) const { return first_row + i * 16 + (lane >> 2) + (j & 2) * 4; }
    __device__ __forceinline__ int token(int j) const { return first_token + (j >> 2) * 8 + 2 * (lane & 3) + (j & 1); }
};

// BT x BR is a block's tile. A warp takes TW of its tokens and RW of its rows: a weight fragment read from shared memory serves
// TW / 8 products, and with one, those reads take as long as the products.
template <bool Packed, int BT, int BR, int TW, int RW, int Stages, int BK, class Epilogue>
__global__ __launch_bounds__((BT / TW) * (BR / RW) * 32, 1) void fused_a8_kernel(FusedA8Operands p, Epilogue epilogue) {
    constexpr int Across = BR / RW, Threads = (BT / TW) * Across * 32, M = TW / 8, J = 4 * M;
    extern __shared__ __align__(16) unsigned char raw[];
    struct Shared { signed char xs[Stages][BT * BK], ws[Stages][BR * BK]; };
    auto& shared = *reinterpret_cast<Shared*>(raw);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, tb = blockIdx.y * BT, rb = blockIdx.x * BR;
    const int steps = p.stride / BK;
    const auto weight = [&](int i, int kt) {        // offset of the 16 codes with index i in the tile of a stage
        const int r = i / (BK / 16), row = rb + r < p.rows ? rb + r : p.rows - 1;
        return std::int64_t(row) * p.stride + kt * BK + i % (BK / 16) * 16;
    };
    const auto place = [&](int stage, int i) {
        const int r = i / (BK / 16);
        return &shared.ws[stage][r * BK + fused_swizzle(r, i % (BK / 16) * 16)];
    };
    // Packed codes travel through registers: read before the products of a stage, expanded into shared memory after them.
    constexpr int Items = Packed ? (BR * (BK / 16) + Threads - 1) / Threads : 1;
    uint2 bases[Items];
    unsigned states[Items];
    const auto fetch = [&](int kt) {
        if constexpr (Packed) {
#pragma unroll
            for (int item = 0; item < Items; ++item) {
                const int i = tid + item * Threads;
                if (i >= BR * (BK / 16)) continue;
                const auto at = weight(i, kt);
                bases[item] = *reinterpret_cast<const uint2*>(p.codes + at / 2);
                states[item] = p.states[at / 16];
            }
        }
    };
    const auto load = [&](int stage, int kt) {
        for (int i = tid; i < BT * (BK / 16); i += Threads) {
            const int r = i / (BK / 16), col = i % (BK / 16) * 16, token = tb + r;
            common::cp_async_zfill<16, Cache::cg>(&shared.xs[stage][r * BK + fused_swizzle(r, col)],
                                                  p.activation + std::int64_t(token < p.tokens ? token : 0) * p.stride + kt * BK + col,
                                                  token < p.tokens ? 16 : 0);
        }
        if constexpr (!Packed)
            for (int i = tid; i < BR * (BK / 16); i += Threads)
                common::cp_async<16, Cache::cg>(place(stage, i), p.codes + weight(i, kt));
        common::cp_commit();
        if constexpr (Packed) {
#pragma unroll
            for (int item = 0; item < Items; ++item) {
                const int i = tid + item * Threads;
                if (i >= BR * (BK / 16)) continue;
                const uint2 q = bases[item];
                const unsigned st = states[item];
                const unsigned a = q.x & 0x0f0f0f0fu, b = (q.x >> 4) & 0x0f0f0f0fu, c = q.y & 0x0f0f0f0fu, d = (q.y >> 4) & 0x0f0f0f0fu;
                *reinterpret_cast<uint4*>(place(stage, i)) = make_uint4(
                    sq4_g4a1s1_four(__byte_perm(a, b, 0x5140), st), sq4_g4a1s1_four(__byte_perm(a, b, 0x7362), st >> 2),
                    sq4_g4a1s1_four(__byte_perm(c, d, 0x5140), st >> 4), sq4_g4a1s1_four(__byte_perm(c, d, 0x7362), st >> 6));
            }
        }
    };
#pragma unroll
    for (int stage = 0; stage < Stages; ++stage)
        if (stage < steps) { fetch(stage); load(stage, stage); }
    const int wr = warp % Across * RW, wt = warp / Across * TW;
    const FusedTile tile{rb + wr, tb + wt, lane, p.rows, p.tokens, raw};
    int acc[RW / 16][J] = {};
    const int am = lane >> 3, ar = wr + (lane & 7) + ((am & 1) << 3), ac = (am >> 1) * 16;
    const int xr = wt + (lane & 7), xc = ((lane >> 3) & 1) * 16;
    for (int kt = 0; kt < steps; ++kt) {
        const int stage = kt % Stages;
        if (kt + Stages <= steps) common::cp_wait<Stages - 1>(); else common::cp_wait<0>();
        __syncthreads();
        if (kt + Stages < steps) fetch(kt + Stages);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 32) {
            unsigned af[RW / 16][4], bf[M][2];
#pragma unroll
            for (int i = 0; i < RW / 16; ++i) {
                const int r = i * 16 + ar;
                common::ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3],
                                    common::smem_addr(&shared.ws[stage][r * BK + fused_swizzle(r, kk + ac)]));
            }
#pragma unroll
            for (int m = 0; m < M; ++m)
                common::ldmatrix_x2(bf[m][0], bf[m][1],
                                    common::smem_addr(&shared.xs[stage][(xr + m * 8) * BK + fused_swizzle(xr, kk + xc)]));
#pragma unroll
            for (int i = 0; i < RW / 16; ++i)
#pragma unroll
                for (int m = 0; m < M; ++m)
                    common::mma_s8(acc[i][4 * m], acc[i][4 * m + 1], acc[i][4 * m + 2], acc[i][4 * m + 3], af[i][0], af[i][1], af[i][2],
                                   af[i][3], bf[m][0], bf[m][1]);
        }
        __syncthreads();
        if (kt + Stages < steps) load(stage, kt + Stages);
    }
    // Indices are clamped rather than tested: behind a branch, each of these loads would wait for the one before it.
    float act[2 * M], scale[RW / 16][2], bias[RW / 16][2], sum[RW / 16][J];
#pragma unroll
    for (int i = 0; i < RW / 16; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = tile.row(i, 2 * h), at = row < p.rows ? row : p.rows - 1;
            scale[i][h] = p.scale[at];
            bias[i][h] = p.bias[at];
        }
#pragma unroll
    for (int e = 0; e < 2 * M; ++e) {
        const int token = tile.token(e / 2 * 4 + (e & 1));
        act[e] = p.act[token < p.tokens ? token : 0];
    }
#pragma unroll
    for (int i = 0; i < RW / 16; ++i)
#pragma unroll
        for (int j = 0; j < J; ++j)
            sum[i][j] = fmaf(float(acc[i][j]) * act[j / 4 * 2 + (j & 1)], scale[i][j >> 1 & 1], bias[i][j >> 1 & 1]);
    epilogue(sum, tile);
}

// BK: columns of a stage.
template <int BT, int BR, int TW, int RW, int Stages = 2, int BK = 128, class Epilogue>
void launch_fused_a8(const FusedA8Operands& p, Epilogue epilogue, cudaStream_t stream) {
    const auto launch = [&]<bool Packed>() {
        constexpr auto kernel = fused_a8_kernel<Packed, BT, BR, TW, RW, Stages, BK, Epilogue>;
        const int bytes = common::prepare_shared<Stages * (BT + BR) * BK, kernel, true>();
        kernel<<<dim3((p.rows + BR - 1) / BR, (p.tokens + BT - 1) / BT), (BT / TW) * (BR / RW) * 32, bytes, stream>>>(p, epilogue);
    };
    if (p.states) launch.template operator()<true>(); else launch.template operator()<false>();
}

} // namespace shifter_native::ops::detail
