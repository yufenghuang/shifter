#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/kernels/hip/linear/pquant/a8.cuh"
#include "shifter/kernels/hip/linear/pquant/balanced_tile.cuh"

namespace shifter_native::ops::detail {

// Four adjacent lanes read a contiguous 128-code row. Apply the same K
// permutation to activations, then accumulate and reduce exclusively in INT32.
template<int Tokens, bool Paired, class Output, class Epilogue>
static __global__ __launch_bounds__(256, 2) void balanced_tile_s8(
    PquantOperands p, PquantA8Workspace a, PquantDomains domains, Output out, Epilogue ep) {
    constexpr int Warps = 8, Rows = BalancedTile::Rows, Columns = BalancedTile::Columns;
    constexpr int Fragments = Tokens / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row0 = blockIdx.x * Rows, token0 = blockIdx.y * Tokens;
    const int domain = domains.index(row0);
    int accum[Fragments][4]{};
    for (int col0 = warp * Columns; col0 < p.k; col0 += Warps * Columns) {
        const int col = col0 + (lane % 4) * 32;
        uint4 codes[2];
        unsigned corrections[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto index = BalancedTile::index(row0 + lane / 4 + 8 * r, col, p.k);
            codes[r] = *reinterpret_cast<const uint4*>(p.codes + index / 2);
            corrections[r] = *reinterpret_cast<const unsigned short*>(p.high + index / 16);
        }
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            unsigned weights[4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned word = reinterpret_cast<const unsigned*>(&codes[r])[group];
                const int correction = int(((corrections[r] >> (group * 4)) & 15) ^ 8) - 8;
                weights[r] = shi4_decode_four(word & 65535, correction);
                weights[2+r] = shi4_decode_four(word >> 16, correction);
            }
#pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                const int token = token0 + 8 * f + lane / 4;
                uint2 input{};
                if (token < p.tokens) {
                    const auto index = (std::int64_t(domain) * p.tokens + token) * p.k;
                    input = *reinterpret_cast<const uint2*>(a.codes + index + col + 8 * group);
                }
                auto& v = accum[f];
                common::mma_s8(v[0], v[1], v[2], v[3], weights[0], weights[1],
                               weights[2], weights[3], input.x, input.y);
            }
        }
    }

    __shared__ int partial[Warps][Tokens][Rows];
#pragma unroll
    for (int f = 0; f < Fragments; ++f)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[warp][8*f+2*(lane%4)+(j%2)][lane/4+8*(j/2)] = accum[f][j];
    __syncthreads();
    for (int i = threadIdx.x; i < Tokens * Rows; i += blockDim.x) {
        const int t = i / Rows, r = i % Rows, token = token0 + t, row = row0 + r;
        if (token >= p.tokens) continue;
        int dot = partial[0][t][r];
#pragma unroll
        for (int w = 1; w < Warps; ++w) dot += partial[w][t][r];
        if constexpr (Paired) {
            a.accum[std::int64_t(token) * p.rows + row] = dot;
        } else {
            const float scale = a.scales[domain * p.tokens + token];
            const float co = __bfloat162float(*pquant_output_scales<true>(p, row));
            const float value[1] = {__fmul_rn(float(dot), scale) * co};
            linear_finish_row(out, ep, row, token, value, 1);
        }
    }
}
} // namespace shifter_native::ops::detail
