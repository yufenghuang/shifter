#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/kernels/hip/common/host/launch.h"
#include "shifter/kernels/hip/linear/common/epilogue.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"

namespace shifter_native::ops::detail {

// For a short batch the INT32 matrix is consumed immediately. This schedule
// keeps it in registers and writes each scaled output through the Op epilogue.
template<int Tokens, int BlockK, int Stages>
struct ShortS8Schedule {
    static constexpr int rows = 32;
    static constexpr int tokens = Tokens;
    static constexpr int k = BlockK;
    static constexpr int stages = Stages;
    static constexpr int threads = 128;
    static constexpr int bytes = Stages * BlockK * (rows + Tokens);
};

template<class Tile,class Output,class Epilogue>
__global__ __launch_bounds__(Tile::threads)
void short_s8_mma(PquantOperands p, PquantA8Workspace a, PquantDomains domains,
                  Output output, Epilogue epilogue) {
    constexpr int Rows = Tile::rows, Tokens = Tile::tokens, K = Tile::k, Stages = Tile::stages;
    constexpr int TokenMmas = Tokens / 16;
    constexpr int Vectors = K / 16;
    extern __shared__ __align__(16) unsigned char storage[];
    auto& weights = *reinterpret_cast<signed char(*)[Stages][Rows][K]>(storage);
    auto& inputs = *reinterpret_cast<signed char(*)[Stages][Tokens][K]>(storage + Stages * Rows * K);

    const int token_tiles = (p.tokens + Tokens - 1) / Tokens;
    const int token_begin = (blockIdx.x % token_tiles) * Tokens;
    const int row_begin = (blockIdx.x / token_tiles) * Rows;
    const int domain = domains.index(row_begin);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int warp_row = (warp % 2) * 16, warp_token = (warp / 2) * (Tokens / 2);
    const auto swizzle = [](int row,int col) { return col ^ ((row & 3) * 16); };
    const auto shared_row = [](int row) { return row ^ ((row >> 2) & 1); };

    const auto stage = [&](int slot,int k_begin) {
#pragma unroll
        for (int i = tid; i < Rows * Vectors; i += Tile::threads) {
            const int row = i / Vectors, col = (i % Vectors) * 16;
            common::cp_async<16,Cache::cg>(&weights[slot][shared_row(row)][swizzle(row,col)],
                p.codes + std::int64_t(row_begin + row) * p.k + k_begin + col);
        }
#pragma unroll
        for (int i = tid; i < Tokens * Vectors; i += Tile::threads) {
            const int row = i / Vectors, col = (i % Vectors) * 16;
            const int token = token_begin + row;
            const bool live = token < p.tokens;
            common::cp_async_zfill<16,Cache::cg>(
                &inputs[slot][shared_row(row)][swizzle(row,col)],
                a.codes + (std::int64_t(domain)*p.tokens + (live ? token : 0)) * p.k + k_begin + col,
                live ? 16 : 0);
        }
        common::cp_commit();
    };

    const int steps = p.k / K;
#pragma unroll
    for (int slot = 0; slot < Stages - 1; ++slot)
        if (slot < steps) stage(slot, slot * K);

    int accum[TokenMmas][4]{};
    for (int step = 0; step < steps; ++step) {
        if (step + Stages - 1 <= steps) common::cp_wait<Stages - 2>();
        else common::cp_wait<0>();
        __syncthreads();
        if (step + Stages - 1 < steps) stage((step + Stages - 1) % Stages, (step + Stages - 1) * K);
        const int slot = step % Stages;
#pragma unroll
        for (int k = 0; k < K; k += 32) {
            unsigned w[4];
            const int row = warp_row + (lane & 7) + (lane & 8);
            const int col = k + (lane >> 4) * 16;
            common::ldmatrix_x4(w[0],w[1],w[2],w[3],
                common::smem_addr(&weights[slot][shared_row(row)][swizzle(row,col)]));
#pragma unroll
            for (int token_tile = 0; token_tile < TokenMmas; ++token_tile) {
                unsigned x[2];
                const int r = warp_token + token_tile * 8 + (lane & 7);
                const int c = k + ((lane >> 3) & 1) * 16;
                common::ldmatrix_x2(x[0],x[1],
                    common::smem_addr(&inputs[slot][shared_row(r)][swizzle(r,c)]));
                auto& sums = accum[token_tile];
                common::mma_s8(sums[0],sums[1],sums[2],sums[3],w[0],w[1],w[2],w[3],x[0],x[1]);
            }
        }
    }

#pragma unroll
    for (int tile = 0; tile < TokenMmas; ++tile) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row_begin + warp_row + (lane >> 2) + (i >= 2 ? 8 : 0);
            const int token = token_begin + warp_token + tile * 8 + (lane & 3) * 2 + (i & 1);
            if (token < p.tokens) {
                const auto scale_row = std::int64_t(row / 128) * (128 + p.k) + row % 128;
                const float scale = __bfloat162float(p.scales[scale_row]);
                const float dot = __fmul_rn(float(accum[tile][i]), a.scales[domain * p.tokens + token]);
                const float value[1] = {dot * scale};
                linear_finish_row(output, epilogue, row, token, value, 1);
            }
        }
    }
}

template<class Output,class Epilogue>
bool launch_short_s8(PquantOperands p, PquantA8Workspace a, Output output,
                     Epilogue epilogue, hipStream_t stream) {
    if (p.tokens < 17 || p.tokens > 32 || p.rows % 32 || p.k % 256 ||
        a.outliers.counts || a.residual) return false;
    const auto domains = pquant_domains(p.rows, a.shared_input_scales);
    const auto launch = [&]<class Tile>() {
        constexpr auto fn = short_s8_mma<Tile,Output,Epilogue>;
        const int shared = common::prepare_shared<Tile::bytes,fn,true>();
        const int tiles = (p.tokens + Tile::tokens - 1) / Tile::tokens;
        fn<<<p.rows / Tile::rows * tiles,Tile::threads,shared,stream>>>(p,a,domains,output,epilogue);
    };
    if (p.rows >= 3 * p.k || (domains.count == 1 && p.rows >= p.k))
        launch.template operator()<ShortS8Schedule<32,128,3>>();
    else
        launch.template operator()<ShortS8Schedule<16,256,2>>();
    return true;
}

} // namespace shifter_native::ops::detail
