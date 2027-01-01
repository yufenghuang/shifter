#include "hip/hip_runtime.h"
#include "shifter_quant/hip/mma.cuh"
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside the signed-product kernels' implementation namespace.
namespace tiled_signed_mma {

struct Operands {
    const unsigned char* activation;
    const unsigned char* weights;
    const float* activation_scales;
    const float* weight_scales;
    const bf* compact_scales;
    float* pair;
    bf* output;
    int stride, begin, mode, rows, tokens, correction_columns;
};

__device__ __forceinline__ void mma_s4(int (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    common::mma_s4(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1]);
}


template<int k, int Terms, bool Compact>
__global__ __launch_bounds__(128)
void product(Operands problem) {
#if SHIFTER_HIP_CUDA_ARCH >= 800
#if SHIFTER_HIP_CUDA_ARCH >= 900
    if constexpr (Terms != 1) return;
#endif
    constexpr int Rows = 64, Tokens = 128, WarpRows = 32, WarpTokens = 64;
    constexpr int RowMmas = WarpRows / 16, TokenMmas = WarpTokens / 8;
    constexpr int WarpsRows = Rows / WarpRows, Stages = 2, Threads = 128, Group = 4;
    constexpr int StageK = 128, StageBytes = StageK / 2, Vectors = StageBytes / 16;
    static_assert(!Compact || Terms == 1 || Terms == 2);
    __shared__ __align__(16) unsigned char weights[Stages][Rows][StageBytes];
    __shared__ __align__(16) unsigned char activations[Stages][Tokens][StageBytes];
    const int t = problem.tokens, n = problem.rows;
    const int token_begin = (blockIdx.y * Group + blockIdx.x % Group) * Tokens;
    if (token_begin >= t) return;
    const int row_begin = blockIdx.x / Group * Rows;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int warp_row = (warp % WarpsRows) * WarpRows;
    const int warp_token = (warp / WarpsRows) * WarpTokens;
    const int correction_k = problem.correction_columns;
    const int correction_stride = (Terms - 1) * correction_k / 2;
    const int activation_stride = k / 2 + correction_stride;
    const auto* activation = problem.activation;
    const auto swizzle = [](int row, int byte) { return byte ^ ((row & 3) << 4); };
    const auto shared_row = [](int row) { return row ^ ((row >> 2) & 1); };

    float folded[RowMmas][TokenMmas][4]{};
#pragma unroll
    for (int phase = 0; phase < Terms; ++phase) {
        const int width = phase == 0 ? k : k / 8;
        const int offset = phase == 0 ? 0 : (k + (phase - 1) * correction_k) / 2;
        const auto* weight = Compact || phase == 0 ? problem.weights :
            problem.weights + size_t(n)*k/2 + (phase-1)*correction_k/2;
        const int weight_stride = phase == 0 ? k / 2 : correction_stride;
        const int step_count = width / StageK;
        const auto load = [&](int stage, int step) {
            const int byte_begin = step * StageBytes;
            for (int i = tid; i < Rows * Vectors; i += Threads) {
                const int row = i / Vectors, byte = (i % Vectors) * 16;
                auto* dst = &weights[stage][shared_row(row)][swizzle(row, byte)];
                if constexpr (Compact) {
                    const int vector = (byte_begin + byte) / 16;
                    uint4 codes;
                    if constexpr (Terms == 1)
                        codes = compact_products::load_interleaved_g4<k>(weight, row_begin + row, vector);
                    else
                        codes = phase == 0
                            ? compact_products::load_interleaved_main<k>(weight, row_begin + row, vector)
                            : compact_products::load_interleaved_correction<k>(weight, row_begin + row, vector);
                    *reinterpret_cast<uint4*>(dst) = codes;
                } else {
                    common::cp_async<16, Cache::ca>(dst, weight + size_t(row_begin+row)*weight_stride + byte_begin + byte);
                }
            }
            for (int i = tid; i < Tokens * Vectors; i += Threads) {
                const int row = i / Vectors, byte = (i % Vectors) * 16;
                const int token = token_begin + row;
                auto* dst = &activations[stage][shared_row(row)][swizzle(row, byte)];
                const bool valid = token < t;
                const auto* src = activation + size_t(valid ? token : 0) * activation_stride + offset + byte_begin + byte;
                common::cp_async_zfill<16, Cache::ca>(dst, src, valid ? 16 : 0);
            }
            common::cp_commit();
        };

#pragma unroll
        for (int stage = 0; stage < Stages - 1; ++stage)
            if (stage < step_count) load(stage, stage);
        int dots[RowMmas][TokenMmas][4]{};
#pragma unroll 2
        for (int step = 0; step < step_count; ++step) {
            const int stage = step % Stages;
            constexpr int Lookahead = Stages - 1;
            if (step + Lookahead <= step_count) common::cp_wait<Lookahead - 1>();
            else common::cp_wait<0>();
            // The barrier publishes the current tile and releases the
            // stage read on the previous iteration for the next copy.
            __syncthreads();
            if (step + Lookahead < step_count)
                load((step + Lookahead) % Stages, step + Lookahead);
#pragma unroll
            for (int byte = 0; byte < StageBytes; byte += 32) {
                unsigned a[RowMmas][4], b[TokenMmas][2];
#pragma unroll
                for (int i = 0; i < RowMmas; ++i) {
                    const int row = warp_row + i * 16 + (lane & 7) + (((lane >> 3) & 1) * 8);
                    const int col = byte + (lane >> 4) * 16;
                    common::ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                        common::smem_addr(&weights[stage][shared_row(row)][swizzle(row, col)]));
                }
                // x4 can deliver two adjacent eight-token fragments. The high
                // half of the warp supplies the addresses for the second tile.
                constexpr int FragmentGroup = TokenMmas % 2 == 0 ? 2 : 1;
#pragma unroll
                for (int j = 0; j < TokenMmas; j += FragmentGroup) {
                    const int tile = j + (FragmentGroup == 2 ? lane >> 4 : 0);
                    const int row = warp_token + tile * 8 + (lane & 7);
                    const int col = byte + ((lane >> 3) & 1) * 16;
                    const auto address = common::smem_addr(
                        &activations[stage][shared_row(row)][swizzle(row, col)]);
                    if constexpr (FragmentGroup == 2)
                        common::ldmatrix_x4(b[j][0], b[j][1], b[j+1][0], b[j+1][1], address);
                    else
                        common::ldmatrix_x2(b[j][0], b[j][1], address);
                }
#pragma unroll
                for (int i = 0; i < RowMmas; ++i)
#pragma unroll
                    for (int j = 0; j < TokenMmas; ++j) mma_s4(dots[i][j], a[i], b[j]);
            }
        }
        __syncthreads(); // All operands from this phase are consumed before reusing shared memory.


        #pragma unroll
        for (int i = 0; i < RowMmas; ++i) {
            #pragma unroll
            for (int j = 0; j < TokenMmas; ++j) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int row = row_begin + warp_row + i * 16 + (lane >> 2) + (c >= 2 ? 8 : 0);
                    const int token = token_begin + warp_token + j * 8 + 2 * (lane & 3) + (c & 1);
                    if (token >= t) continue;
                    const float ws = Compact
                        ? (Terms == 1 || phase ? __bfloat162float(problem.compact_scales[size_t(row / 128) * (128 + k) + row % 128]) : 1.f)
                        : problem.weight_scales[phase * n + row];
                    const float scale = problem.activation_scales[phase * t + token] * ws;
                    auto& saved = folded[i][j][c];
                    saved = __fmul_rn(__fadd_rn(saved, float(dots[i][j][c])), scale);
                    if (phase + 1 != Terms) continue;
                    const int channel = problem.begin + row;
                    const auto offset = size_t(token) * problem.stride;
                    if (!problem.output) {
                        problem.pair[offset + channel] = saved / (1.f + expf(-saved));
                    } else if (problem.mode == 2) {
                        const int up_channel = channel - problem.stride / 2;
                        problem.output[size_t(token) * (problem.stride / 2) + up_channel] =
                            __float2bfloat16_rn(saved * problem.pair[offset + up_channel]);
                    } else {
                        auto& output = problem.output[offset + channel];
                        const float value = problem.mode == 1 ? saved + __bfloat162float(output) : saved;
                        output = __float2bfloat16_rn(value);
                    }
                }
            }
        }
    }
#endif
}

template<int k, int Terms, bool Compact = false>
void launch(const Operands& problem, hipStream_t stream) {
    const int tiles = (problem.tokens + 127) / 128;
    const dim3 grid(problem.rows / 64 * 4, (tiles + 3) / 4);
    product<k, Terms, Compact><<<grid, 128, 0, stream>>>(problem);
    CUDA_CHECK(hipGetLastError());
}
}
