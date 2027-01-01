#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/a8_outliers.cuh"
#include "shifter_quant/hip/convert.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"
#include "shifter_quant/hip/mma.cuh"
#include "shifter_quant/hip/pipeline.cuh"
#include "shifter_quant/hip/tma_layout.cuh"
#include "shifter_quant/hip/token_major_mma_epilogue.cuh"
#include <type_traits>
namespace shifter_native::ops::detail {
struct alignas(128) PquantS8TmaDescriptors { CUtensorMap activation[4],weight; };

// gfx12: when every warp covers whole 16-row tiles (kMmaRows even), the stages run native 16x16x16 WMMA tiles
// instead of emulated m16n8k32 fragments. A tile multiplies 16 weight rows (A) by 16 tokens (B): lane
// (n = l & 15, h = l >> 4) reads 16 bytes of weight row n and of token n at logical byte 32 * step + 16 * h, and
// the step's two WMMAs take bytes 0..7 and 8..15 of them. The products are exact INT32, so this K order gives the
// m16n8k32 sums exactly. Between stages, accumulators[m][2p + (e >> 2)][e & 3] holds element e of tile (token
// tile m, row tile p), D[row 16p + 8(l >> 4) + e][token 16m + (l & 15)]; pquant_s8_publish, called once after
// the last stage, rearranges them into the m16n8 fragment layout the epilogues read.
template <class Schedule>
inline constexpr bool kPquantS8Wmma = Schedule::kMmaRows % 2 == 0;

namespace pquant_wmma {
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 shared_segment(const std::uint8_t* base) {
    return *reinterpret_cast<const uint4*>(base);
}

template <class Schedule>
__device__ __forceinline__ void multiply(int (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                                         int token_tile, int row_tile, uint4 weights, uint4 tokens) {
    v8i d;
#pragma unroll
    for (int e = 0; e < 8; ++e) d[e] = accumulators[token_tile][2 * row_tile + (e >> 2)][e & 3];
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, v2i{int(weights.x), int(weights.y)}, true, v2i{int(tokens.x), int(tokens.y)}, d, false);
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, v2i{int(weights.z), int(weights.w)}, true, v2i{int(tokens.z), int(tokens.w)}, d, false);
#pragma unroll
    for (int e = 0; e < 8; ++e) accumulators[token_tile][2 * row_tile + (e >> 2)][e & 3] = d[e];
}

// Branches > 1 pairs the stage: row tiles in the upper half of the warp's rows take the second activation plane.
template <class Schedule, int Branches>
__device__ __forceinline__ void stage(const std::uint8_t* const (&activation_stage)[Branches],
                                      const std::uint8_t* weight_stage,
                                      int (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], int warp,
                                      int lane) {
    constexpr int BK = Schedule::kBlockK, Tiles = Schedule::kMmaRows / 2;
    static_assert(Tiles % Branches == 0, "each branch covers whole WMMA row tiles");
    const int warp_token = warp / Schedule::kWarpsRows, warp_row = warp % Schedule::kWarpsRows;
    const int n = lane & 15, h = lane >> 4;
#pragma unroll
    for (int step = 0; step < BK / 32; ++step) {
        const int logical = step * 32 + h * 16;
        uint4 weights[Tiles], tokens[Branches][Schedule::kMmaTokens];
#pragma unroll
        for (int p = 0; p < Tiles; ++p) {
            const int row = warp_row * Schedule::kWarpRows + p * 16 + n;
            weights[p] = shared_segment(weight_stage + row * BK + mma_shared_byte<Schedule>(row, logical));
        }
#pragma unroll
        for (int branch = 0; branch < Branches; ++branch)
#pragma unroll
            for (int m = 0; m < Schedule::kMmaTokens; ++m) {
                const int token = warp_token * Schedule::kWarpTokens + m * 16 + n;
                tokens[branch][m] = shared_segment(activation_stage[branch] + token * BK +
                                                   mma_shared_byte<Schedule>(token, logical));
            }
#pragma unroll
        for (int m = 0; m < Schedule::kMmaTokens; ++m)
#pragma unroll
            for (int p = 0; p < Tiles; ++p)
                multiply<Schedule>(accumulators, m, p, weights[p], tokens[p / (Tiles / Branches)][m]);
    }
}
} // namespace pquant_wmma

// Rearrange WMMA-layout accumulators into m16n8 fragments: c{0,1,2,3} = D[g / g+8][2t / 2t+1] of 8-row group
// 2p + q, where lane L = 4g + t. Fragment entry (u = token half, q, b) of lane L is element 2t + b of tile lane
// g + 8u + 16q. In round r, lane L reads entries k = (u, q) = t ^ r, and each tile lane supplies the pair its one
// reader in that round wants, so four rounds of two permutes deliver all eight entries.
template <class Schedule>
__device__ __forceinline__ void pquant_s8_publish(int (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                                                  int lane) {
    if constexpr (kPquantS8Wmma<Schedule>) {
        const unsigned l = unsigned(lane), t = l & 3, g = l >> 2;
        const unsigned own = ((l >> 3) & 1) | ((l >> 4) << 1);
#pragma unroll
        for (int m = 0; m < Schedule::kMmaTokens; ++m)
#pragma unroll
            for (int p = 0; p < Schedule::kMmaRows / 2; ++p) {
                unsigned v[8], c[4][2] = {};
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = unsigned(accumulators[m][2 * p + (e >> 2)][e & 3]);
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) {
                    const unsigned give = own ^ r, k = t ^ r;
                    const unsigned source = g + 8 * (k & 1) + 16 * (k >> 1);
                    const unsigned x0 = common::mma_detail::from_lane(
                        common::mma_detail::pick4(give, v[0], v[2], v[4], v[6]), source);
                    const unsigned x1 = common::mma_detail::from_lane(
                        common::mma_detail::pick4(give, v[1], v[3], v[5], v[7]), source);
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        c[j][0] = k == j ? x0 : c[j][0];
                        c[j][1] = k == j ? x1 : c[j][1];
                    }
                }
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int u = 0; u < 2; ++u)
#pragma unroll
                        for (int b = 0; b < 2; ++b)
                            accumulators[m][2 * p + q][2 * u + b] = int(c[u + 2 * q][b]);
            }
    }
}
// INT32 accumulators take INT8 products; FP32 accumulators take BF16 products of tiles with the same bytes a row.
template <class Schedule, class Sum>
__device__ __forceinline__ void
pquant_s8_compute_stage(const std::uint8_t* activation_stage, const std::uint8_t* weight_stage,
                      Sum (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], int warp,
                      int lane) {
    if constexpr (kPquantS8Wmma<Schedule> && std::is_same_v<Sum, int>) {
        const std::uint8_t* const planes[1] = {activation_stage};
        pquant_wmma::stage<Schedule, 1>(planes, weight_stage, accumulators, warp, lane);
        return;
    }
    constexpr int BK        = Schedule::kBlockK;
    const int warp_token    = warp / Schedule::kWarpsRows;
    const int warp_row      = warp % Schedule::kWarpsRows;
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const auto multiply = [](auto&&... operands) {
        if constexpr (std::is_same_v<Sum, float>) common::mma_bf16(operands...);
        else common::mma_s8(operands...);
    };
    auto load_fragments     = [&](int k_step, unsigned(&a_fragments)[Schedule::kMmaTokens][4],
                              unsigned(&b_fragments)[Schedule::kMmaRows][2]) {
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
            const int logical_byte  = k_step * 32 + a_column_byte;
            const int physical_byte = mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x4(a_fragments[mma_token][0], a_fragments[mma_token][1],
                                a_fragments[mma_token][2], a_fragments[mma_token][3],
                                common::smem_addr(activation_stage + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int row           = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
            const int logical_byte  = k_step * 32 + b_column_byte;
            const int physical_byte = mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x2(b_fragments[mma_row][0], b_fragments[mma_row][1],
                                common::smem_addr(weight_stage + row * BK + physical_byte));
        }
    };

    if constexpr (Schedule::kFragmentPipeline == MmaFragmentPipeline::PingPong) {
        unsigned a_fragments[2][Schedule::kMmaTokens][4];
        unsigned b_fragments[2][Schedule::kMmaRows][2];
        load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            const int slot = k_step & 1;
            if (k_step + 1 < Schedule::kMmaK) {
                load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
            }
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    multiply(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[slot][mma_token][0], a_fragments[slot][mma_token][1],
                        a_fragments[slot][mma_token][2], a_fragments[slot][mma_token][3],
                        b_fragments[slot][mma_row][0], b_fragments[slot][mma_row][1]);
                }
            }
        }
    } else {
        unsigned a_fragments[Schedule::kMmaTokens][4];
        unsigned b_fragments[Schedule::kMmaRows][2];
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            load_fragments(k_step, a_fragments, b_fragments);
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    multiply(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[mma_token][0], a_fragments[mma_token][1],
                        a_fragments[mma_token][2], a_fragments[mma_token][3],
                        b_fragments[mma_row][0], b_fragments[mma_row][1]);
                }
            }
        }
    }
}
template <class Schedule>
__device__ __forceinline__ void
pquant_s8_compute_paired_stage(const std::uint8_t* activation_stage, const std::uint8_t* activation_up, const std::uint8_t* weight_stage,
                      int (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], int warp,
                      int lane) {
    if constexpr (kPquantS8Wmma<Schedule>) {
        const std::uint8_t* const planes[2] = {activation_stage, activation_up};
        pquant_wmma::stage<Schedule, 2>(planes, weight_stage, accumulators, warp, lane);
        return;
    }
    constexpr int BK        = Schedule::kBlockK;
    const int warp_token    = warp / Schedule::kWarpsRows;
    const int warp_row      = warp % Schedule::kWarpsRows;
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    auto load_fragments     = [&](int k_step, unsigned(&a_fragments)[2][Schedule::kMmaTokens][4],
                              unsigned(&b_fragments)[Schedule::kMmaRows][2]) {
#pragma unroll
        for(int branch=0;branch<2;++branch)
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
            const int logical_byte  = k_step * 32 + a_column_byte;
            const int physical_byte = mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x4(a_fragments[branch][mma_token][0], a_fragments[branch][mma_token][1],
                                a_fragments[branch][mma_token][2], a_fragments[branch][mma_token][3],
                                common::smem_addr((branch?activation_up:activation_stage) + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int row           = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
            const int logical_byte  = k_step * 32 + b_column_byte;
            const int physical_byte = mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x2(b_fragments[mma_row][0], b_fragments[mma_row][1],
                                common::smem_addr(weight_stage + row * BK + physical_byte));
        }
    };

    if constexpr (Schedule::kFragmentPipeline == MmaFragmentPipeline::PingPong) {
        unsigned a_fragments[2][2][Schedule::kMmaTokens][4];
        unsigned b_fragments[2][Schedule::kMmaRows][2];
        load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            const int slot = k_step & 1;
            if (k_step + 1 < Schedule::kMmaK) {
                load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
            }
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    common::mma_s8(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[slot][mma_row>=Schedule::kMmaRows/2][mma_token][0], a_fragments[slot][mma_row>=Schedule::kMmaRows/2][mma_token][1],
                        a_fragments[slot][mma_row>=Schedule::kMmaRows/2][mma_token][2], a_fragments[slot][mma_row>=Schedule::kMmaRows/2][mma_token][3],
                        b_fragments[slot][mma_row][0], b_fragments[slot][mma_row][1]);
                }
            }
        }
    } else {
        unsigned a_fragments[2][Schedule::kMmaTokens][4];
        unsigned b_fragments[Schedule::kMmaRows][2];
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            load_fragments(k_step, a_fragments, b_fragments);
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    common::mma_s8(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[mma_row>=Schedule::kMmaRows/2][mma_token][0], a_fragments[mma_row>=Schedule::kMmaRows/2][mma_token][1],
                        a_fragments[mma_row>=Schedule::kMmaRows/2][mma_token][2], a_fragments[mma_row>=Schedule::kMmaRows/2][mma_token][3],
                        b_fragments[mma_row][0], b_fragments[mma_row][1]);
                }
            }
        }
    }
}
template <class Schedule, bool FullTokens, class Epilogue, class Output, class RowPolicy>
__device__ __forceinline__ void
pquant_finish_s8_tile(Output output, Epilogue epilogue, RowPolicy row_policy,
                    unsigned char* shared_raw,
                    int (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                    const float* activation_scales, const __hip_bfloat16* weight_scales,
                    int row_begin, int token_begin, int rows, int tokens, int input_rows, int warp, int lane, PquantOperands p, PquantA8Workspace a, int domain) {
    constexpr bool PairRows = RowPolicy::kPaired;
    constexpr int BM = Schedule::kBlockTokens, BN = Schedule::kBlockRows;
    constexpr int producers = [] {
        if constexpr (requires { Schedule::kProducerThreads; })
            return Schedule::kProducerThreads;
        else
            return 0;
    }();
    constexpr int THREADS     = Schedule::kThreads - producers;
    const int tid             = warp * 32 + lane;
    const int warp_token      = warp / Schedule::kWarpsRows;
    const int warp_row        = warp % Schedule::kWarpsRows;
    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators,
                                                            row_begin, token_begin, rows, tokens);
    };
    static_assert(!PairRows || collective, "paired rows require a collective epilogue");
    const int accumulator_token = lane >> 2;
    const int accumulator_row   = 2 * (lane & 3);
    constexpr int output_stride = BN + 8;
    auto* shared_output         = reinterpret_cast<__hip_bfloat16*>(shared_raw);
    const bool corrected=a.outliers.counts!=nullptr;
    if(corrected) {
        const auto tile=pquant_stage_outliers<BM,THREADS>(p,a,shared_raw,token_begin,domain,tid);
#pragma unroll
        for(int mt=0;mt<Schedule::kMmaTokens;++mt) {
            const int t0=warp_token*Schedule::kWarpTokens+mt*16+(lane>>2);
#pragma unroll
            for(int mr=0;mr<Schedule::kMmaRows;++mr) {
                const int r0=warp_row*Schedule::kWarpRows+mr*8+2*(lane&3);
#pragma unroll
                for(int j=0;j<4;++j) {
                    const int t=t0+(j>=2?8:0),row=row_policy.weight_row(row_begin,r0+(j&1),rows);
                    float value=0.f;
                    if(token_begin+t<tokens){const float co=__bfloat162float(weight_scales[std::int64_t(row/128)*(128+input_rows)+row%128]);value=(float(accumulators[mt][mr][j])*activation_scales[token_begin+t]+pquant_tile_outlier_dot(p,tile,row,t))*co;}
                    accumulators[mt][mr][j]=__float_as_int(value);
                }
            }
        }
        asm volatile("bar.sync 1, %0;"::"r"(THREADS):"memory");
    }
    if constexpr(std::is_same_v<Epilogue,LinearResidualAddEpilogue>) {
        // Stage unrounded FP32 projection values. Each final output vector
        // consumes its residual exactly once, before the sole BF16 rounding.
        constexpr int Half=BM/2,Stride=BN+8;
        auto* values=reinterpret_cast<float*>(shared_raw);
        for(int part=0;part<2;++part) {
            asm volatile("bar.sync 1, %0;"::"r"(THREADS):"memory");
#pragma unroll
            for(int mt=0;mt<Schedule::kMmaTokens;++mt) {
                const int t0=warp_token*Schedule::kWarpTokens+mt*16+(lane>>2);
#pragma unroll
                for(int mr=0;mr<Schedule::kMmaRows;++mr) {
                    const int r0=warp_row*Schedule::kWarpRows+mr*8+2*(lane&3);
#pragma unroll
                    for(int j=0;j<4;++j) {
                        const int t=t0+(j>=2?8:0),r=r0+(j&1),row=row_begin+r;
                        if(t>=part*Half&&t<(part+1)*Half&&token_begin+t<tokens) {
                            const float co=__bfloat162float(weight_scales[std::int64_t(row/128)*(128+input_rows)+row%128]);
                            values[(t-part*Half)*Stride+r]=corrected?__int_as_float(accumulators[mt][mr][j]):float(accumulators[mt][mr][j])*activation_scales[token_begin+t]*co;
                        }
                    }
                }
            }
            asm volatile("bar.sync 1, %0;"::"r"(THREADS):"memory");
            for(int task=tid;task<Half*(BN/8);task+=THREADS) {
                const int t=task/(BN/8),r=(task%(BN/8))*8,token=token_begin+part*Half+t;
                if(token<tokens) {
                    unsigned packed[4];
#pragma unroll
                    for(int pair=0;pair<4;++pair) {
                        const int row=row_begin+r+pair*2;
                        const auto v=__floats2bfloat162_rn(epilogue.apply(row,token,values[t*Stride+r+pair*2]),epilogue.apply(row+1,token,values[t*Stride+r+pair*2+1]));
                        packed[pair]=*reinterpret_cast<const unsigned*>(&v);
                    }
                    linear_store_bf16_vector(output,row_begin+r,token,make_uint4(packed[0],packed[1],packed[2],packed[3]));
                }
            }
        }
        return;
    }

#pragma unroll
    for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
        const int token0 =
            token_begin + warp_token * Schedule::kWarpTokens + mma_token * 16 + accumulator_token;
        const int token1 = token0 + 8;
        const float activation_scale0 =
            (FullTokens || token0 < tokens) ? __ldg(activation_scales + token0) : 0.0F;
        const float activation_scale1 =
            (FullTokens || token1 < tokens) ? __ldg(activation_scales + token1) : 0.0F;
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int local_row0  = warp_row * Schedule::kWarpRows + mma_row * 8 + accumulator_row;
            const int parent_row0 = row_policy.weight_row(row_begin, local_row0, rows);
            const int parent_row1 = row_policy.weight_row(row_begin, local_row0 + 1, rows);
            const auto scale_index=std::int64_t(parent_row0/128)*(128+input_rows)+parent_row0%128;
            const float2 weight_scale=common::bf16x2_bits_to_float2(common::load_ldg<std::uint32_t>(weight_scales+scale_index));
            float value00 =
                corrected?__int_as_float(accumulators[mma_token][mma_row][0]):accumulators[mma_token][mma_row][0] * activation_scale0 * weight_scale.x;
            float value01 =
                corrected?__int_as_float(accumulators[mma_token][mma_row][1]):accumulators[mma_token][mma_row][1] * activation_scale0 * weight_scale.y;
            float value10 =
                corrected?__int_as_float(accumulators[mma_token][mma_row][2]):accumulators[mma_token][mma_row][2] * activation_scale1 * weight_scale.x;
            float value11 =
                corrected?__int_as_float(accumulators[mma_token][mma_row][3]):accumulators[mma_token][mma_row][3] * activation_scale1 * weight_scale.y;
            if constexpr (collective) {
                accumulators[mma_token][mma_row][0] = value00;
                accumulators[mma_token][mma_row][1] = value01;
                accumulators[mma_token][mma_row][2] = value10;
                accumulators[mma_token][mma_row][3] = value11;
            } else {
                if (FullTokens || token0 < tokens) {
                    const float2 value = epilogue_row_pair(epilogue, parent_row0, parent_row1,
                                                           token0, make_float2(value00, value01));
                    value00            = value.x;
                    value01            = value.y;
                }
                if (FullTokens || token1 < tokens) {
                    const float2 value = epilogue_row_pair(epilogue, parent_row0, parent_row1,
                                                           token1, make_float2(value10, value11));
                    value10            = value.x;
                    value11            = value.y;
                }
                auto* destination0 = reinterpret_cast<__hip_bfloat162*>(
                    shared_output + (token0 - token_begin) * output_stride + local_row0);
                auto* destination1 = reinterpret_cast<__hip_bfloat162*>(
                    shared_output + (token1 - token_begin) * output_stride + local_row0);
                *destination0 = __floats2bfloat162_rn(value00, value01);
                *destination1 = __floats2bfloat162_rn(value10, value11);
            }
        }
    }
    asm volatile("bar.sync 1, %0;"::"r"(THREADS):"memory");

    if constexpr (collective) {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators,
                                                            row_begin, token_begin, rows, tokens);
    } else {
        constexpr int stored_rows       = PairRows ? BN / 2 : BN;
        constexpr int vectors_per_token = stored_rows / 8;
        constexpr int output_vectors    = BM * vectors_per_token;
        for (int task = tid; task < output_vectors; task += THREADS) {
            const int token_local = task / vectors_per_token;
            const int row_vector  = task - token_local * vectors_per_token;
            const int token       = token_begin + token_local;
            if constexpr (FullTokens) {
                const uint4 values = common::load_vec<uint4>(
                    shared_output + token_local * output_stride + row_vector * 8);
                linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
            } else if (token < tokens) {
                const uint4 values = common::load_vec<uint4>(
                    shared_output + token_local * output_stride + row_vector * 8);
                linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
            }
        }
    }
}
template<class S,class Output,class Epilogue>
__global__ __launch_bounds__(S::kThreads,S::kMinBlocksPerSm) void pquant_s8_tma_kernel(
    const __grid_constant__ PquantS8TmaDescriptors descriptors,PquantOperands p,
    PquantA8Workspace a,PquantDomains domains,Output output,Epilogue epilogue) {
    constexpr int BT=S::kBlockTokens,BR=S::kBlockRows,BK=S::kBlockK,Stages=S::kStages;
    int rt,tt;mma_tile_coordinates<S>(blockIdx.x,p.rows/BR,(p.tokens+BT-1)/BT,rt,tt);
    const int rb=rt*BR,tb=tt*BT,domain=domains.index(rb);
    extern __shared__ __align__(128) unsigned char mem[];
    auto* activation=mem;auto* weight=activation+Stages*BT*BK;
    auto* full=reinterpret_cast<std::uint64_t*>(mem+tma_scratch_bytes<S,Epilogue>);
    auto* empty=full+Stages;
    if(threadIdx.x==0) {
#pragma unroll
        for(int stage=0;stage<Stages;++stage) {
            common::cta_mbarrier_init(full+stage,1);
            common::cta_mbarrier_init(empty+stage,S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if(threadIdx.x<S::kProducerThreads) {
        if(threadIdx.x==0)for(int kt=0;kt<p.k/BK;++kt) {
            const int stage=kt%Stages;
            common::cta_mbarrier_wait(empty+stage,1U^((kt/Stages)&1U));
            common::cta_mbarrier_arrive_expect_tx(full+stage,(BT+BR)*BK);
            common::tma_load_2d(activation+stage*BT*BK,&descriptors.activation[domain],kt*BK,tb,full+stage);
            common::tma_load_2d(weight+stage*BR*BK,&descriptors.weight,kt*BK,rb,full+stage);
        }
        return;
    }
    const int tid=int(threadIdx.x)-S::kProducerThreads,warp=tid/32,lane=tid&31;
    int acc[S::kMmaTokens][S::kMmaRows][4]={};
    for(int kt=0;kt<p.k/BK;++kt) {
        const int stage=kt%Stages;
        common::cta_mbarrier_wait(full+stage,(kt/Stages)&1U);
        pquant_s8_compute_stage<S>(activation+stage*BT*BK,weight+stage*BR*BK,acc,warp,lane);
        // Generic-proxy LDMATRIX reads must complete before the async-proxy TMA overwrite.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");__syncwarp();if(!lane)common::cta_mbarrier_arrive(empty+stage);
    }
    asm volatile("bar.sync 1, %0;"::"r"(S::kConsumerWarps*32):"memory");
    pquant_s8_publish<S>(acc,lane);
    pquant_finish_s8_tile<S,false>(linear_output_tile<BR>(output,rb),epilogue,IdentityRows{},mem,acc,
        a.scales+domain*p.tokens,p.scales,rb,tb,p.rows,p.tokens,p.k,warp,lane,p,a,domain);
}
// Native warp-paired SwiGLU TMA schedule. The only extra stage is the
// second activation plane required by the existing independent gate/up ci.
template<class S,class Output>
__global__ __launch_bounds__(S::kThreads,S::kMinBlocksPerSm) void pquant_s8_paired_tma_kernel(
 const __grid_constant__ PquantS8TmaDescriptors descriptors,PquantOperands p,
 PquantA8Workspace a,Output output) {
 constexpr int BT=S::kBlockTokens,BR=S::kBlockRows,BK=S::kBlockK,Stages=S::kStages;
 constexpr int storage=Stages*(2*BT+BR)*BK;
 constexpr int epi=SwiGluTokenMajorMmaEpilogue::kSharedBytes<S>;
 constexpr int scratch=((storage>epi?storage:epi)+127)/128*128;
 int rt,tt;mma_tile_coordinates<S>(blockIdx.x,p.rows/BR,(p.tokens+BT-1)/BT,rt,tt);
 const int rb=rt*BR/2,tb=tt*BT;
 extern __shared__ __align__(128) unsigned char mem[];
 auto* activation=mem;auto* activation_up=activation+Stages*BT*BK;
 auto* weight=activation_up+Stages*BT*BK;
 auto* full=reinterpret_cast<std::uint64_t*>(mem+scratch);auto* empty=full+Stages;
 const SwiGluTokenMajorMmaRows<S> row_policy{};
 if(threadIdx.x==0) {
#pragma unroll
  for(int st=0;st<Stages;++st) {common::cta_mbarrier_init(full+st,1);common::cta_mbarrier_init(empty+st,S::kConsumerWarps);}
  common::cta_mbarrier_fence_init();
 }
 __syncthreads();
 if(threadIdx.x<S::kProducerThreads) {
  if(!threadIdx.x)for(int kt=0;kt<p.k/BK;++kt) {
   const int st=kt%Stages;
   common::cta_mbarrier_wait(empty+st,1U^((kt/Stages)&1U));
   common::cta_mbarrier_arrive_expect_tx(full+st,(2*BT+BR)*BK);
   common::tma_load_2d(activation+st*BT*BK,&descriptors.activation[0],kt*BK,tb,full+st);
   common::tma_load_2d(activation_up+st*BT*BK,&descriptors.activation[1],kt*BK,tb,full+st);
#pragma unroll
   for(int local=0;local<BR;local+=S::kWarpRows/2)
    common::tma_load_2d(weight+(st*BR+local)*BK,&descriptors.weight,kt*BK,row_policy.weight_row(rb,local,p.rows),full+st);
  }
  return;
 }
 const int tid=int(threadIdx.x)-S::kProducerThreads,warp=tid/32,lane=tid&31;
 int acc[S::kMmaTokens][S::kMmaRows][4]={};
 for(int kt=0;kt<p.k/BK;++kt) {
  const int st=kt%Stages;common::cta_mbarrier_wait(full+st,(kt/Stages)&1U);
  pquant_s8_compute_paired_stage<S>(activation+st*BT*BK,activation_up+st*BT*BK,weight+st*BR*BK,acc,warp,lane);
  // Generic-proxy LDMATRIX reads must complete before the async-proxy TMA overwrite.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");__syncwarp();if(!lane)common::cta_mbarrier_arrive(empty+st);
 }
 asm volatile("bar.sync 1, %0;"::"r"(S::kConsumerWarps*32):"memory");
 pquant_s8_publish<S>(acc,lane);
 PquantOutlierTile tiles[2]{};
 if(a.outliers.counts){tiles[0]=pquant_stage_outliers<BT,S::kConsumerWarps*32>(p,a,mem,tb,0,tid);tiles[1]=pquant_stage_outliers<BT,S::kConsumerWarps*32>(p,a,mem+BT*(1+2*kPquantOutlierSlots)*sizeof(int),tb,1,tid);}
 float values[S::kMmaTokens][S::kMmaRows][4];
#pragma unroll
 for(int mt=0;mt<S::kMmaTokens;++mt) {
  const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2);
#pragma unroll
  for(int mr=0;mr<S::kMmaRows;++mr) {
   const int local=(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
   const int domain=mr>=S::kMmaRows/2;
#pragma unroll
   for(int j=0;j<4;++j) {
    const int token=t+(j>=2?8:0),row=row_policy.weight_row(rb,local+(j&1),p.rows);
    const float co=__bfloat162float(p.scales[std::int64_t(row/128)*(128+p.k)+row%128]);
    values[mt][mr][j]=(float(acc[mt][mr][j])*(token<p.tokens?a.scales[domain*p.tokens+token]:0.f)+(a.outliers.counts&&token<p.tokens?pquant_tile_outlier_dot(p,tiles[domain],row,token-tb):0.f))*co;
   }
  }
 }
 asm volatile("bar.sync 1, %0;"::"r"(S::kConsumerWarps*32):"memory");
 SwiGluTokenMajorMmaEpilogue{}.template finish_tile<S,false>(linear_output_tile<BR/2>(output,rb),mem,values,rb,tb,p.rows,p.tokens);
}
template<class S,class Output,class Epilogue>
__global__ __launch_bounds__(S::kThreads,S::kMinBlocksPerSm) void pquant_s8_int32_tma_kernel(
    const __grid_constant__ PquantS8TmaDescriptors descriptors,PquantOperands p,
    PquantA8Workspace a,PquantDomains domains,Output output,Epilogue epilogue) {
    constexpr int BT=S::kBlockTokens,BR=S::kBlockRows,BK=S::kBlockK,Stages=S::kStages;
    int rt,tt;mma_tile_coordinates<S>(blockIdx.x,p.rows/BR,(p.tokens+BT-1)/BT,rt,tt);
    const int rb=rt*BR,tb=tt*BT,domain=domains.index(rb);
    extern __shared__ __align__(128) unsigned char mem[];
    auto* activation=mem;auto* weight=activation+Stages*BT*BK;
    auto* full=reinterpret_cast<std::uint64_t*>(mem+tma_scratch_bytes<S,Epilogue>);
    auto* empty=full+Stages;
    if(threadIdx.x==0) {
#pragma unroll
        for(int stage=0;stage<Stages;++stage) {
            common::cta_mbarrier_init(full+stage,1);
            common::cta_mbarrier_init(empty+stage,S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if(threadIdx.x<S::kProducerThreads) {
        if(threadIdx.x==0)for(int kt=0;kt<p.k/BK;++kt) {
            const int stage=kt%Stages;
            common::cta_mbarrier_wait(empty+stage,1U^((kt/Stages)&1U));
            common::cta_mbarrier_arrive_expect_tx(full+stage,(BT+BR)*BK);
            common::tma_load_2d(activation+stage*BT*BK,&descriptors.activation[domain],kt*BK,tb,full+stage);
            common::tma_load_2d(weight+stage*BR*BK,&descriptors.weight,kt*BK,rb,full+stage);
        }
        return;
    }
    const int tid=int(threadIdx.x)-S::kProducerThreads,warp=tid/32,lane=tid&31;
    int acc[S::kMmaTokens][S::kMmaRows][4]={};
    for(int kt=0;kt<p.k/BK;++kt) {
        const int stage=kt%Stages;
        common::cta_mbarrier_wait(full+stage,(kt/Stages)&1U);
        pquant_s8_compute_stage<S>(activation+stage*BT*BK,weight+stage*BR*BK,acc,warp,lane);
        // Generic-proxy LDMATRIX reads must complete before the async-proxy TMA overwrite.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");__syncwarp();if(!lane)common::cta_mbarrier_arrive(empty+stage);
    }
    asm volatile("bar.sync 1, %0;"::"r"(S::kConsumerWarps*32):"memory");
    pquant_s8_publish<S>(acc,lane);
    for(int mt=0;mt<S::kMmaTokens;++mt)for(int mr=0;mr<S::kMmaRows;++mr)for(int j=0;j<4;++j) {
        int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
        int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3)+(j&1);
        if(t<p.tokens)a.accum[std::int64_t(t)*p.rows+r]=acc[mt][mr][j];
    }

}

}
