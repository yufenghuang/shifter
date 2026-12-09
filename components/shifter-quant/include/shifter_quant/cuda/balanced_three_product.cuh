// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter_quant/cuda/mma.cuh"
#include "shifter_quant/cuda/pipeline.cuh"
#include "shifter_quant/cuda/balanced_tile.cuh"
#include <cuda_bf16.h>
#include <type_traits>

namespace shifter_native::ops::detail::balanced_three {

struct Scratch {
    unsigned char* codes;
    float* scales;
    float* result;
};

// Change only nibbles equal to signed -8, which the balanced contract maps to -7.
__device__ __forceinline__ unsigned clamp_weight_s4(unsigned bits) {
    // Adding seven sets the high bit exactly when the lower three bits
    // are nonzero. The nibble sum cannot carry into the next weight.
    const unsigned lower_nonzero = (bits & 0x77777777u) + 0x77777777u;
    return bits | (((bits & ~lower_nonzero) & 0x88888888u) >> 3);
}

#if SHQ_CUDA_ENABLE_E0M3
using DotAccumulator = float;

__device__ __forceinline__ unsigned sign_magnitude_s4(unsigned bits) {
    const unsigned sign = bits & 0x88888888u;
    const unsigned increment = sign >> 3;
    return (((bits & 0x77777777u) ^ (sign - increment)) + increment) | sign;
}

__device__ __forceinline__ void mma_s4(DotAccumulator (&c)[4], const unsigned (&a)[4],
                                       const unsigned (&b)[2]) {
    // The patched instruction reads sign-magnitude codes with unit scales.
    // Every integer partial sum in a tile is exactly representable in FP32.
    constexpr unsigned unit = 0x38383838u;
    common::mma_e0m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3],
                     b[0], b[1], unit, unit);
}
#else
using DotAccumulator = int;

__device__ __forceinline__ void mma_s4(int (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// The selected schedule groups token blocks over each weight slice for L2
// reuse. A 2x2 grid of warps reuses each fragment across four MMA tiles.
struct ProductSchedule {
    static constexpr int Rows = 64, Tokens = 64;
    static constexpr int WarpRows = 32, WarpTokens = 32;
    static constexpr int Stages = 2, Group = 8;
    static constexpr int Threads = (Rows / WarpRows) * (Tokens / WarpTokens) * 32;
};

// Large gate/up batches can amortize each weight tile over more tokens.
struct WideTokenSchedule : ProductSchedule {
    static constexpr int Tokens = 128, WarpTokens = 64;
    static constexpr int Threads = (Rows / WarpRows) * (Tokens / WarpTokens) * 32;
};

enum class ProductOutput { Linear, Residual, Gate, SwiGlu, PairedSwiGlu };

template<class Schedule, int Branches>
struct ProductOperands {
    static constexpr int StageBytes = 64; // 128 signed INT4 codes.
    unsigned char weights[Branches][Schedule::Stages][Schedule::Rows][StageBytes];
    unsigned char activations[Branches][Schedule::Stages][Schedule::Tokens][StageBytes];
    float row_scales[Branches][Schedule::Rows][3];
    float token_scales[Branches][Schedule::Tokens][3];
};

template<class Schedule>
union PairedSwiGluShared {
    ProductOperands<Schedule, 2> operands;
    float gate[Schedule::Tokens][Schedule::Rows];
};

template<class Schedule, ProductOutput Output>
inline constexpr int product_threads =
    Schedule::Threads * (Output == ProductOutput::PairedSwiGlu ? 2 : 1);

template<class Schedule, ProductOutput Output, bool FullTokenTiles = false, int FixedK = 0, bool TiledWeights = false>
__global__ __launch_bounds__(product_threads<Schedule, Output>)
void product_pipelined(Scratch scratch, const unsigned char* main_weights,
                       const unsigned char* corrections, const unsigned char* auxiliary,
                       const __nv_bfloat16* output_scale, int n, int runtime_k, int t,
                       int domain_rows, bool compact, __nv_bfloat16* output) {
    const int k = FixedK ? FixedK : runtime_k;
    constexpr int Rows = Schedule::Rows, Tokens = Schedule::Tokens;
    constexpr int WarpRows = Schedule::WarpRows, WarpTokens = Schedule::WarpTokens;
    constexpr int Stages = Schedule::Stages, Threads = Schedule::Threads, Group = Schedule::Group;
    static_assert(Stages >= 2);
    // Every supported full and G8 K is divisible by 128. Each stage feeds
    // two native S4 MMA steps and holds both operands in packed form.
    constexpr int StageK = 128, StageBytes = StageK / 2;
    constexpr int WarpsRows = Rows / WarpRows;
    constexpr int RowMmas = WarpRows / 16, TokenMmas = WarpTokens / 8;
    constexpr int Vectors = StageBytes / 16;
    constexpr bool Fused = Output == ProductOutput::PairedSwiGlu;
    using Local = std::conditional_t<Fused, unsigned char, ProductOperands<Schedule, 1>>;
    __shared__ __align__(16) Local local;
    extern __shared__ __align__(16) unsigned char shared[];
    auto& memory = *reinterpret_cast<PairedSwiGluShared<Schedule>*>(shared);
    auto& operands = [&]() -> auto& {
        if constexpr (Fused) return memory.operands;
        else return local;
    }();
    const int branch = Fused ? threadIdx.x / Threads : 0;
    auto& weights = operands.weights[branch];
    auto& activations = operands.activations[branch];
    auto& row_scales = operands.row_scales[branch];
    auto& token_scales = operands.token_scales[branch];

    const int token_tile = blockIdx.y * Group + blockIdx.x % Group;
    const int token_begin = token_tile * Tokens;
    if (token_begin >= t) return;
    const bool up = Fused ? branch == 1 : Output == ProductOutput::SwiGlu;
    constexpr bool Paired = Fused || Output == ProductOutput::Gate || Output == ProductOutput::SwiGlu;
    const int output_width = Paired ? n / 2 : n;
    const int row_begin = (blockIdx.x / Group) * Rows + (up ? output_width : 0);
    const int domain = row_begin / domain_rows;
    const int tid = threadIdx.x % Threads, lane = tid % 32, warp = tid / 32;
    const int warp_row = (warp % WarpsRows) * WarpRows;
    const int warp_token = (warp / WarpsRows) * WarpTokens;
    const int correction_k = ((k / 8 + 255) / 256) * 256;
    const int activation_stride = (k + 2 * correction_k) / 2;
    const auto* activation = scratch.codes + size_t(domain) * t * activation_stride;
    const auto* weight_sum_scale = reinterpret_cast<const float*>(auxiliary + size_t(n) * k / 16);

    // XOR the vector column and one row bit to spread each ldmatrix
    // matrix's eight 16-byte segments over the 32 shared-memory banks.
    const auto swizzle = [](int row, int byte) { return byte ^ ((row & 3) << 4); };
    const auto shared_row = [](int row) { return row ^ ((row >> 2) & 1); };

    // The factors are separable by row and token. Compute each division once
    // per tile, keeping the original FP32 multiply/divide order at each output.
    for (int i = tid; i < Rows; i += Threads) {
        const int row = row_begin + i;
        const auto scale_index = compact ? row : size_t(row / 128) * (128 + k) + row % 128;
        const float co = __bfloat162float(output_scale[scale_index]);
        const float sw2 = co * weight_sum_scale[row];
        row_scales[i][0] = co / co;
        row_scales[i][1] = co / sw2;
        row_scales[i][2] = sw2;
    }
    for (int i = tid; i < Tokens; i += Threads) {
        const int token = token_begin + i;
        if (!FullTokenTiles && token >= t) continue;
        const auto* sa = scratch.scales + size_t(domain) * 3 * t + token;
        token_scales[i][0] = sa[0] / sa[t];
        token_scales[i][1] = sa[t] / sa[2 * t];
        token_scales[i][2] = sa[2 * t];
    }
    // Gate and up own disjoint operand tiles. Reserve barrier 0 for the
    // block-wide handoff before the branches share the FP32 gate tile.
    const auto sync_operands = [&] {
        if constexpr (Fused) {
            static_assert(Threads % 32 == 0);
            asm volatile("bar.sync %0, %1;" :: "r"(branch + 1), "n"(Threads) : "memory");
        } else {
            __syncthreads();
        }
    };
    float folded[RowMmas][TokenMmas][4]{};
#pragma unroll
    for (int phase = 0; phase < 3; ++phase) {
        const int width = phase == 0 ? k : k / 8;
        const int offset = phase == 0 ? 0 : (k + (phase - 1) * correction_k) / 2;
        const auto* weight = phase == 0 ? main_weights : phase == 1 ? corrections : auxiliary;
        const int step_count = width / StageK;
        const auto load = [&](int stage, int step) {
            const int byte_begin = step * StageBytes;
            for (int i = tid; i < Rows * Vectors; i += Threads) {
                const int row = i / Vectors, byte = (i % Vectors) * 16;
                auto* dst = &weights[stage][shared_row(row)][swizzle(row, byte)];
                const auto* src = weight + size_t(row_begin + row) * (width / 2) + byte_begin + byte;
                if constexpr (TiledWeights) {
                    const int source_row = row_begin + row;
                    if (phase == 0) {
                        src = weight + BalancedTile::index(source_row, (byte_begin + byte)*2, k)/2;
                    } else if (phase == 1) {
                        // A 16-byte correction span covers two 128-column tiles.
                        const int col = (byte_begin + byte)*16;
                        common::cp_async<8, Cache::ca>(dst, weight + BalancedTile::index(source_row,col,k)/16);
                        common::cp_async<8, Cache::ca>(dst+8, weight + BalancedTile::index(source_row,col+128,k)/16);
                        continue;
                    }
                }
                if constexpr (FixedK)
                    common::cp_async_l2_256(dst, src);
                else
                    common::cp_async<16, Cache::cg>(dst, src);
            }
            for (int i = tid; i < Tokens * Vectors; i += Threads) {
                const int row = i / Vectors, byte = (i % Vectors) * 16;
                const int token = token_begin + row;
                const bool valid = FullTokenTiles || token < t;
                auto* dst = &activations[stage][shared_row(row)][swizzle(row, byte)];
                const auto* src = activation + size_t(valid ? token : 0) * activation_stride + offset + byte_begin + byte;
                if constexpr (FixedK && FullTokenTiles)
                    common::cp_async_l2_256(dst, src);
                else
                    common::cp_async_zfill<16, Cache::cg>(dst, src, valid ? 16 : 0);
            }
            common::cp_commit();
        };

#pragma unroll
        for (int stage = 0; stage < Stages - 1; ++stage)
            if (stage < step_count) load(stage, stage);
        DotAccumulator dots[RowMmas][TokenMmas][4]{};
#pragma unroll (FixedK ? 2 : 1)
        for (int step = 0; step < step_count; ++step) {
            const int stage = step % Stages;
            constexpr int Lookahead = Stages - 1;
            if (step + Lookahead <= step_count) common::cp_wait<Lookahead - 1>();
            else common::cp_wait<0>();
            // The barrier publishes the current tile and releases the
            // stage read on the previous iteration for the next copy.
            sync_operands();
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
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[i][j] = clamp_weight_s4(a[i][j]);
#if SHQ_CUDA_ENABLE_E0M3
                        a[i][j] = sign_magnitude_s4(a[i][j]);
#endif
                    }
                }
                // x4 can deliver two adjacent eight-token fragments. The high
                // half of the warp supplies the addresses for the second tile.
                constexpr int FragmentGroup = FixedK && TokenMmas % 2 == 0 ? 2 : 1;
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
#if SHQ_CUDA_ENABLE_E0M3
#pragma unroll
                    for (int fragment = 0; fragment < FragmentGroup; ++fragment) {
                        b[j + fragment][0] = sign_magnitude_s4(b[j + fragment][0]);
                        b[j + fragment][1] = sign_magnitude_s4(b[j + fragment][1]);
                    }
#endif
                }
#pragma unroll
                for (int i = 0; i < RowMmas; ++i)
#pragma unroll
                    for (int j = 0; j < TokenMmas; ++j) mma_s4(dots[i][j], a[i], b[j]);
            }
        }
        sync_operands(); // All operands from this phase are consumed before reusing shared memory.

        // Fold each exact integer dot in the original FP32 order before
        // starting the next product.
#pragma unroll
        for (int i = 0; i < RowMmas; ++i) {
#pragma unroll
            for (int j = 0; j < TokenMmas; ++j) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int row = row_begin + warp_row + i * 16 + (lane >> 2) + (c >= 2 ? 8 : 0);
                    const int token = token_begin + warp_token + j * 8 + 2 * (lane & 3) + (c & 1);
                    if (!FullTokenTiles && token >= t) continue;
                    const float scale = token_scales[token-token_begin][phase] * row_scales[row-row_begin][phase];
                    float& value = folded[i][j][c];
                    const float dot = float(dots[i][j][c]);
                    if (phase == 0) {
                        value = __fmul_rn(dot, scale);
                    } else if (phase == 1) {
                        value = __fmul_rn(__fadd_rn(value, dot), scale);
                    } else {
                        // Preserve the FP32 boundary of the formerly separate output
                        // kernel, including rounding before a residual add.
                        const float product = __fmul_rn(__fadd_rn(value, dot), scale);
                        const size_t index = size_t(token) * output_width + row - (up ? output_width : 0);
                        if constexpr (Fused) {
                            value = product;
                        } else if constexpr (Output == ProductOutput::Gate) {
                            scratch.result[index] = product;
                        } else if constexpr (Output == ProductOutput::SwiGlu) {
                            const float gate = scratch.result[index];
                            output[index] = __float2bfloat16_rn((gate / (1.f + expf(-gate))) * product);
                        } else if constexpr (Output == ProductOutput::Residual) {
                            output[index] = __float2bfloat16_rn(__fadd_rn(product, __bfloat162float(output[index])));
                        } else {
                            output[index] = __float2bfloat16_rn(product);
                        }
                    }
                }
            }
        }
    }
    if constexpr (Fused) {
        // Both branches finish reading their operands and scales before
        // overlaying them with the FP32 gate tile for the up epilogue.
        __syncthreads();
        const auto publish = [&]<bool StoreGate>() {
#pragma unroll
            for (int i = 0; i < RowMmas; ++i) {
#pragma unroll
                for (int j = 0; j < TokenMmas; ++j) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int row = warp_row + i * 16 + (lane >> 2) + (c >= 2 ? 8 : 0);
                        const int token = warp_token + j * 8 + 2 * (lane & 3) + (c & 1);
                        if (!FullTokenTiles && token_begin + token >= t) continue;
                        if constexpr (StoreGate) {
                            memory.gate[token][row] = folded[i][j][c];
                        } else {
                            const float gate = memory.gate[token][row];
                            const auto index = size_t(token_begin + token) * output_width +
                                               (row_begin - output_width) + row;
                            output[index] = __float2bfloat16_rn(
                                (gate / (1.f + expf(-gate))) * folded[i][j][c]);
                        }
                    }
                }
            }
        };
        if (!up) publish.template operator()<true>();
        __syncthreads();
        if (up) publish.template operator()<false>();
    }
}
}
