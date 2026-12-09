// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer nvfp4_a4_tma.cuh and the existing pquant_e0_fused phase split.
// Preserve exact FP32 software scaling at the base/correction boundary.
#pragma once
#include "shifter/kernels/cuda/linear/kernels/e0m3/e0m3_tma.cuh"
namespace shifter_native::ops::detail::shi4_static {
using namespace ::shifter_native::ops::detail;
// Same packed two's-complement -> E0M3 codec as e0_fused.cuh. Preserve the
// established -8 -> -7 prefill policy without rewriting immutable weight codes.
__device__ __forceinline__ unsigned double_e0_signed_word(unsigned packed) {
    const unsigned sign = packed & 0x88888888u, mask = sign - (sign >> 3);
    const unsigned mag = ((packed & 0x77777777u) ^ mask) + (sign >> 3);
    // Only magnitude eight has this high bit; subtracting one saturates it
    // to seven without a borrow across nibbles.
    return (mag - ((mag & 0x88888888u) >> 3)) | sign;
}

template <class Schedule, class Epilogue, class OutputPolicy, class Rows>
__device__ __forceinline__ void pq_double_fold_compute(
    const E0m3TmaDescriptors& descriptors, float alpha,
    const Epilogue epilogue, const OutputPolicy output,
    int token_count, int output_rows, int input_rows, int token_offset, const float* software_scales, int group, int main_k_unused, const __nv_bfloat16* weight_scales) {
    constexpr int main_k=Schedule::kMainK;
    const int K               = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    constexpr int branches    = Rows::kPaired ? 2 : 1;
    constexpr int loaded_rows = Schedule::kBlockRows / branches;
    static_assert(Schedule::kStages >= 2, "the activation-scale buffer needs two slots");

    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared =
        *reinterpret_cast<E0m3TmaSharedStorage<Schedule, Rows, Epilogue>*>(shared_bytes);
    int block_x = 0;
    int block_y = 0;
    tma_raster_blocks(block_x, block_y);
    const int token_begin = token_offset + block_y * Schedule::kBlockTokens;
    const int row_begin   = block_x * loaded_rows;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    constexpr bool partial = requires { Epilogue::kBaseSplits; };
    const int base_tiles = main_k / Schedule::kBlockK;
    int first_tile = 0, tiles = K / Schedule::kBlockK, base_iterations = base_tiles;
    if constexpr (partial) {
        const int split = blockIdx.z;
        first_tile = split * base_tiles / Epilogue::kBaseSplits;
        const int end = split == Epilogue::kBaseSplits ? tiles
                        : (split + 1) * base_tiles / Epilogue::kBaseSplits;
        tiles = end - first_tile;
        base_iterations = tiles;
    }

    if (threadIdx.x < Schedule::kProducerThreads) {
        if constexpr (Schedule::kProducerThreads == 128) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        }
        if (threadIdx.x == 0) {
#pragma unroll 1
            for (int k_tile = 0; k_tile < tiles; ++k_tile) {
                const int stage                 = k_tile % Schedule::kStages;
                const std::uint32_t empty_phase = 1U ^ ((k_tile / Schedule::kStages) & 1U);
                common::cta_mbarrier_wait(&shared.empty[stage], empty_phase);
                constexpr std::uint32_t kTransactionBytes =
                    (Schedule::kBlockTokens + Schedule::kBlockRows) * Schedule::kCodeRowBytes;
                common::cta_mbarrier_arrive_expect_tx(&shared.full[stage],kTransactionBytes);

                const int global_tile = first_tile + k_tile;
                auto& tensors = shared.scratch.tensors;
                common::tma_load_2d(tensors.a_codes[stage], &descriptors.a_codes,
                                    global_tile * Schedule::kCodeRowBytes, token_begin,
                                    &shared.full[stage]);
#pragma unroll
                for (int branch = 0; branch < branches; ++branch)
                    common::tma_load_2d(
                        tensors.b_codes[stage] + branch * loaded_rows * Schedule::kCodeRowBytes,
                        global_tile * Schedule::kBlockK >= main_k
                            ? &descriptors.b_scales : &descriptors.b_codes,
                        (global_tile * Schedule::kBlockK >= main_k
                            ? global_tile - base_tiles : global_tile) * Schedule::kCodeRowBytes,
                        row_begin + branch * (output_rows / 2), &shared.full[stage]);
            }
        }
        return;
    }

    if constexpr (Schedule::kProducerThreads == 128) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    auto& tensors             = shared.scratch.tensors;
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsRows;
    const int warp_n          = warp - warp_m * Schedule::kWarpsRows;

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;

    // Keep only the base accumulator live throughout the long base phase.
    // The second accumulator becomes live only during the short G4 phase.
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
#pragma unroll 1
    for (int k_tile = 0; k_tile < base_iterations; ++k_tile) {
        const int stage                = k_tile % Schedule::kStages;
        const std::uint32_t full_phase = (k_tile / Schedule::kStages) & 1U;
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);

#pragma unroll
        for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
            unsigned a_fragments[Schedule::kMmaTokens][4];
            unsigned b_fragments[Schedule::kMmaRows][2];
            unsigned a_scales[Schedule::kMmaTokens];
            unsigned b_scales[Schedule::kMmaRows];

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
                const int row          = warp_m * Schedule::kWarpTokens + mma_m * 16 + a_row_offset;
                const int logical_byte = local_k64 * 32 + a_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.a_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x4(a_fragments[mma_m][0], a_fragments[mma_m][1],
                                    a_fragments[mma_m][2], a_fragments[mma_m][3],
                                    common::smem_addr(address));
                a_scales[mma_m] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                constexpr int per_branch = Schedule::kMmaRows / branches;
                const int branch = mma_n / per_branch, fragment = mma_n % per_branch;
                const int pair_row     = warp_n * (Schedule::kWarpRows / branches) + fragment * 8;
                const int row          = branch * loaded_rows + pair_row + b_row_offset;
                const int logical_byte = local_k64 * 32 + b_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1],
                                    common::smem_addr(address));
                b_fragments[mma_n][0]=double_e0_signed_word(b_fragments[mma_n][0]);
                b_fragments[mma_n][1]=double_e0_signed_word(b_fragments[mma_n][1]);
                b_scales[mma_n] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                    common::mma_e0m3(
                        accumulators[mma_m][mma_n][0], accumulators[mma_m][mma_n][1],
                        accumulators[mma_m][mma_n][2], accumulators[mma_m][mma_n][3],
                        a_fragments[mma_m][0], a_fragments[mma_m][1], a_fragments[mma_m][2],
                        a_fragments[mma_m][3], b_fragments[mma_n][0], b_fragments[mma_n][1],
                        a_scales[mma_m], b_scales[mma_n]);
                }
            }
        }
        // Synchronize all consumers before any warp releases the stage to the
        // TMA producer. Warp-only synchronization failed extended replay checks.
        asm volatile("bar.sync 2, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
        if (lane == 0) { common::cta_mbarrier_arrive(&shared.empty[stage]); }
    }

    if constexpr (partial) {
        epilogue.template store<Schedule>(accumulators, row_begin, token_begin, output_rows, token_count);
    } else {

#pragma unroll
    for(int mt=0; mt<Schedule::kMmaTokens; ++mt) {
        const int t0=token_begin+warp_m*Schedule::kWarpTokens+mt*16+(lane>>2);
        const float a0=t0<token_count ? software_scales[0*token_count+t0] : 0.f;
        const float a1=t0+8<token_count ? software_scales[0*token_count+t0+8] : 0.f;
#pragma unroll
        for(int mr=0; mr<Schedule::kMmaRows; ++mr) {
            const int r0=row_begin+warp_n*Schedule::kWarpRows+mr*8+2*(lane&3);
            const float w0=__bfloat162float(weight_scales[((r0)/128)*(128+main_k)+(r0)%128]);
            const float w1=__bfloat162float(weight_scales[((r0+1)/128)*(128+main_k)+(r0+1)%128]);
#pragma unroll
            for(int v=0; v<4; ++v)
                accumulators[mt][mr][v]=fmaf(accumulators[mt][mr][v],(v<2?a0:a1)*(v&1?w1:w0),0.f);
        }
    }

    float correction[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
#pragma unroll 1
    for (int k_tile = main_k / Schedule::kBlockK; k_tile < tiles; ++k_tile) {
        const int stage                = k_tile % Schedule::kStages;
        const std::uint32_t full_phase = (k_tile / Schedule::kStages) & 1U;
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);

#pragma unroll
        for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
            unsigned a_fragments[Schedule::kMmaTokens][4];
            unsigned b_fragments[Schedule::kMmaRows][2];
            unsigned a_scales[Schedule::kMmaTokens];
            unsigned b_scales[Schedule::kMmaRows];

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
                const int row          = warp_m * Schedule::kWarpTokens + mma_m * 16 + a_row_offset;
                const int logical_byte = local_k64 * 32 + a_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.a_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x4(a_fragments[mma_m][0], a_fragments[mma_m][1],
                                    a_fragments[mma_m][2], a_fragments[mma_m][3],
                                    common::smem_addr(address));
                a_scales[mma_m] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                constexpr int per_branch = Schedule::kMmaRows / branches;
                const int branch = mma_n / per_branch, fragment = mma_n % per_branch;
                const int pair_row     = warp_n * (Schedule::kWarpRows / branches) + fragment * 8;
                const int row          = branch * loaded_rows + pair_row + b_row_offset;
                const int logical_byte = local_k64 * 32 + b_column_byte;
                const int physical_byte =
                    ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
                const auto* address =
                    tensors.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
                common::ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1],
                                    common::smem_addr(address));
                b_fragments[mma_n][0]=double_e0_signed_word(b_fragments[mma_n][0]);
                b_fragments[mma_n][1]=double_e0_signed_word(b_fragments[mma_n][1]);
                b_scales[mma_n] = 0x38383838u; // constant E4M3 1.0
            }

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                    common::mma_e0m3(
                        correction[mma_m][mma_n][0], correction[mma_m][mma_n][1],
                        correction[mma_m][mma_n][2], correction[mma_m][mma_n][3],
                        a_fragments[mma_m][0], a_fragments[mma_m][1], a_fragments[mma_m][2],
                        a_fragments[mma_m][3], b_fragments[mma_n][0], b_fragments[mma_n][1],
                        a_scales[mma_m], b_scales[mma_n]);
                }
            }
        }
        // Synchronize all consumers before any warp releases the stage to the
        // TMA producer. Warp-only synchronization failed extended replay checks.
        asm volatile("bar.sync 2, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
        if (lane == 0) { common::cta_mbarrier_arrive(&shared.empty[stage]); }
    }

#pragma unroll
    for(int mt=0; mt<Schedule::kMmaTokens; ++mt) {
        const int t0=token_begin+warp_m*Schedule::kWarpTokens+mt*16+(lane>>2);
        const float a0=t0<token_count ? software_scales[1*token_count+t0] : 0.f;
        const float a1=t0+8<token_count ? software_scales[1*token_count+t0+8] : 0.f;
#pragma unroll
        for(int mr=0; mr<Schedule::kMmaRows; ++mr) {
            const int r0=row_begin+warp_n*Schedule::kWarpRows+mr*8+2*(lane&3);
            const float w0=__bfloat162float(weight_scales[((r0)/128)*(128+main_k)+(r0)%128]);
            const float w1=__bfloat162float(weight_scales[((r0+1)/128)*(128+main_k)+(r0+1)%128]);
#pragma unroll
            for(int v=0; v<4; ++v)
                accumulators[mt][mr][v]=fmaf(correction[mt][mr][v],(v<2?a0:a1)*(v&1?w1:w0),accumulators[mt][mr][v]);
        }
    }
    // The epilogue reuses the tensor pipeline's shared-memory storage. All consumer
    // warps must finish their final tensor reads before any warp starts overwriting it.
    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, false>(
            output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    };
    static_assert(!Rows::kPaired || collective, "paired TMA rows require a collective epilogue");
    if constexpr (collective) {
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt)
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr)
#pragma unroll
                for (int v = 0; v < 4; ++v) accumulators[mt][mr][v] *= alpha;
        epilogue.template finish_tile<Schedule, false>(
            output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    } else {
        constexpr int stride = Schedule::kBlockRows + 8;
        auto* tile           = shared.scratch.output;
        const int ar = lane >> 2, ac = 2 * (lane & 3);
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int t0 = warp_m * Schedule::kWarpTokens + mt * 16 + ar, t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int row = warp_n * Schedule::kWarpRows + mr * 8 + ac;
                float a = accumulators[mt][mr][0] * alpha, b = accumulators[mt][mr][1] * alpha;
                float c = accumulators[mt][mr][2] * alpha, d = accumulators[mt][mr][3] * alpha;
                if (token_begin + t0 < token_count) {
                    a = epilogue.apply(row_begin + row, token_begin + t0, a);
                    b = epilogue.apply(row_begin + row + 1, token_begin + t0, b);
                }
                if (token_begin + t1 < token_count) {
                    c = epilogue.apply(row_begin + row, token_begin + t1, c);
                    d = epilogue.apply(row_begin + row + 1, token_begin + t1, d);
                }
                *reinterpret_cast<__nv_bfloat162*>(tile + t0 * stride + row) =
                    __floats2bfloat162_rn(a, b);
                *reinterpret_cast<__nv_bfloat162*>(tile + t1 * stride + row) =
                    __floats2bfloat162_rn(c, d);
            }
        }
        asm volatile("bar.sync 1, %0;" ::"r"(Schedule::kConsumerThreads) : "memory");
        for (int item = consumer_thread; item < Schedule::kBlockTokens * (Schedule::kBlockRows / 8);
             item += Schedule::kConsumerThreads) {
            const int t = item / (Schedule::kBlockRows / 8),
                      r = (item % (Schedule::kBlockRows / 8)) * 8;
            if (token_begin + t < token_count)
                linear_store_bf16_vector(output, row_begin + r, token_begin + t,
                                         common::load_vec<uint4>(tile + t * stride + r));
        }
    }
    } // complete, unsplit projection
}
template <class Schedule, class Epilogue, class OutputPolicy, class Rows>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void pq_double_fold_kernel(
    const __grid_constant__ E0m3TmaDescriptors descriptors, float alpha,
    const __grid_constant__ Epilogue epilogue, const __grid_constant__ OutputPolicy output,
    int token_count, int output_rows, int input_rows, int token_offset, const float* software_scales, int group, int main_k_unused, const __nv_bfloat16* weight_scales) {
    pq_double_fold_compute<Schedule,Epilogue,OutputPolicy,Rows>(descriptors,alpha,epilogue,output,token_count,output_rows,input_rows,token_offset,software_scales,group,main_k_unused,weight_scales);
}

}
