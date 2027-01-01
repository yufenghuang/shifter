#include "hip/hip_runtime.h"
#pragma once
#include "shifter_quant/hip/packed_a8.cuh"
#include "shifter_quant/hip/packed_a16.cuh"
#include "shifter_quant/hip/a1s1_tile_layout.cuh"
#include "shifter_quant/hip/pipeline.cuh"

#include "shifter_quant/hip/memory.cuh"
#include "shifter_quant/hip/mma.cuh"
#include "shifter_quant/hip/convert.cuh"

// Small-T channel-scaled INT8 or assembled S6 weights x BF16 Tensor Core mainloop.
//
// A CTA owns sixteen output rows and splits K across compile-time-selected warps. Persistent
// integer codes are widened exactly to BF16 MMA operands; the BF16 channel multiplier is applied
// once to the complete FP32 dot product. The public activation is never quantized.

#include "shifter_quant/hip/mma_schedule.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"

#include <hip/hip_bf16.h>

#include <cstdint>
#include <type_traits>

namespace shifter_native::ops::detail {
__device__ __forceinline__ unsigned pquant_s8_pair_to_bf16(unsigned bits) {
    // The byte permutation places both sign bits directly in their BF16 lanes.
    const auto lanes = __byte_perm(bits, 0x43004300u, 0x7150);
    return common::subtract_bf16x2_bits(lanes & 0xff7fff7fu,
                                        (lanes & 0x00800080u) | 0x43004300u);
}

// G8 A1S1 Q4/Q5 codes fit in [-64, 63]. A bias of 64 lets both
// unsigned byte lanes become BF16 mantissas with one shared subtraction.
__device__ __forceinline__ unsigned pquant_offset_pair_to_bf16(unsigned bits) {
    return common::subtract_bf16x2_bits(__byte_perm(bits, 0x43004300u, 0x7150), 0x43404340u);
}

template <bool Compact, class Schedule, class Output, class Epilogue, class RowPolicy,
          int ChannelBits=0, bool G8Append=false, bool PackedStage=false, bool TiledWeight=false,
          bool OffsetBytes=false, bool ExternalStorage=false, bool GroupFour=false>
__device__ __forceinline__ void pquant_a16_sliced_body(
    PquantOperands operands, Output output, Epilogue epilogue, RowPolicy row_policy,
    int token_offset, int block_row, unsigned char* external_storage = nullptr) {
    const auto* __restrict__ x            = operands.x;
    const auto* __restrict__ weight_codes = operands.codes;
    const int kHidden                     = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    constexpr int ActiveTokens =
        Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
    constexpr bool MaskedColumns = !Schedule::kExactTokens;
    constexpr int kTileK         = Schedule::kTileKPerWarp;
    constexpr int kWarps         = Schedule::kKWarps;
    constexpr int kBlockRows     = Schedule::kBlockRows;
    constexpr int kBlockK        = Schedule::kBlockK;
    const int kGroups            = kHidden / kBlockK;
    constexpr int kBlockTokens   = Schedule::kBlockTokens;
    constexpr int kTokenMmas     = kBlockTokens / 8;
    constexpr bool kCompactStage = Schedule::kExactTokens &&
        Schedule::kActivationStage == SlicedActivationStage::ActiveOnly;
    constexpr int kStagedTokens  = kCompactStage ? ActiveTokens : kBlockTokens;
    static_assert(ActiveTokens >= 1 && ActiveTokens <= kBlockTokens);
    static_assert((kWarps & 1) == 0);
    static_assert(!OffsetBytes || (PackedStage && G8Append && (ChannelBits == 4 || ChannelBits == 5)));
    constexpr unsigned kMask = 0xffffffffU;

    union SharedStorage {
        struct {
            std::uint8_t codes[Schedule::kStages][kBlockRows][kBlockK];
            __hip_bfloat16 activations[Schedule::kStages][kWarps][kStagedTokens * kTileK];
        } staging;

        float partial[kWarps * kTokenMmas * 32 * 4];
    };

    static_assert(sizeof(SharedStorage)+(PackedStage?Schedule::kStages*kBlockRows*(kBlockK*ChannelBits/8+((kBlockK/(GroupFour ? 16 : 32)+15)/16)*16):0) == Schedule::kSharedBytes);
    const auto storage = [&] {
        if constexpr (ExternalStorage) return external_storage;
        else return common::shared_storage<Schedule::kSharedBytes>();
    };
    auto& shared = *reinterpret_cast<SharedStorage*>(storage());
    auto& code_shared = shared.staging.codes;
    auto& x_shared    = shared.staging.activations;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = block_row * (kBlockRows / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * ActiveTokens;
    const int live_columns =
        MaskedColumns ? min(ActiveTokens, operands.tokens - token_begin) : ActiveTokens;

    const auto stage_activation = [&](int stage, int group_k0) {
        constexpr auto kActivationCache = Schedule::kActivationCache;
        constexpr bool kPadded     = Schedule::kActivationStage == SlicedActivationStage::PaddedZero;
        constexpr int kStageTokens = kPadded ? kBlockTokens : ActiveTokens;
        constexpr int kItems       = kStageTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int token = item / (kTileK / 8);
            const int k8    = item - token * (kTileK / 8);
            auto* destination =
                &x_shared[stage][warp][token * kTileK + common::swizzle_xor_64(token, k8 * 8)];
            if constexpr (!MaskedColumns && (!kPadded || ActiveTokens == kBlockTokens)) {
                common::cp_async<16, kActivationCache>(
                    destination, x + static_cast<std::int64_t>(token_begin + token) * kHidden +
                                     group_k0 + warp * kTileK + k8 * 8);
            } else {
                const int source_token = token < live_columns ? token : 0;
                common::cp_async_zfill<16, kActivationCache>(
                    destination,
                    x + static_cast<std::int64_t>(token_begin + source_token) * kHidden + group_k0 +
                        warp * kTileK + k8 * 8,
                    token < live_columns ? 16 : 0);
            }
        }
    };

    const auto stage_codes = [&](int stage, int group_k0) {
        constexpr auto kWeightCache = Schedule::kWeightCache;
        if constexpr (TiledWeight) {
            using Layout = A1s1TileLayout<ChannelBits>;
            static_assert(PackedStage && G8Append && kBlockRows == Layout::rows &&
                          kBlockK == Layout::columns && std::is_same_v<RowPolicy, PquantIdentityRows>);
            const auto tile = Layout::tile_offset(block_row, group_k0 / Layout::columns, kHidden);
            constexpr int tile_bytes = kBlockRows * Layout::stride;
            auto* destination = reinterpret_cast<unsigned char*>(&shared) +
                                sizeof(SharedStorage) + stage * tile_bytes;
            // Each CTA loads its own packed tile during short verification.
            for (int byte = tid * 16; byte < tile_bytes; byte += Schedule::kThreads * 16)
                common::cp_async<16, kWeightCache>(destination + byte, weight_codes + tile + byte);
            return;
        } else if constexpr(PackedStage){
            static_assert(G8Append && ChannelBits>=4 && ChannelBits<=6);
            constexpr int PackedBytes=kBlockK*ChannelBits/8,HighBytes=kBlockK/(GroupFour ? 16 : 32),Stride=PackedBytes+((HighBytes+15)/16)*16;
            #pragma unroll
            for(int item=0;item<Schedule::kRowsPerLoaderWarp;++item){
                const int row=warp*Schedule::kRowsPerLoaderWarp+item;
                const int parent=row_policy.weight_row(row0,row,operands.rows);
                auto* packed=reinterpret_cast<unsigned char*>(&shared)+sizeof(SharedStorage)+(stage*kBlockRows+row)*Stride;
                for(int byte=lane*16;byte<PackedBytes;byte+=512)
                    common::cp_async<16,kWeightCache>(packed+byte,weight_codes+std::int64_t(parent)*kHidden*ChannelBits/8+group_k0*ChannelBits/8+byte);
                for(int byte=lane*8;byte<HighBytes;byte+=256)
                    common::cp_async<8,Cache::ca>(packed+PackedBytes+byte,operands.high+std::int64_t(parent)*kHidden/(GroupFour ? 16 : 32)+group_k0/(GroupFour ? 16 : 32)+byte);
            }
            return;
        }
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row = warp * Schedule::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                const int swizzled_chunk = chunk ^ (row & 7);
                if constexpr(Compact) {
                    const auto idx=static_cast<std::int64_t>(row_policy.weight_row(row0,row,operands.rows))*kHidden+group_k0+chunk*16;
                    const uint2 q=common::load_vec<uint2>(weight_codes+idx/2);
                    const unsigned m=operands.high[idx/16];
                    const int r0=(int(m&3)^2)-2,r1=(int((m>>2)&3)^2)-2;
                    const int r2=(int((m>>4)&3)^2)-2,r3=(int((m>>6)&3)^2)-2;
                    uint4 codes;
                    if(operands.wide_correction){const int a=(int(m&15)^8)-8,b=(int((m>>4)&15)^8)-8;
                        codes=make_uint4(shi4_decode_four(q.x&65535u,a),shi4_decode_four(q.x>>16,a),shi4_decode_four(q.y&65535u,b),shi4_decode_four(q.y>>16,b));}
                    else codes=make_uint4(pquant_decode_s6_four(q.x&65535u,r0),pquant_decode_s6_four(q.x>>16,r1),pquant_decode_s6_four(q.y&65535u,r2),pquant_decode_s6_four(q.y>>16,r3));
                    common::store_vec(&code_shared[stage][row][swizzled_chunk*16],codes);
                 } else if constexpr(ChannelBits>0) {
                    const int parent=row_policy.weight_row(row0,row,operands.rows),col=group_k0+chunk*16;
                    uint4 codes;
                    if constexpr(G8Append){const auto a=channel_eight(weight_codes,operands.high,parent,col,kHidden,ChannelBits,true,false),b=channel_eight(weight_codes,operands.high,parent,col+8,kHidden,ChannelBits,true,false);codes=make_uint4(a.x,a.y,b.x,b.y);}
                    else codes=channel_g16_sixteen<ChannelBits>(weight_codes,operands.high,parent,col,kHidden);
                    common::store_vec(&code_shared[stage][row][swizzled_chunk*16],codes);
                } else if constexpr (pquant_tiled_rows<RowPolicy>) {
                    static_assert(!Compact && !ChannelBits);
                    common::cp_async<16, kWeightCache>(&code_shared[stage][row][swizzled_chunk * 16],
                        weight_codes + channel_code_offset<true>(row_policy.weight_row(row0, row, operands.rows),
                                                                 group_k0 + chunk * 16, kHidden));
                } else {
                common::cp_async<16, kWeightCache>(
                    &code_shared[stage][row][swizzled_chunk * 16],
                    weight_codes +
                        static_cast<std::int64_t>(row_policy.weight_row(row0, row, operands.rows)) *
                            kHidden +
                        group_k0 + chunk * 16);
                }
            }
        }
    };

    const int b_row                   = lane & 7;
    const int b_k_offset              = ((lane >> 3) & 1) << 3;
    const int warp_k0                 = warp * kTileK;
    float accumulators[kTokenMmas][4] = {};

#pragma unroll
    for (int stage = 0; stage < Schedule::kStages; ++stage) {
        if (stage < kGroups) {
            stage_codes(stage, stage * kBlockK);
            stage_activation(stage, stage * kBlockK);
            common::cp_commit();
        }
    }
#pragma unroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int stage = group_index % Schedule::kStages;
        if (group_index + Schedule::kStages - 1 < kGroups)
            common::cp_wait<Schedule::kStages - 1>();
        else
            common::cp_wait<0>();
        __syncthreads();
        if constexpr(PackedStage){
            constexpr int PackedBytes=kBlockK*ChannelBits/8,Stride=PackedBytes+((kBlockK/(GroupFour ? 16 : 32)+15)/16)*16;
            #pragma unroll
            for(int item=0;item<Schedule::kRowsPerLoaderWarp;++item){
                const int row=warp*Schedule::kRowsPerLoaderWarp+item;
                const auto* packed=reinterpret_cast<const unsigned char*>(&shared)+sizeof(SharedStorage)+(stage*kBlockRows+row)*Stride;
                for(int chunk=lane;chunk<kBlockK/16;chunk+=32){
                    constexpr int center = OffsetBytes ? 64 : 128;
                    if constexpr (GroupFour && ChannelBits == 4) {
                        static_assert(!TiledWeight && !OffsetBytes);
                        const auto words = *reinterpret_cast<const uint2*>(packed + chunk * 8);
                        const unsigned states = packed[PackedBytes + chunk];
                        const uint4 codes = make_uint4(
                            channel_append_four(words.x, states & 3, 4),
                            channel_append_four(words.x >> 16, (states >> 2) & 3, 4),
                            channel_append_four(words.y, (states >> 4) & 3, 4),
                            channel_append_four(words.y >> 16, states >> 6, 4));
                        common::store_vec(&code_shared[stage][row][(chunk^(row&7))*16], codes);
                    } else if constexpr (GroupFour && ChannelBits == 5) {
                        static_assert(!TiledWeight && !OffsetBytes);
                        // Sixteen 5-bit codes: 80 bits at a 2-byte-aligned offset, four 20-bit groups.
                        const auto* half = reinterpret_cast<const unsigned short*>(packed + chunk * 10);
                        const unsigned a = half[0] | unsigned(half[1]) << 16, b = half[2] | unsigned(half[3]) << 16;
                        const unsigned c = half[4];
                        const unsigned states = packed[PackedBytes + chunk];
                        const uint4 codes = make_uint4(
                            channel_append_four(a, states & 3, 5),
                            channel_append_four((a >> 20) | (b << 12), (states >> 2) & 3, 5),
                            channel_append_four(b >> 8, (states >> 4) & 3, 5),
                            channel_append_four((b >> 28) | (c << 4), states >> 6, 5));
                        common::store_vec(&code_shared[stage][row][(chunk^(row&7))*16], codes);
                    } else if constexpr (GroupFour) {
                        static_assert(ChannelBits == 6 && !TiledWeight && !OffsetBytes);
                        const auto* base = reinterpret_cast<const unsigned*>(packed + chunk * 12);
                        const unsigned a = base[0], b = base[1], c = base[2];
                        const unsigned states = packed[PackedBytes + chunk];
                        const uint4 codes = make_uint4(
                            channel_append_four(a, states & 3, 6),
                            channel_append_four((a >> 24) | (b << 8), (states >> 2) & 3, 6),
                            channel_append_four((b >> 16) | (c << 16), (states >> 4) & 3, 6),
                            channel_append_four(c >> 8, states >> 6, 6));
                        common::store_vec(&code_shared[stage][row][(chunk^(row&7))*16], codes);
                    } else {
                        const auto a=channel_eight<center>(packed,packed+PackedBytes,0,chunk*16,kBlockK,ChannelBits,true,false);
                        const auto b=channel_eight<center>(packed,packed+PackedBytes,0,chunk*16+8,kBlockK,ChannelBits,true,false);
                        common::store_vec(&code_shared[stage][row][(chunk^(row&7))*16],make_uint4(a.x,a.y,b.x,b.y));
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
            const int code_col        = k_step * 16 + lid * 2;
            const auto load_code_pair = [&](int row, int col) {
                const int chunk  = (warp_k0 + col) >> 4;
                const int offset = (chunk ^ (row & 7)) * 16 + (col & 15);
                return static_cast<unsigned>(
                    *reinterpret_cast<const std::uint16_t*>(&code_shared[stage][row][offset]));
            };
            const auto to_bf16 = [](unsigned pair) {
                if constexpr (OffsetBytes) return pquant_offset_pair_to_bf16(pair);
                else return pquant_s8_pair_to_bf16(pair);
            };
            const unsigned a0 = to_bf16(load_code_pair(gid, code_col));
            const unsigned a1 = to_bf16(load_code_pair(gid + 8, code_col));
            const unsigned a2 = to_bf16(load_code_pair(gid, code_col + 8));
            const unsigned a3 = to_bf16(load_code_pair(gid + 8, code_col + 8));
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                unsigned b0;
                unsigned b1;
                int row = token_mma * 8 + b_row;
                // MMA consumes eight columns. Point inactive columns at a
                // staged row and discard their outputs in the epilogue.
                if constexpr (kCompactStage && ActiveTokens < kBlockTokens)
                    row = row < ActiveTokens ? row : 0;
                common::ldmatrix_x2(
                    b0, b1,
                    common::smem_addr(
                        &x_shared[stage][warp][row * kTileK + common::swizzle_xor_64(
                                                                  row, k_step * 16 + b_k_offset)]));
                common::mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                                 accumulators[token_mma][2], accumulators[token_mma][3], a0, a1, a2,
                                 a3, b0, b1);
            }
        }

        // Unpacking already synchronized all readers of the packed tile.
        // Each warp owns its activation slice. The next iteration's CTA barrier
        // precedes any reuse of the decoded code plane.
        if constexpr (TiledWeight && PackedStage && Schedule::kStages >= 2)
            __syncwarp();
        else
            __syncthreads();
        const int next = group_index + Schedule::kStages;
        if (next < kGroups) {
            stage_codes(stage, next * kBlockK);
            stage_activation(stage, next * kBlockK);
            common::cp_commit();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            common::store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                              make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                          accumulators[token_mma][2], accumulators[token_mma][3]));
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const float4 partner = common::load_vec<float4>(
                partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
            accumulators[token_mma][0] += partner.x;
            accumulators[token_mma][1] += partner.y;
            accumulators[token_mma][2] += partner.z;
            accumulators[token_mma][3] += partner.w;
            if (warp != 0) {
                common::store_vec(
                    partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                    make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                accumulators[token_mma][2], accumulators[token_mma][3]));
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const auto destination =
            linear_output_tile<kBlockRows / (RowPolicy::kPaired ? 2 : 1)>(output, row0);
        unsigned lane_scale = 0;
        if (lid < 2) {
            lane_scale = static_cast<unsigned>(__bfloat16_as_ushort(*pquant_output_scales<GroupFour>(operands,
                    row_policy.weight_row(row0,gid+lid*8,operands.rows))));
        }
        const unsigned top_scale_bits    = __shfl_sync(kMask, lane_scale, lane & ~3);
        const unsigned bottom_scale_bits = __shfl_sync(kMask, lane_scale, (lane & ~3) + 1);
        // A policy that reads scattered rows says where their results go; otherwise a result takes its weight row's place.
        const auto output_row = [&](int row) {
            if constexpr (requires { row_policy.output_row(row0, row); }) return row_policy.output_row(row0, row);
            else return row_policy.weight_row(row0, row, operands.rows);
        };
        const float top_scale =
            __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(top_scale_bits)));
        const float bottom_scale =
            __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(bottom_scale_bits)));

#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value = common::load_vec<float4>(
                    partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int local_token = token_mma * 8 + 2 * lid;
            const int token0      = token_begin + local_token;
            const int row_a       = output_row(gid);
            const int row_b       = output_row(gid + 8);
            if constexpr (requires { epilogue.store_parts(destination, row_a, token0, sum.x, sum.y, top_scale); }) {
                if (local_token < live_columns) {
                    epilogue.store_parts(destination, row_a, token0, sum.x, sum.y, top_scale);
                    epilogue.store_parts(destination, row_b, token0, sum.z, sum.w, bottom_scale);
                }
            } else if constexpr (RowPolicy::kPaired) {
                if (local_token < live_columns)
                    epilogue.apply_pair(destination, row_a, token0, sum.x * top_scale,
                                        sum.z * bottom_scale);
                if (local_token + 1 < live_columns)
                    epilogue.apply_pair(destination, row_a, token0 + 1, sum.y * top_scale,
                                        sum.w * bottom_scale);
            } else {
                if (local_token < live_columns) {
                    destination.store(row_a, token0,
                                      epilogue.apply(row_a, token0, sum.x * top_scale));
                    destination.store(row_b, token0,
                                      epilogue.apply(row_b, token0, sum.z * bottom_scale));
                }
                if (local_token + 1 < live_columns) {
                    destination.store(row_a, token0 + 1,
                                      epilogue.apply(row_a, token0 + 1, sum.y * top_scale));
                    destination.store(row_b, token0 + 1,
                                      epilogue.apply(row_b, token0 + 1, sum.w * bottom_scale));
                }
            }
        }
    }
}

template <bool Compact, class Schedule, class Output, class Epilogue, class RowPolicy,
          int ChannelBits=0, bool G8Append=false, bool PackedStage=false, bool TiledWeight=false,
          bool OffsetBytes=false, bool GroupFour=false>
__global__ __launch_bounds__(Schedule::kThreads,Schedule::kMinBlocksPerSm)
void pquant_a16_sliced_kernel(PquantOperands p,Output out,Epilogue ep,RowPolicy rows,int token_offset){
    pquant_a16_sliced_body<Compact, Schedule, Output, Epilogue, RowPolicy,
                           ChannelBits, G8Append, PackedStage, TiledWeight, OffsetBytes, false, GroupFour>(
        p, out, ep, rows, token_offset, int(blockIdx.x));
}

} // namespace shifter_native::ops::detail
