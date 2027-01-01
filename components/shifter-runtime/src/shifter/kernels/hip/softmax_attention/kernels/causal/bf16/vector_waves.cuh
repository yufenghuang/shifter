#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Prefill attention over the BF16 cache (FP16 values) for gfx12: the schedule of causal/int8/vector_waves.cuh with BF16 products.
//
// A block is one wave with two consecutive tokens' eight query heads on one key/value head. QK and PV are both products of the matrix
// instruction with FP32 sums. Its operands take the lanes as in the INT8 kernel: lane (n = lane & 15, h = lane >> 4) brings row n, half h of
// the sixteen columns, and ends with rows 8h + e of column n.
// Queries and the tile of keys lie in shared memory; the values stay in registers. Keys from `visible` on may hold anything, NaN too, and a
// weight of zero would not remove that: their values are cleared.
#pragma once

#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/vector_waves.cuh"

namespace shifter_native::ops::detail::vector_waves {

typedef short v8s __attribute__((ext_vector_type(8)));

// `groups`: the lists of unite_selections, or null for all keys up to the row's own position, first + token.
template<bool Selected>
__global__ __launch_bounds__(32) void bf16_wave_attention(const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ gate,
        __hip_bfloat16* __restrict__ out, const __hip_bfloat16* __restrict__ keys, const __half* __restrict__ values,
        const std::int64_t* __restrict__ pages, const unsigned* __restrict__ groups, int first, int tokens, int visible) {
    constexpr unsigned Full = ~0u;
    constexpr int RowPitch = 132;                       // words of a staged row: rows start four banks apart
    constexpr float ScaleLog2 = 0.0625f * common::kLog2E;
    constexpr float Unit = 8, Room = 4;                 // probabilities are 256 * 2^(score - base), at most 2^12 as FP16
    __shared__ __align__(16) unsigned query[kRows * RowPitch];
    __shared__ __align__(16) unsigned staged[kRows * RowPitch];
    const int lane = threadIdx.x, n = lane & 15, h = lane >> 4;
    const int token0 = blockIdx.x * kTokens, kv_head = blockIdx.y;

#pragma unroll 1
    for (int r = 0; r < kRows; ++r) {
        const int token = token0 + r / kGroup, head = kv_head * kGroup + r % kGroup;
        const auto* row = reinterpret_cast<const v4u*>(q + (std::size_t(token) * kHeads + head) * kDims) + lane;
        *reinterpret_cast<v4u*>(query + r * RowPitch + 4 * lane) = token < tokens ? *row : v4u{};
    }
    in_order();

    v8f sums[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) sums[d] = v8f{};
    float base = -1e30f, total = 0;
    const int own = token0 + n / kGroup, last = first + min(token0 + kTokens, tokens) - 1;
    const unsigned own_keys = 0x01000000u << (4 * (n / kGroup) + h);
    const unsigned* list = groups + std::size_t(blockIdx.x) * kUnionStride;
    const int tiles = Selected ? int(list[kUnionStride - 1]) / 4 : last / 16 + 1;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        // A lane takes 32 bytes, dimensions 16n to 16n + 15, of keys 2e + h, of both planes; row 8h + e of the staged tile is key 2e + h.
        v4u blocks, value[8][2];
        if constexpr (Selected) blocks = *reinterpret_cast<const v4u*>(list + 4 * tile);
        int position[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            position[b] = 4 * (Selected ? int(blocks[b] & 0xffffffu) : 4 * tile + b);
            const std::size_t at = pages[position[b] >> kv::kPageShift] / 2 +
                std::size_t(kDims) * (kPagedKVPageSize * kv_head + (position[b] & kv::kPageMask) + h) + 16 * n;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const auto* key = reinterpret_cast<const v4u*>(keys + at + 2 * kDims * k);
                const auto* from = reinterpret_cast<const v4u*>(values + at + 2 * kDims * k);
                auto* to = reinterpret_cast<v4u*>(staged + (8 * h + 2 * b + k) * RowPitch + 8 * n);
#pragma unroll
                for (int part = 0; part < 2; ++part) { value[2 * b + k][part] = from[part]; to[part] = key[part]; }
            }
        }
        in_order();
        v8f dots{};
#pragma unroll
        for (int s = 0; s < 16; ++s)
            dots = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(*reinterpret_cast<const v8s*>(staged + n * RowPitch + 8 * s + 4 * h),
                                                                    *reinterpret_cast<const v8s*>(query + n * RowPitch + 8 * s + 4 * h), dots);
        in_order();
        float score[8], highest = -HIP_INF_F;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int key = position[e / 2] + 2 * (e % 2) + h;
            const bool seen = Selected ? blocks[e / 2] & (own_keys << (2 * (e % 2))) : key <= first + own;
            float scaled = dots[e] * ScaleLog2;
            asm volatile("" : "+v"(scaled));            // without it each of the eight becomes a branch
            score[e] = seen ? scaled : -HIP_INF_F;
            highest = fmaxf(highest, score[e]);
            const unsigned written = key < visible ? ~0u : 0u;
#pragma unroll
            for (int part = 0; part < 2; ++part) value[e][part] &= written;
        }
        highest = fmaxf(highest, across(highest));
        const bool raise = highest > base + Room;
        if (__any_sync(Full, raise)) {
            const float next = raise ? highest : base, fade = __builtin_amdgcn_exp2f(base - next);
            base = next; total *= fade;
#pragma unroll
            for (int d = 0; d < 16; ++d) sums[d] *= fade;
        }
        v8h weights;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float p = __builtin_amdgcn_exp2f(score[e] - (base - Unit));
            total += p;
            weights[e] = _Float16(p);
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const unsigned pick = d % 2 ? 0x07060302u : 0x05040100u;
            v4u pairs;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pairs[i] = __builtin_amdgcn_perm(value[2 * i + 1][d / 8][d % 8 / 2], value[2 * i][d / 8][d % 8 / 2], pick);
            sums[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(v8h, pairs), weights, sums[d]);
        }
    }

    total += across(total);
    const float inverse = total > 0 ? 1.0f / total : 0.0f;
#pragma unroll
    for (int d = 0; d < 16; ++d) sums[d] *= inverse;
    if (own >= tokens) return;
    write_gated(sums, gate, out, (std::size_t(own) * kHeads + kv_head * kGroup + n % kGroup) * kDims + 128u * h);
}

}  // namespace shifter_native::ops::detail::vector_waves
