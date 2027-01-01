#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Prefill attention over the INT8 cache for gfx12, for sixteen query heads on two key/value heads of 256 dimensions.
//
// A block is one wave. It owns two consecutive tokens' eight query heads on one key/value head: sixteen rows that share every key.
// It walks the keys in tiles of sixteen, either all keys up to the later row's position or the union of the four-token blocks that
// the two tokens selected:
//   - QK: exact INT32 sums. Lane (n = lane & 15, h = lane >> 4) ends with row n's scores of eight keys, 2e + h for e = 0 .. 7.
//   - The softmax runs online in FP32. The probabilities keep that place, which is the one PV wants, and never leave the registers.
//   - PV: FP16 products, FP32 sums. A value code enters as the FP16 number (code + 128) * 2^-24, a single byte move and exact;
//     its scale goes into the probability instead (times 1024, to stay normal). One more product per tile yields the share of the
//     128s, which is taken off at the end.
//   - The H256 rotation, the output gate and the BF16 roundings run on the sums where they lie.
#pragma once

#include "shifter/kernels/hip/common/quant/integer.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/hadamard.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/protected_query.cuh"
#include <hipcub/hipcub.hpp>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace shifter_native::ops::detail::vector_waves {

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

inline constexpr int kRows = 16, kTokens = 2, kHeads = 16, kGroup = 8, kDims = 256;
// The union of two tokens' selections: up to 1,026 blocks of four keys, padded to a multiple of four, and their number in the last
// word. A block is its number | the first token's keys << 24 | the second token's << 28.
inline constexpr int kUnionStride = 1032;
inline constexpr int kUnionWords = 2048;        // of a bitmap: 65,536 blocks

__global__ __launch_bounds__(128) void unite_selections(const int* __restrict__ selected, int stride, int tokens, int blocks,
                                                        unsigned* __restrict__ out) {
    constexpr int Threads = 128;
    using Scan = hipcub::BlockScan<int, Threads>;
    __shared__ Scan::TempStorage scan;
    __shared__ unsigned maps[kTokens][kUnionWords];
    __shared__ int partial[kTokens];
    __shared__ unsigned partial_keys[kTokens];
    const int thread = threadIdx.x, first = blockIdx.x * kTokens;
    const int words = min((blocks + 31) / 32, kUnionWords);
    for (int w = thread; w < words; w += Threads) maps[0][w] = maps[1][w] = 0;
    if (thread < kTokens) { partial[thread] = -1; partial_keys[thread] = 0; }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        if (first + t >= tokens) continue;
        const int* list = selected + std::size_t(first + t) * stride;
        const int keys = list[stride - 1];
        for (int i = thread; i < (keys + 3) / 4; i += Threads) {
            const int block = list[4 * i] / 4;
            atomicOr(&maps[t][block / 32], 1u << (block % 32));
            if (i == keys / 4) { partial[t] = block; partial_keys[t] = (1u << (keys % 4)) - 1; }
        }
    }
    __syncthreads();
    // A thread owns consecutive words, so the blocks stay in order.
    const int each = (words + Threads - 1) / Threads, begin = min(thread * each, words), end = min(begin + each, words);
    int mine = 0, before, total;
    for (int w = begin; w < end; ++w) mine += __popc(maps[0][w] | maps[1][w]);
    Scan(scan).ExclusiveSum(mine, before, total);
    unsigned* list = out + std::size_t(blockIdx.x) * kUnionStride;
    for (int w = begin; w < end; ++w) {
        const unsigned a = maps[0][w], b = maps[1][w];
        for (unsigned left = a | b; left; left &= left - 1) {
            const int bit = __ffs(left) - 1, block = 32 * w + bit;
            const unsigned one = (a >> bit) & 1u ? (block == partial[0] ? partial_keys[0] : 15u) : 0u;
            const unsigned two = (b >> bit) & 1u ? (block == partial[1] ? partial_keys[1] : 15u) : 0u;
            list[before++] = unsigned(block) | one << 24 | two << 28;
        }
    }
    const int padded = (total + 3) & ~3;
    if (thread < padded - total) list[total + thread] = 0;
    if (thread == 0) list[kUnionStride - 1] = padded;
}

// A block is one wave: its instructions run in order, so shared memory needs no barrier, only the compiler's promise not to move them.
__device__ __forceinline__ void in_order() { __atomic_signal_fence(__ATOMIC_SEQ_CST); }

// The value of lane ^ 16.
__device__ __forceinline__ float across(float value) {
    const auto bits = __builtin_bit_cast(unsigned, value);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, true, false));
}

// The bits of a finite value rounded to BF16, in the upper half; the lower half is not cleared.
__device__ __forceinline__ unsigned round_bf16(float value) {
    const auto bits = __builtin_bit_cast(unsigned, value);
    return bits + 0x7fffu + ((bits >> 16) & 1u);
}
__device__ __forceinline__ float as_bf16(float value) { return __builtin_bit_cast(float, round_bf16(value) & 0xffff0000u); }

// The end of a row: the output gate and both BF16 roundings. sums[d][e] is dimension 16 (8h + e) + d of the lane's row, whose half h
// starts at element `at`.
__device__ __forceinline__ void write_gated(const v8f (&sums)[16], const __hip_bfloat16* __restrict__ gate, __hip_bfloat16* __restrict__ out, std::size_t at) {
#pragma unroll
    for (int e = 0; e < 8; ++e)
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            in_order();                                 // eight gates at a time: the registers do not hold them all
            v4u words = *reinterpret_cast<const v4u*>(gate + at + 16 * e + 8 * part);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned pair[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float value = sums[8 * part + 2 * i + j][e];
                    asm volatile("" : "+v"(value));
                    const float g = __builtin_bit_cast(float, j ? words[i] & 0xffff0000u : words[i] << 16);
                    const float open = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-common::kLog2E * g));
                    pair[j] = round_bf16(as_bf16(value) * as_bf16(open));
                }
                words[i] = __builtin_amdgcn_perm(pair[1], pair[0], 0x07060302u);
            }
            *reinterpret_cast<v4u*>(out + at + 16 * e + 8 * part) = words;
        }
}

// `groups`: the lists of unite_selections, or null for all keys up to the row's own position, first + token.
template<bool Selected>
__global__ __launch_bounds__(32) void int8_wave_attention(const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ gate,
        __hip_bfloat16* __restrict__ out, const std::int8_t* __restrict__ keys, const std::int8_t* __restrict__ values,
        const __half* __restrict__ key_scales, const __half* __restrict__ value_scales, const std::int64_t* __restrict__ pages,
        const unsigned* __restrict__ groups, int first, int tokens) {
    constexpr unsigned Full = ~0u;
    constexpr int Pitch = 68;                           // words of a staged row: rows start four banks apart
    constexpr float ScaleLog2 = 0.0625f * common::kLog2E;
    // Probabilities are 256 * 2^(score - base). The base moves only when a score exceeds it by more than kRoom, and the sums fade then;
    // at most 2^12 times a value scale enters the products as FP16.
    constexpr float Unit = 8, Room = 4;
    __shared__ __align__(16) unsigned staged[kRows * Pitch];
    const int lane = threadIdx.x, n = lane & 15, h = lane >> 4;
    const int token0 = blockIdx.x * kTokens, kv_head = blockIdx.y;

    float row_scale = 0, row_rest = 0;                  // of row n, with the column of its largest component
    int row_peak = 0;
#pragma unroll 1
    for (int r = 0; r < kRows; ++r) {
        const int token = token0 + r / kGroup, head = kv_head * kGroup + r % kGroup;
        const __hip_bfloat16* row = q + (std::size_t(token) * kHeads + head) * kDims + unsigned(lane);
        float x[8]{}, peak = 0, outlier;
        int column;
        if (token < tokens)
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(row[32 * i]);
        kv::normalized_hadamard_d256_inplace(x, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(x[i]));
        remove_query_peak(x, lane, peak, column, outlier);
        peak = common::warp_max(peak, Full);
        const float scale = peak > 0 ? peak / 127.0f : 0.0f, inverse = scale > 0 ? 1.0f / scale : 0.0f;
        auto* codes = reinterpret_cast<std::int8_t*>(staged + r * Pitch) + lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) codes[32 * i] = common::int8_quant_code(x[i], inverse);
        if (n == r) {
            row_scale = scale * ScaleLog2;
            row_rest = (outlier - float(common::int8_quant_code(outlier, inverse)) * scale) * ScaleLog2;
            row_peak = column;
        }
    }
    in_order();
    v2i query[16];
#pragma unroll
    for (int s = 0; s < 16; ++s) query[s] = *reinterpret_cast<const v2i*>(staged + n * Pitch + 4 * s + 2 * h);
    in_order();

    v8f sums[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) sums[d] = v8f{};
    float base = -1e30f, total = 0, offset = 0;
    const int own = token0 + n / kGroup, last = first + min(token0 + kTokens, tokens) - 1;
    const unsigned lane_at = kDims * h + 16 * n, own_keys = 0x01000000u << (4 * (n / kGroup) + h);
    const unsigned* list = groups + std::size_t(blockIdx.x) * kUnionStride;
    const int tiles = Selected ? int(list[kUnionStride - 1]) / 4 : last / 16 + 1;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        // A lane takes sixteen bytes of keys 2e + h, of both planes; row 8h + e of the staged tile is key 2e + h.
        v4u key_codes[8], value_codes[8], blocks;
        v2i key_scale[4], value_scale[4];
        unsigned at = lane_at;
        asm volatile("" : "+v"(at));                    // seen here as 32 bits, it becomes the offset of a scalar address
        if constexpr (Selected) blocks = *reinterpret_cast<const v4u*>(list + 4 * tile);
        const std::int8_t *key_at[4], *value_at[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int position = 4 * (Selected ? int(blocks[b] & 0xffffffu) : 4 * tile + b);
            const std::int64_t page = pages[position >> kv::kPageShift];
            const int row = kPagedKVPageSize * kv_head + (position & kv::kPageMask);
            key_at[b] = keys + page + kDims * row; value_at[b] = values + page + kDims * row;
            key_scale[b] = *reinterpret_cast<const v2i*>(key_scales + page / 2 + row);
            value_scale[b] = *reinterpret_cast<const v2i*>(value_scales + page / 2 + row);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) key_codes[e] = *reinterpret_cast<const v4u*>(key_at[e / 2] + at + 2 * kDims * (e % 2));
#pragma unroll
        for (int e = 0; e < 8; ++e) value_codes[e] = *reinterpret_cast<const v4u*>(value_at[e / 2] + at + 2 * kDims * (e % 2));
#pragma unroll
        for (int e = 0; e < 8; ++e) *reinterpret_cast<v4u*>(staged + (8 * h + e) * Pitch + 4 * n) = key_codes[e];
        in_order();
        v8i dots{};
#pragma unroll
        for (int s = 0; s < 16; ++s)
            dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, *reinterpret_cast<const v2i*>(staged + n * Pitch + 4 * s + 2 * h),
                                                                   true, query[s], dots, false);
        float score[8], highest = -HIP_INF_F;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int code = reinterpret_cast<const std::int8_t*>(staged + (8 * h + e) * Pitch)[row_peak];
            const float scale = float(__builtin_bit_cast(_Float16, static_cast<unsigned short>(unsigned(key_scale[e / 2][e % 2]) >> (16 * h))));
            const bool seen = Selected ? blocks[e / 2] & (own_keys << (2 * (e % 2))) : 16 * tile + 2 * e <= first + own - h;
            float value = (row_scale * float(dots[e]) + row_rest * float(code)) * scale;
            asm volatile("" : "+v"(value));             // without it each of the eight becomes a branch
            score[e] = seen ? value : -HIP_INF_F;
            highest = fmaxf(highest, score[e]);
        }
        in_order();
        highest = fmaxf(highest, across(highest));
        const bool raise = highest > base + Room;
        if (__any_sync(Full, raise)) {
            const float next = raise ? highest : base, fade = __builtin_amdgcn_exp2f(base - next);
            base = next; total *= fade; offset *= fade;
#pragma unroll
            for (int d = 0; d < 16; ++d) sums[d] *= fade;
        }
        v8h weights;                                    // probability times value scale: the B operand of PV
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float p = __builtin_amdgcn_exp2f(score[e] - (base - Unit));
            total += p;
            weights[e] = _Float16(p * float(__builtin_bit_cast(_Float16, static_cast<unsigned short>(unsigned(value_scale[e / 2][e % 2]) >> (16 * h)))));
        }
        const v8f shift = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v8h(_Float16(0x1p-17f)), weights, v8f{});
        offset += shift[0];
#pragma unroll
        for (int e = 0; e < 8; ++e) value_codes[e] ^= 0x80808080u;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const unsigned pick = 0x0c000c00u | unsigned(d % 4) | unsigned(4 + d % 4) << 16;
            v4u pairs;
#pragma unroll
            for (int i = 0; i < 4; ++i) pairs[i] = __builtin_amdgcn_perm(value_codes[2 * i + 1][d / 4], value_codes[2 * i][d / 4], pick);
            sums[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(v8h, pairs), weights, sums[d]);
        }
    }

    // sums[d][e] is dimension 16 (8h + e) + d of row n.
    const float side = h ? -1.0f : 1.0f;
    total += across(total);
    const float inverse = total > 0 ? 0x1p20f / total : 0.0f;       // 2^24 of the codes, 1/16 of the rotation
#pragma unroll
    for (int d = 0; d < 16; ++d) sums[d] = (sums[d] - offset) * inverse;
#pragma unroll
    for (int bit = 1; bit < 16; bit *= 2)
#pragma unroll
        for (int d = 0; d < 16; ++d)
            if (!(d & bit)) {
                const v8f a = sums[d], b = sums[d + bit];
                sums[d] = a + b; sums[d + bit] = a - b;
            }
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        asm volatile("" : "+v"(sums[d]));               // one row after the other, or the registers would not hold them
#pragma unroll
        for (int bit = 1; bit < 8; bit *= 2)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (!(e & bit)) {
                    const float a = sums[d][e], b = sums[d][e + bit];
                    sums[d][e] = a + b; sums[d][e + bit] = a - b;
                }
#pragma unroll
        for (int e = 0; e < 8; ++e) sums[d][e] = fmaf(sums[d][e], side, across(sums[d][e]));
        asm volatile("" : "+v"(sums[d]));
    }
    if (own >= tokens) return;
    const std::size_t at = (std::size_t(own) * kHeads + kv_head * kGroup + n % kGroup) * kDims + 128u * h;
    write_gated(sums, gate, out, at);
}

}  // namespace shifter_native::ops::detail::vector_waves
