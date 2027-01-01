// SPDX-License-Identifier: Apache-2.0
// Sparse attention of neighbouring queries over the union of their selected blocks (build_query_block_union), INT8 keys and values with a
// scale a row, for long prompts. A workgroup has `Queries` tokens and one key-value head, so 8 rows a token. Its warps form a grid of 16
// rows by a quarter of the work: every warp takes part in every phase of a tile of eight blocks (32 keys): the scores of eight keys, their
// probabilities beside a part of the values' conversion to FP16, and 64 of the 256 output columns. Descriptors and page records are read a
// tile ahead, so nothing but the copies of keys and values is waited for. The last phase divides, rotates back and gates the rows.
// Measured at 260,107 tokens: groups of eight queries read 21% fewer keys and values but were slower on the RTX 5090 and the A6000.
#pragma once

#include "shifter/kernels/cuda/common/host/launch.h"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/grouped_mma.cuh"

namespace shifter_native::models::qwen4_moe::shared_attention {
namespace {
namespace common = shifter_native::ops::common;
namespace detail = shifter_native::ops::detail;
namespace kv = shifter_native::ops::detail::kv;
using G = detail::CausalD256H16Kv2;

constexpr int kDim = 256, kKeys = 32, kBlocks = kKeys / 4, kSlices = 4;

struct Cache {
    const std::int8_t *keys, *values;
    const __half *key_scales, *value_scales;
    const std::int64_t* tables;
    const std::int32_t* table_rows;
    int table_stride;
};

// Keys, values, then the values as FP16; the finished rows take the same memory at the end.
template<int Rows> union Arena {
    struct { std::int8_t keys[kKeys * kDim], values[kKeys * kDim]; __half converted[kKeys * kDim]; } tile;
    float rows[Rows][kDim];
};

template<int Queries> inline constexpr int kThreads = 32 * kSlices * (Queries * G::GroupSize / 16);

template<int Queries>
__global__ __launch_bounds__(kThreads<Queries>, 2) void attend(const __nv_bfloat16* __restrict__ q, const int2* __restrict__ groups,
        int stride, Cache cache, float scale, const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out, int tokens) {
    constexpr int Rows = Queries * G::GroupSize, RowTiles = Rows / 16, Warps = kSlices * RowTiles, Threads = 32 * Warps;
    static_assert(Rows % 16 == 0 && Warps <= 16 && kDim * kKeys / 16 % Threads == 0);
    extern __shared__ __align__(16) std::int8_t arena_bytes[];
    auto& arena = *reinterpret_cast<Arena<Rows>*>(arena_bytes);
    __shared__ __align__(16) std::int8_t query[Rows * kDim];
    __shared__ __align__(16) __half probability[Rows * kKeys];
    __shared__ __align__(8) __half key_scale[kKeys], value_scale[kKeys];
    __shared__ unsigned masks[kBlocks];
    __shared__ float query_scale[Rows], query_rest[Rows], partial[kSlices][Rows];
    __shared__ int query_column[Rows];

    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32, tile = warp % RowTiles, slice = warp / RowTiles;
    const int kv_head = blockIdx.x, first_token = blockIdx.y * Queries;
    const auto* blocks = groups + std::size_t(blockIdx.y) * stride;
    const std::int64_t* table = cache.tables + (cache.table_rows ? std::int64_t(cache.table_rows[0]) * cache.table_stride : 0);

    // The descriptors of the tile after next, one a copy: all lanes of a warp copy from the same blocks.
    constexpr int CopyBlocks = kKeys * (kDim / 16) / Threads;
    const auto block_of = [&](int copy) { return (thread + copy * Threads) / 64; };
    int2 next[CopyBlocks];
    std::int64_t record[CopyBlocks];
    const auto read_descriptors = [&](int k) {
#pragma unroll
        for (int c = 0; c < CopyBlocks; ++c) next[c] = blocks[min(kBlocks * k + block_of(c), stride - 2)];
    };
    const auto read_records = [&](int k, int count) {
#pragma unroll
        for (int c = 0; c < CopyBlocks; ++c) {
            if (kBlocks * k + block_of(c) >= count) next[c] = make_int2(-1, 0);
            else record[c] = table[4 * next[c].x >> kv::kPageShift];
        }
    };
    const auto copy_tile = [&] {
#pragma unroll
        for (int c = 0; c < CopyBlocks; ++c) {
            const int packet = thread + c * Threads, key = packet / 16, column = packet % 16, block = key / 4;
            // One lane of the block's first warp each: the mask and the scales of its four keys.
            const bool first = packet % 64 == 0, second = packet % 64 == 1;
            if (first) masks[block] = unsigned(next[c].y);
            if (next[c].x < 0) {
                if (first) *reinterpret_cast<int2*>(key_scale + 4 * block) = make_int2(0, 0);
                if (second) *reinterpret_cast<int2*>(value_scale + 4 * block) = make_int2(0, 0);
                continue;
            }
            const int at = (4 * next[c].x & kv::kPageMask) + key % 4;
            const auto from = kv::Int8VectorLayout::code_offset(record[c], kv_head, 16 * column, at);
            common::cp_async<16>(arena.tile.keys + key * kDim + 2 * common::swizzle_xor_64(key, 8 * column), cache.keys + from);
            common::cp_async<16>(arena.tile.values + key * kDim + 16 * column, cache.values + from);
            if (first || second) {
                const auto scales = kv::Int8VectorLayout::scale_offset(record[c], kv_head, at);     // key % 4 is 0 here
                if (first) common::cp_async<8>(key_scale + 4 * block, cache.key_scales + scales);
                else common::cp_async<8>(value_scale + 4 * block, cache.value_scales + scales);
            }
        }
        common::cp_commit();
    };
    read_descriptors(0);

#pragma unroll 1
    for (int row = warp; row < Rows; row += Warps) {
        const int token = first_token + row / G::GroupSize, head = kv_head * G::GroupSize + row % G::GroupSize;
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = token < tokens ? __bfloat162float(q[detail::causal_q_index<G>(head, lane + 32 * i, token)]) : 0.f;
        kv::normalized_hadamard_d256_inplace(x, lane);
        float peak = 0.f, outlier = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(x[i]));
        int column = 0;
        detail::remove_query_peak(x, lane, peak, column, outlier);
        peak = common::warp_max(peak);
        const float qs = peak > 0.f ? peak / 127.f : 0.f, inverse = qs > 0.f ? 1.f / qs : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) detail::causal_store_query_code(query, row, lane + 32 * i, common::int8_quant_code(x[i], inverse));
        if (lane == 0) {
            query_scale[row] = qs;
            query_column[row] = column;
            query_rest[row] = outlier - float(common::int8_quant_code(outlier, inverse)) * qs;
        }
    }
    const int count = blocks[stride - 1].x, tiles = (count + kBlocks - 1) / kBlocks;
    read_records(0, count);
    copy_tile();
    read_descriptors(1);
    common::cp_wait<0>();
    __syncthreads();

    const int group = lane / 4, member = lane % 4, row0 = 16 * tile + group, row1 = row0 + 8;
    const int bit0 = row0 / G::GroupSize, bit1 = row1 / G::GroupSize;
    const float scale0 = query_scale[row0] * scale, scale1 = query_scale[row1] * scale, rest0 = query_rest[row0] * scale, rest1 = query_rest[row1] * scale;
    const int column0 = query_column[row0], column1 = query_column[row1];
    // Lanes of the matrix loads: `a` for 16 rows by 16 columns, `b` for 8 (transposed: 16) rows.
    const int a_row = lane % 8 + 8 * (lane / 8 % 2), a_column = lane / 16 * 8, b_row = lane % 8, b_half = lane / 8 % 2 * 8;
    const auto* queries16 = reinterpret_cast<const __nv_bfloat16*>(query);
    const auto* keys16 = reinterpret_cast<const __nv_bfloat16*>(arena.tile.keys);

    float acc[8][4]{};
    float most0 = -1e30f, most1 = -1e30f, sum0 = 0.f, sum1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < tiles; ++k) {
        if (k + 1 < tiles) read_records(k + 1, count);
        int dot[4]{};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            unsigned a[4], b[2];
            common::ldmatrix_x4(a[0], a[1], a[2], a[3], common::smem_addr(queries16 + (16 * tile + a_row) * (kDim / 2) +
                                                                          common::swizzle_xor_64(a_row, 16 * s + a_column)));
            common::ldmatrix_x2(b[0], b[1], common::smem_addr(keys16 + (8 * slice + b_row) * (kDim / 2) + common::swizzle_xor_64(b_row, 16 * s + b_half)));
            common::mma_s8(dot[0], dot[1], dot[2], dot[3], a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        float score[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int key = 8 * slice + 2 * member + j;
            const float ks = __half2float(key_scale[key]);
            const unsigned mask = masks[key / 4] >> (8 * (key % 4));
            const auto code = [&](int column) { return float(arena.tile.keys[key * kDim + 2 * common::swizzle_xor_64(key, column / 2) + column % 2]); };
            score[j] = mask >> bit0 & 1u ? fmaf(rest0, code(column0) * ks, scale0 * ks * float(dot[j])) : -CUDART_INF_F;
            score[2 + j] = mask >> bit1 & 1u ? fmaf(rest1, code(column1) * ks, scale1 * ks * float(dot[2 + j])) : -CUDART_INF_F;
        }
        const float here0 = common::warp_max<4>(fmaxf(score[0], score[1])), here1 = common::warp_max<4>(fmaxf(score[2], score[3]));
        if (member == 0) {
            partial[slice][row0] = here0;
            partial[slice][row1] = here1;
        }
        __syncthreads();

        float now0 = most0, now1 = most1;
#pragma unroll
        for (int s = 0; s < kSlices; ++s) {
            now0 = fmaxf(now0, partial[s][row0]);
            now1 = fmaxf(now1, partial[s][row1]);
        }
        const float keep0 = detail::causal_exp_difference(most0, now0, common::kLog2E), keep1 = detail::causal_exp_difference(most1, now1, common::kLog2E);
        most0 = now0;
        most1 = now1;
        float here[2]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = j / 2 ? row1 : row0, key = 8 * slice + 2 * member + j % 2;
            const float p = detail::causal_exp_difference(score[j], j / 2 ? now1 : now0, common::kLog2E);
            here[j / 2] += p;
            probability[row * kKeys + detail::causal_probability_swizzle<kKeys>(row, key)] = __float2half_rn(p);
        }
        sum0 = sum0 * keep0 + here[0];
        sum1 = sum1 * keep1 + here[1];
#pragma unroll
        for (int i = 0; i < kKeys * kDim / 8 / Threads; ++i) {
            const int packet = thread + i * Threads, key = packet / 32, d = packet % 32 * 8;
            const float vs = __half2float(value_scale[key]);
            const int2 raw = *reinterpret_cast<const int2*>(arena.tile.values + key * kDim + d);
            const auto* codes = reinterpret_cast<const signed char*>(&raw);
            const auto pair = [&](int at) { return int(common::pack_f16x2(float(codes[at]) * vs, float(codes[at + 1]) * vs)); };
            *reinterpret_cast<int4*>(arena.tile.converted + key * kDim + common::swizzle_xor_64(key, d)) = make_int4(pair(0), pair(2), pair(4), pair(6));
        }
        __syncthreads();

        if (k + 1 < tiles) {
            copy_tile();
            read_descriptors(k + 2);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] *= keep0;
            acc[n][1] *= keep0;
            acc[n][2] *= keep1;
            acc[n][3] *= keep1;
        }
#pragma unroll
        for (int s = 0; s < kKeys / 16; ++s) {
            unsigned p[4];
            common::ldmatrix_x4(p[0], p[1], p[2], p[3], common::smem_addr(probability + (16 * tile + a_row) * kKeys +
                                                                          detail::causal_probability_swizzle<kKeys>(a_row, 16 * s + a_column)));
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                unsigned v[4];
                const int row = 16 * s + b_half + b_row, column = (8 * slice + n + lane / 16) * 8;
                common::ldmatrix_x4_t(v[0], v[1], v[2], v[3], common::smem_addr(arena.tile.converted + row * kDim + common::swizzle_xor_64(row, column)));
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p[0], p[1], p[2], p[3], v[0], v[1]);
                common::mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3], p[0], p[1], p[2], p[3], v[2], v[3]);
            }
        }
        common::cp_wait<0>();
        __syncthreads();
    }

    sum0 = common::warp_sum<4>(sum0);
    sum1 = common::warp_sum<4>(sum1);
    if (member == 0) {
        partial[slice][row0] = sum0;
        partial[slice][row1] = sum1;
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int d = (8 * slice + n) * 8 + 2 * member;
        *reinterpret_cast<float2*>(arena.rows[row0] + d) = make_float2(acc[n][0], acc[n][1]);
        *reinterpret_cast<float2*>(arena.rows[row1] + d) = make_float2(acc[n][2], acc[n][3]);
    }
    __syncthreads();
#pragma unroll 1
    for (int row = warp; row < Rows; row += Warps) {
        const int token = first_token + row / G::GroupSize, head = kv_head * G::GroupSize + row % G::GroupSize;
        if (token >= tokens) break;
        const float norm = partial[0][row] + partial[1][row] + partial[2][row] + partial[3][row];
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = norm > 0.f ? arena.rows[row][lane + 32 * i] / norm : 0.f;
        kv::normalized_hadamard_d256_inplace(x, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto to = detail::causal_q_index<G>(head, lane + 32 * i, token);
            const float open = __bfloat162float(__float2bfloat16_rn(1.f / (1.f + expf(-__bfloat162float(gate[to])))));
            out[to] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(x[i])) * open);
        }
    }
}
template<int Queries>
void launch(const __nv_bfloat16* q, const int2* groups, int stride, const Cache& cache, float scale, const __nv_bfloat16* gate, __nv_bfloat16* out,
            int tokens, cudaStream_t stream) {
    constexpr int bytes = sizeof(Arena<Queries * G::GroupSize>);
    constexpr auto kernel = attend<Queries>;
    (void)common::prepare_shared<bytes, kernel, true>();
    kernel<<<dim3(G::KVHeads, (tokens + Queries - 1) / Queries), kThreads<Queries>, bytes, stream>>>(q, groups, stride, cache, scale, gate, out, tokens);
}
} // namespace
} // namespace shifter_native::models::qwen4_moe::shared_attention
