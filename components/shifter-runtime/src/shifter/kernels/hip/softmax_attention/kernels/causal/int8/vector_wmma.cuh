#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// gfx12 form of int8_vector_warp_mma_kernel (vector_warp_mma.cuh): same launch, schedule, shared tiles and
// results, with QK and PV on native 16x16x16 WMMA tiles instead of emulated m16n8 fragments.
//
//   - QK multiplies a 16-key tile (A) by the warp's 16 query rows (B). Lane (n = l & 15, h = l >> 4) holds the
//     INT32 dots of query row n with keys 8h .. 8h + 7 of each key tile.
//   - Those are exactly the B operand of PV (keys as K, query rows as N), so P never leaves the lane. PV
//     multiplies 16 head dims of V^T (A) by P: V is decoded transposed, V^T[dim][key], so a lane reads one
//     16-byte segment per operand. O^T[dim][row] accumulates in lane (n, h) as dims 16t + 8h .. 16t + 8h + 7.
//   - Every float operation of the reference kernel is kept, in its order: the products of 16 keys are formed
//     from zero with the same K-slot order as the emulated m16n8k16 (keys 8 .. 15 in pair order 6, 7, 4, 5)
//     and added to the accumulators; the row sums keep four partial sums per row in the reference's key order
//     and combine them as its four-lane reduction does; the H256 epilogue runs the same butterflies in the same
//     order. The output is therefore bitwise identical to the emulated kernel.
#pragma once

#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/vector_warp_mma.cuh"

namespace shifter_native::ops::detail {
namespace vector_wmma {
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i dot16(v8i d, uint4 keys, uint4 queries) {
    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i{int(keys.x), int(keys.y)}, true,
                                                         v2i{int(queries.x), int(queries.y)}, d, false);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i{int(keys.z), int(keys.w)}, true,
                                                            v2i{int(queries.z), int(queries.w)}, d, false);
}

// Byte offset of the 16-byte segment `segment` of a D256 INT8 row in the swizzle_xor_64 layout of the query and
// key tiles.
__device__ __forceinline__ int code_segment(int row, int segment) {
    return row * 256 + ((segment ^ (row & 7)) << 4);
}

// V^T rows hold Bc keys; the segment of keys 8g .. 8g + 7 is XORed with bits 2.. of the dim.
template <int Bc>
__device__ __forceinline__ int transposed_segment(int dim, int group) {
    return dim * Bc * 2 + ((group ^ ((dim >> 2) & (Bc / 8 - 1))) << 4);
}
} // namespace vector_wmma

template <class Geometry, class Schedule, class Metadata, bool Split = false,
          class Partition = CausalKvPartition, bool Protected = false, int DimGroups = 1>
__global__ __launch_bounds__(Schedule::kThreads * DimGroups) void int8_vector_wmma_kernel(
    const __hip_bfloat16* __restrict__ q, const std::int8_t* __restrict__ cache_k,
    const std::int8_t* __restrict__ cache_v, const __half* __restrict__ cache_k_scale,
    const __half* __restrict__ cache_v_scale, Metadata metadata,
    const std::int32_t* __restrict__ positions, float scale,
    __hip_bfloat16* out, std::int32_t width, Partition partition, CausalPartialView partial) {
    using namespace vector_wmma;
    constexpr bool Selected = requires { metadata.selected_word(0,0); };
    static_assert(Selected || !requires { metadata.selected(0,0); }, "selected metadata must expose selected_word");
    constexpr int D             = 256;
    constexpr int Br            = Schedule::kQueryRows;
    constexpr int Bc            = Schedule::kKeyRows;
    constexpr int KeyTiles      = Bc / 16;
    constexpr int DimTiles      = D / (16 * DimGroups);
    constexpr int DimSpan       = 16 * DimTiles;
    constexpr int Threads       = Schedule::kThreads * DimGroups;
    static_assert(DimGroups == 1 || DimGroups == 2);
    static_assert(DimGroups == 1 || Br * DimSpan * sizeof(float) <= Schedule::kSharedBytes);
    constexpr unsigned FullMask = 0xffffffffU;
    static_assert(Bc % 32 == 0 && Schedule::kVStageBytes == Bc * D * 2);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* q_i8 = reinterpret_cast<std::int8_t*>(smem_raw);
    // Both dimension groups consume the same softmax probabilities.
    __shared__ uint4 shared_probabilities[DimGroups == 2 ? Br * KeyTiles * 2 : 1];
    __shared__ float shared_alpha[DimGroups == 2 ? Br : 1];
    __shared__ int protected_dim[Protected ? Br : 1];
    __shared__ float protected_residual[Protected ? Br : 1];
    float* q_scale      = reinterpret_cast<float*>(q_i8 + Schedule::kQBytes);
    std::int8_t* k_i8 = reinterpret_cast<std::int8_t*>(
        reinterpret_cast<unsigned char*>(q_scale) + Schedule::kQScaleBytes);
    std::int8_t* v_codes = k_i8 + Schedule::kKBytes;
    auto* v_t           = reinterpret_cast<unsigned char*>(v_codes + Schedule::kVBytes);
    auto* k_scale_s = reinterpret_cast<__half*>(v_t + Schedule::kVStageBytes);
    auto* v_scale_s = k_scale_s + Bc;

    const int q_block = static_cast<int>(gridDim.y - 1 - blockIdx.y);
    const int q_head  = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int dim_group = warp / Schedule::kWarps;
    const int dim_offset = dim_group * DimSpan;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    if (q_head >= Geometry::QHeads || q0 >= width) return;
    if (q0 >= tokens) {
        if constexpr (!Split)
            causal_zero_rows<Geometry>(out,q_head,q0,min(q0+Br,width),tid,Threads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int64_t* block_table = metadata.block_table();
    const int tile_rows             = min(Br, tokens - q0);
    const int max_query_abs         = base_pos + q0 + tile_rows - 1;
    const int split = Split ? int(blockIdx.z) : 0;
    const int visible = positions[width-1]+1;
    const int active = Split ? partition.active(visible) : 1;
    if (split >= active) return;
    const int logical_tiles = (visible+Bc-1)/Bc;
    const int first_owned_tile = split*logical_tiles/active;
    const int end_owned_tile = (split+1)*logical_tiles/active;
    const int key_blocks = max(0,min(end_owned_tile,max_query_abs/Bc+1)-first_owned_tile);

    for (int row = warp; row < Br; row += Schedule::kWarps * DimGroups) {
        float values[8];
        float local_absmax = 0.0F;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r]   = row < tile_rows
                              ? __bfloat162float(q[causal_q_index<Geometry>(q_head, d, q0 + row)])
                              : 0.0F;
        }
        kv::normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) local_absmax = fmaxf(local_absmax, fabsf(values[r]));
        float peak_value = 0.f;
        int peak_dim = 0;
        if constexpr (Protected) {
            remove_query_peak(values,lane,local_absmax,peak_dim,peak_value);
        }
        const float absmax = common::warp_max(local_absmax, FullMask);
        const float qs     = absmax > 0.0F ? absmax / 127.0f : 0.0F;
        const float inv    = qs > 0.0F ? 1.0F / qs : 0.0F;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            causal_store_query_code(q_i8, row, d, common::int8_quant_code(values[r], inv));
        }
        if (lane == 0) {
            q_scale[row] = qs;
            if constexpr (Protected) {
                protected_dim[row] = peak_dim;
                protected_residual[row] = peak_value - float(common::int8_quant_code(peak_value,inv))*qs;
            }
        }
    }
    __syncthreads();

    const int n         = lane & 15;
    const int h         = lane >> 4;
    const int warp_row0 = (warp % Schedule::kWarps) * 16;
    const int row       = warp_row0 + n;
    const float row_scale = q_scale[row];

    auto issue_kv_tile = [&](int tile_k0) {
        const std::int64_t record_offset = block_table[tile_k0 >> kv::kPageShift];
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key = tile_k0 + key_l;
            __half* kd    = &k_scale_s[key_l];
            __half* vd    = &v_scale_s[key_l];
            if (key <= max_query_abs) {
                const auto off = kv::Int8VectorLayout::scale_offset(
                    record_offset, kv_head, key & kv::kPageMask);
                *kd = cache_k_scale[off];
                *vd = cache_v_scale[off];
            } else {
                *kd = __float2half_rn(0.0f);
                *vd = __float2half_rn(0.0f);
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l = chunk / (D / 16);
            const int dc    = chunk - key_l * (D / 16);
            const int d     = dc * 16;
            const int key   = tile_k0 + key_l;
            std::int8_t* kd = k_i8 + code_segment(key_l, dc);
            std::int8_t* vd = &v_codes[key_l * D + d];
            if (key <= max_query_abs) {
                const std::int64_t off =
                    kv::Int8VectorLayout::code_offset(record_offset, kv_head, d, key & kv::kPageMask);
                common::cp_async<16, Cache::cg>(kd, &cache_k[off]);
                common::cp_async<16, Cache::cg>(vd, &cache_v[off]);
            } else {
                common::store_vec(kd, make_int4(0, 0, 0, 0));
                common::store_vec(vd, make_int4(0, 0, 0, 0));
            }
        }
        common::cp_commit();
    };
    // gfx12 has no asynchronous global-to-LDS copy: the next tile is loaded into registers at the start of a
    // step (overlapping the V decode and QK) and written to LDS where the reference issues its copy.
    constexpr int kChunks = Bc * (D / 16), kChunksPer = (kChunks + Threads - 1) / Threads;
    struct KvStage { uint4 k[kChunksPer], v[kChunksPer]; __half ks, vs; };
    auto fetch_kv_tile = [&](KvStage& g, int tile_k0) {
        const std::int64_t record_offset = block_table[tile_k0 >> kv::kPageShift];
        if (tid < Bc) {
            const int key = tile_k0 + tid;
            g.ks = g.vs = __float2half_rn(0.0f);
            if (key <= max_query_abs) {
                const auto off = kv::Int8VectorLayout::scale_offset(record_offset, kv_head, key & kv::kPageMask);
                g.ks = cache_k_scale[off];
                g.vs = cache_v_scale[off];
            }
        }
#pragma unroll
        for (int i = 0; i < kChunksPer; ++i) {
            const int chunk = tid + i * Threads;
            const int key_l = chunk / (D / 16), d = (chunk % (D / 16)) * 16, key = tile_k0 + key_l;
            g.k[i] = g.v[i] = make_uint4(0, 0, 0, 0);
            if (chunk < kChunks && key <= max_query_abs) {
                const std::int64_t off = kv::Int8VectorLayout::code_offset(record_offset, kv_head, d, key & kv::kPageMask);
                g.k[i] = *reinterpret_cast<const uint4*>(&cache_k[off]);
                g.v[i] = *reinterpret_cast<const uint4*>(&cache_v[off]);
            }
        }
    };
    auto commit_kv_tile = [&](const KvStage& g) {
        if (tid < Bc) { k_scale_s[tid] = g.ks; v_scale_s[tid] = g.vs; }
#pragma unroll
        for (int i = 0; i < kChunksPer; ++i) {
            const int chunk = tid + i * Threads;
            if (chunk < kChunks) {
                const int key_l = chunk / (D / 16), dc = chunk % (D / 16);
                *reinterpret_cast<uint4*>(k_i8 + code_segment(key_l, dc)) = g.k[i];
                *reinterpret_cast<uint4*>(&v_codes[key_l * D + dc * 16]) = g.v[i];
            }
        }
    };
    KvStage next_kv;

    if (key_blocks>0) issue_kv_tile(first_owned_tile*Bc);
    common::cp_wait<0>();
    __syncthreads();

    v8f acc[DimTiles];
#pragma unroll
    for (int t = 0; t < DimTiles; ++t) acc[t] = v8f{};
    float m = -HIP_INF_F;
    // Row-sum partials of the reference lane (row, j): keys 2j and 2j + 1 of every 8-key group.
    float l[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const float scale_l2 = scale * common::kLog2E;
    const auto step = [&]<bool FullTile>(int kb) {
        const int k0 = (first_owned_tile+kb)*Bc;
        if (kb + 1 < key_blocks) fetch_kv_tile(next_kv, k0 + Bc);
        constexpr int Words = Bc / 32;
        unsigned picked[Words];
#pragma unroll
        for (int w = 0; w < Words; ++w) {
            picked[w] = ~0u;
            if constexpr (Selected)
                picked[w] = q0 + row < tokens ? metadata.selected_word(q0 + row, k0 / 32 + w) : 0u;
        }
        // V^T in FP16: four dims of eight keys per item, the eight products of the reference decode. The odd
        // 8-key group of each 16-key tile stores its pairs in the emulated K-slot order (2, 3, 0, 1).
#pragma unroll 1
        for (int item = tid; item < (D / 4) * (Bc / 8); item += Threads) {
            const int d0 = (item % (D / 4)) * 4, group = item / (D / 4);
            unsigned words[8];
            __half scales[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                words[i] = *reinterpret_cast<const unsigned*>(v_codes + (group * 8 + i) * D + d0);
                scales[i] = v_scale_s[group * 8 + i];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned pairs[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 codes = __halves2half2(
                        __int2half_rn(int(static_cast<signed char>(words[2 * i] >> (8 * j)))),
                        __int2half_rn(int(static_cast<signed char>(words[2 * i + 1] >> (8 * j)))));
                    const __half2 decoded = __hmul2(codes, __halves2half2(scales[2 * i], scales[2 * i + 1]));
                    pairs[i] = common::load_vec<unsigned>(&decoded);
                }
                const uint4 segment = group & 1 ? make_uint4(pairs[2], pairs[3], pairs[0], pairs[1])
                                                : make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
                *reinterpret_cast<uint4*>(v_t + transposed_segment<Bc>(d0 + j, group)) = segment;
            }
        }
        uint4 p_operand[KeyTiles];
        float alpha;
        // Only the first group carries the running maximum and row sums.
        if (dim_group == 0) {
            // QK: exact INT32 dots of query row n with keys 16t + 8h + e. Segment 2s + h of the query and key rows
            // feeds the two WMMAs of contraction step s.
            v8i dots[KeyTiles];
#pragma unroll
            for (int t = 0; t < KeyTiles; ++t) dots[t] = v8i{};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 query = *reinterpret_cast<const uint4*>(q_i8 + code_segment(row, 2 * s + h));
#pragma unroll
                for (int t = 0; t < KeyTiles; ++t)
                    dots[t] = dot16(dots[t], *reinterpret_cast<const uint4*>(k_i8 + code_segment(16 * t + n, 2 * s + h)),
                                    query);
            }
            float score[KeyTiles][8];
#pragma unroll
            for (int t = 0; t < KeyTiles; ++t) {
                const uint4 packed_scales = *reinterpret_cast<const uint4*>(k_scale_s + 16 * t + 8 * h);
                const auto* key_scales = reinterpret_cast<const __half*>(&packed_scales);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float ka = __half2float(key_scales[e]);
                    score[t][e] = __fmaf_rn(row_scale * ka, float(dots[t][e]), 0.0f);
                    if constexpr (Protected) {
                        const int key = 16 * t + 8 * h + e;
                        const int d = protected_dim[row];
                        const int col = 2 * common::swizzle_xor_64(key, d / 2) + d % 2;
                        score[t][e] = fmaf(protected_residual[row], float(k_i8[key*D+col])*ka, score[t][e]);
                    }
                }
            }
            // QK is finished with the codes and V^T is decoded.
            if constexpr (DimGroups == 1) {
                __syncthreads();
                if (kb + 1 < key_blocks) commit_kv_tile(next_kv);
            }
            const int qrow = q0 + row;
            const int qabs = (qrow < tokens) ? base_pos + qrow : -1;

            float tile_maximum = -HIP_INF_F;
#pragma unroll
            for (int t = 0; t < KeyTiles; ++t)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if constexpr (!(FullTile && !Selected)) {
                        const int local = 16 * t + 8 * h + e;
                        const bool admitted = (FullTile || k0 + local <= qabs) && ((picked[local / 32] >> (local % 32)) & 1u);
                        score[t][e] = admitted ? score[t][e] : -HIP_INF_F;
                    }
                    tile_maximum = fmaxf(tile_maximum, score[t][e]);
                }
            tile_maximum = fmaxf(tile_maximum, __shfl_xor_sync(FullMask, tile_maximum, 16));

            const float previous = m;
            m = fmaxf(m, tile_maximum);
            alpha = int8_vector_softmax_rescale(previous, m, scale_l2);
            const float base = m == -HIP_INF_F ? 0.0f : m * scale_l2;

            // P in FP16 as the PV B operand: word j of lane (n, h) holds key pair j ^ 2h of its eight keys.
            float pair_sum[KeyTiles][4];
#pragma unroll
            for (int t = 0; t < KeyTiles; ++t) {
                float p[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) p[e] = common::exp2_approx(__fmaf_rn(score[t][e], scale_l2, -base));
                unsigned pairs[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    pairs[j] = common::pack_f16x2(p[2 * j], p[2 * j + 1]);
                    pair_sum[t][j] = p[2 * j] + p[2 * j + 1];
                }
                p_operand[t] = h ? make_uint4(pairs[2], pairs[3], pairs[0], pairs[1])
                                 : make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            }
            // Reference row-sum order: 8-key groups in key order, group 2t + h held by lane half h.
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float block = 0.0f;
#pragma unroll
                for (int t = 0; t < KeyTiles; ++t) {
                    const float other = __shfl_xor_sync(FullMask, pair_sum[t][j], 16);
                    block += h ? other : pair_sum[t][j];
                    block += h ? pair_sum[t][j] : other;
                }
                l[j] = __fmaf_rn(l[j], alpha, block);
            }
        }
        if constexpr (DimGroups == 2) {
            if (dim_group == 0) {
#pragma unroll
                for (int t = 0; t < KeyTiles; ++t)
                    shared_probabilities[(row * KeyTiles + t) * 2 + h] = p_operand[t];
                if (h == 0) shared_alpha[row] = alpha;
            }
            __syncthreads();
            if (kb + 1 < key_blocks) commit_kv_tile(next_kv);
            if (dim_group != 0) {
#pragma unroll
                for (int t = 0; t < KeyTiles; ++t)
                    p_operand[t] = shared_probabilities[(row * KeyTiles + t) * 2 + h];
                alpha = shared_alpha[row];
            }
        }
        if (__any_sync(FullMask, alpha != 1.0f)) {
#pragma unroll
            for (int d = 0; d < DimTiles; ++d) acc[d] *= alpha;
        }

        // O^T += V^T P, sixteen keys per step; each product is formed from zero and then added.
#pragma unroll
        for (int t = 0; t < KeyTiles; ++t) {
            const v8h b = __builtin_bit_cast(v8h, p_operand[t]);
#pragma unroll
            for (int d = 0; d < DimTiles; ++d) {
                const uint4 a_bits = *reinterpret_cast<const uint4*>(v_t + transposed_segment<Bc>(dim_offset + 16 * d + n, 2 * t + h));
                const v8f product = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    __builtin_bit_cast(v8h, a_bits), b, v8f{});
                acc[d] += product;
                // Other geometries can spill if products are grouped; the
                // protected 64-row gfx12 schedule is faster without this barrier.
                if constexpr (!(Protected && DimGroups == 2 && Br == 64))
                    __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (kb + 1 < key_blocks) common::cp_wait<0>();
        __syncthreads();
    };
    const int full_blocks =
        q0 + Br <= tokens ? min(key_blocks, max(0, (base_pos + q0 + 1) / Bc - first_owned_tile))
                          : 0;
    for (int kb = 0; kb < full_blocks; ++kb) step.template operator()<true>(kb);
    for (int kb = full_blocks; kb < key_blocks; ++kb) step.template operator()<false>(kb);
    // The reference's four-lane sum: (l0 + l2) + (l1 + l3).
    float sum = (l[0] + l[2]) + (l[1] + l[3]);
    if constexpr (DimGroups == 2 && !Split) {
        if (dim_group == 0 && h == 0) shared_alpha[row] = sum;
        __syncthreads();
        sum = shared_alpha[row];
    }
    if constexpr(Split) {
        if(dim_group==0 && h==0 && row<tile_rows){const auto at=causal_stat_index<Geometry>(q_head,q0+row,split,width);partial.maximum[at]=m*scale;partial.sum[at]=sum;}
#pragma unroll
        for(int d=0;d<DimTiles;++d)
#pragma unroll
            for(int e=0;e<8;e+=2)
                if(row<tile_rows)causal_store_partial_pair(partial.acc+causal_partial_index<Geometry>(q_head,dim_offset+16*d+8*h+e,q0+row,split,width),acc[d][e],acc[d][e+1]);
        return;
    }
    // H256 epilogue: dims 16d + 8h + e. Butterflies over dim bits 1, 2, 4 (e), 8 (h, across lane halves) and
    // 16 .. 128 (d), each sum and difference as the reference forms it.
    const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
#pragma unroll
    for (int d = 0; d < DimTiles; ++d)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const float a = __fmul_rn(acc[d][e], inverse);
            const float b = __fmul_rn(acc[d][e + 1], inverse);
            acc[d][e] = __fadd_rn(a, b);
            acc[d][e + 1] = __fsub_rn(a, b);
        }
#pragma unroll
    for (int bit = 2; bit <= 4; bit *= 2)
#pragma unroll
        for (int d = 0; d < DimTiles; ++d)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (!(e & bit)) {
                    const float a = acc[d][e], b = acc[d][e + bit];
                    acc[d][e] = __fadd_rn(a, b);
                    acc[d][e + bit] = __fsub_rn(a, b);
                }
#pragma unroll
    for (int d = 0; d < DimTiles; ++d)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(FullMask, acc[d][e], 16);
            acc[d][e] = h ? __fsub_rn(other, acc[d][e]) : __fadd_rn(acc[d][e], other);
        }
#pragma unroll
    for (int bit = 1; bit < DimTiles; bit *= 2)
#pragma unroll
        for (int d = 0; d < DimTiles; ++d)
            if (!(d & bit)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float a = acc[d][e], b = acc[d + bit][e];
                    acc[d][e] = __fadd_rn(a, b);
                    acc[d + bit][e] = __fsub_rn(a, b);
                }
            }
    if constexpr (DimGroups == 2) {
        // The two waves agree through the H128 butterflies. Share the lower
        // half only for the final H256 butterfly, reusing the retired Q/K/V LDS.
        __syncthreads();
        auto* lower = reinterpret_cast<float*>(smem_raw);
        if (dim_group == 0 && row < tile_rows) {
#pragma unroll
            for (int d = 0; d < DimTiles; ++d)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    lower[row * DimSpan + 16 * d + 8 * h + e] = acc[d][e];
        }
        __syncthreads();
        if (dim_group == 1 && row < tile_rows) {
#pragma unroll
            for (int d = 0; d < DimTiles; ++d)
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    const int col = 16 * d + 8 * h + e;
                    const float x = lower[row * DimSpan + col];
                    const float y = lower[row * DimSpan + col + 1];
                    causal_store_output_pair<Geometry>(out, q_head, col, q0 + row,
                        __fmul_rn(__fadd_rn(x, acc[d][e]), 0x1p-4f),
                        __fmul_rn(__fadd_rn(y, acc[d][e + 1]), 0x1p-4f));
                    causal_store_output_pair<Geometry>(out, q_head, DimSpan + col, q0 + row,
                        __fmul_rn(__fsub_rn(x, acc[d][e]), 0x1p-4f),
                        __fmul_rn(__fsub_rn(y, acc[d][e + 1]), 0x1p-4f));
                }
        }
    } else if (row < tile_rows) {
#pragma unroll
        for (int d = 0; d < DimTiles; ++d)
#pragma unroll
            for (int e = 0; e < 8; e += 2)
                causal_store_output_pair<Geometry>(out, q_head, 16 * d + 8 * h + e, q0 + row,
                    __fmul_rn(acc[d][e], 0x1p-4f), __fmul_rn(acc[d][e + 1], 0x1p-4f));
    }
    causal_zero_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Threads);
}
} // namespace shifter_native::ops::detail
