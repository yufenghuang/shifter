#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/protected_query.cuh"
// SPDX-License-Identifier: Apache-2.0
// One warp owns QK, softmax and PV for 16 query rows; whole-head scales only.
// Split instances publish unnormalized FP32 partials for the shared stable merge.
#pragma once

#include "shifter/kernels/cuda/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/cuda/common/quant/integer.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/hadamard.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/epilogue.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/operands.h"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/partition.h"
#include "shifter/kernels/cuda/softmax_attention/kernels/softmax.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/tile_io.cuh"

namespace shifter_native::ops::detail {

// The probabilities subtract the rounded scaled maximum. State rescaling must
// use that same reference on both sides. FMA(previous, scale, -rounded_new)
// introduces a residual even when the maximum is unchanged, repeatedly scaling
// the accumulated numerator/denominator away from their current reference.
__device__ __forceinline__ float int8_vector_softmax_rescale(float previous, float maximum,
                                                            float scale_log2) {
    if (previous == -CUDART_INF_F) return 0.0f;
    if (previous == maximum) return 1.0f;
    return common::exp2_approx(__fsub_rn(__fmul_rn(previous, scale_log2),
                                       __fmul_rn(maximum, scale_log2)));
}


template <class Geometry, class Schedule, class Metadata, bool Split = false,
          class Partition = CausalKvPartition, bool Protected = false>
__global__ __maxnreg__(Schedule::kMaxRegisters) void int8_vector_warp_mma_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int8_t* __restrict__ cache_k,
    const std::int8_t* __restrict__ cache_v, const __half* __restrict__ cache_k_scale,
    const __half* __restrict__ cache_v_scale, Metadata metadata,
    const std::int32_t* __restrict__ positions, float scale,
    __nv_bfloat16* out, std::int32_t width, Partition partition, CausalPartialView partial) {
    // Selected metadata exposes each row's selection as 32-key words: selected_word(token, word) holds
    // keys [32 word, 32 word + 32), and words past the visible keys read as empty.
    constexpr bool Selected = requires { metadata.selected_word(0,0); };
    static_assert(Selected || !requires { metadata.selected(0,0); }, "selected metadata must expose selected_word");
    constexpr int D             = 256;
    constexpr int Br            = Schedule::kQueryRows;
    constexpr int Bc            = Schedule::kKeyRows;
    constexpr int DB16          = 128;
    constexpr int QKKs          = D / 32;
    constexpr int QKNt          = Bc / 8;
    constexpr int PVNtPerWarp   = D / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr unsigned FullMask = 0xffffffffU;
    static_assert(QKKs == 8);
    static_assert(PVNtPerWarp == 32);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* q_i8 = reinterpret_cast<std::int8_t*>(smem_raw);
    __shared__ int protected_dim[Protected ? Br : 1];
    __shared__ float protected_residual[Protected ? Br : 1];
    float* q_scale      = reinterpret_cast<float*>(q_i8 + Schedule::kQBytes);
    std::int8_t* k_i8 = reinterpret_cast<std::int8_t*>(
        reinterpret_cast<unsigned char*>(q_scale) + Schedule::kQScaleBytes);
    std::int8_t* v_codes = k_i8 + Schedule::kKBytes;
    __half* v_f16           = reinterpret_cast<__half*>(v_codes + Schedule::kVBytes);
    auto* k_scale_s = reinterpret_cast<__half*>(
        reinterpret_cast<unsigned char*>(v_f16) + Schedule::kVStageBytes);
    auto* v_scale_s = k_scale_s + Bc;

    // Later query blocks see more keys: the block scheduler starts them first, so the short blocks fill the tail.
    const int q_block = static_cast<int>(gridDim.y - 1 - blockIdx.y);
    const int q_head  = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    if (q_head >= Geometry::QHeads || q0 >= width) return;
    if (q0 >= tokens) {
        if constexpr (!Split)
            causal_zero_rows<Geometry>(out,q_head,q0,min(q0+Br,width),tid,Schedule::kThreads);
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

    for (int row = warp; row < Br; row += Schedule::kWarps) {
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

    const int gid              = lane >> 2;
    const int lid              = lane & 3;
    const int a_mat            = lane >> 3;
    const int a_rin            = lane & 7;
    const int a_rowoff         = a_rin + ((a_mat & 1) << 3);
    const int b_rin            = lane & 7;
    const int b_koff           = ((lane >> 3) & 1) << 3;
    const int warp_row0        = warp * 16;
    const float q_scale_r0     = q_scale[warp_row0 + gid];
    const float q_scale_r1     = q_scale[warp_row0 + gid + 8];
    const unsigned q_lane_base = common::smem_addr(q_i8) + (warp_row0 + a_rowoff) * D;
    const unsigned q_as        = (a_mat >> 1) << 4;
    const unsigned q_r         = a_rin << 4;
    const unsigned k_lane_base = common::smem_addr(k_i8) + b_rin * D + (lane >> 4) * (8 * D);
    const unsigned k_as        = (b_koff >> 3) << 4;
    const unsigned k_r         = b_rin << 4;
    const unsigned v_lane_base = common::smem_addr(v_f16) + (((lane >> 3) & 1) * 8 + b_rin) * D * 2;
    const unsigned v_as        = (lane >> 4) << 4;
    const unsigned v_r         = b_rin << 4;
    auto issue_kv_tile = [&](int tile_k0) {
        const std::int64_t record_offset = block_table[tile_k0 >> kv::kPageShift];
        for (int key_l = tid; key_l < Bc; key_l += Schedule::kThreads) {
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
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Schedule::kThreads) {
            const int key_l = chunk / (D / 16);
            const int dc    = chunk - key_l * (D / 16);
            const int d     = dc * 16;
            const int key   = tile_k0 + key_l;
            std::int8_t* kd = &k_i8[(key_l * DB16 + common::swizzle_xor_64(key_l, dc * 8)) * 2];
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

    if (key_blocks>0) issue_kv_tile(first_owned_tile*Bc);
    common::cp_wait<0>();
    __syncthreads();

    float acc[PVNtPerWarp][4]{};
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;
    const float scale_l2      = scale * common::kLog2E;
    const auto update_softmax = [&](float& maximum, float tile_maximum) {
        const float previous = maximum;
        maximum              = fmaxf(maximum, tile_maximum);
        return int8_vector_softmax_rescale(previous, maximum, scale_l2);
    };
    const auto step = [&]<bool FullTile>(int kb) {
        const int k0             = (first_owned_tile+kb)*Bc;
        // A row past the tokens admits no key. Selected rows read the tile's words before the products,
        // shifted so that bits 8 g and 8 g + 1 are the lane's two keys of the word's 8-key group g.
        constexpr int Words = Bc / 32;
        unsigned picked0[Words], picked1[Words];
#pragma unroll
        for (int w = 0; w < Words; ++w) {
            picked0[w] = picked1[w] = ~0u;
            if constexpr (Selected) {
                const int r0 = warp_row0 + gid, r1 = r0 + 8;
                picked0[w] = (q0 + r0 < tokens ? metadata.selected_word(q0 + r0, k0 / 32 + w) : 0u) >> (2 * lid);
                picked1[w] = (q0 + r1 < tokens ? metadata.selected_word(q0 + r1, k0 / 32 + w) : 0u) >> (2 * lid);
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc*(D/8); chunk += Schedule::kThreads) {
            const int row = chunk/(D/8), d = (chunk%(D/8))*8;
            common::store_vec(&v_f16[row*D+common::swizzle_xor_64(row,d)],
                common::int8_dequant_f16x8(v_codes+row*D+d,v_scale_s[row]));
        }
        // Native INT8 QK: one INT32 reduction over all D256, then row multipliers.
        // Software pipeline: issue the ldmatrix for contraction
        // step k+1 while the m16n8k32 MMAs for step k run, so the LSU (ldmatrix)
        // and tensor pipes overlap instead of stalling on each other.
        int dots[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            dots[nt][0] = dots[nt][1] = dots[nt][2] = dots[nt][3] = 0;
        }
        // Swizzled ldmatrix addresses via precomputed per-lane bases + immediates.
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        {
            common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                                common::swizzle_xor_address(q_lane_base, 0u, q_as, q_r));
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                common::ldmatrix_x4(
                    bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                    common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * (8 * D)),
                                                0u, k_as, k_r));
            }
        }
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            if (k + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    common::ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(nt2 * (8 * D)), ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                common::mma_s8(dots[nt][0],dots[nt][1],dots[nt][2],dots[nt][3],
                    af[cur][0],af[cur][1],af[cur][2],af[cur][3],bf[cur][nt][0],bf[cur][nt][1]);
            }
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt=0;nt<QKNt;++nt) {
            const float ka=__half2float(k_scale_s[nt*8+2*lid]);
            const float kb=__half2float(k_scale_s[nt*8+2*lid+1]);
            score[nt][0]=__fmaf_rn(q_scale_r0*ka,float(dots[nt][0]),0.0f);
            score[nt][1]=__fmaf_rn(q_scale_r0*kb,float(dots[nt][1]),0.0f);
            score[nt][2]=__fmaf_rn(q_scale_r1*ka,float(dots[nt][2]),0.0f);
            score[nt][3]=__fmaf_rn(q_scale_r1*kb,float(dots[nt][3]),0.0f);
            if constexpr (Protected) {
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    const int row = warp_row0 + gid + (j / 2) * 8;
                    const int key = nt*8 + 2*lid + (j & 1);
                    const int d = protected_dim[row];
                    const int col = 2 * common::swizzle_xor_64(key, d / 2) + d % 2;
                    score[nt][j] = fmaf(protected_residual[row],float(k_i8[key*D+col])*((j&1)?kb:ka),score[nt][j]);
                }
            }
        }
        // QK is finished with the codes; V has been decoded into its own arena.
        __syncthreads();
        if (kb + 1 < key_blocks) issue_kv_tile(k0 + Bc);
        const int row0  = warp_row0 + gid;
        const int row1  = warp_row0 + gid + 8;
        const int qrow0 = q0 + row0;
        const int qrow1 = q0 + row1;
        const int qabs0 = (qrow0 < tokens) ? base_pos + qrow0 : -1;
        const int qabs1 = (qrow1 < tokens) ? base_pos + qrow1 : -1;

        // Row maximum before attention scaling; scale is folded into exp2 below.
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if constexpr (FullTile && !Selected) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
            // A row past the tokens has qabs = -1 and admits no key.
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                const unsigned bits0 = picked0[nt / 4] >> (nt % 4 * 8), bits1 = picked1[nt / 4] >> (nt % 4 * 8);
                score[nt][0]   = ((FullTile || key0 <= qabs0) && (bits0 & 1u)) ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = ((FullTile || key1 <= qabs0) && (bits0 & 2u)) ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = ((FullTile || key0 <= qabs1) && (bits1 & 1u)) ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = ((FullTile || key1 <= qabs1) && (bits1 & 2u)) ? score[nt][3] : -CUDART_INF_F;
                bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = common::warp_max<4>(bm0, FullMask);
        bm1 = common::warp_max<4>(bm1, FullMask);

        const float alpha0     = update_softmax(m0, bm0);
        const float alpha1     = update_softmax(m1, bm1);
        const float nm0_scaled = m0 * scale_l2;
        const float nm1_scaled = m1 * scale_l2;

        // P = exp2(S - m), repacked into the PV A-fragment layout, plus local block row-sum.
        // The row-sum allreduce is deferred to the epilogue; only row max must be reduced per tile.
        float bl0 = 0.0f, bl1 = 0.0f;
        unsigned p_frag[PVKs][4];
        // exp2 of a masked score is zero once the row has a finite maximum. A row whose keys are all masked so
        // far subtracts zero instead of its infinite maximum, so its masked scores give zero rather than NaN.
        const float base0 = m0 == -CUDART_INF_F ? 0.0f : nm0_scaled;
        const float base1 = m1 == -CUDART_INF_F ? 0.0f : nm1_scaled;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -base0));
            const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -base0));
            const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -base1));
            const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -base1));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = common::pack_f16x2(p00, p01);
                p_frag[pk][1] = common::pack_f16x2(p10, p11);
            } else {
                p_frag[pk][2] = common::pack_f16x2(p00, p01);
                p_frag[pk][3] = common::pack_f16x2(p10, p11);
            }
        }

        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
        // Multiplication by one leaves every finite accumulator unchanged.
        // A warp-uniform decision avoids revisiting all 128 accumulator
        // registers when no row's running maximum changes.
        if (__any_sync(FullMask, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        // O += P V, contracting over the Bc keys. The (k, n) iteration space is
        // flattened and software-pipelined: the transposed ldmatrix for the next
        // V fragment is issued while the current MMA runs.
        // Each x4.trans load covers 2 output n-tiles (16 dims); pipeline the next
        // load against the current pair of MMAs.
        constexpr int PVHalf  = PVNtPerWarp / 2; // 16 n-tile pairs
        constexpr int PVLoads = PVKs * PVHalf;   // 64 x4.trans loads
        // Swizzled V x4.trans addresses via precomputed per-lane base + immediates.
        unsigned vf[2][4];
        {
            common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                                  common::swizzle_xor_address(v_lane_base, 0u, v_as, v_r));
        }
#pragma unroll
        for (int li = 0; li < PVLoads; ++li) {
            const int k   = li / PVHalf;
            const int n2  = (li % PVHalf) * 2;
            const int cur = li & 1;
            const int nxt = cur ^ 1;
            if (li + 1 < PVLoads) {
                const int k2       = (li + 1) / PVHalf;
                const int n2b      = ((li + 1) % PVHalf) * 2;
                const unsigned ckv = static_cast<unsigned>(n2b << 4);
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    common::swizzle_xor_address(
                        v_lane_base + static_cast<unsigned>(k2 * (16 * D * 2)), ckv, v_as, v_r));
            }
            common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0],
                            p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
            common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                            p_frag[k][0], p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2],
                            vf[cur][3]);
        }

        if (kb + 1 < key_blocks) common::cp_wait<0>();
        __syncthreads();
    };
    const int full_blocks =
        q0 + Br <= tokens ? min(key_blocks, max(0, (base_pos + q0 + 1) / Bc - first_owned_tile))
                          : 0;
    for (int kb = 0; kb < full_blocks; ++kb) step.template operator()<true>(kb);
    for (int kb = full_blocks; kb < key_blocks; ++kb) step.template operator()<false>(kb);
    l0             = common::warp_sum<4>(l0, FullMask);
    l1             = common::warp_sum<4>(l1, FullMask);
    const int row0 = warp_row0 + gid;
    const int row1 = row0 + 8;
    if constexpr(Split) {
        if(lid==0) {
            if(row0<tile_rows){const auto at=causal_stat_index<Geometry>(q_head,q0+row0,split,width);partial.maximum[at]=m0*scale;partial.sum[at]=l0;}
            if(row1<tile_rows){const auto at=causal_stat_index<Geometry>(q_head,q0+row1,split,width);partial.maximum[at]=m1*scale;partial.sum[at]=l1;}
        }
#pragma unroll
        for(int n=0;n<32;++n){const int d=n*8+2*lid;
            if(row0<tile_rows)causal_store_partial_pair(partial.acc+causal_partial_index<Geometry>(q_head,d,q0+row0,split,width),acc[n][0],acc[n][1]);
            if(row1<tile_rows)causal_store_partial_pair(partial.acc+causal_partial_index<Geometry>(q_head,d,q0+row1,split,width),acc[n][2],acc[n][3]);
        }
        return;
    }
    // Four lanes own one complete row in MMA-fragment order. Explicit RNE
    // operations preserve the H256 transform's rounding boundaries, including
    // the normalization before its first butterfly and the final 1/16 factor.
    const float inverse0 = l0 > 0.0f ? __frcp_rn(l0) : 0.0f;
    const float inverse1 = l1 > 0.0f ? __frcp_rn(l1) : 0.0f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const float a = __fmul_rn(acc[n][0], inverse0);
        const float b = __fmul_rn(acc[n][1], inverse0);
        const float c = __fmul_rn(acc[n][2], inverse1);
        const float d = __fmul_rn(acc[n][3], inverse1);
        acc[n][0] = __fadd_rn(a, b);
        acc[n][1] = __fsub_rn(a, b);
        acc[n][2] = __fadd_rn(c, d);
        acc[n][3] = __fsub_rn(c, d);
    }
#pragma unroll
    for (int bit = 1; bit <= 2; bit *= 2) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float other = __shfl_xor_sync(FullMask, acc[n][c], bit);
                acc[n][c] = (lid & bit) ? __fsub_rn(other, acc[n][c])
                                        : __fadd_rn(acc[n][c], other);
            }
        }
    }
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            if (!(n & bit)) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float a = acc[n][c], b = acc[n + bit][c];
                    acc[n][c] = __fadd_rn(a, b);
                    acc[n + bit][c] = __fsub_rn(a, b);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int d = n*8 + 2*lid;
        if (row0 < tile_rows)
            causal_store_output_pair<Geometry>(out, q_head, d, q0 + row0,
                __fmul_rn(acc[n][0], 0x1p-4f), __fmul_rn(acc[n][1], 0x1p-4f));
        if (row1 < tile_rows)
            causal_store_output_pair<Geometry>(out, q_head, d, q0 + row1,
                __fmul_rn(acc[n][2], 0x1p-4f), __fmul_rn(acc[n][3], 0x1p-4f));
    }
    causal_zero_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Schedule::kThreads);
}
} // namespace shifter_native::ops::detail
