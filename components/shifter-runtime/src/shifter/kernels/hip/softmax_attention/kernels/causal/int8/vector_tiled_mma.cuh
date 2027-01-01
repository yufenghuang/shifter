#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Whole-head INT8 attention: scalar row scales and full-D integer accumulation.
#pragma once
#include "shifter/kernels/hip/common/quant/integer.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/hadamard.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/tile_io.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/operands.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/vector_schedule.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/epilogue.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/softmax.cuh"

namespace shifter_native::ops::detail {

template <typename Geometry, typename Schedule, typename Metadata>
__global__ __maxnreg__(Schedule::kMaxRegisters) void int8_vector_tiled_mma_kernel(
    const __hip_bfloat16* __restrict__ q, const std::int8_t* __restrict__ cache_k,
    const std::int8_t* __restrict__ cache_v, const __half* __restrict__ cache_k_scale,
    const __half* __restrict__ cache_v_scale, Metadata metadata,
    const std::int32_t* __restrict__ positions, float scale, __hip_bfloat16* __restrict__ out,
    std::int32_t width) {
    constexpr int D             = 256;
    constexpr int Br            = Schedule::kQueryRows;
    constexpr int Bc            = Schedule::kKeyRows;
    constexpr int DB16          = 128;
    constexpr int QKSteps       = 8;

    constexpr int QKNt          = Bc / 8;
    constexpr int PVNtPerWarp   = D / (Schedule::kDConsumers * 8);
    constexpr int PVKs          = Bc / 16;
    constexpr int ProducerWarps = Schedule::kRowTiles;
    constexpr int VWorkerWarps  = Schedule::kWarps - ProducerWarps;
    constexpr int WorkerThreads = VWorkerWarps * 32;
    constexpr float Log2E       = common::kLog2E;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(QKSteps == 8);
    static_assert(PVNtPerWarp == 8 || PVNtPerWarp == 16);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* q_i8 = reinterpret_cast<std::int8_t*>(smem_raw);
    float* q_scale    = reinterpret_cast<float*>(q_i8 + Schedule::kQBytes);
    std::int8_t* k_i8 = reinterpret_cast<std::int8_t*>(reinterpret_cast<unsigned char*>(q_scale) +
                                                       Schedule::kQScaleBytes);
    std::int8_t* v_i8 = k_i8 + Schedule::kKBytes;
    __half* v_f16     = reinterpret_cast<__half*>(v_i8 + Schedule::kVBytes);
    __half* p_s =
        reinterpret_cast<__half*>(reinterpret_cast<unsigned char*>(v_f16) + Schedule::kVStageBytes);
    __half* k_scale_s =
        reinterpret_cast<__half*>(reinterpret_cast<unsigned char*>(p_s) + Schedule::kPBytes);
    __half* v_scale_s    = k_scale_s + Bc;
    float* alpha_s       = reinterpret_cast<float*>(v_scale_s + Bc);
    float* final_l_s     = alpha_s + Br;
    __hip_bfloat16* q_b16 = reinterpret_cast<__hip_bfloat16*>(q_i8);
    __hip_bfloat16* k_b16 = reinterpret_cast<__hip_bfloat16*>(k_i8);

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    if (q_head >= Geometry::QHeads || q0 >= width) { return; }
    if (q0 >= tokens) {
        causal_zero_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid, Schedule::kThreads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int64_t* block_table = metadata.block_table();

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int key_blocks    = max_query_abs / Bc + 1;

    // Quantize Q cooperatively. One full warp rotates and encodes one D256 row at a time.
    for (int row = warp; row < Br; row += Schedule::kWarps) {
        float q_values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            q_values[r] = 0.0f;
            if (row < tile_rows) {
                q_values[r] = __bfloat162float(q[causal_q_index<Geometry>(q_head, d, q0 + row)]);
            }
        }
        kv::normalized_hadamard_d256_inplace(q_values, lane);
        float peak = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) peak = fmaxf(peak, fabsf(q_values[r]));
        peak = common::warp_max(peak, FullMask);
        const float qs = peak > 0.0f ? peak / 127.0f : 0.0f;
        const float inverse = qs > 0.0f ? 1.0f / qs : 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            causal_store_query_code(q_i8, row, lane + 32*r,
                                    common::int8_quant_code(q_values[r], inverse));
        if (lane == 0) q_scale[row] = qs;
    }
    __syncthreads();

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
            std::int8_t* vd = &v_i8[key_l * D + d];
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

    issue_kv_tile(0);
    common::cp_wait<0>();
    __syncthreads();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    // A whole-head multiplier stays in registers for the complete K traversal.
    float qs0 = 0.0f, qs1 = 0.0f;
    if (warp < ProducerWarps) {
        qs0 = q_scale[warp * 16 + gid];
        qs1 = q_scale[warp * 16 + gid + 8];
    }

    float acc[PVNtPerWarp][4];
#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float running_m0     = -HIP_INF_F;
    float running_m1     = -HIP_INF_F;
    float running_l0     = 0.0f;
    float running_l1     = 0.0f;
    const float scale_l2 = scale * Log2E;
    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = kb * Bc;
        if (warp < ProducerWarps) {
            const int row_base = warp * 16;
            // Stream one K32 operand fragment at a time. Integer accumulators
            // span all D=256; no partial conversion/scaling inside this reduction.
            int dots[QKNt][4] = {};
#pragma unroll
            for (int kk = 0; kk < QKSteps; ++kk) {
                unsigned af[4];
                const int acol = kk * 16 + a_coloff;
                common::ldmatrix_x4(af[0], af[1], af[2], af[3], common::smem_addr(
                    &q_b16[(row_base + a_rowoff)*DB16 +
                           common::swizzle_xor_64(row_base + a_rowoff, acol)]));
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    const int brow = nt*8 + b_rin;
                    const int bcol = kk*16 + b_koff;
                    unsigned bf[2];
                    common::ldmatrix_x2(bf[0], bf[1], common::smem_addr(
                        &k_b16[brow*DB16 + common::swizzle_xor_64(brow, bcol)]));
                    common::mma_s8(dots[nt][0], dots[nt][1], dots[nt][2], dots[nt][3],
                                   af[0], af[1], af[2], af[3], bf[0], bf[1]);
                }
            }
            float score[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int keya = nt*8 + 2*lid;
                const float ks0 = __half2float(k_scale_s[keya]);
                const float ks1 = __half2float(k_scale_s[keya + 1]);
                score[nt][0] = __fmaf_rn(qs0*ks0, float(dots[nt][0]), 0.0f);
                score[nt][1] = __fmaf_rn(qs0*ks1, float(dots[nt][1]), 0.0f);
                score[nt][2] = __fmaf_rn(qs1*ks0, float(dots[nt][2]), 0.0f);
                score[nt][3] = __fmaf_rn(qs1*ks1, float(dots[nt][3]), 0.0f);
            }

            const int row0             = row_base + gid;
            const int row1             = row0 + 8;
            const int qabs0            = row0 < tile_rows ? base_pos + q0 + row0 : -1;
            const int qabs1            = row1 < tile_rows ? base_pos + q0 + row1 : -1;
            const bool full_score_tile = q0 + Br <= tokens && k0 + Bc - 1 <= base_pos + q0;
            float bm0                  = -HIP_INF_F;
            float bm1                  = -HIP_INF_F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                if (!full_score_tile) {
                    score[nt][0] = key0 <= qabs0 ? score[nt][0] : -HIP_INF_F;
                    score[nt][1] = key1 <= qabs0 ? score[nt][1] : -HIP_INF_F;
                    score[nt][2] = key0 <= qabs1 ? score[nt][2] : -HIP_INF_F;
                    score[nt][3] = key1 <= qabs1 ? score[nt][3] : -HIP_INF_F;
                }
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
            bm0 = common::warp_max<4>(bm0, FullMask);
            bm1 = common::warp_max<4>(bm1, FullMask);

            const float nm0        = fmaxf(running_m0, bm0);
            const float nm1        = fmaxf(running_m1, bm1);
            const float nm0_scaled = nm0 * scale_l2;
            const float nm1_scaled = nm1 * scale_l2;
            const float alpha0     = running_m0 == -HIP_INF_F
                                         ? 0.0f
                                         : causal_exp_scaled(running_m0, nm0_scaled, scale_l2);
            const float alpha1     = running_m1 == -HIP_INF_F
                                         ? 0.0f
                                         : causal_exp_scaled(running_m1, nm1_scaled, scale_l2);
            float bl0              = 0.0f;
            float bl1              = 0.0f;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0  = nt * 8 + 2 * lid;
                const int col1  = col0 + 1;
                const float p00 = score[nt][0] > -HIP_INF_F
                                      ? causal_exp_scaled(score[nt][0], nm0_scaled, scale_l2)
                                      : 0.0f;
                const float p01 = score[nt][1] > -HIP_INF_F
                                      ? causal_exp_scaled(score[nt][1], nm0_scaled, scale_l2)
                                      : 0.0f;
                const float p10 = score[nt][2] > -HIP_INF_F
                                      ? causal_exp_scaled(score[nt][2], nm1_scaled, scale_l2)
                                      : 0.0f;
                const float p11 = score[nt][3] > -HIP_INF_F
                                      ? causal_exp_scaled(score[nt][3], nm1_scaled, scale_l2)
                                      : 0.0f;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                p_s[row0 * Bc + causal_probability_swizzle<Bc>(row0, col0)] = __float2half_rn(p00);
                p_s[row0 * Bc + causal_probability_swizzle<Bc>(row0, col1)] = __float2half_rn(p01);
                p_s[row1 * Bc + causal_probability_swizzle<Bc>(row1, col0)] = __float2half_rn(p10);
                p_s[row1 * Bc + causal_probability_swizzle<Bc>(row1, col1)] = __float2half_rn(p11);
            }
            bl0        = common::warp_sum<4>(bl0, FullMask);
            bl1        = common::warp_sum<4>(bl1, FullMask);
            running_l0 = __fmaf_rn(running_l0, alpha0, bl0);
            running_l1 = __fmaf_rn(running_l1, alpha1, bl1);
            running_m0 = nm0;
            running_m1 = nm1;
            if (lid == 0) {
                alpha_s[row0] = alpha0;
                alpha_s[row1] = alpha1;
            }
        } else if (warp < ProducerWarps + VWorkerWarps) {
            const int worker_tid = tid - ProducerWarps * 32;
#pragma unroll 1
            for (int chunk = worker_tid; chunk < Bc * (D / 8); chunk += WorkerThreads) {
                const int key_l = chunk / (D / 8);
                const int dc    = chunk - key_l * (D / 8);
                const int d     = dc * 8;
                const int key   = k0 + key_l;
                __half* dst     = &v_f16[key_l * D + common::swizzle_xor_64(key_l, d)];
                if (key <= max_query_abs) {
                    const __half vs = v_scale_s[key_l];
                    const auto* source = &v_i8[key_l * D + d];
                    common::store_vec(dst, common::int8_dequant_f16x8(source, vs));
                } else {
                    common::store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }
        __syncthreads();

        const bool has_next = kb + 1 < key_blocks;
        if (has_next) { issue_kv_tile((kb + 1) * Bc); }

        const int row_tile = warp % Schedule::kRowTiles;
        const int d_slice  = warp / Schedule::kRowTiles;
        const int row_base = row_tile * 16;
        const float alpha0 = alpha_s[row_base + gid];
        const float alpha1 = alpha_s[row_base + gid + 8];
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            unsigned pf[4];
            const int pcol = k * 16 + a_coloff;
            common::ldmatrix_x4(
                pf[0], pf[1], pf[2], pf[3],
                common::smem_addr(&p_s[(row_base + a_rowoff) * Bc +
                                       causal_probability_swizzle<Bc>(row_base + a_rowoff, pcol)]));
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                const int global_n = d_slice * PVNtPerWarp + n;
                unsigned vf[2];
                const int vrow = k * 16 + b_koff + b_rin;
                const int vcol = global_n * 8;
                common::ldmatrix_x2_t(
                    vf[0], vf[1],
                    common::smem_addr(&v_f16[vrow * D + common::swizzle_xor_64(vrow, vcol)]));
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2],
                                pf[3], vf[0], vf[1]);
            }
        }
        if (has_next) { common::cp_wait<0>(); }
        __syncthreads();
    }

    if (warp < ProducerWarps && lid == 0) {
        const int row0  = warp * 16 + gid;
        const int row1  = row0 + 8;
        final_l_s[row0] = running_l0;
        final_l_s[row1] = running_l1;
    }
    __syncthreads();

    const int row_tile = warp % Schedule::kRowTiles;
    const int d_slice  = warp / Schedule::kRowTiles;
    const int row_base = row_tile * 16;
    const int row0     = row_base + gid;
    const int row1     = row0 + 8;
    const float inv_l0 = final_l_s[row0] > 0.0f ? __frcp_rn(final_l_s[row0]) : 0.0f;
    const float inv_l1 = final_l_s[row1] > 0.0f ? __frcp_rn(final_l_s[row1]) : 0.0f;
    // Reuse dead staging, restoring at most one row tile when a compact K tile
    // does not leave room for every query row. Statistics stay outside this arena.
    constexpr int DeadBytes = Schedule::kQBytes + Schedule::kQScaleBytes +
        Schedule::kKBytes + Schedule::kVBytes + Schedule::kVStageBytes;
    constexpr int OutputRows = DeadBytes >= Br*D*int(sizeof(float)) ? Br : 16;
    static_assert(DeadBytes >= OutputRows*D*int(sizeof(float)));
    auto* normalized = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int first = 0; first < Br; first += OutputRows) {
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int d = (d_slice*PVNtPerWarp + n)*8 + 2*lid;
            if (row0 >= first && row0 < min(first + OutputRows, tile_rows)) {
                normalized[(row0-first)*D+d] = acc[n][0]*inv_l0;
                normalized[(row0-first)*D+d+1] = acc[n][1]*inv_l0;
            }
            if (row1 >= first && row1 < min(first + OutputRows, tile_rows)) {
                normalized[(row1-first)*D+d] = acc[n][2]*inv_l1;
                normalized[(row1-first)*D+d+1] = acc[n][3]*inv_l1;
            }
        }
        __syncthreads();
        for (int row = warp; row < min(OutputRows, tile_rows-first); row += Schedule::kWarps)
            causal_store_inverse_rotated_row<Geometry>(normalized+row*D, out, q_head, q0+first+row);
        if constexpr (OutputRows < Br) __syncthreads();
    }
    causal_zero_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Schedule::kThreads);
}

} // namespace shifter_native::ops::detail
