// The kernels of Radiance's DFlash2 drafter as our 358 tok/s experiment ran them (Apache License 2.0; see LICENSE and NOTICE), for the
// experimental baseline only: their arithmetic has a scale for every 128 columns, of the weights and of the activations, where Shifter's
// formats have one a row. Copied whole, comments included, and changed for Shifter only in this:
//   every kernel       takes R4dTail and exists only in its chained form.
//   dense              r4d_gemm_i8a8.hip: the K-parallel tile, its several-weight form and the gated form with rotation and quantiser.
//   coefficients       r4d_gemm_bf16_nt_m64.hip: the BF16 product, without its bias and FP32 forms.
//   convolution        r4d_dflash_conv_fused.hip: both junctions.
//   heads              gen_qkv_norm_rope.hip. Changed: positions and cache slots follow from the round record or `DraftStep` instead of
//                      two arrays, and the cache is a ring of its pages.
//   quantiser          r4d_quant_act_fp8.hip: the rotated INT8 form of the attention's output and of the taps.
//   norm               r4d_fused_quant.hip, rmsnorm_quant_direct, for the context.
#include "drafter-i8.h"

#include "rad_yarn.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_fwht.h"
#include "r4d_gdn_wmma.h"
#include "r4d_q8.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace shifter_native::ops::pass::grouped {
namespace {

namespace dense {
using namespace r4d_fp8;
constexpr uint32_t kWave = 32, kBlock = 128, kMaxCtr = 8192;
constexpr int kRbBias = 0x4B400000;                 // r4d_gemm_8a8_prefill.h
constexpr float kRbBiasF = 12582912.0f;
template <int RB>
__device__ __forceinline__ f8v rb_first() {
    if constexpr (RB != 0) return __builtin_bit_cast(f8v, (i8v)(kRbBias));
    else return acc_zero();
}

#define R4D_I8KPAR_PARAMS                                                                      \
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,                           \
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb, uint16_t* __restrict__ C,     \
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld

typedef uint32_t r4d_u32x4_a8 __attribute__((ext_vector_type(4), aligned(8)));

__device__ __forceinline__ f8v kpar_wmma_128(const Stage8 (&a)[2], const r4d_u32x4 (&v)[4],
                                             uint32_t h, f8v acc) {
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t s0 = h ? v[p][0] : v[p][2];
        const uint32_t s1 = h ? v[p][1] : v[p][3];
        const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
        const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
        i2v b0, b1;
        b0[0] = (int)(h ? r0 : v[p][0]);
        b0[1] = (int)(h ? r1 : v[p][1]);
        b1[0] = (int)(h ? v[p][2] : r0);
        b1[1] = (int)(h ? v[p][3] : r1);
        acc = mma_i8(frag_of(a[p >> 1], (p & 1u) * 2u),      b0, acc);
        acc = mma_i8(frag_of(a[p >> 1], (p & 1u) * 2u + 1u), b1, acc);
    }
    return acc;
}

/* Fold a 128-K biased int32 accumulator (started at kRbBias = 0x4B400000) into f32 `dst`.
 * Folding two elements per iteration lets mul/sub/fma pair into VOPD on gfx1201 while keeping
 * temporary VGPR usage to 4 registers and staying bit-exact to (float)sum for |sum| < 2^22. */
template <bool INIT = false>
__device__ __forceinline__ void kpar_fold_128(f8v& dst, const f8v& raw, const r4d_u32x4& q,
                                              float as) {
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const float s0 = __uint_as_float(q[t] << 16) * as;
        const float s1 = __uint_as_float(q[t] & 0xFFFF0000u) * as;
        const float r0 = raw[2u * t] - kRbBiasF;
        const float r1 = raw[2u * t + 1u] - kRbBiasF;
        dst[2u * t]      = __builtin_fmaf(r0, s0, INIT ? 0.0f : dst[2u * t]);
        dst[2u * t + 1u] = __builtin_fmaf(r1, s1, INIT ? 0.0f : dst[2u * t + 1u]);
    }
}

/* Waves per SIMD for the K-parallel tile (R4D_WAVES): sizes the register budget to the live
 * double-buffered operand/scale state plus NT accumulators (SB 128 folds each token tile in place
 * with one 8-VGPR raw accumulator; SB 256 keeps NT raw accumulators across its two 128-K units;
 * SINGLE drops the next-group double buffers when each wave owns exactly one scale group). Targets
 * are rounded to multiples achievable at the block's wave count on a 4-SIMD WGP. */
constexpr uint32_t kpar_waves(uint32_t sb, uint32_t nt, uint32_t kw = 4u, bool single = false) {
    if (single) return nt == 1u ? 12u : nt <= 3u ? 9u : 6u;
    if (kw == 8u) return nt <= 2u ? 10u : 5u;
    if (sb == kBlock)
        return nt <= 2u ? 10u : 5u;
    return nt == 1u ? 10u : nt == 2u ? 9u : nt == 3u ? 8u : 7u;
}

/* Waves per SIMD for paired 2-tile-per-wave K-parallel blocks (gemm_i8_kpar2_kernel). */
constexpr uint32_t kpar2_waves(uint32_t kw, uint32_t nt) {
    if (kw >= 24u) return 6u;
    if (kw >= 16u) return nt <= 2u ? 8u : 6u;
    if (kw >= 12u) return nt == 1u ? 9u : 6u;
    return 6u;
}

/* Waves per SIMD for 2*KW-wave K-parallel blocks (gated and quant_fp8): sized to both the register
 * budget and the WGP wave/LDS granularity of a 2*KW-wave workgroup so every (KW, NT) stays at zero
 * spills without giving up LDS-capped occupancy. */
constexpr uint32_t kpar_waves_2x(uint32_t kw, uint32_t nt) {
    if (kw >= 12u) return nt <= 2u ? 6u : 5u;
    if (kw >= 8u)  return nt <= 2u ? 8u : 5u;
    if (kw == 1u)  return nt == 1u ? 10u : nt == 2u ? 7u : 5u;
    return nt == 1u ? 10u : nt == 2u ? 8u : 5u;
}

/* K-parallel group accumulation over one 16-row weight tile `rt` for K-slice wave `kw_id`.
 *
 * VMEM loads return in FIFO order on gfx12, so a group's weight and activation scales are
 * prefetched alongside its weight and first token tile, ahead of the next unit's loads, and every
 * remaining token tile of the current unit is issued before the next unit's weight/scale prefetch.
 * Activation fragments load four 16-byte chunks per token tile and redistribute odd/even k-steps
 * via v_permlanex16 (half the activation VMEM load instructions). For chained launches the static
 * weight and weight-scale loads for the first group are issued before r4d_chain_wait_vec() so they
 * overlap the predecessor's tail while activation reads stay strictly behind the acquire. */
template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE = false, class CH = R4dUnchained>
__device__ __forceinline__ void gemm_i8_kpar_accum(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt, uint32_t kw_id, uint32_t lane, f8v (&out)[NT]) {
    static_assert(!SINGLE || SB == kBlock, "single-group K-parallel path requires SB == 128");
    constexpr uint32_t kUG = SB / kBlock;   /* 128-K units a scale group */
    const uint32_t ngrp = cols / SB;
    const uint32_t ksuper = cols / r4d_fp8::kSuperK;
    /* Token tile j is tokens 16 j .. 16 j + 15; a column past M reads token M - 1. */
    const uint32_t col = frag_c(lane);
    const uint32_t h = lane >> 4;
    /* Keep per-lane offsets in 32-bit VGPRs against uniform 64-bit SGPR bases so global loads
     * use SADDR addressing without 64-bit vector pointer arithmetic. */
    const uint32_t aoff = lane * r4d_fp8::kLaneBytes;
    const uint32_t saoff = acc_row(lane, 0) * (uint32_t)sizeof(uint16_t);
    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j] = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld * (uint32_t)sizeof(float);
    }

    const uint8_t* const abase = Ap + (size_t)rt * ksuper * r4d_fp8::kTileBytes;
    const uint16_t* const sabase = Sa + (size_t)rt * ngrp * 16u;

    /* Unit u of the tile: the weight's two 64-K supertiles, a token tile's four 16-byte loads. */
    auto aload = [&](uint32_t u, Stage8 (&a)[2]) {
        const uint8_t* const base = abase + (size_t)(2u * u) * r4d_fp8::kTileBytes;
#pragma unroll
        for (uint32_t p = 0; p < 2u; ++p) {
            const uint8_t* const src = base + (size_t)p * r4d_fp8::kTileBytes + aoff;
            const r4d_u32x4 v = __builtin_nontemporal_load((const r4d_u32x4*)src);
            const r4d_u32x4 w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));
            a[p].v = StageU4(v[0], v[1], v[2], v[3]);
            a[p].w = StageU4(w[0], w[1], w[2], w[3]);
        }
    };
    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p)
            b[p] = *(const r4d_u32x4_a8*)(base + xoff[j] + p * 32u);
    };
    /* The lane's eight rows' bf16 scales of group g are consecutive in the tile-major plane
     * (one 16-byte load), paired with each token tile's f32 activation scale for group g. */
    auto saload = [&](uint32_t g) -> r4d_u32x4 {
        const uint8_t* const sa_g = (const uint8_t*)(sabase + (size_t)g * 16u);
        return *(const r4d_u32x4*)(sa_g + saoff);
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
        const uint8_t* const sb_g = (const uint8_t*)(Sb + g);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j)
            as[j] = *(const float*)(sb_g + xsoff[j]);
    };

    if constexpr (SINGLE) {
        constexpr uint32_t kBQ = NT > 1u ? 2u : 1u;
        Stage8 ac[2];
        r4d_u32x4 bq[kBQ][4];
        float asc[NT];
        aload(kw_id, ac);
        const r4d_u32x4 qc = saload(kw_id);
        if constexpr (CH::on) r4d_chain_wait_vec();
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asc);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, kw_id, bq[(j + 1u) & 1u]);
            }
            const f8v raw = kpar_wmma_128(ac, bq[j & 1u], h, rb_first<1>());
            kpar_fold_128<true>(out[j], raw, qc, asc[j]);
        }
        return;
    }

    constexpr uint32_t kPfJ = NT >= 2u ? NT - 2u : 0u;

#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) out[j] = acc_zero();

    if constexpr (kUG == 1u) {
        /* Every dispatcher guarantees ngrp >= KW (so kw_id < ngrp always); keeping the prologue
         * and loop-body prefetches unconditional avoids CFG joins with mismatched VMEM counts that
         * otherwise force s_wait_loadcnt 0 before the WMMA steps. */
        Stage8 abuf[2][2];
        r4d_u32x4 bq[2][4];
        r4d_u32x4 qbuf[2];
        float asbuf[2][NT];
        aload(kw_id, abuf[0]);
        qbuf[0] = saload(kw_id);
        if constexpr (CH::on) r4d_chain_wait_vec();
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asbuf[0]);

        auto step_ug1 = [&](auto par_c, uint32_t g, uint32_t gn, auto has_next_c) {
            constexpr uint32_t P = decltype(par_c)::value;
            constexpr uint32_t PN = P ^ 1u;
            constexpr bool kHasNext = decltype(has_next_c)::value;
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t bj = (P * NT + j) & 1u;
                const uint32_t bjn = bj ^ 1u;
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, g, bq[bjn]);
                }
                if constexpr (kHasNext) {
                    if (j == kPfJ) {
                        aload(gn, abuf[PN]);
                        qbuf[PN] = saload(gn);
                        if constexpr (NT == 1u) bload(0u, gn, bq[bjn]);
                        sbload(gn, asbuf[PN]);
                    }
                    if constexpr (NT > 1u) {
                        if (j + 1u == NT) bload(0u, gn, bq[bjn]);
                    }
                }
                const f8v raw = kpar_wmma_128(abuf[P], bq[bj], h, rb_first<1>());
                kpar_fold_128<false>(out[j], raw, qbuf[P], asbuf[P][j]);
                if constexpr (NT >= 3u) sched_barrier();
            }
        };

        uint32_t g = kw_id;
        for (; g + 2u * KW < ngrp; g += 2u * KW) {
            step_ug1(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::true_type{});
            step_ug1(std::integral_constant<uint32_t, 1u>{}, g + KW, g + 2u * KW, std::true_type{});
        }
        if (g + KW < ngrp) {
            step_ug1(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::true_type{});
            step_ug1(std::integral_constant<uint32_t, 1u>{}, g + KW, g + 2u * KW,
                     std::false_type{});
        } else if (g < ngrp) {
            step_ug1(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::false_type{});
        }
        return;
    }

    auto qload = [&](uint32_t g, r4d_u32x4& q, float (&as)[NT]) {
        q = saload(g);
        sbload(g, as);
    };
    constexpr uint32_t kBQ = NT > 1u ? 2u : 1u;
    const uint32_t nunit = cols / kBlock;
    Stage8 ac[2], an[2];
    r4d_u32x4 bq[kBQ][4], bn[4];
    r4d_u32x4 qc, qn;
    float asc[NT], asn[NT];
    if (kw_id < ngrp) {
        aload(kw_id * kUG, ac);
        qc = saload(kw_id);
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (kw_id < ngrp) {
        bload(0u, kw_id * kUG, bq[0]);
        sbload(kw_id, asc);
    }

    for (uint32_t g = kw_id; g < ngrp; g += KW) {
        f8v raw[NT];   /* int32 sums */
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) raw[j] = acc_zero();
#pragma unroll
        for (uint32_t h_u = 0; h_u < kUG; ++h_u) {
            const uint32_t u = g * kUG + h_u;
            const uint32_t un = h_u + 1u < kUG ? u + 1u : (g + KW) * kUG;
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, u, bq[(j + 1u) & 1u]);
                }
                if (j == kPfJ) {
                    if (un < nunit) {
                        aload(un, an);
                        if constexpr (NT == 1u) bload(0u, un, bn);
                    }
                    if (h_u + 1u == kUG && g + KW < ngrp) qload(g + KW, qn, asn);
                }
                if constexpr (NT > 1u) {
                    if (j + 1u == NT && un < nunit) bload(0u, un, bq[NT & 1u]);
                }
                raw[j] = kpar_wmma_128(ac, bq[j & 1u], h, raw[j]);
            }
            if (h_u + 1u < kUG) {
#pragma unroll
                for (uint32_t p = 0; p < 2u; ++p) ac[p] = an[p];
                if constexpr (NT == 1u) {
#pragma unroll
                    for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bn[p];
                } else if constexpr ((NT & 1u) != 0u) {
#pragma unroll
                    for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bq[1][p];
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const float as = asc[j];
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                out[j][2 * t] = __builtin_fmaf(acc_i32(raw[j][2 * t]),
                                               __uint_as_float(qc[t] << 16) * as,
                                               out[j][2 * t]);
                out[j][2 * t + 1] = __builtin_fmaf(acc_i32(raw[j][2 * t + 1]),
                                                   __uint_as_float(qc[t] & 0xFFFF0000u) * as,
                                                   out[j][2 * t + 1]);
            }
        }
#pragma unroll
        for (uint32_t p = 0; p < 2u; ++p) ac[p] = an[p];
        if constexpr (NT == 1u) {
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bn[p];
        } else if constexpr ((NT & 1u) != 0u) {
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bq[1][p];
        }
        qc = qn;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) asc[j] = asn[j];
    }
}

/* `rt` is the block's 16-row weight tile: its blockIdx.x, or its place in a slice of the
 * several-weight form (gemm_i8_kpar_multi_kernel). */
template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE = false, class CH = R4dUnchained>
__device__ __forceinline__ void gemm_i8_kpar_body(R4D_I8KPAR_PARAMS, uint32_t rt) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);

    f8v out[NT];
    gemm_i8_kpar_accum<KW, SB, NT, SINGLE, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, rt, wave,
                                               lane, out);
    const uint32_t col = frag_c(lane);

    if constexpr (KW == 1u) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tok = j * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + rt * 16u + acc_row(lane, 0)) =
                    make_uint4(bf16x2_rne(out[j][0], out[j][1]), bf16x2_rne(out[j][2], out[j][3]),
                               bf16x2_rne(out[j][4], out[j][5]), bf16x2_rne(out[j][6], out[j][7]));
        }
    } else {
        __shared__ float4 s_red[KW - 1u][NT][2][kWave];

        if constexpr (KW >= NT && NT > 1u) {
            /* Parallel epilogue: wave j (0..NT-1) keeps out[j] in registers, receives the other
             * KW-1 waves through s_red, and sums in ascending wave order so all NT tiles store
             * concurrently with identical rounding. */
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                if (wave != j) {
                    const uint32_t slot = (wave < j) ? wave : (wave - 1u);
                    s_red[slot][j][0][lane] =
                        make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
                    s_red[slot][j][1][lane] =
                        make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
                }
            }
            lds_barrier();
            if (wave >= NT) return;
            f8v mine = out[0];
#pragma unroll
            for (uint32_t j = 1u; j < NT; ++j)
                if (wave == j) mine = out[j];
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = s_red[slot][wave][0][lane];
                    v1 = s_red[slot][wave][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = wave * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + rt * 16u + acc_row(lane, 0)) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
            return;
        }

        if (wave != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                s_red[wave - 1u][j][0][lane] =
                    make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
                s_red[wave - 1u][j][1][lane] =
                    make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
            }
        }
        lds_barrier();
        if (wave != 0u) return;
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            float4 a0 = make_float4(0.0f + out[j][0], 0.0f + out[j][1],
                                    0.0f + out[j][2], 0.0f + out[j][3]);
            float4 a1 = make_float4(0.0f + out[j][4], 0.0f + out[j][5],
                                    0.0f + out[j][6], 0.0f + out[j][7]);
#pragma unroll
            for (uint32_t w = 1u; w < KW; ++w) {
                const float4 v0 = s_red[w - 1u][j][0][lane];
                const float4 v1 = s_red[w - 1u][j][1][lane];
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = j * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + rt * 16u + acc_row(lane, 0)) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
        }
    }
}

// The kernel around the body, whose non-storing waves return after the fold: CH `r4dchain` is
// the chained form (r4d_chain.h). Unchained launches may pad grid.x past the 2048-wave cliff.
template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE, class CH>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar_waves(SB, NT, KW, SINGLE))
void gemm_i8_kpar_kernel(R4D_I8KPAR_PARAMS, R4dTail) {
    if constexpr (!CH::on) {
        if (blockIdx.x >= (rows >> 4)) return;
    }
    gemm_i8_kpar_body<KW, SB, NT, SINGLE, CH>(Ap, Sa, Bp, Sb, C, rows, cols, M, b_ld, sb_ld,
                                              blockIdx.x);
    if constexpr (CH::on) r4d_chain_done();
}

/* Several int8 linears at one M and K in one launch (gemm_nt_q_multi): slice s owns blocks
 * [end[s-1], end[s]) of the grid, a block its 16-row weight tile, so each slice's bytes are the
 * K-parallel tile's for that linear alone. */
constexpr uint32_t kI8MultiMax = 5;
struct I8KparSlices {
    const uint8_t*  w[kI8MultiMax];
    const uint16_t* ws[kI8MultiMax];
    const int8_t*   a[kI8MultiMax];
    const float*    as[kI8MultiMax];
    uint16_t*       c[kI8MultiMax];
    uint32_t        rows[kI8MultiMax], a_ld[kI8MultiMax], sa_ld[kI8MultiMax], end[kI8MultiMax];
    uint32_t        n;
};

template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE, class CH>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar_waves(SB, NT, KW, SINGLE))
void gemm_i8_kpar_multi_kernel(I8KparSlices S, uint32_t cols, uint32_t M, R4dTail) {
    const uint32_t b = blockIdx.x;
    if constexpr (!CH::on) {
        if (b >= S.end[S.n - 1u]) return;
    }
    uint32_t s = 0, beg = 0;
    while (s + 1u < S.n && b >= S.end[s]) beg = S.end[s++];
    gemm_i8_kpar_body<KW, SB, NT, SINGLE, CH>(S.w[s], S.ws[s], S.a[s], S.as[s], S.c[s], S.rows[s],
                                              cols, M, S.a_ld[s], S.sa_ld[s], b - beg);
    if constexpr (CH::on) r4d_chain_done();
}

/* Fused i8a8h gate_up (K-parallel 16-row tile) + SiLU + FWHT-128 + int8 group-128 quantisation:
 * block `rt` computes 16 gated columns (KW waves on gate tile `rt`, KW waves on up tile
 * `rt + ff/16`), writes bf16(silu(bf16(g)) * bf16(u)) into coalesced group-major scratch
 * `H[grp][tok][128]` (and optional `Yb`), and the 8th block of each 128-column group to arrive
 * runs r4d_fwht_wave<128> + q8_pack4<true> into `(Q, S)`. Eliminates the [M, 2*ff] bf16 plane and
 * gated_had_quant_i8g launch. */
template <uint32_t KW, uint32_t NT, class CH>
__global__ __launch_bounds__(2 * KW * kWave) R4D_WAVES(kpar_waves_2x(KW, NT))
void gemm_i8_kpar_gated_kernel(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint16_t* __restrict__ H, uint16_t* __restrict__ Yb,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    unsigned int* __restrict__ ctr,
    uint32_t ff, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld, R4dTail) {
    /* Alias s_last with s_red (disjoint lifetimes across lds_barrier()) so KW=4 NT=4 and KW=8 NT=2
     * stay at 32 KiB LDS rather than spilling 4 bytes over the occupancy boundary. */
    __shared__ __attribute__((aligned(16))) union {
        float red[2][KW][NT][2][kWave][4];
        unsigned last;
    } smem;
    const uint32_t rt    = blockIdx.x;
    if constexpr (!CH::on) {
        if (rt >= (ff >> 4)) return;
    }
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t wave  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t is_up = (wave >= KW) ? 1u : 0u;
    const uint32_t kw_id = is_up ? (wave - KW) : wave;
    const uint32_t wrt   = rt + (is_up ? (ff >> 4) : 0u);

    f8v out[NT];
    gemm_i8_kpar_accum<KW, kBlock, NT, false, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, wrt, kw_id,
                                                  lane, out);

#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        *(float4*)smem.red[is_up][kw_id][j][0][lane] =
            make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
        *(float4*)smem.red[is_up][kw_id][j][1][lane] =
            make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
    }
    lds_barrier();

    const uint32_t col = frag_c(lane);
    const bool yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t grp = rt >> 3;
    const uint32_t rbase = rt * 16u + acc_row(lane, 0);
    const uint32_t h_off = (rt & 7u) * 16u + acc_row(lane, 0);
    for (uint32_t j = wave; j < NT; j += 2u * KW) {
        const uint32_t tok = j * 16u + col;
        if (tok >= M) continue;
        float gv[8], uv[8];
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            float4 ga = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ua = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) {
                const float4 g4 = *(const float4*)smem.red[0][w][j][h][lane];
                const float4 u4 = *(const float4*)smem.red[1][w][j][h][lane];
                ga.x += g4.x; ga.y += g4.y; ga.z += g4.z; ga.w += g4.w;
                ua.x += u4.x; ua.y += u4.y; ua.z += u4.z; ua.w += u4.w;
            }
            gv[4 * h + 0] = ga.x; gv[4 * h + 1] = ga.y; gv[4 * h + 2] = ga.z; gv[4 * h + 3] = ga.w;
            uv[4 * h + 0] = ua.x; uv[4 * h + 1] = ua.y; uv[4 * h + 2] = ua.z; uv[4 * h + 3] = ua.w;
        }
        uint32_t hi[8];
#pragma unroll
        for (uint32_t t = 0; t < 8u; ++t) {
            const float gf = __uint_as_float(bf16_hi_rne(gv[t]) & 0xFFFF0000u);
            const float uf = __uint_as_float(bf16_hi_rne(uv[t]) & 0xFFFF0000u);
            hi[t] = bf16_hi_rne((gf / (1.0f + expf(-gf))) * uf);
        }
        const uint4 v4 = make_uint4(bf16_pack_hi(hi[0], hi[1]), bf16_pack_hi(hi[2], hi[3]),
                                    bf16_pack_hi(hi[4], hi[5]), bf16_pack_hi(hi[6], hi[7]));
        *(uint4*)(H + ((size_t)grp * M + tok) * 128u + h_off) = v4;
        if (yb_vec) {
            *(uint4*)(Yb + (size_t)tok * y_ld + rbase) = v4;
        } else if (Yb) {
            const uint32_t w4[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                Yb[(size_t)tok * y_ld + rbase + 2u * t]      = (uint16_t)(w4[t] & 0xFFFFu);
                Yb[(size_t)tok * y_ld + rbase + 2u * t + 1u] = (uint16_t)(w4[t] >> 16);
            }
        }
    }

    const uint32_t cstride = ((ff >> 7) <= kMaxCtr / 64u) ? 64u : 1u;
    if constexpr (NT == 1u) {
        if (wave == 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            if (lane == 0u) {
                const bool last =
                    __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) + 1u == 8u;
                if (last)
                    __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
                smem.last = last;
            }
        }
    } else {
        if (wave < NT) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (tid == 0u) {
            const bool last =
                __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) + 1u == 8u;
            if (last)
                __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            smem.last = last;
        }
    }
    lds_barrier();
    if (!smem.last) { if constexpr (CH::on) r4d_chain_done(); return; }

    if (wave < M) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const uint32_t j0 = grp * 128u;
        const uint32_t c0 = lane * 4u;
        const uint16_t* const h_grp = H + (size_t)grp * M * 128u;
        const uint32_t h_lane = c0 * (uint32_t)sizeof(uint16_t);
        constexpr uint32_t kNW = 2u * KW;
        constexpr uint32_t kTB = (NT >= 2u) ? 4u : 2u;
        for (uint32_t tok0 = wave; tok0 < M; tok0 += kNW * kTB) {
            uint32_t rx[kTB] = {}, ry[kTB] = {};
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                if (b == 0u || tok0 + b * kNW < M) {
                    const uint32_t t = tok0 + b * kNW;
                    const uint2 r = *(const uint2*)((const uint8_t*)(h_grp + (size_t)t * 128u) + h_lane);
                    rx[b] = r.x;
                    ry[b] = r.y;
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                const uint32_t tok = tok0 + b * kNW;
                if (tok >= M) break;
                float v[4];
                v[0] = __uint_as_float((rx[b] & 0xFFFFu) << 16);
                v[1] = __uint_as_float(rx[b] & 0xFFFF0000u);
                v[2] = __uint_as_float((ry[b] & 0xFFFFu) << 16);
                v[3] = __uint_as_float(ry[b] & 0xFFFF0000u);
                r4d_fwht_wave<128>(v, (int)lane);
                float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                m = r4d_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                if (lane == 0u) S[(size_t)tok * s_ld + grp] = sc;
                *(uint32_t*)(Q + (size_t)tok * q_ld + j0 + c0) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

#undef R4D_I8KPAR_PARAMS
} // namespace dense

#define WAVE32 32
namespace coefficients {
typedef __attribute__((address_space(1))) const unsigned long long* r4d_gu2;
typedef __attribute__((address_space(1))) const r4d_u32x4* r4d_gu4;

__device__ __forceinline__ v8bf fragU(r4d_gu2 p, int u) {
  union { unsigned long long w[2]; v8bf f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

// 16-byte global load fragment path: lanes 0..15 read elements [0..7] and lanes 16..31 read
// [8..15] of each 16-element k-step in one global_load_b128, then a single v_permlanex16 swap
// redistributes halves to the exact WMMA fragment layout (bit-identical to fragU, half the VMEM
// load instructions). Requires 16-byte aligned base pointers and row stride % 8 == 0 (or M == 1).
__device__ __forceinline__ unsigned rowGo16(unsigned rowstride, int row0, int lim, int lane) {
  int r = row0 + (lane & 15);
  r = r < lim ? r : lim;
  return (unsigned)r * rowstride + 8u * (unsigned)(lane >> 4);
}

__device__ __forceinline__ v8bf frag_from_b128(r4d_u32x4 v, int h) {
  const uint32_t s0 = h ? v[0] : v[2];
  const uint32_t s1 = h ? v[1] : v[3];
  const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
  const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
  const r4d_u32x4 f = {
    h ? r0 : v[0],
    h ? r1 : v[1],
    h ? v[2] : r0,
    h ? v[3] : r1,
  };
  return __builtin_bit_cast(v8bf, f);
}

// The store of one reduced element. M64Store is the plain GEMM's: the language's float-to-bf16
// conversion on purpose (the header's f2bf rounds half away from zero), or f32 logits as summed.
struct M64Store {
  template <typename CT>
  __device__ __forceinline__ void operator()(CT* C, int m, int n, int LDC, float v) const {
    if constexpr (std::is_same<CT, float>::value) C[(size_t)m * LDC + n] = v;
    else C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
  }
};
// MT = row tiles per block, held as MT v8f accumulators (8 VGPRs each); grid.y covers the rest.
// More amortises each weight fragment, fewer puts more blocks on the machine, so MT is tunable.
// KU is the k-step unroll; see the loop.
constexpr int KU = 8;
// CHAIN brackets the body with the chained launch's wait and add (r4d_chain.h); no block returns
// early. r4d_gemm_bf16_nt_m64_kernel and r4dchain_gemm_bf16_nt_m64 below wrap it.
template <int MT, bool CHAIN, typename CT = __hip_bfloat16, typename Epi = M64Store>
__device__ __forceinline__ void r4d_gemm_bf16_nt_m64_body(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    CT* C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX, Epi epi = Epi{}) {
  // C is not __restrict__: the bias form's residual may be C itself.
  if (CHAIN) r4d_chain_wait_vec();
  /* 1D flattened grid (gx * gy): avoids reading blockIdx.y (TTMP7 on gfx12, where LLVM omits
   * the 16-bit mask when blockIdx.z is unused and CWSR trap state can leak into upper bits). */
  const uint32_t bid = blockIdx.x;
  const uint32_t by = bid / (uint32_t)GX;
  const uint32_t bx = bid - by * (uint32_t)GX;
  if constexpr (!CHAIN) {
    // Unchained launches may pad gy or gx past the 2048-wave cliff (r4d_cliff_rows).
    if ((long)by * MT * 16 >= M || (long)bx * WV * 16 >= N) return;
  }
  extern __shared__ float red[];              // WV*SK*256 floats: one 16x16 tile per (column, split)
  const int tid = (int)threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt = (int)bx * WV + col_local;
  const int n0 = nt * 16;
  const int mt0 = (int)by * MT;
  const int Ks = K / SK, ksteps = Ks / 16, kbase = ksplit * Ks;

  v8f acc[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i] = (v8f)(0.f);

  // Unrolled 16-byte load path (two-stage software-pipelined) for multi-tile M (MT >= 2) when A
  // and W are 16-byte aligned and A's row stride preserves 16-byte alignment; MT == 1 (decode
  // M <= 16) keeps the lower-VGPR 8-byte fragU loop with zero lane-shuffle overhead.
  if (n0 < N) {
    const bool fast16 = (MT >= 2) && (((uintptr_t)A & 15u) == 0u) &&
                        (((uintptr_t)W & 15u) == 0u) && (M == 1 || (LDA & 7) == 0);
    if (fast16) {
      constexpr int KB = (MT <= 2) ? 2 : 1;
      const int h = lane >> 4;
      const unsigned woff16 = rowGo16((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
      unsigned aoff16[MT];
#pragma unroll
      for (int i = 0; i < MT; i++)
        aoff16[i] = rowGo16((unsigned)LDA, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
      r4d_gu4 pw4 = (r4d_gu4)(const r4d_u32x4*)(W + woff16);
      r4d_gu4 pa4[MT];
#pragma unroll
      for (int i = 0; i < MT; i++) pa4[i] = (r4d_gu4)(const r4d_u32x4*)(A + aoff16[i]);

      auto load_blk = [&](int step_off, r4d_u32x4 (&wb)[KB], r4d_u32x4 (&ab)[MT][KB])
          __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < KB; ++u) {
          wb[u] = pw4[2 * (step_off + u)];
#pragma unroll
          for (int i = 0; i < MT; ++i) ab[i][u] = pa4[i][2 * (step_off + u)];
        }
      };
      auto mma_blk = [&](const r4d_u32x4 (&wb)[KB], const r4d_u32x4 (&ab)[MT][KB])
          __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < KB; ++u) {
          const v8bf b = frag_from_b128(wb[u], h);
#pragma unroll
          for (int i = 0; i < MT; ++i) acc[i] = mma(frag_from_b128(ab[i][u], h), b, acc[i]);
        }
      };

      int s = 0;
      if (ksteps >= KB) {
        r4d_u32x4 cw[KB], nw[KB], ca[MT][KB], na[MT][KB];
        load_blk(0, cw, ca);
        pw4 += KB * 2;
#pragma unroll
        for (int i = 0; i < MT; ++i) pa4[i] += KB * 2;
        s = KB;
        for (; s + 2 * KB <= ksteps; s += 2 * KB) {
          load_blk(0, nw, na);
          mma_blk(cw, ca);
          __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
          __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
          load_blk(KB, cw, ca);
          mma_blk(nw, na);
          __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
          __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
          pw4 += 4 * KB;
#pragma unroll
          for (int i = 0; i < MT; ++i) pa4[i] += 4 * KB;
        }
        if (s + KB <= ksteps) {
          load_blk(0, nw, na);
          mma_blk(cw, ca);
#pragma unroll
          for (int u = 0; u < KB; ++u) {
            cw[u] = nw[u];
#pragma unroll
            for (int i = 0; i < MT; ++i) ca[i][u] = na[i][u];
          }
          pw4 += 2 * KB;
#pragma unroll
          for (int i = 0; i < MT; ++i) pa4[i] += 2 * KB;
          s += KB;
        }
        mma_blk(cw, ca);
      }
      for (; s < ksteps; ++s) {
        const v8bf b = frag_from_b128(pw4[0], h);
        pw4 += 2;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          acc[i] = mma(frag_from_b128(pa4[i][0], h), b, acc[i]);
          pa4[i] += 2;
        }
      }
    } else {
      unsigned woff = rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
      unsigned aoff[MT];
#pragma unroll
      for (int i = 0; i < MT; i++)
        aoff[i] = rowGo((unsigned)LDA, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
      r4d_gu2 pw = (r4d_gu2)(const unsigned long long*)(W + woff);
      r4d_gu2 pa[MT];
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] = (r4d_gu2)(const unsigned long long*)(A + aoff[i]);
      int s = 0;
      for (; s + KU <= ksteps; s += KU) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
          const v8bf b = fragU(pw, u);
#pragma unroll
          for (int i = 0; i < MT; i++) acc[i] = mma(fragU(pa[i], u), b, acc[i]);
        }
        pw += KU * 4;
#pragma unroll
        for (int i = 0; i < MT; i++) pa[i] += KU * 4;
      }
      for (; s < ksteps; s++) {
        const v8bf b = fragU(pw, 0);
        pw += 4;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          acc[i] = mma(fragU(pa[i], 0), b, acc[i]);
          pa[i] += 4;
        }
      }
    }
  }

  // SK == 1 needs no cross-wave reduction: store directly from registers with zero LDS/barriers.
  // SK > 1 reduces one row tile at a time in LDS (conflict-free) using lds_barrier to avoid
  // global_inv cache flushes and skips out-of-bounds rows when M < 16.
  if (SK == 1) {
    const int n = n0 + (lane & 15);
    if (n < N) {
      const int mb0 = mt0 * 16 + 8 * (lane >> 4);
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int mb = mb0 + i * 16;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int m = mb + e;
          if (m < M) epi(C, m, n, LDC, 0.f + acc[i][e]);
        }
      }
    }
  } else {
    const int slot = (col_local * SK + ksplit) * 256;
    const int nthreads = WV * SK * WAVE32;
    const int m_lane0 = 8 * (lane >> 4);
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i > 0) lds_barrier();
      const int mrem = M - (mt0 + i) * 16;
      if (mrem >= 16) {
#pragma unroll
        for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[i][e];  // conflict-free
      } else if (m_lane0 < mrem) {
#pragma unroll
        for (int e = 0; e < 8; e++)
          if (m_lane0 + e < mrem) red[slot + e * WAVE32 + lane] = acc[i][e];
      }
      lds_barrier();
      for (int idx = tid; idx < WV * 256; idx += nthreads) {
        const int col = idx >> 8, off = idx & 255;
        const int l = off & 31;
        const int n = ((int)bx * WV + col) * 16 + (l & 15);
        const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
        if (n < N && m < M) {
          float v = 0.f;
          for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
          epi(C, m, n, LDC, v);
        }
      }
    }
  }
  if (CHAIN) r4d_chain_done();
}

template <int MT>
__global__ __launch_bounds__(1024) void r4dchain_gemm_bf16_nt_m64(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX, R4dTail) {
  r4d_gemm_bf16_nt_m64_body<MT, true>(A, W, C, M, K, N, WV, SK, LDA, LDC, GX);
}
} // namespace coefficients
#undef WAVE32

namespace convolution {
constexpr uint32_t kWave   = 32;
constexpr uint32_t kQThr   = 256;
constexpr uint32_t kQWaves = kQThr / kWave;
constexpr uint32_t kHadGrp = 128;

/* Block-wide sum broadcast to all threads, matching rmsnorm / add_rmsnorm reduction order. */
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* Load 4 contiguous bf16 elements from an 8-byte aligned pointer into four floats. */
__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

/* ============================================================ dflash_conv_had_quant_i8g */

/* One workgroup per token row t. Each wave handles 128-column (SUB=1) or 256-column (SUB=2) scale
 * groups; each lane owns 4 contiguous columns c0..c0+3. Because group_size is a power of two >= 4,
 * all 4 columns share one conv group g = c0 >> gshift and one delta load per tap. */
template <int TAPS, uint32_t SUB>
__device__ __forceinline__ void dflash_conv_had_quant_i8g_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint16_t* __restrict__ xrow = x + (size_t)t * x_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint8_t* __restrict__ qrow        = q + (size_t)t * q_ld;
    float* __restrict__ srow          = s + (size_t)t * s_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    for (uint32_t kb = wave; kb < nkb; kb += kQWaves) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            const uint32_t g  = c0 >> gshift;

            float x0[4], b0[4];
            load4_bf16(xrow + c0, x0);
            load4_bf16(base + c0, b0);
            const float d0 = bf16_to_f32(drow[g]);

            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * x0[j];

#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xs[4], bt[4];
                    load4_bf16(xrow - (size_t)tap * x_ld + c0, xs);
                    load4_bf16(base + (size_t)tap * H + c0, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                }
            }

            /* Round each conv output element to bf16 before FWHT128 so output matches standalone
             * dflash_conv followed by had_quant_act_i8g bit for bit. */
#pragma unroll
            for (int j = 0; j < 4; ++j) v[sub][j] = bf16_to_f32(f32_to_bf16(acc[j]));

            r4d_fwht_wave<(int)kHadGrp>(v[sub], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sub][j]));
        }

        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) srow[kb] = sc;
        const float inv = 1.0f / sc;

#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            *(uint32_t*)(qrow + c0) =
                q8_pack4<true>(v[sub][0], v[sub][1], v[sub][2], v[sub][3], inv);
        }
    }
}

#define R4D_DFCQ_PARAMS                                                                         \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,                         \
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,          \
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,                         \
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld

template <int TAPS, uint32_t SUB, class CH>
__global__ __launch_bounds__(kQThr) void dflash_conv_had_quant_i8g_kernel(R4D_DFCQ_PARAMS, R4dTail) {
    if constexpr (CH::on) r4d_chain_wait();
    dflash_conv_had_quant_i8g_body<TAPS, SUB>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                              gshift, blockmask, x_ld, q_ld, s_ld);
    if constexpr (CH::on) r4d_chain_done();
}
#undef R4D_DFCQ_PARAMS

/* ============================================================ dflash_conv_add_rmsnorm */

/* One workgroup per token row t. Evaluates dflash_conv into registers (rounded to bf16), updates
 * residual x[t] = bf16(x[t] + h2) in place, then normalises the written bf16 x[t] into y[t] using
 * add_rmsnorm's kR4dSumLanes (256) reduction partition. Requires src, x and y to be mutually
 * non-aliasing because tap > 0 reads src[t - tap] across concurrent blocks. */
template <int TAPS, bool WF32, uint32_t THR>
__device__ __forceinline__ void dflash_conv_add_rmsnorm_body(
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,
    uint32_t blockmask, float eps, float wadd, float mult,
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[THR / kWave];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint16_t* __restrict__ srow = src + (size_t)t * s_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint16_t* __restrict__ xr         = x + (size_t)t * x_ld;
    uint16_t* __restrict__ yr         = y + (size_t)t * y_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    auto conv_bf16 = [&](uint32_t i) -> uint16_t {
        const uint32_t g = i >> gshift;
        float acc = (bf16_to_f32(base[i]) + bf16_to_f32(drow[g])) * bf16_to_f32(srow[i]);
#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                const float bt = bf16_to_f32(base[(size_t)tap * H + i]);
                const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
                const float xs = bf16_to_f32(srow[(size_t)i - (size_t)tap * s_ld]);
                acc += (bt + dt) * xs;
            }
        }
        return f32_to_bf16(acc);
    };

    float ss = 0.0f;
    if constexpr (THR == kR4dSumLanes) {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            const uint16_t xn = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
            xr[i] = xn;
            const float v = bf16_to_f32(xn);
            ss += v * v;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
        }
        __syncthreads();
        ss = r4d_lanes_sumsq(xr, H, [](uint16_t h) { return bf16_to_f32(h); });
    }

    ss = block_sum<THR / kWave>(ss, lds);
    const float inv_rms = rsqrtf(ss / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += THR) {
        const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * (g + wadd) * mult);
    }
}

#define R4D_DFCAN_PARAMS                                                                        \
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,                       \
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,                                \
    const void* __restrict__ w, uint16_t* __restrict__ y,                                       \
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,                      \
    uint32_t blockmask, float eps, float wadd, float mult,                                      \
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld

template <int TAPS, bool WF32, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void dflash_conv_add_rmsnorm_kernel(R4D_DFCAN_PARAMS, R4dTail) {
    if constexpr (CH::on) r4d_chain_wait();
    dflash_conv_add_rmsnorm_body<TAPS, WF32, THR>(src, delta, base, x, w, y, T, H, dpitch, NG,
                                                  gshift, blockmask, eps, wadd, mult,
                                                  s_ld, x_ld, y_ld);
    if constexpr (CH::on) r4d_chain_done();
}
#undef R4D_DFCAN_PARAMS

} // namespace convolution

namespace heads {
constexpr uint32_t kWave = 32;
template <uint32_t HD>
__device__ __forceinline__ float head_ss(const uint16_t* __restrict__ x, uint32_t P, float* lds) {
    float ss = 0.0f;
    if (threadIdx.x < P)
        for (uint32_t i = threadIdx.x; i < HD; i += P) { const float v = bf16_to_f32(x[i]); ss += v * v; }
    ss = r4d_wave_sum(ss);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = ss;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < HD / kWave; ++w) s += lds[w];
    return s;
}

template <uint32_t HD>
__device__ __forceinline__ void rotate(const uint16_t* __restrict__ nb, uint16_t* __restrict__ out,
                                       float p0, uint32_t rot, uint32_t nfreq, int den, float theta,
                                       RadYarn yarn, uint16_t* __restrict__ st) {
    const uint32_t half = rot / 2, t = threadIdx.x;
    if (t < half) {
        float inv = 1.0f / powf(theta, (float)(2 * t) / (float)den);
        if (t >= nfreq) inv = 0.0f;
        else inv = yarn.frequency(inv, (int)t);
        const float ang = p0 * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        const float x0 = bf16_to_f32(nb[t]), x1 = bf16_to_f32(nb[t + half]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s), y1 = f32_to_bf16(x0 * s + x1 * c);
        out[t]        = y0;
        out[t + half] = y1;
        if (st) { st[t] = y0; st[t + half] = y1; }
    }
    for (uint32_t i = rot + t; i < HD; i += HD) {
        out[i] = nb[i];
        if (st) st[i] = nb[i];
    }
}

/* KV 2: bf16 cache, KV 3: int8 cache + f16 scale. */
template <uint32_t HD, int KV>
__device__ __forceinline__ void kv_put(void* __restrict__ kv, size_t off,
                                       const uint16_t* __restrict__ src, float inv,
                                       size_t soff = 0, float* red = nullptr) {
    const uint32_t t = threadIdx.x;
    if (KV == 3) {
        (void)inv;
        const float f = bf16_to_f32(src[t]);
        float am = r4d_wave_max(fabsf(f));
        if ((t & 31u) == 0u) red[t >> 5] = am;
        __syncthreads();
        am = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < HD / kWave; ++w) am = fmaxf(am, red[w]);
        const __fp16 s16 = (__fp16)fminf(am / 127.0f, 515.0f);
        const float sc = (float)s16;
        const float r = sc > 0.0f ? rintf(f / sc) : 0.0f;
        ((uint8_t*)kv)[off + t] = (uint8_t)(int8_t)(int)fminf(fmaxf(r, -127.0f), 127.0f);
        if (t == 0u) *(uint16_t*)((uint8_t*)kv + soff) = __builtin_bit_cast(uint16_t, s16);
    } else if (KV == 2) {
        for (uint32_t i = t; i < HD; i += HD) ((uint16_t*)kv)[off + i] = src[i];
    }
}

template <uint32_t HD, bool WF32, bool VK, int KV>
__device__ __forceinline__ void qkv_norm_rope_body(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    DraftStep step, int32_t offset, const void* __restrict__ qw, const void* __restrict__ kw,
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd, float q_mult,
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, RadYarn yarn,
    uint32_t m_rows, void* __restrict__ kvc,
    uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv, uint32_t vnorm) {
    __shared__ float l1[HD / kWave], l2[HD / kWave];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[KV ? HD : 1];
    __shared__ uint16_t vb[(KV && VK) ? HD : 1];
    /* 1-D grid over (m, hh): avoids blockIdx.y on gfx12 where CWSR restores TTMP7 upper bits. */
    const uint32_t heads = nq + nkv + ((VK || (!vnorm && !KV)) ? 0u : nkv);
    const uint32_t m = blockIdx.x / heads, hh = blockIdx.x % heads, t = threadIdx.x;
    if (m >= m_rows) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const int32_t position = (step.record ? step.record->end : step.hist) + offset + (int32_t)m;
    const float p0 = (float)position / div;
    constexpr size_t ROW = KV == 3 ? 2 * HD + 4 : 2 * HD;
    size_t base = 0;
    bool put = false;
    if (KV) {
        const int32_t sl = position >= step.first && position >= 0 ? (int32_t)((uint32_t)position % (block_size * n_blocks)) : -1;
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            put = true;
            base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                    (size_t)((uint32_t)sl % block_size)) * ROW;
        }
    }
    const size_t head_step = (size_t)block_size * ROW;

    if (hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vnorm) {
            const float s = rsqrtf(head_ss<HD>(x, pv, l1) / (float)HD + eps);
            __syncthreads();
            for (uint32_t i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * s);
                x[i] = y;
                if (KV) sb[i] = y;
            }
        } else if (KV) {
            for (uint32_t i = t; i < HD; i += HD) sb[i] = x[i];
        }
        if (KV && put) {
            __syncthreads();
            const size_t r0 = base + (size_t)h * head_step;
            kv_put<HD, KV>(kvc, r0 + HD, sb, v_inv, r0 + 2 * HD + 2, l1);
        }
        return;
    }
    const bool isq = hh < nq;
    const uint32_t h = isq ? hh : hh - nq;
    uint16_t* __restrict__ x = isq ? q + (size_t)m * q_ld + (size_t)h * HD
                                   : k + (size_t)m * k_ld + (size_t)h * HD;
    const void* __restrict__ w = isq ? qw : kw;

    if (VK && !isq) {
        uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
        const float sv = rsqrtf(head_ss<HD>(x, pv, l2) / (float)HD + eps);
        for (uint32_t i = t; i < HD; i += HD) {
            const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * sv);
            vo[i] = y;
            if (KV && VK) vb[i] = y;
        }
    }
    const float s = rsqrtf(head_ss<HD>(x, isq ? pq : pk, l1) / (float)HD + eps);
    const float mult = isq ? q_mult : 1.0f;
    for (uint32_t i = t; i < HD; i += HD) {
        const float g = w ? ((WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i])) + wadd)
                          : 1.0f;
        nb[i] = f32_to_bf16(bf16_to_f32(x[i]) * s * g * mult);
    }
    __syncthreads();
    uint16_t* const st = (KV && !isq) ? sb : nullptr;
    if (rot > 0) rotate<HD>(nb, x, p0, rot, nfreq, den, theta, yarn, st);
    else for (uint32_t i = t; i < HD; i += HD) { x[i] = nb[i]; if (st) st[i] = nb[i]; }
    if (KV && !isq && put) {
        __syncthreads();
        const size_t r0 = base + (size_t)h * head_step;
        kv_put<HD, KV>(kvc, r0, sb, k_inv, r0 + 2 * HD, l1);
        if (VK) kv_put<HD, KV>(kvc, r0 + HD, vb, v_inv, r0 + 2 * HD + 2, l2);
    }
}

#define GEN_QNR_PARAMS uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v, \
    DraftStep step, int32_t offset, const void* __restrict__ qw, const void* __restrict__ kw,        \
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,                                \
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd, float q_mult,                \
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, RadYarn yarn,  \
    uint32_t m_rows, void* __restrict__ kvc,      \
    uint32_t block_size, uint32_t n_blocks, float k_inv, float v_inv, uint32_t vnorm
#define GEN_QNR_ARGS q, k, v, step, offset, qw, kw, nq, nkv, pq, pk, pv, q_ld, k_ld, v_ld, eps, wadd, q_mult, \
    rot, nfreq, den, theta, rscale, yarn, m_rows, kvc, block_size, n_blocks,    \
    k_inv, v_inv, vnorm

template <uint32_t HD, bool WF32, bool VK, int KV>
__global__ __launch_bounds__(HD) void r4dchain_qkv_norm_rope(GEN_QNR_PARAMS, R4dTail) {
    r4d_chain_wait();
    qkv_norm_rope_body<HD, WF32, VK, KV>(GEN_QNR_ARGS);
    r4d_chain_done();
}
#undef GEN_QNR_ARGS
#undef GEN_QNR_PARAMS

} // namespace heads

namespace quantiser {
constexpr uint32_t kWave = 32, kThreads = 256, kWaves = kThreads / kWave, kGroup = 128;
__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f; /* FLT_MIN -> normal exponent >= 1 */
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u; /* max finite E8M0 exponent 254 (2^127) */
    return __uint_as_float(e);
}

__device__ __forceinline__ float ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

template <bool ROT, bool I8 = false, bool CHAIN = false, uint32_t SUB = 1, bool UE8M0 = false>
__device__ __forceinline__ void quant_act_fp8_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if (CHAIN) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    if (row < M) {
        const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
        const size_t xrow = (size_t)row * x_ld;
        const size_t qrow = (size_t)row * q_ld;
        const bool x_vec_al = (((uintptr_t)(x + xrow) & 7u) == 0u);

        for (uint32_t kb = wave; kb < nkb; kb += kWaves) {
            float v[SUB][4];
            float m = 0.0f;
#pragma unroll
            for (uint32_t h = 0; h < SUB; ++h) {
                const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
                if (x_vec_al && c0 + 4u <= K) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(x + xrow + c0);
                    v[h][0] = bf16w_lo(xv.x);
                    v[h][1] = bf16w_hi(xv.x);
                    v[h][2] = bf16w_lo(xv.y);
                    v[h][3] = bf16w_hi(xv.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t c = c0 + (uint32_t)j;
                        v[h][j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
                    }
                }
                // The rotated launcher requires K % 128 == 0: a partial block would rotate real values
                // with padding zeros, and the weight has no matching block.
                if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v[h], (int)lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
            }
            m = r4d_wave_max(m);
            constexpr float kTop = I8 ? 127.0f : 448.0f;
            const float sc = m > 0.0f
                ? (UE8M0 ? ue8m0_ceil(m * (1.0f / kTop)) : m * (1.0f / kTop))
                : 1.0f;
            if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
            const float inv = UE8M0 ? ue8m0_inv(sc) : (1.0f / sc);
#pragma unroll
            for (uint32_t h = 0; h < SUB; ++h) {
                const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
                int pk = 0;
                if constexpr (I8) {
                    uint32_t b = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = (int)rintf(fminf(fmaxf(v[h][j] * inv, -127.0f), 127.0f));
                        b |= ((uint32_t)c & 0xFFu) << (8 * j);
                    }
                    pk = (int)b;
                } else {
                    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[h][0] * inv, -448.0f), 448.0f),
                                                         fminf(fmaxf(v[h][1] * inv, -448.0f), 448.0f),
                                                         pk, false);
                    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[h][2] * inv, -448.0f), 448.0f),
                                                         fminf(fmaxf(v[h][3] * inv, -448.0f), 448.0f),
                                                         pk, true);
                }
                // A ragged last group is written zero-padded; the GEMM's bounds guard keeps the
                // padding out of the accumulators. The caller must own K rounded up to 4 bytes of `q`.
                if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
            }
        }
    }
    if (CHAIN) r4d_chain_done();
}

template <bool ROT, bool I8 = false, uint32_t SUB = 1, bool UE8M0 = false>
__global__ __launch_bounds__(kThreads) void r4dchain_quant_act_fp8(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld, R4dTail) {
    quant_act_fp8_body<ROT, I8, true, SUB, UE8M0>(x, q, s, M, K, nkb, x_ld, q_ld, s_ld);
}
} // namespace quantiser

namespace norm {
constexpr uint32_t kWave = 32;
__device__ __forceinline__ float bf2f(uint16_t v) { return bf16_to_f32(v); }
// A barrier that orders LDS only.
__device__ __forceinline__ void r4d_lds_barrier() {
  // On gfx1201, LLVM omits s_wait_dscnt 0 for a local-only fence; emit it explicitly so LDS
  // stores land before the workgroup barrier.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
  asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ r4d_u32x4 fq_add_bf16x8_u4(r4d_u32x4 a, r4d_u32x4 b) {
    return r4d_u32x4{
        bf16x2_rne(bf16w_lo(a[0]) + bf16w_lo(b[0]), bf16w_hi(a[0]) + bf16w_hi(b[0])),
        bf16x2_rne(bf16w_lo(a[1]) + bf16w_lo(b[1]), bf16w_hi(a[1]) + bf16w_hi(b[1])),
        bf16x2_rne(bf16w_lo(a[2]) + bf16w_lo(b[2]), bf16w_hi(a[2]) + bf16w_hi(b[2])),
        bf16x2_rne(bf16w_lo(a[3]) + bf16w_lo(b[3]), bf16w_hi(a[3]) + bf16w_hi(b[3]))
    };
}
// A row's sum of squares in the standalone norm's partition (kR4dSumLanes, r4d_common.h): lane
// v < 256 adds columns v, v + 256, ... of `row` in order and the lanes past it add nothing, so a
// row's bits do not depend on the block's width. Issues loads in 8-, 4-, 3-/2-, and 1-wide bursts
// while preserving strict ascending accumulation order.
__device__ __forceinline__ float lanes_sumsq_at(const uint16_t* row, uint32_t n, uint32_t ltid) {
    float ss = 0.0f;
    if (ltid >= kR4dSumLanes) return ss;
    uint32_t i = ltid;
    for (; i + 7u * kR4dSumLanes < n; i += 8u * kR4dSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = bf2f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    if (i + 3u * kR4dSumLanes < n) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = bf2f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 4; ++k) ss += v[k] * v[k];
        i += 4u * kR4dSumLanes;
    }
    if (i + 2u * kR4dSumLanes < n) {
        const float v0 = bf2f(row[i]);
        const float v1 = bf2f(row[i + kR4dSumLanes]);
        const float v2 = bf2f(row[i + 2u * kR4dSumLanes]);
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        i += 3u * kR4dSumLanes;
    } else if (i + kR4dSumLanes < n) {
        const float v0 = bf2f(row[i]);
        const float v1 = bf2f(row[i + kR4dSumLanes]);
        ss += v0 * v0;
        ss += v1 * v1;
        i += 2u * kR4dSumLanes;
    }
    if (i < n) {
        const float v0 = bf2f(row[i]);
        ss += v0 * v0;
    }
    return ss;
}

__device__ __forceinline__ void fq_preload_gains8_raw(
    const void* __restrict__ w, bool w_f32, uint32_t lw, uint32_t lane, r4d_u32x4 g_raw[2]) {
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    if (w_f32) {
        const u4a4 g0 = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l8);
        const u4a4 g1 = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l8 + 4u);
        g_raw[0] = r4d_u32x4{ g0[0], g0[1], g0[2], g0[3] };
        g_raw[1] = r4d_u32x4{ g1[0], g1[1], g1[2], g1[3] };
    } else {
        const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)w + c_base) + l8);
        g_raw[0] = r4d_u32x4{ gv[0], gv[1], gv[2], gv[3] };
        g_raw[1] = r4d_u32x4{ 0u, 0u, 0u, 0u };
    }
}

template <uint32_t SUB, bool RAW_G, bool QZ = true>
__device__ __forceinline__ void fq_emit8(
    uint32_t lw, const r4d_u32x4& hx,
    const float* g_pre, const r4d_u32x4* g_raw, bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ sr,
    float rs, uint32_t lane) {
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    float gw[8];
    if constexpr (RAW_G) {
        if (w_f32) {
            gw[0] = __uint_as_float(g_raw[0][0]) + wadd;
            gw[1] = __uint_as_float(g_raw[0][1]) + wadd;
            gw[2] = __uint_as_float(g_raw[0][2]) + wadd;
            gw[3] = __uint_as_float(g_raw[0][3]) + wadd;
            gw[4] = __uint_as_float(g_raw[1][0]) + wadd;
            gw[5] = __uint_as_float(g_raw[1][1]) + wadd;
            gw[6] = __uint_as_float(g_raw[1][2]) + wadd;
            gw[7] = __uint_as_float(g_raw[1][3]) + wadd;
        } else {
            gw[0] = bf16w_lo(g_raw[0][0]) + wadd;
            gw[1] = bf16w_hi(g_raw[0][0]) + wadd;
            gw[2] = bf16w_lo(g_raw[0][1]) + wadd;
            gw[3] = bf16w_hi(g_raw[0][1]) + wadd;
            gw[4] = bf16w_lo(g_raw[0][2]) + wadd;
            gw[5] = bf16w_hi(g_raw[0][2]) + wadd;
            gw[6] = bf16w_lo(g_raw[0][3]) + wadd;
            gw[7] = bf16w_hi(g_raw[0][3]) + wadd;
        }
    } else {
        (void)g_raw; (void)w_f32; (void)wadd;
#pragma unroll
        for (int j = 0; j < 8; ++j) gw[j] = g_pre[j];
    }
    const float xh[8] = {
        bf16w_lo(hx[0]), bf16w_hi(hx[0]),
        bf16w_lo(hx[1]), bf16w_hi(hx[1]),
        bf16w_lo(hx[2]), bf16w_hi(hx[2]),
        bf16w_lo(hx[3]), bf16w_hi(hx[3])
    };
    float v[8];
    uint32_t ho[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t hi = bf16_hi_rne(xh[j] * rs * gw[j]);
        ho[j] = hi;
        v[j] = __uint_as_float(hi & 0xFFFF0000u);
    }
    if (yr) {
        uint16_t* const yb = yr + c_base;
        if ((((uintptr_t)yb) & 15u) == 0u) {
            *reinterpret_cast<r4d_u32x4*>(yb + l8) = r4d_u32x4{
                bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]),
                bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7])
            };
        } else if ((((uintptr_t)yb) & 7u) == 0u) {
            uint16_t* const yp = yb + l8;
            *reinterpret_cast<uint2*>(yp) =
                make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
            *reinterpret_cast<uint2*>(yp + 4u) =
                make_uint2(bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7]));
        } else {
            uint16_t* const yp = yb + l8;
#pragma unroll
            for (int j = 0; j < 8; ++j) yp[j] = (uint16_t)(ho[j] >> 16);
        }
    }
    if constexpr (QZ) {
        r4d_fwht_part<8, 16>(v, (int)lane);
        const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
        float m = fmaxf(m0, m1);
        if constexpr (SUB == 1u) m = r4d_xor_max<16>(m);
        else                     m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if constexpr (SUB == 1u) {
            if ((lane & 15u) == 0u) sr[lw * 2u + (lane >> 4)] = sc;
        } else {
            if (lane == 0u) sr[lw] = sc;
        }
        const float isc = 1.0f / sc;
        const uint32_t q0 = q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        const uint32_t q1 = q8_pack4<true>(v[4], v[5], v[6], v[7], isc);
        uint8_t* const qb = qr + c_base;
        if ((((uintptr_t)qb) & 7u) == 0u) {
            *reinterpret_cast<uint2*>(qb + l8) = make_uint2(q0, q1);
        } else {
            *reinterpret_cast<uint32_t*>(qb + l8)      = q0;
            *reinterpret_cast<uint32_t*>(qb + l8 + 4u) = q1;
        }
    } else {
        (void)qr; (void)sr; (void)v;
    }
}

// Direct-in-register rotated int8 path for 256 <= n <= 4096 (n % 256 == 0) with 16-byte aligned
// inputs: launches exactly n / 256 waves per row (0% idle waves), issues x, optional res, and norm
// gain loads in one burst, computes kR4dSumLanes' exact 8-wave sum of squares via n * 2 bytes of
// dynamic LDS (<= 8 KiB) with LDS-only barriers (no L0/L1 cache invalidation), and emits rotated
// int8 codes (8B q stores) and optional bf16 y (16B stores) directly from registers.
#define R4D_RQD_PARAMS const uint16_t* __restrict__ x, uint16_t* __restrict__ res,               \
    const void* __restrict__ w, uint16_t* __restrict__ y, uint8_t* __restrict__ q,               \
    float* __restrict__ s, uint32_t M, uint32_t n, float eps, float wadd, uint32_t x_ld,         \
    uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld
#define R4D_RQD_ARGS x, res, w, y, q, s, M, n, eps, wadd, x_ld, r_ld, y_ld, q_ld, s_ld
template <bool WF32, bool RES, uint32_t SUB>
__device__ __forceinline__ void rmsnorm_quant_direct_body(R4D_RQD_PARAMS) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    extern __shared__ uint16_t d_ss[];
    __shared__ alignas(16) float s_red[8];
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const uint32_t nw_row = n >> 8;
    const uint32_t c_base = wave * 256u;
    const uint32_t l8 = lane * 8u;

    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ rr = RES ? (res + (size_t)row * r_ld) : nullptr;
    r4d_u32x4 h = *reinterpret_cast<const r4d_u32x4*>((xr + c_base) + l8);
    r4d_u32x4 rv = { 0u, 0u, 0u, 0u };
    (void)rr; (void)rv;
    if constexpr (RES) rv = *reinterpret_cast<const r4d_u32x4*>((rr + c_base) + l8);
    r4d_u32x4 g_raw[2];
    fq_preload_gains8_raw(w, WF32, wave, lane, g_raw);
    if constexpr (RES) {
        h = fq_add_bf16x8_u4(rv, h);
        *reinterpret_cast<r4d_u32x4*>((rr + c_base) + l8) = h;
    }
    reinterpret_cast<r4d_u32x4*>(d_ss)[wave * 32u + lane] = h;
    r4d_lds_barrier();

    for (uint32_t sw = wave; sw < 8u; sw += nw_row) {
        float ss = lanes_sumsq_at(d_ss, n, sw * 32u + lane);
        ss = r4d_wave_sum(ss);
        if (lane == 0u) s_red[sw] = ss;
    }
    r4d_lds_barrier();

    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0]);
    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[4]);
    float tot = 0.0f;
    tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
    tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
    const float rs = rsqrtf(tot / (float)n + eps);
    fq_emit8<SUB, true, true>(
        wave, h, nullptr, g_raw, WF32, wadd,
        y ? (y + (size_t)row * y_ld) : nullptr,
        q + (size_t)row * q_ld,
        s + (size_t)row * s_ld,
        rs, lane);
}
template <bool WF32, bool RES, uint32_t SUB>
__global__ __launch_bounds__(512) void r4dchain_rmsnorm_quant_direct(R4D_RQD_PARAMS, R4dTail) {
    r4d_chain_wait_vec();
    rmsnorm_quant_direct_body<WF32, RES, SUB>(R4D_RQD_ARGS);
    r4d_chain_done();
}
#undef R4D_RQD_ARGS
#undef R4D_RQD_PARAMS
} // namespace norm

constexpr std::uint32_t Rows = kDraftRows, H = 2048, FF = kGatedColumns, Taps = kWidestInput, Kv = 256, Group = kScaleColumns, Conv = 128;
constexpr float Eps = 1e-6f;

struct Launcher {
    const std::uint8_t* w;
    const DraftBuffers& q;
    hipStream_t stream;
    int status = 0;

    template <class... P, class... A>
    void run(void (*kernel)(P...), dim3 grid, std::uint32_t threads, std::size_t lds, const A&... args) {
        if (!status) status = R4D_EMIT(stream, kernel, grid, dim3(threads), lds, args...);
    }
    template <class T> const T* at(std::int64_t offset) const { return reinterpret_cast<const T*>(w + offset); }
    std::int8_t* codes() const { return static_cast<std::int8_t*>(q.operand); }

    void quantise(const std::uint16_t* x, std::uint32_t columns) {
        run(quantiser::r4dchain_quant_act_fp8<true, true, 1u, false>, dim3(Rows), 256, 0, x, reinterpret_cast<std::uint8_t*>(codes()), q.operand_scales,
            Rows, columns, columns / Group, columns, columns, columns / Group);
    }
    // gemm_i8a8_nt_m16_emit: at most 2048 rows and a multiple of 1024 columns take eight waves.
    void product(const DraftMatrix& m, const std::int8_t* x, const float* scales, std::uint32_t columns, std::uint16_t* out) {
        run(dense::gemm_i8_kpar_kernel<8u, 128u, 1u, false, r4dchain>, dim3(H / 16), 8 * 32, 0, at<std::uint8_t>(m.codes), at<std::uint16_t>(m.scales), x,
            scales, out, H, columns, Rows, columns, columns / Group);
    }
    // Queries (or none), keys and values: the 2048, 256 and 256 rows of one matrix.
    void heads_product(const DraftMatrix& m, bool queries, std::uint16_t* keys) {
        dense::I8KparSlices s{};
        std::uint32_t row = queries ? 0 : H, blocks = 0;
        std::uint16_t* const out[3] = {q.q, keys, keys + Rows * Kv};
        for (int part = queries ? 0 : 1; part < 3; ++part) {
            const std::uint32_t rows = part ? Kv : H, i = s.n++;
            s.w[i] = at<std::uint8_t>(m.codes) + std::size_t(row) * H;
            s.ws[i] = at<std::uint16_t>(m.scales) + std::size_t(row) * (H / Group);
            s.a[i] = codes(); s.as[i] = q.operand_scales; s.c[i] = out[part];
            s.rows[i] = rows; s.a_ld[i] = H; s.sa_ld[i] = H / Group; s.end[i] = blocks += rows / 16;
            row += rows;
        }
        run(dense::gemm_i8_kpar_multi_kernel<4u, 128u, 1u, false, r4dchain>, dim3(blocks), 4 * 32, 0, s, H, Rows);
    }
    void head_norms(const BlockDrafterLayer& a, bool queries, std::uint16_t* keys, DraftStep step, int offset, int layer) {
        const std::uint32_t nq = queries ? H / 128 : 0, nkv = Kv / 128;
        run(heads::r4dchain_qkv_norm_rope<128u, true, false, 3>, dim3(Rows * (nq + 2 * nkv)), 128, 0, q.q, keys, keys + Rows * Kv, step, offset,
            static_cast<const void*>(w + a.q_norm), static_cast<const void*>(w + a.k_norm), nq, nkv, 128u, 128u, 128u, H, Kv, Kv, Eps, 0.0f, 1.0f, 128u, 64u, 128,
            1.0e7f, 1.0f, RadYarn{}, Rows, static_cast<void*>(q.pages + layer * kDraftCacheLayer), 16u, std::uint32_t(kDraftRing / 16), 1.0f, 1.0f, 0u);
    }
    // cfg_for(BR_FLAT) at eight rows of 2048 columns: the smallest split that gives 128 waves.
    void coefficient_product(const DraftMatrix& m, int rows, std::uint16_t* out) {
        const int split = 128 / (rows / 16);
        run(coefficients::r4dchain_gemm_bf16_nt_m64<1>, dim3(rows / 16), split * 32, split * 256 * sizeof(float), q.normed, at<std::uint16_t>(m.codes),
            reinterpret_cast<__hip_bfloat16*>(out), int(Rows), int(H), rows, 1, split, int(H), rows, rows / 16);
    }
    void convolve_in(std::int64_t base) {
        run(convolution::dflash_conv_had_quant_i8g_kernel<2, 1u, r4dchain>, dim3(Rows), 256, 0, q.normed, q.dyn, at<std::uint16_t>(base),
            reinterpret_cast<std::uint8_t*>(codes()), q.operand_scales, Rows, H, H / Group, 4 * Conv, Conv, 4u, Rows - 1, H, H, H / Group);
    }
    void convolve_out(std::int64_t base, std::int64_t norm) {
        run(convolution::dflash_conv_add_rmsnorm_kernel<2, true, 1024u, r4dchain>, dim3(Rows), 1024, 0, q.projected, q.dyn + 2 * Conv,
            at<std::uint16_t>(base) + 2 * H, q.stream, static_cast<const void*>(w + norm), q.normed, Rows, H, 4 * Conv, Conv, 4u, Rows - 1, Eps, 0.0f, 1.0f, H, H, H);
    }
};

} // namespace

int context(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, DraftStep step, hipStream_t stream) {
    Launcher l{w, q, stream};
    l.quantise(q.taps, Taps);
    l.product(s.fc, l.codes(), q.operand_scales, Taps, q.projected);
    l.run(norm::r4dchain_rmsnorm_quant_direct<true, false, 1u>, dim3(Rows), H / 256 * 32, H * sizeof(std::uint16_t), q.projected, static_cast<std::uint16_t*>(nullptr),
          static_cast<const void*>(w + s.hidden_norm), q.context, reinterpret_cast<std::uint8_t*>(l.codes()), q.operand_scales, Rows, H, Eps, 0.0f, H, H, H, H, H / Group);
    for (int i = 0; i < kDraftLayers; ++i) {
        l.heads_product(s.layers[i].qkv, false, q.raw_kv);
        l.head_norms(s.layers[i], false, q.raw_kv, step, -int(Rows), i);
    }
    return l.status;
}

int layer_in(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, DraftStep step, int i, hipStream_t stream) {
    Launcher l{w, q, stream};
    const auto& a = s.layers[i];
    l.coefficient_product(a.attention_dyn, 512, q.dyn);
    l.convolve_in(a.attention_base);
    l.heads_product(a.qkv, true, q.qkv);
    l.head_norms(a, true, q.qkv, step, 0, i);
    return l.status;
}

int layer_out(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, int i, hipStream_t stream) {
    Launcher l{w, q, stream};
    const auto& a = s.layers[i];
    l.quantise(q.attended, H);
    l.product(a.out, l.codes(), q.operand_scales, H, q.projected);
    l.convolve_out(a.attention_base, a.post_norm);
    l.coefficient_product(a.mlp_dyn, 512, q.dyn);
    l.convolve_in(a.mlp_base);
    l.run(dense::gemm_i8_kpar_gated_kernel<2u, 1u, r4dchain>, dim3(FF / 16), 2 * 2 * 32, 0, l.at<std::uint8_t>(a.gate_up.codes),
          l.at<std::uint16_t>(a.gate_up.scales), static_cast<const std::int8_t*>(l.codes()), static_cast<const float*>(q.operand_scales), q.mid,
          static_cast<std::uint16_t*>(nullptr), q.gated, q.gated_scales, q.counters, FF, H, Rows, H, H / Group, FF, FF / Group, 0u);
    l.product(a.down, reinterpret_cast<const std::int8_t*>(q.gated), q.gated_scales, FF, q.projected);
    l.convolve_out(a.mlp_base, i + 1 == kDraftLayers ? s.final_norm : s.layers[i + 1].input_norm);
    return l.status;
}

int selector_gate(const BlockDrafterSetup& s, const std::uint8_t* w, const DraftBuffers& q, hipStream_t stream) {
    Launcher l{w, q, stream};
    l.coefficient_product(s.gate, 256, q.gate);
    return l.status;
}

} // namespace shifter_native::ops::pass::grouped
