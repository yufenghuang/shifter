// The product silu(gate) * up of the shared expert, stored as BF16 and as rotated INT8 codes with a scale per 128 columns, from Radiance's
// r4d_fused_quant.hip (Apache-2.0; see NOTICE). Modified for Shifter: chained form only.
#pragma once
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"

namespace gated {
constexpr uint32_t kWave = 32, kGroup = 128;
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r4d_xor_lane, r4d_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r4d_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}

#define R4D_GQ_PARAMS const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,                 \
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t M, uint32_t n, uint32_t nkb,         \
    uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld, float gcap, float ucap
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1>
__device__ __forceinline__ void gated_quant_fp8_body(R4D_GQ_PARAMS) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t nwaves = blockDim.x / kWave;
    const bool multi_row = (nkb <= 2u && nwaves > nkb);
    const uint32_t rpb_w = multi_row ? (nwaves / nkb) : 1u;
    const uint32_t row = multi_row ? (blockIdx.x * rpb_w + wave / nkb) : blockIdx.x;
    if (multi_row && row >= M) return;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
    const bool vec_al = (((uintptr_t)gr & 7u) == 0u) && ((n & 3u) == 0u);
    const bool y_vec_al = yr && (((uintptr_t)yr & 7u) == 0u);

    const uint32_t kb0 = multi_row ? (wave % nkb) : wave;
    const uint32_t kb_step = multi_row ? nkb : nwaves;
    for (uint32_t kb = kb0; kb < nkb; kb += kb_step) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns; see norm_quant_row.
            if (c0[b] < n) {
                uint16_t gb[4], ub[4];
                if (vec_al) {
                    const uint2 gv = *reinterpret_cast<const uint2*>(gr + c0[b]);
                    const uint2 uv = *reinterpret_cast<const uint2*>(gr + n + c0[b]);
                    gb[0] = (uint16_t)gv.x; gb[1] = (uint16_t)(gv.x >> 16);
                    gb[2] = (uint16_t)gv.y; gb[3] = (uint16_t)(gv.y >> 16);
                    ub[0] = (uint16_t)uv.x; ub[1] = (uint16_t)(uv.x >> 16);
                    ub[2] = (uint16_t)uv.y; ub[3] = (uint16_t)(uv.y >> 16);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        gb[j] = gr[c0[b] + j];
                        ub[j] = gr[n + c0[b] + j];
                    }
                }
                uint16_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = bf2f(gb[j]);
                    uint16_t h;
                    if constexpr (ACT == 3) {
                        /* SiTU (expf, not __expf, matching situ_mul): capped gate * sigmoid(gate) *
                         * capped up, one bf16 rounding before Hadamard/quantisation. */
                        const float ga = gcap > 0.0f ? gcap * tanhf(g / gcap) : g;
                        const float uv = bf2f(ub[j]);
                        const float ua = ucap > 0.0f ? ucap * tanhf(uv / ucap) : uv;
                        h = f2bf(ga * (1.0f / (1.0f + expf(-g))) * ua);
                    } else {
                        const float a = ACT == 0 ? g / (1.0f + expf(-g)) : 1.0f / (1.0f + expf(-g));
                        h = f2bf(a * bf2f(ub[j]));
                    }
                    ho[j] = h;
                    v[b][j] = bf2f(h);
                }
                if (yr) {
                    if (y_vec_al && (c0[b] + 4u <= n)) {
                        *reinterpret_cast<uint2*>(yr + c0[b]) =
                            make_uint2((uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                                       (uint32_t)ho[2] | ((uint32_t)ho[3] << 16));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[b] + j] = ho[j];
                    }
                }
            }
            // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
            if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<I8, SUB>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
}
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(1024) void gated_quant(R4D_GQ_PARAMS, R4dTail) {
    r4d_chain_wait_vec();
    gated_quant_fp8_body<ACT, ROT, I8, SUB>(gu, y, q, s, M, n, nkb, gu_ld, y_ld, q_ld, s_ld, gcap,
                                            ucap);
    r4d_chain_done();
}
#undef R4D_GQ_PARAMS
} // namespace gated
