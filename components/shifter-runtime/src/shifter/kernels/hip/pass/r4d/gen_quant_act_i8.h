// gen_quant_act_i8.h -- Radiance's per-row INT8 quantiser with the sums of every group of columns, for the products of 2-bit weights
// (libgeneric/gen_quant_act_i8.hip, Apache License 2.0; see LICENSE and NOTICE).
// Modified for Shifter: only the chained 16-byte kernel is kept (its last argument is the chain record), and the launcher is left out.
#pragma once
#include "r4d_chain.h"
#include "r4d_common.h"
#include <hip/hip_bf16.h>
#include <cstdint>

__device__ __forceinline__ int gen_qai8_clamp(float v, float inv) {
  const int t = __float2int_rn(v * inv);
  return t < -128 ? -128 : (t > 127 ? 127 : t);
}

__device__ __forceinline__ uint32_t gen_qai8_pack4(uint32_t u01, uint32_t u23, float inv,
                                                   int& gsum) {
  const int c0 = gen_qai8_clamp(__uint_as_float(u01 << 16), inv);
  const int c1 = gen_qai8_clamp(__uint_as_float(u01 & 0xFFFF0000u), inv);
  const int c2 = gen_qai8_clamp(__uint_as_float(u23 << 16), inv);
  const int c3 = gen_qai8_clamp(__uint_as_float(u23 & 0xFFFF0000u), inv);
  gsum += c0 + c1 + c2 + c3;
  return ((uint32_t)(uint8_t)c0) | (((uint32_t)(uint8_t)c1) << 8) |
         (((uint32_t)(uint8_t)c2) << 16) | (((uint32_t)(uint8_t)c3) << 24);
}

/* Single-read 16-element-per-thread register-cached quantiser for 16B-aligned A/Q and K <= 8192
 * (and power-of-2 group in [16, 512] when HAS_ASUM): each thread owns one 16-element k-step
 * (2 x 16B loads kept in 8 VGPRs), runs 1 LDS-only barrier for row absmax, writes one coalesced
 * 16B uint4 in fragment byte order, and reduces per-group Asum via intra-wave DPP shuffles with
 * zero LDS atomics and zero second pass over A. */
template <bool HAS_ASUM>
__global__ __launch_bounds__(512) void r4dchain_quant_act_i8_vec16(
    const __hip_bfloat16* __restrict__ A, signed char* __restrict__ Q, float* __restrict__ S,
    float* __restrict__ Asum, int M, int K, int group, int Mpad, R4dTail) {
  r4d_chain_wait_vec();
  const int row = (int)blockIdx.x;
  if (row < M) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int nw = (int)blockDim.x >> 5;
    const int n_steps = K >> 4;

    const __hip_bfloat16* a = A + (size_t)row * K;
    signed char* q = Q + (size_t)row * K;

    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    float m = 0.f;
    if (tid < n_steps) {
      const uint4* ap = reinterpret_cast<const uint4*>(a + (size_t)tid * 16u);
      a0 = ap[0];
      a1 = ap[1];
      auto upd = [&](uint32_t u) __attribute__((always_inline)) {
        m = fmaxf(m, fabsf(__uint_as_float(u << 16)));
        m = fmaxf(m, fabsf(__uint_as_float(u & 0xFFFF0000u)));
      };
      upd(a0.x); upd(a0.y); upd(a0.z); upd(a0.w);
      upd(a1.x); upd(a1.y); upd(a1.z); upd(a1.w);
    }

    __shared__ float red[16];
    m = r4d_wave_max(m);
    if (nw > 1) {
      if (lane == 0) red[wave] = m;
      lds_barrier();
      m = red[0];
      for (int w = 1; w < nw; ++w) m = fmaxf(m, red[w]);
    }
    const float scale = fmaxf(m, 1e-8f) / 127.f;
    const float inv = 1.f / scale;
    if (tid == 0) S[row] = scale;

    int gsum = 0;
    if (tid < n_steps) {
      // Exact fragment byte order inside a 16-element k-step: [0..3][8..11][4..7][12..15].
      const uint32_t p0 = gen_qai8_pack4(a0.x, a0.y, inv, gsum);
      const uint32_t p1 = gen_qai8_pack4(a1.x, a1.y, inv, gsum);
      const uint32_t p2 = gen_qai8_pack4(a0.z, a0.w, inv, gsum);
      const uint32_t p3 = gen_qai8_pack4(a1.z, a1.w, inv, gsum);
      *reinterpret_cast<uint4*>(q + (size_t)tid * 16u) = make_uint4(p0, p1, p2, p3);
    }
    if constexpr (HAS_ASUM) {
      const int lpg = group >> 4;   // 1, 2, 4, 8, 16, or 32
      if (lpg >= 2)  gsum += __shfl_xor(gsum, 1);
      if (lpg >= 4)  gsum += __shfl_xor(gsum, 2);
      if (lpg >= 8)  gsum += __shfl_xor(gsum, 4);
      if (lpg >= 16) gsum += __shfl_xor(gsum, 8);
      if (lpg >= 32) gsum += __shfl_xor(gsum, 16);
      if (tid < n_steps && (lane & (lpg - 1)) == 0) {
        const int g = (tid * 16) / group;
        Asum[(size_t)g * Mpad + row] = (float)gsum;
      }
    }
  }
  r4d_chain_done();
}

