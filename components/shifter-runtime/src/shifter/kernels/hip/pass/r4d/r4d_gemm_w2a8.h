// r4d_gemm_w2a8.h -- Radiance's 2-bit weight, INT8 activation product of the DFlash2 draft head (libr4d/r4d_gemm_w2a8_nt.hip, Apache License
// 2.0; see LICENSE and NOTICE). Modified for Shifter: only the chained kernel is kept (its last argument is the chain record), and the
// launcher is left out. The body is unchanged.
//
// A 512-byte packed block (32 lanes x 16 bytes) covers 16 rows and 128 columns: of dword d, fragment h and element e the code is in field
// 4 * (e & 3) + (e >> 2) + 2 * h. The scale plane has one dword for every (tile, group, row): the FP16 scale and, above it, -(1024 + zero)
// in FP16. The unsigned product is corrected with the activation's sums of 128 columns ([K / 128][rows padded to 16]).
#pragma once
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define R4D_GEMM_W2A8_GROUP 128
#define R4D_GEMM_W2A8_KPB   128      // K per packed block: 8 k steps, 16 bytes per lane
#define WAVE32 32

typedef int      v8i    __attribute__((ext_vector_type(8)));
typedef float    v4f    __attribute__((ext_vector_type(4)));
typedef int      v2i    __attribute__((ext_vector_type(2)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));
typedef unsigned uint2v __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) const uint4v*        r4d_w2_gw4;
typedef __attribute__((address_space(1))) const unsigned*      r4d_w2_gu1;
typedef __attribute__((address_space(1))) const uint2v*        r4d_w2_ga2;

__device__ __forceinline__ v2i w2_fragA(r4d_w2_ga2 p, int u) {
  const uint2v w = p[2 * u];
  v2i r;
  r[0] = (int)w[0];
  r[1] = (int)w[1];
  return r;
}

// One dword of sixteen 2-bit fields -> the two 16x16x16 B fragments it holds.
__device__ __forceinline__ void w2_dequant(unsigned w, v2i& f0, v2i& f1) {
  const unsigned M2 = 0xC0C0C0C0u;
  f0[0] = (int)((w << 6) & M2);
  f0[1] = (int)((w << 4) & M2);
  f1[0] = (int)((w << 2) & M2);
  f1[1] = (int)(w & M2);
}

__device__ __forceinline__ v8i w2_mmai(v2i a, v2i b, v8i c) {
  // B unsigned: the code is offset binary and the zero point is corrected with the activation sum.
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false);
}

// __launch_bounds__ depends on MT as well as NPW. Accumulators are 8*MT*NPW VGPRs per array plus
// 8*MT for the activation sums; a bound of 1024 budgets 1536/32 = 48 VGPRs per wave, and every MT=4
// config then spills badly. The bound must be what the config can run. r4d_gemm_w4a8_nt_m64 has
// the same rule on NPW alone.
#define R4D_W2A8_BOUNDS(MT, NPW) \
    ((MT) >= 4 ? 256 : (((MT) >= 2 || (NPW) >= 4) ? 512 : 1024))

#define R4D_GEMM_W2A8_NT_PARAMS                                                                 \
    const signed char* __restrict__ A, const float* __restrict__ Ascale,                        \
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,                           \
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C, int M, int K, int N,        \
    int WV, int SK
template <int MT, int NPW, bool NT>
__device__ __forceinline__ void r4d_gemm_w2a8_nt_body(R4D_GEMM_W2A8_NT_PARAMS) {
  extern __shared__ float redw2[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int ncols = WV * NPW;
  const int ntiles = N / 16;
  if ((int)blockIdx.x * ncols >= ntiles) return;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK;
  const int groups = Ks / R4D_GEMM_W2A8_GROUP;
  const int kbase = ksplit * Ks;
  const int Mpad = ((M + 15) / 16) * 16;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  if (n0 < N) {
    r4d_w2_ga2 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      int r = (mt0 + i) * 16 + (lane & 15);
      r = r < M - 1 ? r : M - 1;
      pa[i] = (r4d_w2_ga2)(const uint2v*)(A + (size_t)r * K + kbase + 8 * (lane >> 4));
    }

    const int kpb = K / R4D_GEMM_W2A8_KPB;
    const int nsz = K / R4D_GEMM_W2A8_GROUP;
    r4d_w2_gw4 pw[NPW];
    r4d_w2_gu1 ps[NPW];
    const int ntlast = N / 16 - 1;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      pw[j] = (r4d_w2_gw4)(const uint4v*)(Wq) +
              (size_t)(t * kpb + kbase / R4D_GEMM_W2A8_KPB) * WAVE32 + lane;
      ps[j] = (r4d_w2_gu1)(const unsigned*)(Ws) +
              (size_t)(t * nsz + kbase / R4D_GEMM_W2A8_GROUP) * 16 + (lane & 15);
    }

    // No next-group weight prefetch: four more VGPRs per column tile on a kernel at 214 costs a wave
    // per SIMD, which loses more latency cover than the prefetch gains (likewise in w4a8_nt_m64).
    for (int g = 0; g < groups; g++) {
      // Two f32 FMAs, sc*g_acc and (-sc*z64)*asum, rather than fmaf(g_acc - z64*asum, sc, acc),
      // which compiles to v_mul + v_sub + v_fma_mix per element. This saves an instruction and
      // pairs as VOPD; the scale is converted to f32 once per group.
      float sc[NPW], scz[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const unsigned sz = ps[j][(size_t)g * 16];
        sc[j] = __half2float(__ushort_as_half((unsigned short)(sz & 0xFFFFu)));
        const float nz = __half2float(__ushort_as_half((unsigned short)(sz >> 16)));
        scz[j] = -sc[j] * (64.f * (-nz - 1024.f));
      }
      // Element e of tile i at this lane is output row (mt0+i)*16 + 8*(lane>>4) + e, so a lane's
      // eight rows are contiguous at a fixed group; hence Asum is [G][Mpad].
      float asum[MT][8];
      {
        const size_t gi = (size_t)(kbase / R4D_GEMM_W2A8_GROUP + g) * Mpad;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          // Clamped: MB may exceed the row tiles, and an unclamped read could fault.
          int rb = (mt0 + i) * 16 + 8 * (lane >> 4);
          rb = rb < Mpad - 8 ? rb : Mpad - 8;
          const v4f* pv = (const v4f*)(Asum + gi + rb);
          const v4f v0 = pv[0], v1 = pv[1];
#pragma unroll
          for (int e = 0; e < 4; e++) {
            asum[i][e] = v0[e];
            asum[i][e + 4] = v1[e];
          }
        }
      }

      uint4v wv[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const size_t o = (size_t)g * WAVE32;
        wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
      }

      v8i g_acc[NPW][MT];
#pragma unroll
      for (int d = 0; d < 4; d++) {
        v2i bf[NPW][2];
#pragma unroll
        for (int j = 0; j < NPW; j++) w2_dequant(wv[j][d], bf[j][0], bf[j][1]);
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int u = 2 * d + h;
          v2i afrag[MT];
#pragma unroll
          for (int i = 0; i < MT; i++) afrag[i] = w2_fragA(pa[i], u);
#pragma unroll
          for (int j = 0; j < NPW; j++)
#pragma unroll
            for (int i = 0; i < MT; i++)
              g_acc[j][i] = (u == 0) ? w2_mmai(afrag[i], bf[j][h], (v8i)(0))
                                     : w2_mmai(afrag[i], bf[j][h], g_acc[j][i]);
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int e = 0; e < 8; e++) {
            float a = fmaf((float)g_acc[j][i][e], sc[j], acc[j][i][e]);
            acc[j][i][e] = fmaf(asum[i][e], scz[j], a);
          }
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += R4D_GEMM_W2A8_GROUP / 8;
    }
  }

  if (SK == 1) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const int mbase = (mt0 + i) * 16 + 8 * (lane >> 4);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int m = mbase + e;
        if (m < M) {
          const float scale = Ascale[m] * 0.015625f;
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const int n = (nt0 + j) * 16 + (lane & 15);
            if (n < N) C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * scale);
          }
        }
      }
    }
    return;
  }

  const int nthreads = WV * SK * WAVE32;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    if (i > 0) lds_barrier();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int slot = ((col_local * NPW + j) * SK + ksplit) * 256;
#pragma unroll
      for (int e = 0; e < 8; e++) redw2[slot + e * WAVE32 + lane] = acc[j][i][e];
    }
    lds_barrier();
    for (int idx = tid; idx < ncols * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      const int l = off & 31;
      const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
      const int n = (blockIdx.x * ncols + col) * 16 + (l & 15);
      if (m < M && n < N) {
        float v = 0.f;
        for (int s = 0; s < SK; s++) v += redw2[(col * SK + s) * 256 + off];
        // 1/64 undoes the shift that put the 2-bit code in the byte's high half.
        C[(size_t)m * N + n] = (__hip_bfloat16)(v * Ascale[m] * 0.015625f);
      }
    }
  }
}

template <int MT, int NPW, bool NT>
__global__ __launch_bounds__(R4D_W2A8_BOUNDS(MT, NPW))
void r4dchain_gemm_w2a8_nt(R4D_GEMM_W2A8_NT_PARAMS, R4dTail) {
  r4d_chain_wait_vec();
  r4d_gemm_w2a8_nt_body<MT, NPW, NT>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
  r4d_chain_done();
}
#undef R4D_GEMM_W2A8_NT_PARAMS
#undef WAVE32
