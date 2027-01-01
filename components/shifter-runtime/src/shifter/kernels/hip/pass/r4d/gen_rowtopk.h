// gen_rowtopk.h -- Radiance's exact top-R of a wide bf16 row (libgeneric/gen_rowtopk_bf16.hip and two helpers of gen_common.h, Apache
// License 2.0; see LICENSE and NOTICE).
// Modified for Shifter: only the chained kernels of the 32-bit form are kept (their last argument is the chain record) and the launchers
// are left out. The rerank behind it is in drafter.hip, which reads Shifter's head rows.
#pragma once
#include "r4d_chain.h"
#include <hip/hip_runtime.h>
#include <cstdint>

template <int N>
__device__ __forceinline__ unsigned long long gen_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, N, 32);
    const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), N, 32);
    return ((unsigned long long)hi << 32) | lo;
}

#define GEN_TOPK_WAVE  32
#define GEN_TOPK_PT2   32      // stage 2: >= R, so a lane can hold the whole answer

typedef unsigned u4v_tk __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const u4v_tk* gen_tk_gv4;

#define GEN_TOPK_WPB 8        // max independent waves per block: one chunk each, no barrier between
#define GEN_TOPK_UNROLL 4     // vector loads issued before any of them is consumed
#define GEN_TOPK_CH_U32 65528 // max chunk width whose local index fits in 16 bits with key != 0

__device__ __forceinline__ unsigned long long tk_key(unsigned short bf, unsigned idx) {
  unsigned u = (unsigned)bf << 16;
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ float tk_val(unsigned long long k) {
  unsigned u = (unsigned)(k >> 32);
  u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
  return __uint_as_float(u);
}

__device__ __forceinline__ int tk_idx(unsigned long long k) {
  return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFull));
}

__device__ __forceinline__ uint32_t tk_max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }
__device__ __forceinline__ uint32_t tk_min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Order-preserving 16-bit image of two packed bf16 values. Matches the high 16 bits of tk_key
// across all 65,536 bit patterns (+-0, +-inf, +-NaN, subnormals).
__device__ __forceinline__ uint32_t tk_ord16x2(uint32_t w) {
  const uint32_t s = w & 0x80008000u;
  const uint32_t m = (s - (s >> 15)) | 0x80008000u;
  return w ^ m;
}

__device__ __forceinline__ uint32_t tk_ord16(unsigned short bf) {
  return (bf & 0x8000u) ? ((uint32_t)bf ^ 0xFFFFu) : ((uint32_t)bf | 0x8000u);
}

__device__ __forceinline__ uint32_t tk_max8_ord16(uint32_t o0, uint32_t o1,
                                                  uint32_t o2, uint32_t o3) {
  const uint32_t lo01 = tk_max_u32(o0 & 0xFFFFu, o1 & 0xFFFFu);
  const uint32_t lo23 = tk_max_u32(o2 & 0xFFFFu, o3 & 0xFFFFu);
  const uint32_t hi01 = tk_max_u32(o0 & 0xFFFF0000u, o1 & 0xFFFF0000u);
  const uint32_t hi23 = tk_max_u32(o2 & 0xFFFF0000u, o3 & 0xFFFF0000u);
  return tk_max_u32(tk_max_u32(lo01, lo23), tk_max_u32(hi01, hi23) >> 16);
}

// Exact wave-wide lower bound on the chunk's RC-th largest ord16 key (RC <= 32). Every lane's
// top16 comes from a distinct column; within each group of G >= RC lanes, min(top16) is beaten
// or tied by at least G distinct elements, so the max across the 32/G groups is <= the RC-th key.
__device__ __forceinline__ uint32_t tk_wave_floor16(uint32_t top16, int RC) {
  uint32_t m = top16;
  if (RC <= 1) {
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 2) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 4) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 8) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 16) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 32) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  return 0u;
}

__device__ __forceinline__ unsigned long long tk_expand_u32(uint32_t w32, unsigned c0) {
  if (!w32) return 0ull;
  const uint32_t o16 = w32 >> 16;
  const uint32_t u = (o16 & 0x8000u) ? (o16 << 16) : ((o16 << 16) | 0xFFFFu);
  const unsigned idx = c0 + (0xFFFFu - (w32 & 0xFFFFu));
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

// 32-lane sub-warp ballot and 64-bit shuffles (portable across wave32 and wave64).
__device__ __forceinline__ uint32_t tk_ballot32(bool cond) {
  const unsigned long long m = __ballot(cond);
  if (warpSize == 64) return (uint32_t)(m >> (threadIdx.x & 32));
  return (uint32_t)m;
}

__device__ __forceinline__ unsigned long long gen_shfl_u64(unsigned long long v, int src) {
  const uint32_t lo = (uint32_t)__shfl((int)(uint32_t)v, src, 32);
  const uint32_t hi = (uint32_t)__shfl((int)(uint32_t)(v >> 32), src, 32);
  return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ unsigned long long gen_shfl_up_u64(unsigned long long v, unsigned d) {
  const uint32_t lo = (uint32_t)__shfl_up((int)(uint32_t)v, d, 32);
  const uint32_t hi = (uint32_t)__shfl_up((int)(uint32_t)(v >> 32), d, 32);
  return ((unsigned long long)hi << 32) | lo;
}

// The larger of this lane's key and its partner's at lane ^ N, read through DPP or permlanex16
// (see gen_xor_lane).
template <int N>
__device__ __forceinline__ unsigned long long tk_xor_max(unsigned long long m) {
  const unsigned long long p = gen_xor_lane_u64<N>(m);
  return p > m ? p : m;
}

template <int N>
__device__ __forceinline__ uint32_t tk_xor_max32(uint32_t m) {
  const uint32_t p = (uint32_t)__shfl_xor((int)m, N, 32);
  return tk_max_u32(p, m);
}

// Wave-local bitonic sort and streaming top-R merge over 64-bit keys (zero per-lane array).
template <int D>
__device__ __forceinline__ unsigned long long tk_bitonic_step(
    unsigned long long v, bool asc, int lane) {
  const unsigned long long p = gen_xor_lane_u64<D>(v);
  const bool keep_hi = ((lane & D) != 0) == asc;
  return ((p > v) == keep_hi) ? p : v;
}

__device__ __forceinline__ unsigned long long tk_bitonic_merge32(
    unsigned long long v, bool asc, int lane) {
  v = tk_bitonic_step<16>(v, asc, lane);
  v = tk_bitonic_step<8>(v, asc, lane);
  v = tk_bitonic_step<4>(v, asc, lane);
  v = tk_bitonic_step<2>(v, asc, lane);
  v = tk_bitonic_step<1>(v, asc, lane);
  return v;
}

__device__ __forceinline__ unsigned long long tk_bitonic_sort16(
    unsigned long long v, bool asc, int lane) {
  v = tk_bitonic_step<1>(v, (lane & 2) != 0, lane);
  const bool d4 = (lane & 4) != 0;
  v = tk_bitonic_step<2>(v, d4, lane);
  v = tk_bitonic_step<1>(v, d4, lane);
  const bool d8 = (lane & 8) != 0;
  v = tk_bitonic_step<4>(v, d8, lane);
  v = tk_bitonic_step<2>(v, d8, lane);
  v = tk_bitonic_step<1>(v, d8, lane);
  v = tk_bitonic_step<8>(v, asc, lane);
  v = tk_bitonic_step<4>(v, asc, lane);
  v = tk_bitonic_step<2>(v, asc, lane);
  v = tk_bitonic_step<1>(v, asc, lane);
  return v;
}

__device__ __forceinline__ unsigned long long tk_bitonic_sort32(
    unsigned long long v, bool asc, int lane) {
  v = tk_bitonic_sort16(v, (lane & 16) != 0, lane);
  return tk_bitonic_merge32(v, asc, lane);
}

__device__ __forceinline__ void tk_wave_insert_one(
    unsigned long long& a, unsigned long long k1, int lane) {
  const unsigned long long prev = gen_shfl_up_u64(a, 1u);
  const bool gt = (k1 > a);
  const bool prev_gt = (lane > 0) && (k1 > prev);
  a = gt ? (prev_gt ? prev : k1) : a;
}

// Merge one 32-lane batch of keys into the wave's descending sorted top-R state `a`, skipping
// batches where no key beats the current R-th largest key `thresh`.
__device__ __forceinline__ void tk_wave_merge32(
    unsigned long long& a, unsigned long long& thresh, unsigned long long k, int R, int lane) {
  const bool hit = (k > thresh);
  const uint32_t mask = tk_ballot32(hit);
  if (!mask) return;
  const uint32_t m1 = mask & (mask - 1u);
  if (m1 == 0u) {
    tk_wave_insert_one(a, gen_shfl_u64(k, __builtin_ctz(mask)), lane);
  } else if ((m1 & (m1 - 1u)) == 0u) {
    const unsigned long long k0 = gen_shfl_u64(k, __builtin_ctz(mask));
    const unsigned long long k1 = gen_shfl_u64(k, __builtin_ctz(m1));
    tk_wave_insert_one(a, k0, lane);
    tk_wave_insert_one(a, k1, lane);
  } else {
    unsigned long long b = hit ? k : 0ull;
    b = tk_bitonic_sort32(b, true, lane);
    a = (a > b) ? a : b;
    a = tk_bitonic_merge32(a, false, lane);
  }
  thresh = gen_shfl_u64(a, R - 1);
}

// The insert's only guard is its own key compare. Every stage and the merge rank on the key
// alone, so they agree on one total order (including ties and NaN).
template <int PT>
__device__ __forceinline__ void tk_insert(unsigned long long* t, unsigned long long k) {
  if (k > t[PT - 1]) {
    unsigned long long c = k;
#pragma unroll
    for (int q = 0; q < PT; q++) {
      const unsigned long long hi = t[q] > c ? t[q] : c;
      c = t[q] > c ? c : t[q];
      t[q] = hi;
    }
  }
}

template <int PT>
__device__ __forceinline__ void tk_insert32(uint32_t* t, uint32_t k) {
  if (k > t[PT - 1]) {
    uint32_t c = k;
#pragma unroll
    for (int q = 0; q < PT; q++) {
      const uint32_t hi = tk_max_u32(t[q], c);
      c = tk_min_u32(t[q], c);
      t[q] = hi;
    }
  }
}

template <int PT>
__device__ __forceinline__ void tk_insert_vec8_u32(
    uint32_t* t, const u4v_tk& p, unsigned local_base, uint32_t wave_floor) {
  const uint32_t o0 = tk_ord16x2(p[0]);
  const uint32_t o1 = tk_ord16x2(p[1]);
  const uint32_t o2 = tk_ord16x2(p[2]);
  const uint32_t o3 = tk_ord16x2(p[3]);
  const uint32_t thr = tk_max_u32(wave_floor, t[PT - 1] >> 16);
  if (tk_max8_ord16(o0, o1, o2, o3) < thr) return;
  const uint32_t os[4] = { o0, o1, o2, o3 };
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const uint32_t lo = os[e] & 0xFFFFu;
    if (lo >= thr)
      tk_insert32<PT>(t, (lo << 16) | (0xFFFFu - (local_base + 2u * e)));
    const uint32_t hi = os[e] >> 16;
    if (hi >= thr)
      tk_insert32<PT>(t, (os[e] & 0xFFFF0000u) | (0xFFFFu - (local_base + 2u * e + 1u)));
  }
}

// One reduction round over the wave: every lane gets the winner and its owner drops its head. No
// LDS and no barrier.
template <int PT>
__device__ __forceinline__ unsigned long long tk_round(unsigned long long* t) {
  unsigned long long m = t[0];
  m = tk_xor_max<16>(m);
  m = tk_xor_max<8>(m);
  m = tk_xor_max<4>(m);
  m = tk_xor_max<2>(m);
  m = tk_xor_max<1>(m);
  if (m && t[0] == m) {
#pragma unroll
    for (int q = 0; q < PT - 1; q++) t[q] = t[q + 1];
    t[PT - 1] = 0ull;
  }
  return m;
}

template <int PT>
__device__ __forceinline__ uint32_t tk_round32(uint32_t* t) {
  uint32_t m = t[0];
  m = tk_xor_max32<16>(m);
  m = tk_xor_max32<8>(m);
  m = tk_xor_max32<4>(m);
  m = tk_xor_max32<2>(m);
  m = tk_xor_max32<1>(m);
  if (m && t[0] == m) {
#pragma unroll
    for (int q = 0; q < PT - 1; q++) t[q] = t[q + 1];
    t[PT - 1] = 0u;
  }
  return m;
}

// Compact 32-bit stage-1 body for CH <= 65528: packs (ord16, ~local_idx) into one uint32_t so
// per-lane lists, inserts, and wave reductions run in 32-bit registers and single-cycle max/min,
// with a 16-bit vector pre-filter against max(wave_floor, t[PT - 1] >> 16).
template <int PT>
__device__ __forceinline__ void gen_rowtopk_stage1_u32_body(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
  const int m = blockIdx.y;
  const int c = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
  if (c >= NCH) return;
  const int lane = threadIdx.x & 31;
  const int c0 = c * CH;
  int c1 = c0 + CH;
  if (c1 > N) c1 = N;

  uint32_t t[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) t[q] = 0u;

  const unsigned short* row = Y + (size_t)m * N;
  const int v0 = c0 >> 3, v1 = c1 >> 3;
  const int step = GEN_TOPK_WAVE * 2;
  int vb = v0;
  uint32_t wave_floor = 0u;
  for (; vb + step <= v1; vb += step) {
    const int v = vb + lane;
    const u4v_tk p0 = *(gen_tk_gv4)(row + (size_t)v * 8);
    const u4v_tk p1 = *(gen_tk_gv4)(row + (size_t)(v + GEN_TOPK_WAVE) * 8);
    tk_insert_vec8_u32<PT>(t, p0, (unsigned)((v - v0) * 8), wave_floor);
    tk_insert_vec8_u32<PT>(t, p1, (unsigned)((v + GEN_TOPK_WAVE - v0) * 8), wave_floor);
    wave_floor = tk_wave_floor16(t[0] >> 16, RC);
  }
  for (int v = vb + lane; v < v1; v += GEN_TOPK_WAVE) {
    const u4v_tk p = *(gen_tk_gv4)(row + (size_t)v * 8);
    tk_insert_vec8_u32<PT>(t, p, (unsigned)((v - v0) * 8), wave_floor);
  }
  for (int i = (v1 << 3) + lane; i < c1; i += GEN_TOPK_WAVE) {
    const uint32_t o = tk_ord16(row[i]);
    if (o >= wave_floor)
      tk_insert32<PT>(t, (o << 16) | (0xFFFFu - (unsigned)(i - c0)));
  }

  unsigned long long* out = P + ((size_t)m * NCH + c) * RC;
  if (RC <= GEN_TOPK_WAVE) {
    uint32_t win = 0u;
    for (int r = 0; r < RC; r++) {
      const uint32_t w = tk_round32<PT>(t);
      if (lane == r) win = w;
    }
    if (lane < RC) out[lane] = tk_expand_u32(win, (unsigned)c0);
  } else {
    for (int r = 0; r < RC; r++) {
      const uint32_t w = tk_round32<PT>(t);
      if (lane == 0) out[r] = tk_expand_u32(w, (unsigned)c0);
    }
  }
}

template <int PT>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_TOPK_WPB) void r4dchain_rowtopk_stage1_u32(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH, R4dTail) {
  r4d_chain_wait_vec();
  gen_rowtopk_stage1_u32_body<PT>(Y, P, N, RC, NCH, CH);
  r4d_chain_done();
}

// `off` is the first global column this rank's plane stands for, and `OP` the optional (id, value)
// pair plane an all-gather moves: eight bytes an entry, an int32 id in the first float slot, the
// layout core/sample/sampler.h holds as buf_pairs_. Both are inert at off = 0 with OP null, which
// is the single-rank launch bit for bit.
//
// An empty slot is not token `off`. A chunk that ran out of candidates leaves a zero key; OI gets
// column 0 for it, without the offset, so a pad cannot look like this rank's first real token. The
// pair plane writes -1, the sentinel the merge drops (not -INFINITY, a valid masked logit).
// Maintains the exact descending top-R across the 32 lanes in one 64-bit register per lane via
// ballot-filtered streaming bitonic merges (zero per-lane candidate array, coalesced output writes).
__device__ __forceinline__ void gen_rowtopk_stage2_body(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;

  unsigned long long a = 0ull;
  unsigned long long thresh = 0ull;
  const unsigned long long* const p = P + (size_t)m * n;

  int base = 0;
  constexpr int STEP = GEN_TOPK_WAVE * GEN_TOPK_UNROLL;
  for (; base + STEP <= n; base += STEP) {
    unsigned long long kv[GEN_TOPK_UNROLL];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++)
      kv[u] = p[base + u * GEN_TOPK_WAVE + lane];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++)
      tk_wave_merge32(a, thresh, kv[u], R, lane);
  }
  for (; base < n; base += GEN_TOPK_WAVE) {
    const unsigned long long k = (base + lane < n) ? p[base + lane] : 0ull;
    tk_wave_merge32(a, thresh, k, R, lane);
  }

  if (lane < R) {
    const float v = a ? tk_val(a) : -INFINITY;
    OV[(size_t)m * R + lane] = v;
    OI[(size_t)m * R + lane] = a ? tk_idx(a) + off : 0;
    if (OP) {
      float* const q = OP + ((size_t)m * R + lane) * 2;
      const int id = a ? tk_idx(a) + off : -1;
      __builtin_memcpy(q, &id, sizeof(int));
      q[1] = v;
    }
  }
}
__global__ __launch_bounds__(GEN_TOPK_WAVE) void r4dchain_rowtopk_stage2(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n, R4dTail) {
    r4d_chain_wait_vec();
    gen_rowtopk_stage2_body(P, OV, OI, OP, off, R, n);
    r4d_chain_done();
}

// Chunks are a multiple of eight columns so stage 1 stays on the vector load; the last one is
// clamped to N rather than padded (a padded tail would need a mask per element). The caller sizes
// `partial` from gen_rowtopk_bf16_chunks, so the rounding lives here only.
static inline int rowtopk_chunk_width(int N, int NCH) {
  const int CH = ((N + NCH - 1) / NCH + 7) & ~7;
  return CH < 8 ? 8 : CH;
}

// Spread chunks across CUs at small M while keeping the block count <= 64 (inside chain_room)
// and wpb >= 2 (full wave64 on CDNA, full WGP spread on RDNA4).
static inline int rowtopk_stage1_wpb(int M, int nch) {
  if ((long long)M * nch <= 256) {
    if ((long long)M * ((nch + 1) / 2) <= 64) return 2;
    if ((long long)M * ((nch + 3) / 4) <= 64) return 4;
  }
  return GEN_TOPK_WPB;
}

__device__ __forceinline__ unsigned long long tk_key_f32(float v, unsigned id) {
  unsigned u = __float_as_uint(v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - id);
}

