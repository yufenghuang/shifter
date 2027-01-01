// Shifter: the experiment's form, an activation scale per 128 columns. row-scale/ holds the production one (row-scale/README.md).
#if SHIFTER_HIP_ROW_SCALES
#include "row-scale/gdn-window.hip"
#else
// gdn-window.hip -- the linear-attention recurrence of one decode or verify window (one to eight
// rows a sequence), as one launch: convolution, recurrence, gated norm, rotated SQ8 activations.
//
// Adapted from Radiance's r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip (Apache License 2.0,
// Copyright the Radiance authors; see LICENSE and NOTICE of that project). Kept from it: the
// operands, the convolution's arithmetic and rounding, the gate and the norm, the arrival-counted
// rewrite of the shared convolution history, and the anchor-plus-replay rollback contract.
// Changed for Shifter:
//   1. The state, the convolution history and the weights are loaded BEFORE the chained wait. Only this window's rows are read
//      behind it.
//   2. State and history are read-only. The window leaves the runtime's records (key, value, decay and beta of every row; the
//      projected rows are the convolution's record), and the shared commit folds the accepted ones in (core/gdn_replay_records.h).
//      A pass issued ahead of that commit folds them itself, as the original does: in front of its chained wait, from the
//      previous window's `replay` records (u = beta (v - S k), so h = e^g h + u k needs no dot product), into a second image.
//   3. The rows are computed from one state in registers. With S_t = e^g S_(t-1) + u_t k_t^T, a row
//      only needs S . k_x and S . q_x for the window's vectors x, which follow the same recursion
//      with the products k_t . x. (Radiance has the low-rank form for tree verification.)
//   4. The window's vectors reach the rows by DPP row_share instead of 128 LDS copies, and all
//      row norms close in one pass: three barriers a window instead of two a row.
//   5. The four heads of one H512 group are rotated by their last arrival with DPP exchanges.
//   6. Several sequences share a launch, one per blockIdx.y, each with its own state offset and `rows` rows. A sequence's values do
//      not depend on the sequences beside it.
//   7. A step (one row a sequence, no records) writes state and history in place, in this launch.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_gdn_conv_tap.h"
#include "r4d_q8.h"
#include "r4d_emit.h"
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

namespace shifter_gdn_window {
constexpr int K = 128, V = 128, HK = 64, CW = R4D_GDN_CONV_W, CS = CW - 1, Heads = 32, KeyHeads = 16, Channels = 8192;

struct Win {
  const unsigned short *x, *z, *a, *b;       // [sequence][rows]: [q|k|v], gate, a and b
  const unsigned short* w;                   // convolution taps, [channel][4]
  const unsigned short* history;             // [3][channel], at offsets[sequence]
  const float* state;                        // [head][V][K], at offsets[sequence]
  const long long* offsets;                  // [sequence], bytes
  const float *alog, *dtb;
  const unsigned short* gain;
  unsigned short* o;
  signed char* oq;
  float* os;
  const signed char* signs;
  unsigned* ctr;                             // [sequence][8], zero between launches
  unsigned short *key, *value;               // records: [row][KeyHeads][K], [row][Heads][V]
  float* gate;                               // [row][Heads]{decay, beta}
  const long long* source;                   // where the state in front of the previous window lies, or null: no fold
  const int* accepted;                       // the previous window's accepted rows, 1 to 8
  const unsigned short* before_x;            // its projected rows
  const float* before;                       // its replay records
  float* replay;                             // this window's: [head]{k [8][K], u [8][V], decay [8]}
  int rows, act;                             // rows of every sequence
  float scale, thr, eps, pad;
};

constexpr int TM = 8, RecU = TM * K, RecG = RecU + TM * V, Rec = RecG + TM;

typedef float f4 __attribute__((ext_vector_type(4)));

template <int N, class F>
__device__ __forceinline__ void each(F&& f) {
  [&]<int... I>(std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
  }(std::make_integer_sequence<int, N>{});
}

// Lane J of this lane's row of sixteen.
template <int J>
__device__ __forceinline__ float share(float v) {
  return __uint_as_float((unsigned)__builtin_amdgcn_update_dpp(0, (int)__float_as_uint(v), 0x150 | J,
                                                               0xf, 0xf, true));
}

__device__ __forceinline__ float dot4(f4 a, f4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float softplus(float x, float thr) {
  if (x > thr) return x;
  return (x > 0.0f) ? (x + __logf(1.0f + __expf(-x))) : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float gate(float z, int kind) {
  const float s = 1.0f / (1.0f + __expf(-z));
  return kind ? s : z * s;
}

// The recurrence row by row (Exact), as a step of one row does it: item 3 of the list above does not hold there.
#include "gdn-exact.cuh"

// The last arriving head of a group of four turns the group's rows into rotated codes, one row a
// wave: H512 over the signed values, one scale per 128 columns.
__device__ __forceinline__ void finish_group(const Win& p, int hv, int T) {
  const int tid = threadIdx.x, lane = tid & 31, t = tid >> 5;
  if (t >= T) return;
  const int g = hv >> 2;
  const size_t tok = (size_t)t;
  const unsigned short* const in = p.o + (tok * Heads + (size_t)g * 4) * V;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = bf2f(in[i * 32 + lane]);
  auto level = [&](auto s) {
    constexpr int S = decltype(s)::value;
    const float sg = (lane & S) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __builtin_fmaf(v[i], sg, r4d_xor_lane<S>(v[i]));
  };
  level(std::integral_constant<int, 1>{});
  level(std::integral_constant<int, 2>{});
  level(std::integral_constant<int, 4>{});
  level(std::integral_constant<int, 8>{});
  level(std::integral_constant<int, 16>{});
#pragma unroll
  for (int s = 1; s < 16; s *= 2)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (!(i & s)) { const float a = v[i], b = v[i + s]; v[i] = a + b; v[i + s] = a - b; }
  signed char* const q = p.oq + tok * Heads * V + (size_t)g * 512;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float m = fmaxf(fmaxf(fabsf(v[4 * h]), fabsf(v[4 * h + 1])),
                    fmaxf(fabsf(v[4 * h + 2]), fabsf(v[4 * h + 3])));
    m = r4d_wave_max(m) * 0.04419417382415922f;
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    const float inv = 0.04419417382415922f / sc;
    if (lane == 0) p.os[tok * Heads + (size_t)g * 4 + h] = sc;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      q[h * 128 + j * 32 + lane] =
          (signed char)(int)rintf(fminf(fmaxf(v[4 * h + j] * inv, -127.0f), 127.0f));
  }
}

// RT: the most rows of a sequence. Step: one row, written into the state instead of the records. Exact: see above.
template <int RT, bool Step, bool Exact, class CH>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(1, 6)))
void gdn_window_kernel(const Win all, R4dTail) {
  static_assert(!Step || RT == 1, "a step has one row");
  Win p = all;                               // this sequence's part
  {
    const size_t first = (size_t)blockIdx.y * all.rows;
    p.x += first * Channels; p.z += first * Heads * V; p.a += first * 2 * Heads; p.b += first * 2 * Heads;
    p.o += first * Heads * V; p.oq += first * Heads * V; p.os += first * Heads; p.ctr += blockIdx.y * 8;
    if constexpr (!Step) { p.key += first * KeyHeads * K; p.value += first * Heads * V; p.gate += first * Heads * 2; }
  }
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, half = lane >> 4, r15 = lane & 15;
  const int row = wave * 16 + r15, k0 = half * HK;
  __shared__ __attribute__((aligned(16))) float sq[RT * K], sk[RT * K];
  __shared__ float gram[RT * 16], sks[RT], sqs[RT], sg[RT], seg[RT], sbt[RT], swq[RT * 8];
  __shared__ unsigned group;

  // The packet carries no acquire (r4d_chain.h), and what follows was written a pass ago.
  if (CH::on) r4d_chain_acquire(true);
  typedef unsigned short CWT;
  const int hv = (int)blockIdx.x, hk = hv / (Heads / KeyHeads), T = p.rows;
  const long long offset = p.offsets[blockIdx.y], from = p.source ? p.source[0] : offset;
  const int nacc = p.source ? p.accepted[0] : 0;
  const float alog = p.alog[hv], dtb = p.dtb[hv], nwr = bf2f(p.gain[row]);
  const float sgn = (float)p.signs[(size_t)hv * V + row];
  const float* const st = p.state + from / 4 + (size_t)hv * K * V + (size_t)row * K + k0;
  f4 h4[HK / 4];
#pragma unroll
  for (int j = 0; j < HK / 4; ++j) h4[j] = __builtin_nontemporal_load((const f4*)(st + 4 * j));

  const int ca = tid < K ? hk * K + tid : (KeyHeads + hk) * K + (tid - K);
  const int cb = (2 * KeyHeads + hv) * V + row;
  const unsigned short* const past = p.history + from / 2;
  const auto old = [&](int i, int c) { return i < CS ? past[(size_t)i * Channels + c] : p.before_x[(size_t)(i - CS) * Channels + c]; };
  const auto taps = [&](int c) { return cp_taps<CWT>{p.w[c], p.w[Channels + c], p.w[2 * Channels + c], p.w[3 * Channels + c]}; };
  const cp_taps<CWT> wa = taps(ca);
  cp_taps<CWT> wb = {};
  unsigned short ha[CS], hb[CS] = {};
#pragma unroll
  for (int i = 0; i < CS; ++i) ha[i] = old(nacc + i, ca);
  if (half) {
    wb = taps(cb);
#pragma unroll
    for (int i = 0; i < CS; ++i) hb[i] = old(nacc + i, cb);
  }
  float h[HK];
#pragma unroll
  for (int j = 0; j < HK / 4; ++j) { h[4*j] = h4[j].x; h[4*j+1] = h4[j].y; h[4*j+2] = h4[j].z; h[4*j+3] = h4[j].w; }

  if (p.source) {
    // The accepted rows, all loads in flight together.
    const float* const rec = p.before + (size_t)hv * Rec;
    float kk[TM][4], u[TM], g[TM];
    each<TM>([&](auto t) {
      if (t < nacc) {
#pragma unroll
        for (int c = 0; c < 4; ++c) kk[t][c] = rec[t * K + k0 + c * 16 + r15];
        u[t] = rec[RecU + t * V + row];
        g[t] = rec[RecG + t];
      }
    });
    each<TM>([&](auto t) {
      if (t < nacc) {
        const float eg = __expf(g[t]);
        if constexpr (Exact) advance_exact(h, kk[t], eg, u[t]);
        else each<4>([&](auto c) {
          each<16>([&](auto j) {
            const float d = h[c * 16 + j] * eg;
            h[c * 16 + j] = __builtin_fmaf(u[t], share<j>(kk[t][c]), d);
          });
        });
      }
    });
    float* const to = const_cast<float*>(p.state) + offset / 4 + (size_t)hv * K * V + (size_t)row * K + k0;
#pragma unroll
    for (int j = 0; j < HK / 4; ++j) {
      const f4 s = {h[4*j], h[4*j+1], h[4*j+2], h[4*j+3]};
      __builtin_nontemporal_store(s, (f4*)(to + 4 * j));
    }
    unsigned short* const next = const_cast<unsigned short*>(p.history) + offset / 2;
#pragma unroll
    for (int i = 0; i < CS; ++i) {
      if (!(hv & 1)) next[(size_t)i * Channels + ca] = ha[i];
      if (half) next[(size_t)i * Channels + cb] = hb[i];
    }
  }

  // ---------------------------------------------------------------- this window
  if (CH::on) r4d_chain_wait();
  unsigned short xa[RT], xb[RT], zr[RT];
  float ra = 0.0f, rb = 0.0f;
  each<RT>([&](auto t) { if (t < T) xa[t] = p.x[(size_t)t * Channels + ca]; });
  if (half) {
    each<RT>([&](auto t) { if (t < T) xb[t] = p.x[(size_t)t * Channels + cb]; });
    each<RT>([&](auto t) { if (t < T) zr[t] = p.z[(size_t)(t * Heads + hv) * V + row]; });
  }
  if (tid < T) {
    ra = bf2f(p.a[(size_t)tid * 2 * Heads + hv]);
    rb = bf2f(p.b[(size_t)tid * 2 * Heads + hv]);
  }
  auto conv = [&](const cp_taps<CWT>& w, const unsigned short (&hist)[CS],
                  const unsigned short (&xs)[RT], auto put) {
    float w0 = bf2f(hist[0]), w1 = bf2f(hist[1]), w2 = bf2f(hist[2]);
    each<RT>([&](auto t) {
      if (t < T) {
        const float w3 = bf2f(xs[t]);
        float acc = cp_tap(w.x) * w0;
        acc += cp_tap(w.y) * w1; acc += cp_tap(w.z) * w2; acc += cp_tap(w.w) * w3;
        put(t, bf2f(f2bf(cp_silu(acc))));
        w0 = w1; w1 = w2; w2 = w3;
      }
    });
  };
  conv(wa, ha, xa, [&](int t, float c) { (tid < K ? sq : sk)[t * K + (tid & (K - 1))] = c;
    if (!Step && p.key && tid >= K && !(hv & 1)) p.key[(size_t)(t * KeyHeads + hk) * K + (tid - K)] = f2bf(c); });
  float v[RT] = {};
  if (half) conv(wb, hb, xb, [&](int t, float c) { v[t] = c; if (!Step && p.value) p.value[(size_t)(t * Heads + hv) * V + row] = f2bf(c); });
  if (tid < T) {
    const float g = -__expf(alog) * softplus(ra + dtb, p.thr);
    sg[tid] = g; seg[tid] = __expf(g); sbt[tid] = 1.0f / (1.0f + __expf(-rb));
    if constexpr (!Step) {
      float* const to = p.gate + (size_t)(tid * Heads + hv) * 2;
      if (p.gate) { to[0] = g; to[1] = sbt[tid]; }
    }
  }
  lds_barrier();

  // A wave's own k against every k and q of the window, and the row's two l2 scales.
  if (wave < T) {
    const f4 ki = *(const f4*)(sk + wave * K + lane * 4), qi = *(const f4*)(sq + wave * K + lane * 4);
    float ac[16] = {};
    if constexpr (Exact) {
      const float kk = r4d_wave_sum(dot4_exact(ki, ki)), kq = r4d_wave_sum(dot4_exact(ki, qi)), qq = r4d_wave_sum(dot4_exact(qi, qi));
      if (lane == 0) { gram[wave] = kq; sks[wave] = __frsqrt_rn(kk + 1e-6f); sqs[wave] = __frsqrt_rn(qq + 1e-6f) * p.scale; }
    } else {
    each<RT>([&](auto j) {
      ac[j] = dot4(ki, *(const f4*)(sk + j * K + lane * 4));
      ac[8 + j] = dot4(ki, *(const f4*)(sq + j * K + lane * 4));
    });
    const float qq = r4d_wave_sum(dot4(qi, qi));
    const float r = red16(ac, lane);
    const int at = (int)red16_row(lane);
    if (lane < 16) {
      gram[wave * 16 + at] = r;
      if (at == wave) sks[wave] = __frsqrt_rn(r + 1e-6f);
    }
    if (lane == 0) sqs[wave] = __frsqrt_rn(qq + 1e-6f) * p.scale;
    }
  }

  float on[RT] = {}, ur[RT] = {};
  if constexpr (Exact) {
    lds_barrier();
    each<RT>([&](auto t) {
      if (t < T) {
        float k[4], q[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) { k[c] = sk[t * K + k0 + c * 16 + r15]; q[c] = sq[t * K + k0 + c * 16 + r15]; }
        // Every lane takes part in the swap: inside the choice only the lower half would run it, and read itself.
        const float other = r4d_xor_lane<16>(v[t]);
        const float ks = sks[t], qs = sqs[t], eg = seg[t], value = half ? v[t] : other;
        const float aq = state_dot(h, q), uk = update_exact(value, eg, sbt[t], state_dot(h, k), ks) * ks;
        on[t] = __builtin_fmaf(uk * qs, gram[t], eg * (aq * qs));
        ur[t] = uk;
        // A window's last row leaves no state behind it: the fold works that out if the row is accepted.
        if (Step || t + 1 < T) advance_exact(h, k, eg, uk);
      }
    });
  }
  // S . k and S . q of the state in front of the window, for every row of it.
  float ak[Exact ? 1 : RT] = {}, aq[Exact ? 1 : RT] = {};
  if constexpr (!Exact) {
  each<4>([&](auto c) {
    float kc[RT], qc[RT];
    each<RT>([&](auto t) { kc[t] = sk[t * K + k0 + c * 16 + r15]; qc[t] = sq[t * K + k0 + c * 16 + r15]; });
    each<16>([&](auto j) {
      each<RT>([&](auto t) {
        ak[t] = __builtin_fmaf(share<j>(kc[t]), h[c * 16 + j], ak[t]);
        aq[t] = __builtin_fmaf(share<j>(qc[t]), h[c * 16 + j], aq[t]);
      });
    });
  });
  each<RT>([&](auto t) { ak[t] += r4d_xor_lane<16>(ak[t]); aq[t] += r4d_xor_lane<16>(aq[t]); });
  lds_barrier();

  // The rows in order; ak[x] and aq[x] are always those of the state in front of row t.
  each<RT>([&](auto t) {
    if (t < T) {
      const float ks = sks[t], qs = sqs[t], eg = seg[t], bt = sbt[t];
      const float u = (v[t] - eg * (ak[t] * ks)) * bt, uk = u * ks;
      on[t] = eg * (aq[t] * qs) + (uk * qs) * gram[t * 16 + 8 + t];
      ur[t] = u;
      each<RT>([&](auto x) {
        if constexpr (x > t) {
          ak[x] = eg * ak[x] + uk * gram[t * 16 + x];
          aq[x] = eg * aq[x] + uk * gram[t * 16 + 8 + x];
        }
      });
    }
  });

  }

  if constexpr (Step) {
    if constexpr (!Exact) {
    // S = e^g S + u k^T over the block's own part of the state, and the value channels' history, which only this block reads.
    const float ks = sks[0], eg = seg[0], other = r4d_xor_lane<16>(v[0]);
    const float uk = ((half ? v[0] : other) - eg * (ak[0] * ks)) * sbt[0] * ks;
    each<4>([&](auto c) {
      const float kc = sk[k0 + c * 16 + r15];
      each<16>([&](auto j) { h[c * 16 + j] = eg * h[c * 16 + j] + uk * share<j>(kc); });
    });
    }
    float* const to = const_cast<float*>(st);
#pragma unroll
    for (int j = 0; j < HK / 4; ++j) *(f4*)(to + 4 * j) = f4{h[4*j], h[4*j+1], h[4*j+2], h[4*j+3]};
    if (half) {
      unsigned short* const at = const_cast<unsigned short*>(past) + cb;
      at[0] = hb[1]; at[Channels] = hb[2]; at[2 * Channels] = xb[0];
    }
  }

  // The window's records for the fold of the pass behind it, then the rows' norms.
  if (!Step && p.replay) {
    float* const rec = p.replay + (size_t)hv * Rec;
    if (tid < K) each<RT>([&](auto t) { if (t < T) rec[t * K + tid] = Exact ? sk[t * K + tid] : sk[t * K + tid] * sks[t]; });
    if (tid < T) rec[RecG + tid] = sg[tid];
    if (half) each<RT>([&](auto t) { if (t < T) rec[RecU + t * V + row] = ur[t]; });
  }
  each<RT>([&](auto t) {
    if (t < T) {
      const float ss = r4d_wave_sum(half ? on[t] * on[t] : 0.0f);
      if (lane == 0) swq[t * 8 + wave] = ss;
    }
  });
  lds_barrier();
  if (half) {
    each<RT>([&](auto t) {
      if (t < T) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += swq[t * 8 + i];
        const float sc = __frsqrt_rn(tot * (1.0f / V) + p.eps);
        const float out = on[t] * (sc * nwr * gate(bf2f(zr[t]), p.act));
        p.o[(size_t)(t * Heads + hv) * V + row] = f2bf(bf2f(f2bf(out)) * sgn);
      }
    });
  }

  // The four heads of an H512 group meet: whoever stores last rotates and encodes the rows.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (tid == 0) {
    unsigned* const gc = p.ctr + (hv >> 2);
    group = __hip_atomic_fetch_add(gc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (group == 3u) __hip_atomic_store(gc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  lds_barrier();
  if (group == 3u) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    finish_group(p, hv, T);
    if constexpr (Step) {
      // Two heads read each query and key channel's history: it moves on once all four of the group have read theirs.
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int head = (hv >> 2) * 2 + i, c = tid < K ? head * K + tid : (KeyHeads + head) * K + (tid - K);
        unsigned short* const at = const_cast<unsigned short*>(past) + c;
        const unsigned short h1 = at[Channels], h2 = at[2 * Channels];
        at[0] = h1; at[Channels] = h2; at[2 * Channels] = p.x[c];
      }
    }
  }
  if (CH::on) r4d_chain_done();
}

}  // namespace shifter_gdn_window
#endif  // SHIFTER_HIP_ROW_SCALES
