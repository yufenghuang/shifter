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
//   9. (Tree) The rows of a draft tree (native/host/window_tree.h), each from its parent's state: the walk's order, where a branch
//      starts again from the state in front of the window. A row's convolution reads its ancestors, and the fold in front takes the rows of the path that stayed.
//   8. A row's codes share one scale: the eight groups' last arrivals leave their peaks, meet once more and quantise what they hold.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_gdn_conv_tap.h"
#include "r4d_q8.h"
#include "r4d_emit.h"
#include "prepare-v.cuh"
#include "shifter/kernels/hip/common/wait_limit.cuh"
#include "shifter/native/host/window_tree.h"
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

namespace shifter_gdn_window {
namespace row_scale {}
using namespace row_scale;
namespace row_scale {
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
  float* os;                                 // [8] row scales, then for every row the peaks of its eight H512 groups
  const signed char* signs;
  unsigned* ctr;                             // [sequence][8], zero between launches: heads arrived a group; word 0 also counts groups
  unsigned short *key, *value;               // records: [row][KeyHeads][K], [row][Heads][V]
  float* gate;                               // [row][Heads]{decay, beta}
  const long long* source;                   // where the state in front of the previous window lies, or null: no fold
  const int* accepted;                       // the previous window's accepted rows, 1 to 8
  const unsigned short* before_x;            // its projected rows
  const float* before;                       // its replay records
  float* replay;                             // this window's: [head]{k [8][K], u [8][V], decay [8]}
  const unsigned* shape;                     // Tree: {this window's tree, the path of the previous one, order, save, restore} (RoundRecord)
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
#include "../gdn-exact.cuh"

// The last arriving head of a group of four turns the group's rows into rotated codes, one row a wave. A row's scale comes from all
// eight groups, so their last arrivals meet: each leaves its peaks and waits, its rotated values in registers, for the others'. At most
// eight of a sequence's 32 blocks wait here, and the blocks they wait for depend on nothing but the launch in front.
constexpr unsigned kPeaksReady = 1u << 8, kPeaksRead = 1u << 16;     // in ctr[0], above the heads of group 0
__device__ __forceinline__ void finish_group(const Win& p, float* peaks, int hv, int T) {
  using namespace shifter_gdn_out_a8;
  constexpr int Groups = Heads / 4;
  __shared__ unsigned leaving;
  const int tid = threadIdx.x, lane = tid & 31, t = tid >> 5, g = hv >> 2;
  const size_t at = (size_t)(t < T ? t : 0) * Heads * V + (size_t)g * RotationWidth;
  float v[16] = {};
  if (t < T) {
    const PrepareIn in = prepare_load(p.o + at, lane * 16);
    const unsigned x[8] = {in.x0.x, in.x0.y, in.x0.z, in.x0.w, in.x1.x, in.x1.y, in.x1.z, in.x1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[2 * i] = __uint_as_float(x[i] << 16); v[2 * i + 1] = __uint_as_float(x[i] & 0xffff0000u); }
    rotate16(v, lane);
    const float peak = peak16(v);
    if (lane == 0) peaks[t * Groups + g] = peak;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (tid == 0) {
    __hip_atomic_fetch_add(p.ctr, kPeaksReady, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    shifter_native::ops::common::WaitLimit limit;
    while (((__hip_atomic_load(p.ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >> 8) & 0xffu) != (unsigned)Groups) {
      __builtin_amdgcn_s_sleep(1);
      if (limit.over(100000000ull)) __builtin_trap();   // a second: a counter was not zero
    }
    leaving = __hip_atomic_fetch_add(p.ctr, kPeaksRead, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (leaving >> 16 == (unsigned)Groups - 1) __hip_atomic_store(p.ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (t < T) {
    float peak[Groups];
#pragma unroll
    for (int i = 0; i < Groups; ++i) peak[i] = peaks[t * Groups + i];
    const float scale = scale_of_peaks<Groups>(peak);
    if (g == 0 && lane == 0) p.os[t] = scale;
    store_codes(v, scale, p.oq + at + lane * 16);
  }
}

// RT: the most rows of a sequence. Step: one row, written into the state instead of the records. Exact: see above.
// Tree: nine waves a SIMD keep the kernel at the line's allocation, 168 registers, where the compiler would take 238; the tree's own branch spills a
// few for it, the line's none.
template <int RT, bool Step, bool Exact, bool Tree, class CH>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(Tree ? 9 : 1, Tree ? 9 : 6)))
void gdn_window_kernel(const Win all, R4dTail) {
  static_assert(!Step || RT == 1, "a step has one row");
  static_assert(!Tree || (Exact && !Step), "a tree's rows are taken one by one");
  Win p = all;                               // this sequence's part
  {
    const size_t first = (size_t)blockIdx.y * all.rows;
    p.x += first * Channels; p.z += first * Heads * V; p.a += first * 2 * Heads; p.b += first * 2 * Heads;
    p.o += first * Heads * V; p.oq += first * Heads * V; p.os += first; p.ctr += blockIdx.y * 8;
    if constexpr (Tree) { p.shape += blockIdx.y * 5; p.replay += (size_t)blockIdx.y * Heads * Rec; }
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
  // The previous window's row at depth t of the path that stayed.
  const unsigned stayed = Tree && p.source ? p.shape[1] : 0u;
  const auto front = [&](int t) { return Tree ? (int)shifter::window_tree::on_path(stayed, t) : t; };
  const auto old = [&](int i, int c) { return i < CS ? past[(size_t)i * Channels + c] : p.before_x[(size_t)front(i - CS) * Channels + c]; };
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
        // The row's part first: one address for all lanes, so a load needs no registers of its own for it.
        const int from_row = front(t);
        const float *const ks_of = rec + from_row * K, *const us_of = rec + RecU + from_row * V;
        const unsigned at = (unsigned)(k0 + r15);
#pragma unroll
        for (int c = 0; c < 4; ++c) kk[t][c] = ks_of[at + c * 16u];
        u[t] = us_of[(unsigned)row];
        g[t] = rec[RecG + from_row];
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
  const unsigned tree = Tree ? p.shape[0] : 0u, order = Tree ? p.shape[2] : 0u, restore = Tree ? p.shape[4] : 0u;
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
    // A tree's window takes a rolled loop, out of the line's way: unrolled in front of the line's code, it cost a window that is a line 0.24 ms a pass.
    if (Tree && __builtin_expect(tree != 0u, 0)) {
#pragma unroll 1
      for (int t = 0; t < T; ++t) {
        const int depth = (int)shifter::window_tree::depth(tree, t);
        const unsigned rows = shifter::window_tree::path(tree, t);
        // The input `back` rows in front of the row: an ancestor's, or the history's.
        const auto input = [&](int back) {
          const int d = depth - back, from = d < 0 ? -1 : (int)shifter::window_tree::on_path(rows, d);
          unsigned v = 0u;
          each<CS>([&](auto i) { if (d == i - CS) v = hist[i]; });
          each<RT>([&](auto r) { if (r == from) v = xs[r]; });
          return bf2f((unsigned short)v);
        };
        float acc = cp_tap(w.x) * input(3);
        acc += cp_tap(w.y) * input(2); acc += cp_tap(w.z) * input(1); acc += cp_tap(w.w) * input(0);
        put(t, bf2f(f2bf(cp_silu(acc))));
      }
      return;
    }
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
  if (half) conv(wb, hb, xb, [&](auto t, float c) { if constexpr (!std::is_same_v<decltype(t), int>) v[t] = c;      // a tree takes its values from the record
    if (!Step && p.value) p.value[(size_t)(t * Heads + hv) * V + row] = f2bf(c); });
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
    if (Tree && __builtin_expect(tree != 0u, 0)) {         // a window that is a line takes the line's own path
      // Rolled, each value under its row's number: unrolled, the choices between the steps take more registers and code.
      // advance_exact, a component of k at a time: the compiler would otherwise put all 64 products in registers first.
      const auto advance_tight = [](float (&h)[HK], const float (&k)[4], float eg, float uk) {
        each<4>([&](auto c) {
          __builtin_amdgcn_sched_barrier(-1);
          each<16>([&](auto j) { h[c * 16 + j] = __builtin_fmaf(uk, share<j>(k[c]), h[c * 16 + j] * eg); });
        });
        __builtin_amdgcn_sched_barrier(-1);
      };
      float* const taken = p.replay + (size_t)hv * Rec + RecU + row;       // the rows' updates: their records already
#pragma unroll 1
      for (int s = 0; s < RT; ++s) {
        const int t = (int)(order >> (4 * s) & 7u);
        if (t >= T) continue;
        if (restore >> t & 1u) {        // from the state in front of the window, which lies in memory, over the rows between
          const float* const stored = p.state + offset / 4 + (size_t)hv * K * V + (size_t)row * K + k0;
#pragma unroll
          for (int j = 0; j < HK / 4; ++j) {
            const f4 four = *(const f4*)(stored + 4 * j);
            h[4*j] = four.x; h[4*j+1] = four.y; h[4*j+2] = four.z; h[4*j+3] = four.w;
          }
          const unsigned rows = shifter::window_tree::path(tree, t);
          const int behind = (int)shifter::window_tree::depth(tree, t);
#pragma unroll 1
          for (int d = 0; d < behind; ++d) {
            const int r = (int)shifter::window_tree::on_path(rows, d);
            float k[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) k[c] = sk[r * K + k0 + c * 16 + r15];
            advance_tight(h, k, seg[r], taken[r * V]);
          }
        }
        float k[4], q[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) { k[c] = sk[t * K + k0 + c * 16 + r15]; q[c] = sq[t * K + k0 + c * 16 + r15]; }
        const float mine = half ? bf2f(p.value[(size_t)(t * Heads + hv) * V + row]) : 0.0f, other = r4d_xor_lane<16>(mine);      // the record: v is BF16
        const float ks = sks[t], qs = sqs[t], eg = seg[t], value = half ? mine : other;
        const float aq = state_dot(h, q), uk = update_exact(value, eg, sbt[t], state_dot(h, k), ks) * ks;
        const float out = __builtin_fmaf(uk * qs, gram[t], eg * (aq * qs));
        each<RT>([&](auto j) { if (j == t) on[j] = out; });
        taken[t * V] = uk;
        // A row with nothing behind it leaves the state as it is: times one, plus nothing.
        const bool beside = order >> (4 * s) & 8u;
        advance_tight(h, k, beside ? 1.0f : eg, beside ? 0.0f : uk);
      }
    } else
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
    if (half && !(Tree && tree)) each<RT>([&](auto t) { if (t < T) rec[RecU + t * V + row] = ur[t]; });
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
    group = __hip_atomic_fetch_add(gc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) & 0xffu;
    if (group == 3u && hv >> 2) __hip_atomic_store(gc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  lds_barrier();
  if (group == 3u) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    finish_group(p, all.os + 16 + (size_t)blockIdx.y * T * 8, hv, T);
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

}  // namespace row_scale
}  // namespace shifter_gdn_window
