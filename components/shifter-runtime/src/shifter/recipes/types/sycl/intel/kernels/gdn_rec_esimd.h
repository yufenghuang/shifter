// The GDN recurrence of one work-group of gdn_recurrent_lazy_lds / gdn_recurrent_ckpt_lds (32 lanes x 4 value rows) done by
// one ESIMD hardware thread, so that a launch of another kernel can give its threads the recurrence beside their own work
// (hc-gdn track). Registers only (about 60 of 128): no shared local memory, no barrier.
//
//   const auto rec = gdn_esimd::args(dispatch, false);          // a dispatch of gdn_recurrent_lazy_lds (true: of ..._ckpt_lds)
//   gdn_esimd::groups(dispatch)                                 // how many groups it has
//   gdn_esimd::recurrence(rec, gx);                             // in an ESIMD kernel, once for every gx below that count
//
// The arithmetic is that of gdn_recurrence.cpp (ckpt_tokens, lazy_group): the same fused multiply-adds, the 32-lane sums in the
// same order (x[l] + x[l + 16], then distances 8, 4, 2 and 1), so results and state have the same bits (gdnbench esimdhash).
#pragma once
#include "../kernel.h"
#include "shifter/native/host/window_tree.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace gdn_esimd {

namespace es = sycl::ext::intel::esimd;
namespace xes = sycl::ext::intel::experimental::esimd;
using u32 = std::uint32_t;

struct Geometry {   // the constants of the two kernels
    u32 qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
    u32 snapshotStride, reserved;
    // The lazy kernel, for a window that is a draft tree (window_tree.h; all zero for a line): the tree, its walk and what the walk keeps (save | restore << 8);
    // path: the rows of the previous window that the pending tokens have, four bits each, 0 for its first rows.
    u32 tree, walk, marks, path;
};

// The lazy kernel's snapshotStride: the pending tokens, and how the state lies in memory. In FP16 a layer's state is 1 MB instead of 2, and
// what a pass writes of it no longer goes out of the L2 at the expense of the experts' weight reads behind it (0.15 ms of a 4-row pass).
constexpr u32 kPending = 0xffffu, kLoadHalf = 1u << 16, kStoreHalf = 1u << 17;
constexpr u32 kStore = 1u << 18;    // store also without pending tokens: with a window of no tokens, the state from one form into the other

struct Args {
    u32 qkHeads, valueHeads, valueWidth, tokens;
    float queryScale;
    u32 pending;        // lazy: the previous window's accepted tokens, applied and stored before this window
    std::int32_t back;  // their inputs lie this many floats from this window's
    bool commit;        // keep a checkpoint and store the state after the window (the committing forward)
    const float *queries, *keys, *values, *decayLog, *beta, *normalizers;
    float *state, *result;
    float *checkpoint;  // lazy: where the state with the pending tokens goes (the state itself, or the other half of a double buffer)
    bool load_half, store_half, store;
    u32 walk, marks, path;      // lazy: Geometry's
};

inline Args args(const shifter_sycl::Dispatch& d, bool commit) {
    const auto g = d.constants<Geometry>();
    return {g.qkHeads, g.valueHeads, g.valueWidth, g.tokens, g.queryScale, commit ? 0u : g.snapshotStride & kPending, std::int32_t(g.reserved), commit,
            d.binding<const float>(0), d.binding<const float>(1), d.binding<const float>(2), d.binding<const float>(3),
            d.binding<const float>(4), d.binding<const float>(8), d.binding<float>(5), d.binding<float>(6), d.binding<float>(7),
            !commit && (g.snapshotStride & kLoadHalf), !commit && (g.snapshotStride & kStoreHalf), !commit && (g.snapshotStride & (kPending | kStore)),
            commit ? 0u : g.walk, commit ? 0u : g.marks, commit ? 0u : g.path};
}

inline u32 groups(const shifter_sycl::Dispatch& d) { return d.groups.x * 4 * d.groups.y * d.groups.z; }

namespace detail {

using V32 = es::simd<float, 32>;
using V128 = es::simd<float, 128>;
constexpr u32 ROWS = 4;

SYCL_ESIMD_FUNCTION inline V128 load128(const float* at) {
    V128 v;
    v.select<64, 1>(0) = es::block_load<float, 64>(at);
    v.select<64, 1>(64) = es::block_load<float, 64>(at + 64);
    return v;
}
SYCL_ESIMD_FUNCTION inline void store128(float* at, V128 v) {
    es::block_store<float, 64>(at, es::simd<float, 64>(v.select<64, 1>(0)));
    es::block_store<float, 64>(at + 64, es::simd<float, 64>(v.select<64, 1>(64)));
}
// The state's values are small (a few tenths at most, the many far below) and a half under 2^-14 is flushed to zero: they lie 1,024 times as large,
// which is exact. Values to 63 fit; larger ones are held there.
constexpr float kHalfScale = 1024.f;
SYCL_ESIMD_FUNCTION inline V128 load128_half(const float* base, u32 at) {
    return V128(es::block_load<sycl::half, 128>(reinterpret_cast<const sycl::half*>(base) + at)) * (1.f / kHalfScale);
}
SYCL_ESIMD_FUNCTION inline void store128_half(float* base, u32 at, V128 v) {
    es::block_store<sycl::half, 128>(reinterpret_cast<sycl::half*>(base) + at, es::simd<sycl::half, 128>(V128(es::min<float, 128>(es::max<float, 128>(V128(v * kHalfScale), -65504.f), 65504.f))));
}
SYCL_ESIMD_FUNCTION inline float load1(const float* at) { return es::block_load<float, 1>(at)[0]; }

// per lane l: fma(a[l+96], b[l+96], fma(a[l+64], b[l+64], fma(a[l], b[l], a[l+32] * b[l+32]))) (igc_dot4)
SYCL_ESIMD_FUNCTION inline V32 dot4_lanes(V128 a, V128 b) {
    V32 s = V32(a.select<32, 1>(32)) * V32(b.select<32, 1>(32));
    s = xes::fma(V32(a.select<32, 1>(0)), V32(b.select<32, 1>(0)), s);
    s = xes::fma(V32(a.select<32, 1>(64)), V32(b.select<32, 1>(64)), s);
    s = xes::fma(V32(a.select<32, 1>(96)), V32(b.select<32, 1>(96)), s);
    return s;
}
// the 32-lane tree of lane_sums / lane_sums_xor
SYCL_ESIMD_FUNCTION inline float tree32(V32 p) {
    es::simd<float, 16> y = p.select<16, 1>(0) + p.select<16, 1>(16);
    es::simd<float, 8> z = y.select<8, 1>(0) + y.select<8, 1>(8);
    es::simd<float, 4> w = z.select<4, 1>(0) + z.select<4, 1>(4);
    es::simd<float, 2> v = w.select<2, 1>(0) + w.select<2, 1>(2);
    return float(v[0]) + float(v[1]);
}
SYCL_ESIMD_FUNCTION inline float fma1(float a, float b, float c) {
    return xes::fma(es::simd<float, 1>(a), es::simd<float, 1>(b), es::simd<float, 1>(c))[0];
}

// One token on the four rows: q, k its head's vectors, value the rows' inputs. Returns the rows' outputs as bf16 bits (Replay: nothing, only the state moves).
template<bool Replay>
SYCL_ESIMD_FUNCTION inline es::simd<u32, ROWS> token_rows(const V128& q, const V128& k, const es::simd<float, ROWS>& value, float qNorm, float kNorm, float alpha,
                                                          float betaValue, float queryScale, V128 (&rowState)[ROWS]) {
    float delta[ROWS];
#pragma unroll
    for (u32 row = 0; row < ROWS; ++row) {
        const float sum = tree32(dot4_lanes(k, rowState[row]));
        delta[row] = betaValue * fma1(-(alpha * sum), kNorm, float(value[row]));
    }
    const V128 kn = k * kNorm;
    const V128 qn = q * qNorm;
    es::simd<float, ROWS> out;
#pragma unroll
    for (u32 row = 0; row < ROWS; ++row) {
        const V128 scaled = kn * delta[row];
        rowState[row] = xes::fma(V128(alpha), rowState[row], scaled);
        if constexpr (!Replay) out[row] = tree32(dot4_lanes(rowState[row], qn));
    }
    es::simd<u32, ROWS> bits(0);
    if constexpr (!Replay) {
        es::simd<float, ROWS> r = queryScale * out;
        bits = r.template bit_cast_view<u32>();
        bits = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;   // round_bf16
    }
    return bits;
}

// Row `token` of the stored inputs (`back` floats from this window's) on the four rows. Replay: only the state moves.
template<bool Replay>
SYCL_ESIMD_FUNCTION inline void run_token(const Args& a, std::int32_t back, u32 token, u32 first, u32 valueHead, u32 keyHead, V128 (&rowState)[ROWS]) {
    const u32 qk = (token * a.qkHeads + keyHead) * 128;
    const V128 q = load128(a.queries + back + qk);
    const V128 k = load128(a.keys + back + qk);
    const u32 valueBase = token * a.valueHeads * a.valueWidth + first;
    es::simd<float, ROWS> value = es::block_load<float, ROWS>(a.values + back + valueBase);
    const u32 norm = token * 2 * a.qkHeads + keyHead;
    const float qNorm = load1(a.normalizers + back + norm), kNorm = load1(a.normalizers + back + norm + a.qkHeads);
    const u32 control = token * a.valueHeads + valueHead;
    const float alpha = es::exp(es::simd<float, 1>(load1(a.decayLog + back + control)))[0];
    const float betaValue = load1(a.beta + back + control);
    es::simd<u32, ROWS> bits = token_rows<Replay>(q, k, value, qNorm, kNorm, alpha, betaValue, a.queryScale, rowState);
    if constexpr (!Replay) es::block_store<float, ROWS>(a.result + valueBase, es::simd<float, ROWS>(bits.template bit_cast_view<float>()));
}

// ckpt_tokens: the accepted rows of the previous window (Replay), or this window's. Tree: the rows in the order of the walk (window_tree.h). A row with nothing
// behind it is computed beside the state; a state that a later branch starts from waits in shared local memory at `room`, 2 KB.
template<bool Replay, bool Tree = false>
SYCL_ESIMD_FUNCTION inline void run_tokens(const Args& a, std::int32_t back, u32 tokens, u32 first, u32 valueHead, u32 keyHead,
                                           V128 (&rowState)[ROWS], u32 room = 0) {
    if constexpr (Replay) {
        for (u32 token = 0; token < tokens; ++token)
            run_token<true>(a, back, a.path ? shifter::window_tree::on_path(a.path, token) : token, first, valueHead, keyHead, rowState);
    } else if constexpr (!Tree) {
        for (u32 token = 0; token < tokens; ++token) run_token<false>(a, back, token, first, valueHead, keyHead, rowState);
    } else {
        for (u32 step = 0; step < tokens; ++step) {
            const u32 entry = (a.walk >> (4 * step)) & 15u, token = entry & 7u;
            if ((a.marks >> (8 + token)) & 1u) {
#pragma unroll
                for (u32 row = 0; row < ROWS; ++row) rowState[row] = es::slm_block_load<float, 128>(room + row * 512);
            }
            if (entry & 8u) {
                V128 beside[ROWS];
#pragma unroll
                for (u32 row = 0; row < ROWS; ++row) beside[row] = rowState[row];
                run_token<false>(a, back, token, first, valueHead, keyHead, beside);
            } else {
                run_token<false>(a, back, token, first, valueHead, keyHead, rowState);
            }
            if ((a.marks >> token) & 1u) {
#pragma unroll
                for (u32 row = 0; row < ROWS; ++row) es::slm_block_store<float, 128>(room + row * 512, rowState[row]);
            }
        }
    }
}

}  // namespace detail

// a / b for a below 2^22, inline. The integer division is a subroutine in the machine code, and the compiler waits for every load
// in flight before a call: the state's eight loads were waited for before the inputs' could be asked for.
SYCL_ESIMD_FUNCTION inline u32 quotient(u32 a, u32 b) {
    u32 q = u32(float(a) / float(b));
    if (q * b > a) q -= 1;
    else if ((q + 1) * b <= a) q += 1;
    return q;
}

// Group gx of the dispatch: value rows 4 * gx .. + 3.
constexpr u32 kTreeRoom = detail::ROWS * 512;     // shared local memory a thread needs for a window that is a tree
template<bool Tree = false>
SYCL_ESIMD_FUNCTION inline void recurrence(const Args& a, u32 gx, u32 room = 0) {
    using namespace detail;
    const u32 first = gx * ROWS;
    const u32 valueHead = quotient(first, a.valueWidth);
    const u32 keyHead = quotient(valueHead, quotient(a.valueHeads, a.qkHeads));
    V128 rowState[ROWS];
#pragma unroll
    for (u32 row = 0; row < ROWS; ++row) {
        if (a.load_half) rowState[row] = load128_half(a.state, (first + row) * 128);
        else rowState[row] = load128(a.state + (first + row) * 128);
    }
    if (a.commit) {
#pragma unroll
        for (u32 row = 0; row < ROWS; ++row) store128(a.checkpoint + (first + row) * 128, rowState[row]);
    } else if (a.store) {
        run_tokens<true>(a, a.back, a.pending, first, valueHead, keyHead, rowState);
#pragma unroll
        for (u32 row = 0; row < ROWS; ++row) {
            if (a.store_half) store128_half(a.checkpoint, (first + row) * 128, rowState[row]);
            else store128(a.checkpoint + (first + row) * 128, rowState[row]);
        }
    }
    run_tokens<false, Tree>(a, 0, a.tokens, first, valueHead, keyHead, rowState, room);
    if (a.commit) {
#pragma unroll
        for (u32 row = 0; row < ROWS; ++row) store128(a.state + (first + row) * 128, rowState[row]);
    }
    // a dispatch with no tokens would leave the state's loads in flight at the thread's end
#pragma unroll
    for (u32 row = 0; row < ROWS; ++row) {                       // wait() reads one register: one call for each of a row's two loads
        sycl::ext::intel::experimental::esimd::wait(es::simd<float, 16>(rowState[row].select<16, 1>(0)));
        sycl::ext::intel::experimental::esimd::wait(es::simd<float, 16>(rowState[row].select<16, 1>(64)));
    }
}

}  // namespace gdn_esimd
