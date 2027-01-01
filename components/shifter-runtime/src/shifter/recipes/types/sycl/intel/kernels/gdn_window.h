#pragma once
// The GDN's middle of a verification window (1 to 8 rows of one sequence) in one launch: convolution, controls and recurrence, which are today the two
// launches gdn_ingress_snap + gdn_controls and gdn_recurrent_lazy_lds. One work-group of 32 ESIMD threads a value head, so 32 groups: one a core.
//   A thread convolves 8 of the 256 query and key channels of its head and the 4 value channels of its own rows, puts q and k into shared local memory,
//   folds the previous window's accepted rows into its 4 rows of the state, meets the others ONCE, and runs the window from registers and local memory.
// Not in it: the norm and the output rotation. A rotated block takes four heads, 128 threads; a core has 64.
// It is to leave what the two launches leave, bit for bit (the arithmetic follows their machine code): the window's records (q, k, v, decay, beta, norms),
// the history in front of every row and behind the window, the state with the folded rows, y as rounded bf16 values in floats.
// Different from them: `history` is read by every thread of two heads, so the history behind the window goes to ANOTHER place (the engine's repeatable
// form does that already); a pass that fails can then be run again.
#include "gdn_rec_esimd.h"

#include <cstdint>
#include <stdexcept>

namespace gdn_window {

namespace es = sycl::ext::intel::esimd;
namespace xes = sycl::ext::intel::experimental::esimd;
using u32 = std::uint32_t;

constexpr u32 kMaxRows = 8, kThreads = 32, kKey = 128, kValue = 128;

// A window's recurrence inputs, by row: q and k [qk heads][128], v [value heads][128], decay and beta [value heads], norms [2][qk heads].
struct Records { float *query, *key, *value, *decay, *beta, *norms; };

struct Args {
    u32 qkHeads, valueHeads, rows;
    u32 shareBits;                              // valueHeads = qkHeads << shareBits
    u32 pending;                                // rows of `before` to fold into the state; 0: the state is only read
    float queryScale, epsilon;
    const float* projected;                     // [rows][channels]: q, k, v
    const float *controlA, *controlB;           // [rows][value heads]
    const float* taps;                          // [4][channels]
    const float* controlGain;                   // [2][value heads]
    const float* history;                       // [3][channels]
    float* historyAfter;                        // the same behind the window; not `history`
    float* snapshots;                           // [rows][3][channels]: the history in front of each row
    const float* state;                         // [value heads * 128][128]
    float* stateAfter;                          // with the pending rows; may be `state`
    Records records, before;
    float* output;                              // [rows][value heads * 128]
};

inline u32 channels(const Args& a) { return 2 * a.qkHeads * kKey + a.valueHeads * kValue; }

template<int N> SYCL_ESIMD_FUNCTION inline es::simd<float, N> round_bf16(es::simd<float, N> x) {
    es::simd<u32, N> bits = x.template bit_cast_view<u32>();
    bits = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
    return bits.template bit_cast_view<float>();
}
// 1 / (1 + exp(-x))
template<int N> SYCL_ESIMD_FUNCTION inline es::simd<float, N> sigmoid(es::simd<float, N> x) {
    const es::simd<float, N> e = es::exp(es::simd<float, N>(-x));
    return es::inv(es::simd<float, N>(e + 1.0f));
}

// N neighbouring channels over the window: their activated values by row; `writes`: also the histories (one thread a channel).
template<int N> SYCL_ESIMD_FUNCTION inline es::simd<float, N * kMaxRows> convolve(const Args& a, u32 channel, bool writes) {
    const u32 width = channels(a);
    using V = es::simd<float, N>;
    V h0 = es::block_load<float, N>(a.history + channel), h1 = es::block_load<float, N>(a.history + width + channel), h2 = es::block_load<float, N>(a.history + 2 * width + channel);
    const V f0 = round_bf16<N>(es::block_load<float, N>(a.taps + channel)), f1 = round_bf16<N>(es::block_load<float, N>(a.taps + width + channel));
    const V f2 = round_bf16<N>(es::block_load<float, N>(a.taps + 2 * width + channel)), f3 = round_bf16<N>(es::block_load<float, N>(a.taps + 3 * width + channel));
    es::simd<float, N * kMaxRows> out(0.0f);
    u32 t = 0;
    do {                                                                    // rows is at least 1 (check): no way past the loads that leaves one unread
        if (writes) {
            float* to = a.snapshots + t * 3 * width + channel;
            es::block_store<float, N>(to, h0);
            es::block_store<float, N>(to + width, h1);
            es::block_store<float, N>(to + 2 * width, h2);
        }
        const V current = round_bf16<N>(es::block_load<float, N>(a.projected + t * width + channel));
        const V c = xes::fma(f0, h0, V(xes::fma(f1, h1, V(xes::fma(f2, h2, V(f3 * current))))));
        out.template select<N, 1>(t * N) = round_bf16<N>(V(c * sigmoid<N>(c)));
        h0 = h1;
        h1 = h2;
        h2 = current;
    } while (++t < a.rows);
    if (writes) {
        es::block_store<float, N>(a.historyAfter + channel, h0);
        es::block_store<float, N>(a.historyAfter + width + channel, h1);
        es::block_store<float, N>(a.historyAfter + 2 * width + channel, h2);
    }
    return out;
}

SYCL_ESIMD_FUNCTION inline float head_norm(es::simd<float, 128> x, float epsilon) {
    using V = es::simd<float, 32>;
    V s = V(x.select<32, 1>(0)) * V(x.select<32, 1>(0));
    s = xes::fma(V(x.select<32, 1>(32)), V(x.select<32, 1>(32)), s);
    s = xes::fma(V(x.select<32, 1>(64)), V(x.select<32, 1>(64)), s);
    s = xes::fma(V(x.select<32, 1>(96)), V(x.select<32, 1>(96)), s);
    return es::rsqrt(es::simd<float, 1>(gdn_esimd::detail::tree32(s) + epsilon))[0];
}

// Thread `thread` of value head `head`.
SYCL_ESIMD_FUNCTION inline void window(const Args& a, u32 head, u32 thread) {
    using namespace gdn_esimd::detail;
    const u32 keyHead = head >> a.shareBits, first = head * kValue + thread * ROWS;
    const bool keeper = (keyHead << a.shareBits) == head;                                  // of the heads that share a key head, the one that writes its records
    const u32 qkWidth = a.qkHeads * kKey;

    // 8 of the head's 256 query and key channels, then the own rows' value channels
    const u32 part = thread * 8, half = part / kKey, in = part % kKey;      // half 0: queries, 1: keys
    es::simd<float, 8 * kMaxRows> shared = convolve<8>(a, half * qkWidth + keyHead * kKey + in, keeper);
    es::simd<float, ROWS * kMaxRows> own = convolve<ROWS>(a, 2 * qkWidth + first, true);
    float* const stored = (half ? a.records.key : a.records.query) + keyHead * kKey + in;
    u32 row_of = 0;
    do {
        const u32 t = row_of;
        const es::simd<float, 8> x = shared.select<8, 1>(t * 8);
        es::slm_block_store<float, 8>((t * 2 * kKey + part) * 4, x);
        if (keeper) es::block_store<float, 8>(stored + t * qkWidth, x);
        es::block_store<float, ROWS>(a.records.value + t * a.valueHeads * kValue + first, es::simd<float, ROWS>(own.select<ROWS, 1>(t * ROWS)));
    } while (++row_of < a.rows);

    // the state with the previous window's accepted rows: needs nothing of this window
    V128 rowState[ROWS];
#pragma unroll
    for (u32 row = 0; row < ROWS; ++row) rowState[row] = load128(a.state + (first + row) * 128);
    if (a.pending != 0) {
        const gdn_esimd::Args old{a.qkHeads, a.valueHeads, kValue, a.pending, a.queryScale, 0, 0, false, a.before.query, a.before.key, a.before.value,
                                  a.before.decay, a.before.beta, a.before.norms, nullptr, nullptr, nullptr};
        run_tokens<true>(old, 0, a.pending, first, head, keyHead, rowState);
#pragma unroll
        for (u32 row = 0; row < ROWS; ++row) store128(a.stateAfter + (first + row) * 128, rowState[row]);
    }

    es::barrier();                                                          // the head's q and k are in local memory
    row_of = 0;
    do {
        const u32 t = row_of;
        V128 q, k;
        q.select<64, 1>(0) = es::slm_block_load<float, 64>(t * 1024);
        q.select<64, 1>(64) = es::slm_block_load<float, 64>(t * 1024 + 256);
        k.select<64, 1>(0) = es::slm_block_load<float, 64>(t * 1024 + 512);
        k.select<64, 1>(64) = es::slm_block_load<float, 64>(t * 1024 + 768);
        const float qNorm = head_norm(q, a.epsilon), kNorm = head_norm(k, a.epsilon);
        // gdn_controls. softplus: log2 * ln2 and the maximum in ONE rounding, as its code has them
        using S = es::simd<float, 1>;
        const S x = round_bf16<1>(es::block_load<float, 1>(a.controlA + t * a.valueHeads + head)) + es::block_load<float, 1>(a.controlGain + a.valueHeads + head);
        const S e = es::exp(S(-es::abs(x)));
        const S softplus = xes::fma(S(es::log2(S(e + 1.0f))), S(0.69314718f), S(es::max<float>(x, S(0.0f))));
        const S decay = softplus * S(-es::exp(S(es::block_load<float, 1>(a.controlGain + head))));
        const S beta = sigmoid<1>(round_bf16<1>(es::block_load<float, 1>(a.controlB + t * a.valueHeads + head)));
        if (thread == 0) {
            es::block_store<float, 1>(a.records.decay + t * a.valueHeads + head, decay);
            es::block_store<float, 1>(a.records.beta + t * a.valueHeads + head, beta);
            if (keeper) {
                es::block_store<float, 1>(a.records.norms + t * 2 * a.qkHeads + keyHead, S(qNorm));
                es::block_store<float, 1>(a.records.norms + t * 2 * a.qkHeads + a.qkHeads + keyHead, S(kNorm));
            }
        }
        const float alpha = es::exp(decay)[0];
        es::simd<u32, ROWS> bits = token_rows<false>(q, k, es::simd<float, ROWS>(own.select<ROWS, 1>(t * ROWS)), qNorm, kNorm, alpha, float(beta[0]), a.queryScale, rowState);
        es::block_store<float, ROWS>(a.output + t * a.valueHeads * kValue + first, es::simd<float, ROWS>(bits.template bit_cast_view<float>()));
    } while (++row_of < a.rows);
}

inline void check(const Args& a) {
    if (a.rows < 1 || a.rows > kMaxRows || a.pending > kMaxRows || !a.qkHeads || a.shareBits > 5 || a.valueHeads != a.qkHeads << a.shareBits) throw std::invalid_argument("gdn window: shape");
    const std::size_t bytes = std::size_t(3) * channels(a) * 4;
    const auto from = reinterpret_cast<std::uintptr_t>(a.history), to = reinterpret_cast<std::uintptr_t>(a.historyAfter);
    if (from < to + bytes && to < from + bytes) throw std::invalid_argument("gdn window: the history behind the window needs a place of its own");
}

void launch(sycl::queue& queue, const Args& a);                              // kernels/gdn_window.cpp

}  // namespace gdn_window
