// HyperConnection kernels on the XMX engines that are specific to the SYCL engine (hc-gdn track).
//
//   hcf_project_xmx_pf   hcf_project_xmx (hcdense_xmx.cpp) for one to eight SQ8 rows of a decode or verification step:
//                        - the activation operands are built on whole register blocks (the per-row conversions of the bf16
//                          activations were more than half of the kernel on the B70); for one row, a block load a step and a
//                          DPAS repeat count of one;
//                        - the order of the loads is fixed (keep_order): the first two steps' operands, the conversion of step 0,
//                          the other steps' operands. Left to itself the compiler places them otherwise, 0.1-0.2 us a site slower;
//                        - each thread ends with block prefetches of the up-mix's weights (the kernel that follows)
//                          (SHIFTER_HC_PF=0: hcf_project_xmx).
//
//   hcf_up_mix_xmx_v     hcf_up_mix_xmx for one to eight rows of a consistent step: the rank operands converted over blocks, and
//                        for one row no tiles through local memory and a DPAS repeat count of one.
//
// The arithmetic (DPAS tiles, k order, the order of the sums, rounding points) is that of the hcdense_xmx.cpp kernels, so the
// results have the same bits. Everything else goes to them.
#include "../native/pass/linked.h"
#include "hcdense_access.h"
#include "hcdense_common.h"
#include "shifter/native/host/sycl_overrides.h"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdlib>

using namespace hcd;
namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using sycl::half;

namespace {

constexpr u32 HC_W = 2048, HC_S = 4, HC_K = 8192, HC_RANK = 256;
constexpr auto WEIGHT_HINTS = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>};

using VU = es::simd<u32, 16>;
using VF = es::simd<float, 16>;
using VH = es::simd<half, 16>;

SYCL_ESIMD_FUNCTION inline VF vf(VU bits) { return bits.template bit_cast_view<float>(); }
SYCL_ESIMD_FUNCTION inline VU vu(VF value) { return value.template bit_cast_view<u32>(); }
SYCL_ESIMD_FUNCTION inline VU pick(const es::simd_mask<16>& mask, VU a, VU b) {
    b.merge(a, mask);
    return b;
}

// fp32 -> fp16 as the original's half(x) on the graphics driver: round to nearest even, fp16 subnormals flushed to signed zero.
SYCL_ESIMD_FUNCTION inline VH to_half(const VF& x) {
    VH h = x;
    es::simd<std::uint16_t, 16> bits = h.template bit_cast_view<std::uint16_t>();
    const es::simd_mask<16> tiny = (bits & 0x7c00u) == 0;
    bits.merge(es::simd<std::uint16_t, 16>(bits & 0x8000u), tiny);
    return bits.template bit_cast_view<half>();
}
SYCL_ESIMD_FUNCTION inline VF round_bf16_v(const VF& x) {
    const VU bits = vu(x);
    return vf((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
SYCL_ESIMD_FUNCTION inline VF sigmoid_v(const VF& x) {
    const VF one(1.0f);
    return one / (one + es::exp(VF(-x)));
}

// row_scale of hcdense_common.h for 16 rows (the bf16 at byte 2 * row of the table) in two parts: the load, then the conversion
SYCL_ESIMD_FUNCTION inline VU row_scale_words(const std::byte* scales, const VU& row, const es::simd_mask<16>& active) {
    return es::gather<u32, 16>(reinterpret_cast<const u32*>(scales), VU((row >> 1) * 4u), active);
}
SYCL_ESIMD_FUNCTION inline VF row_scale_of(const VU& word, const VU& row) {
    const es::simd_mask<16> odd = (row & 1u) != 0;
    VU half_word = word & 0xffffu;
    half_word.merge(VU(word >> 16), odd);
    return vf(half_word << 16);
}
SYCL_ESIMD_FUNCTION inline VF row_scale_v(const std::byte* scales, const VU& row, const es::simd_mask<16>& active) {
    return row_scale_of(row_scale_words(scales, row, active), row);
}
// The compiler moves no memory access across this point; it makes no instruction (fence mask "software barrier").
SYCL_ESIMD_FUNCTION inline void keep_order() { es::fence<std::uint8_t(0x80)>(); }
// B fragment of int8 codes: raw holds four dword registers (register q lane l = codes 4q..4q+3 of row l); B[k][lane] = code k.
SYCL_ESIMD_FUNCTION inline es::simd<half, 256> int8_b(es::simd<u32, 64> raw) {
    es::simd<std::int8_t, 256> bytes = raw.template bit_cast_view<std::int8_t>();
    es::simd<half, 256> b;
#pragma unroll
    for (u32 q = 0; q < 4; ++q)
#pragma unroll
        for (u32 s = 0; s < 2; ++s)
#pragma unroll
            for (u32 e = 0; e < 2; ++e) {
                es::simd<std::int8_t, 16> codes = bytes.template select<16, 4>(q * 64 + 2 * s + e);
                VH h = codes;
                b.template select<16, 2>((2 * q + s) * 32 + e) = h;
            }
    return b;
}

// The bf16 pairs of the two A tiles (2 x 8 rows of 16) of a step in one gather; dword e of row m of tile j at [e * 16 + j * 8 + m].
// PAST_L1: for a linked consumer, whose activations another launch has just written.
template<bool PAST_L1 = false>
SYCL_ESIMD_FUNCTION inline es::simd<u32, 128> load_bf16_step(const u32* x, u32 pair_stride, u32 last, u32 first_pair) {
    const VU lane(0, 1);
    const VU m = lane & 7u;
    const VU row = pick(m < last, m, VU(last));
    const VU at((row * pair_stride + first_pair + (lane >> 3) * 8u) * 4u);
    if constexpr (PAST_L1)
        return es::gather<u32, 128, 8>(x, at, es::simd_mask<16>(true),
                                       es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>});
    else
        return es::gather<u32, 128, 8>(x, at);
}

// ---- the same operands made on whole register blocks (one conversion over a block instead of one a row: the elements, their
// rounding and their places are those of a_of_bf16_step and int8_b) -----------------------------------------------------------
// fp32 -> fp16 as to_half above, over a block
template<int N>
SYCL_ESIMD_FUNCTION inline es::simd<half, N> to_half_block(es::simd<float, N> x) {
    es::simd<half, N> h = x;
    es::simd<std::uint16_t, N> bits = h.template bit_cast_view<std::uint16_t>();
    es::simd<std::uint16_t, N> sign = bits & 0x8000u;
    bits.merge(sign, es::simd_mask<N>((bits & 0x7c00u) == 0));
    es::simd<half, N> out = bits.template bit_cast_view<half>();
    return out;
}
// two bf16 a dword -> two fp16 in the same places
template<int N>
SYCL_ESIMD_FUNCTION inline es::simd<half, 2 * N> half_of_bf16_pairs(es::simd<u32, N> pairs) {
    es::simd<std::uint16_t, 2 * N> codes = pairs.template bit_cast_view<std::uint16_t>();
    es::simd<u32, 2 * N> wide = codes;
    wide <<= 16;
    return to_half_block<2 * N>(es::simd<float, 2 * N>(wide.template bit_cast_view<float>()));
}

// ---- read-ahead into L2 (nothing waits for it) -------------------------------------------------------------------------------
const bool hc_pf = [] {
    const shifter::host::SyclOverrides options;
    const char* v = options.sycl_hc_pf.get();
    return !v || std::atoi(v) != 0;
}();
constexpr u32 CHUNK = 512;   // one block prefetch message

struct Region { const std::byte* first; u32 chunks; };
// The last `bytes` of a weight binding: the host binds a bank from its start to the end of this mixer's rows.
inline Region binding_tail(const shifter_sycl::Dispatch& d, int index, std::uint64_t bytes) {
    const auto& v = d.bindings[index];
    if (!hc_pf || !v.base || v.range < bytes) return {nullptr, 0};
    const std::byte* first = v.as<const std::byte>() + (v.range - bytes);
    if (reinterpret_cast<std::uintptr_t>(first) % 8 != 0) return {nullptr, 0};
    return {first, u32(bytes / CHUNK)};
}
// The chunks of a region, spread over `threads` hardware threads (every address lies inside the binding).
SYCL_ESIMD_FUNCTION inline void prefetch_chunks(const Region& r, u32 thread, u32 threads) {
    constexpr auto L2 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>,
                                       es::alignment<8>};
    for (u32 c = thread; c < r.chunks; c += threads)
        es::prefetch<std::uint64_t, CHUNK / 8>(reinterpret_cast<const std::uint64_t*>(r.first + std::size_t(c) * CHUNK), 0, L2);
}

struct ProjectArgs { u32 tokens, downRowOffset, injRowOffset, consistent; };

// project_xmx<64> of hcdense_xmx.cpp (BITS 8), one to eight rows, plus the read-ahead of the up-mix weights: each thread ends
// with block prefetches of its share, behind its DPAS chain (its own weights have arrived by then).
// LINKED (native/pass/linked.h): waits, then signals. In front of the wait: ALL weights (2 KB a thread) and the row scales, into the registers they are used
// from, in every thread, the one that polls too (that costs nothing, 13 of the same notes; a second set of the loads behind the wait would take the
// compiler's tokens from the first). As Radiance's hc_read_g_down_kernel (r4d_hc_bf16.hip:2710). In a bench of this shape behind a 1.5 / 3.5 us producer (notes-chain-early.md, 14): 512 B a thread early gains
// 0.34 / 0.16 us a pair against in order, all 2 KB 0.74 / 1.37, a prefetch into L2 -0.43 / +0.91. The activations are another launch's output and are read
// behind the wait, past L1. AHEAD false (Link::kBehind): the weights behind the wait, for comparison. Nothing is read ahead for an up-mix that asks for its
// weights itself (Link::kNextAsks): those messages would only stand in front of this launch's epilogue and signal.
template<bool ONE, bool LINKED = false, bool STAMPED = false, bool AHEAD = true>
void project_xmx_pf(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 P_SPLITS = 64, P_STEPS = HC_K / (P_SPLITS * 32), BITS = 8;
    const auto args = d.constants<ProjectArgs>();
    const std::byte* downWeights = d.binding<const std::byte>(0);
    const std::byte* downScales = d.binding<const std::byte>(1);
    const std::byte* injWeights = d.binding<const std::byte>(2);
    const std::byte* injScales = d.binding<const std::byte>(3);
    const u32* rotDown = d.binding<const u32>(4);
    const u32* rotInj = d.binding<const u32>(5);
    float* rankOut = d.binding<float>(6);
    float* gatesOut = d.binding<float>(7);
    // the up-mix's cold weights: 4 streams x 2,048 SQ8 rows of 256 bytes
    const Region up = binding_tail(d, 9, std::uint64_t(HC_S) * HC_W * HC_RANK);
    const u32 threads = d.groups.x * d.groups.y * d.groups.z * P_SPLITS;
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    queue.parallel_for(shifter_sycl::range(d.groups, P_SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<P_SPLITS * 512>();
        const u32 gx = u32(it.get_group(2)), split = u32(it.get_local_id(2));
        shifter_sycl::chain::Clocked<STAMPED> clock;
        clock.start();
        const auto body = [&]() SYCL_ESIMD_FUNCTION {
        const bool injection = gx == 16;
        const VU lane(0, 1);
        const VU row = injection ? pick(lane < 4u, lane, VU(0)) : VU(gx * 16 + lane);
        const VU rowBase = VU((injection ? args.injRowOffset + row : args.downRowOffset + row) * (HC_K / 8 * BITS));
        const std::byte* weights = injection ? injWeights : downWeights;
        const u32* rot = injection ? rotInj : rotDown;
        const u32 last = args.tokens - 1;
        const VU scaleRow = injection ? VU(args.injRowOffset + lane) : VU(args.downRowOffset + gx * 16 + lane);
        VU scaleWords;
        const auto load_scales = [&]() SYCL_ESIMD_FUNCTION {
            scaleWords = row_scale_words(injection ? injScales : downScales, scaleRow,
                                         injection ? es::simd_mask<16>(lane < 4u) : es::simd_mask<16>(true));
        };
        // two weight tiles (32 bytes of each row) a step, four steps; the activations of a step are 32 columns a row (for one row
        // 16 bf16 pairs in one block load and a DPAS repeat count of one: the same rows in the same order)
        constexpr u32 REPEAT = ONE ? 1 : 8, PAIRS = 16 * REPEAT;
        const u32* rows32 = reinterpret_cast<const u32*>(weights);
        es::simd<u32, PAIRS> rows[P_STEPS];
        es::simd<u32, 128> raw[P_STEPS];
        const auto load_rows = [&](u32 i) SYCL_ESIMD_FUNCTION {
            const u32 pair = ((split + i * P_SPLITS) * 32) / 2;
            if constexpr (ONE && LINKED) rows[i] = es::block_load<u32, 16>(rot + pair, es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                               es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>});
            else if constexpr (ONE) rows[i] = es::block_load<u32, 16>(rot + pair);
            else rows[i] = load_bf16_step<LINKED>(rot, HC_K / 2, last, pair);
        };
        const auto load_weights = [&](u32 i) SYCL_ESIMD_FUNCTION {
            raw[i] = es::gather<u32, 128, 8>(rows32, VU(rowBase + (split + i * P_SPLITS) * (4 * BITS)), es::simd_mask<16>(true), WEIGHT_HINTS);
        };
        const auto halves_of = [&](u32 i) SYCL_ESIMD_FUNCTION -> es::simd<half, 2 * PAIRS> {
            if constexpr (ONE) return half_of_bf16_pairs<16>(rows[i]);
            else {
                es::simd<u32, 128> pairs;   // [tile][row][pair]
#pragma unroll
                for (u32 j = 0; j < 2; ++j)
#pragma unroll
                    for (u32 m = 0; m < 8; ++m) pairs.template select<8, 1>(j * 64 + m * 8) = rows[i].template select<8, 16>(j * 8 + m);
                return half_of_bf16_pairs<128>(pairs);
            }
        };
        es::simd<float, PAIRS> out(0.0f);
        const auto step = [&](u32 i, es::simd<half, 2 * PAIRS>& a) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (u32 j = 0; j < 2; ++j)
                out = xmx::dpas<8, REPEAT, float>(out, int8_b(raw[i].template select<64, 1>(j * 64)), es::simd<half, PAIRS>(a.template select<PAIRS, 1>(j * PAIRS)));
        };
        static_assert(P_STEPS == 4);
        if constexpr (LINKED) {
            bool there = true;
            if constexpr (!AHEAD) there = shifter_sycl::chain::enter(link, split, 0);
            keep_order();
#pragma unroll
            for (u32 i = 0; i < P_STEPS; ++i) load_weights(i);
            load_scales();
            keep_order();
            if constexpr (AHEAD) there = shifter_sycl::chain::enter(link, split, 0);
            if (!there) {                                           // no load stays in flight at the end of a thread
#pragma unroll
                for (u32 i = 0; i < P_STEPS; ++i) sycl::ext::intel::experimental::esimd::wait(raw[i]);
                sycl::ext::intel::experimental::esimd::wait(scaleWords);
                return;
            }
            clock.ready();
            keep_order();
#pragma unroll
            for (u32 i = 0; i < P_STEPS; ++i) load_rows(i);
        } else {
            load_scales();
            load_rows(0);
            keep_order();
            load_weights(0);
            keep_order();
            load_rows(1);
            keep_order();
            load_weights(1);
        }
        keep_order();
        es::simd<half, 2 * PAIRS> a = halves_of(0);
        if constexpr (!LINKED) {
            keep_order();
            load_rows(2);
            keep_order();
            load_rows(3);
            keep_order();
            load_weights(2);
            load_weights(3);
            keep_order();
        }
        step(0, a);
#pragma unroll
        for (u32 i = 1; i < P_STEPS; ++i) { a = halves_of(i); step(i, a); }
        es::simd<float, 128> acc(0.0f);
        acc.template select<PAIRS, 1>(0) = out;
        // behind the DPAS chain: this thread's own weights have arrived by now
        if (!LINKED || !(link.chunk & shifter_sycl::chain::Link::kNextAsks)) prefetch_chunks(up, gx * P_SPLITS + split, threads);
        es::slm_block_store<float, 128>(split * 512, acc);
        es::barrier();
        const VF scale = row_scale_of(scaleWords, scaleRow);
        sycl::ext::intel::experimental::esimd::wait(scaleWords);      // in every thread: none ends with the load outstanding
        if (split < 8) {
            const u32 token = split;
            if (token < args.tokens) {
                VF total(0.0f);
#pragma unroll
                for (u32 s = 0; s < P_SPLITS; ++s) total += es::slm_block_load<float, 16>(s * 512 + token * 64);
                if (injection) {
                    const es::simd_mask<16> active = lane < 4u;
                    const VF v = total * scale;
                    es::scatter(gatesOut, VU((token * HC_S + lane) * 4u), v, active);
                } else {
                    const VF v = total * scale;
                    const VF a = round_bf16_v(round_bf16_v(v) / VF(float(HC_S)));
                    es::block_store<float, 16>(rankOut + token * HC_RANK + gx * 16, round_bf16_v(a * sigmoid_v(a)));
                }
            }
        }
        };
        body();
        if constexpr (LINKED) shifter_sycl::chain::signal(link, split);
        clock.stamp(link, gx, split);
    });
}

// ---- the up-mix (hcf_up_mix_xmx of hcdense_xmx.cpp, BITS 8, one tile of rows) --------------------------------------------------
struct UpMixArgs { u32 tokens, rowOffset, consistent; };
// ONE: one row. The rank vector converted once by each thread and a DPAS repeat count of one; no tiles through local memory.
template<bool ONE>
void up_mix_fast(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<UpMixArgs>();
    const std::byte* upWeights = d.binding<const std::byte>(0);
    const std::byte* upScales = d.binding<const std::byte>(1);
    const float* rank = d.binding<const float>(2);
    const float* normalized = d.binding<const float>(3);
    float* hidden = d.binding<float>(4);
    queue.parallel_for(shifter_sycl::range(d.groups, HC_S), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        // SLM: the 16 A tiles (256 bytes each, the same for the four streams) then the four streams' logits
        constexpr u32 TILES = HC_RANK / 16, LOGITS = TILES * 256, OWN = TILES / HC_S;
        es::slm_init<LOGITS + HC_S * 512>();
        const u32 stream = u32(it.get_local_id(2));
        const u32 c0 = u32(it.get_group(2)) * 16;
        const VU lane(0, 1);
        const VU rowBase = VU((args.rowOffset + stream * HC_W + c0 + lane) * HC_RANK);
        const u32 last = args.tokens - 1;
        const u32* rows32 = reinterpret_cast<const u32*>(upWeights);
        const auto load_stream = [&](u32 token, u32 s) SYCL_ESIMD_FUNCTION {
            return es::block_load<float, 16>(normalized + (token * HC_S + s) * HC_W + c0);
        };
        const auto scale_of = [&](u32 s) SYCL_ESIMD_FUNCTION {
            return row_scale_v(upScales, VU(args.rowOffset + s * HC_W + c0 + lane), es::simd_mask<16>(true));
        };
        es::simd<u32, 128> raw[8];
        const auto load_weights = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (u32 g = 0; g < 8; ++g) raw[g] = es::gather<u32, 128, 8>(rows32, VU(rowBase + g * 32), es::simd_mask<16>(true), WEIGHT_HINTS);
        };
        if constexpr (ONE) {
            es::simd<float, 256> x;
#pragma unroll
            for (u32 i = 0; i < 4; ++i) x.template select<64, 1>(i * 64) = es::block_load<float, 64>(rank + i * 64);
            load_weights();
            es::simd<half, 256> a;
            a.template select<128, 1>(0) = to_half_block<128>(es::simd<float, 128>(x.template select<128, 1>(0)));
            a.template select<128, 1>(128) = to_half_block<128>(es::simd<float, 128>(x.template select<128, 1>(128)));
            es::simd<float, 16> acc(0.0f);
#pragma unroll
            for (u32 g = 0; g < 8; ++g)
#pragma unroll
                for (u32 j = 0; j < 2; ++j)
                    acc = xmx::dpas<8, 1, float>(acc, int8_b(raw[g].template select<64, 1>(j * 64)),
                                                 es::simd<half, 16>(a.template select<16, 1>((g * 2 + j) * 16)));
            es::slm_block_store<float, 16>(LOGITS + stream * 64, acc);
            es::barrier();
            if (stream == 0) {
                VF sum(0.0f);
#pragma unroll
                for (u32 s = 0; s < HC_S; ++s) {
                    const VF logit = es::slm_block_load<float, 16>(LOGITS + s * 64) * scale_of(s);
                    const VF weight = round_bf16_v(sigmoid_v(round_bf16_v(logit)));
                    sum += round_bf16_v(weight * load_stream(0, s));
                }
                es::block_store<float, 16>(hidden + c0, round_bf16_v(sum / VF(float(HC_S))));
            }
        } else {
            // the rank rows of this thread's A tiles (hot, so asked for first), one block load a row and tile
            es::simd<float, 128> tiles[OWN];
#pragma unroll
            for (u32 j = 0; j < OWN; ++j) {
                tiles[j] = 0.0f;
#pragma unroll
                for (u32 m = 0; m < 8; ++m)
                    if (m <= last) tiles[j].template select<16, 1>(m * 16) = es::block_load<float, 16>(rank + m * HC_RANK + (stream + j * HC_S) * 16);
            }
            load_weights();
            // the epilogue's row scales and streams behind the weights, before the barrier
            VF scale[HC_S], xin[2][HC_S];
#pragma unroll
            for (u32 s = 0; s < HC_S; ++s) scale[s] = scale_of(s);
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const u32 token = stream + 4 * j;
#pragma unroll
                for (u32 s = 0; s < HC_S; ++s) xin[j][s] = token < args.tokens ? load_stream(token, s) : VF(0.0f);
            }
#pragma unroll
            for (u32 j = 0; j < OWN; ++j) es::slm_block_store<half, 128>((stream + j * HC_S) * 256, to_half_block<128>(tiles[j]));
            es::barrier();
            es::simd<float, 128> acc(0.0f);
#pragma unroll
            for (u32 g = 0; g < 8; ++g)
#pragma unroll
                for (u32 j = 0; j < 2; ++j)
                    acc = xmx::dpas<8, 8, float>(acc, int8_b(raw[g].template select<64, 1>(j * 64)),
                                                 es::slm_block_load<half, 128>((g * 2 + j) * 256));
            es::slm_block_store<float, 128>(LOGITS + stream * 512, acc);
            es::barrier();
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const u32 token = stream + 4 * j;
                if (token < args.tokens) {
                    VF sum(0.0f);
#pragma unroll
                    for (u32 s = 0; s < HC_S; ++s) {
                        const VF logit = es::slm_block_load<float, 16>(LOGITS + s * 512 + (token & 7u) * 64) * scale[s];
                        const VF weight = round_bf16_v(sigmoid_v(round_bf16_v(logit)));
                        sum += round_bf16_v(weight * xin[j][s]);
                    }
                    es::block_store<float, 16>(hidden + token * HC_W + c0, round_bf16_v(sum / VF(float(HC_S))));
                }
            }
        }
    });
}

// The up-mix as a linked launch (native/pass/linked.h): waits, then signals. The numbers and the order of the sums are up_mix_fast's, the work is cut otherwise:
// - a group is UP_BLOCKS column blocks of the ordinary kernel, a thread one stream of one block: a quarter as many groups poll and count on the link words.
// - in front of the wait a thread asks for ALL it reads that no launch of the pass wrote: its 16 weight rows (4 KB; 2.1 MB a launch) and their scales, into
//   the registers they are used from. As Radiance's hc_up_w_kernel (r4d_hc_bf16.hip:3165).
// - behind it, past L1, it asks for one rank tile and for its own stream's normalized residual, a message each: with the nine in front 11 of a thread's 16
//   tokens. With a message a row the compiler gave the wait's own barrier the tokens of weights in flight, and it stood until they were back.
// - it makes its stream's part of the sum itself and hands it over as bf16, to which it is rounded anyway: 4 KB of local memory a group. The driver gives a
//   launch of one group a core at most 16 KB there: with the 12 KB of before only 15 of the 32 groups started beside the projection (ledger.h: beside),
//   the others at its end.
// AHEAD false (Link::kBehind): the weights behind the wait. The projection in front then reads them ahead into L2. For comparison: both launches start
// together, and what this one asks for early it takes from the bandwidth of the one it waits for.
constexpr u32 UP_BLOCKS = 4, UP_THREADS = HC_S * UP_BLOCKS, UP_SLM = 4096;
inline bool up_mix_links(const shifter_sycl::Groups& g) { return g.x % UP_BLOCKS == 0 && g.y == 1 && g.z == 1; }

template<int N>
SYCL_ESIMD_FUNCTION inline es::simd<float, N> round_bf16_block(es::simd<float, N> x) {
    const es::simd<u32, N> bits = x.template bit_cast_view<u32>();
    es::simd<u32, N> rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return rounded.template bit_cast_view<float>();
}
// 16 floats of each of `rows` (at most ROWS) rows, `pitch` bytes apart, in one message, past L1. It reads nothing behind the last row.
template<u32 ROWS>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16 * ROWS> produced_rows(const float* from, u32 rows, u32 pitch) {
    const auto at = reinterpret_cast<std::uintptr_t>(from);        // the message wants a base of whole lines
    return es::load_2d<float, 16, ROWS>(reinterpret_cast<const float*>(at & ~std::uintptr_t(63)), 127u, rows - 1, pitch - 1, int(at & 63) / 4, 0, WEIGHT_HINTS);
}

// ROWS 1, 4 or 8: one, up to four, up to eight rows. LINKED false: the same kernel without the wait and the signal, the plain
// launch of such a step (its loads of the rank tile and the residual, one message each, are faster than up_mix_fast's).
template<u32 ROWS, bool AHEAD = true, bool STAMPED = false, bool LINKED = true>
void up_mix_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    static_assert(UP_THREADS == HC_RANK / 16);
    // local memory: the 16 A tiles, the same for the four streams, then a part a thread. For eight rows the parts take the place of the tiles.
    constexpr u32 N = 16 * ROWS, TILE = ROWS * 32, PART = N * 2, PARTS = ROWS == 4 ? UP_THREADS * TILE : 0;
    static_assert(PARTS + UP_THREADS * PART <= UP_SLM && UP_THREADS * TILE <= UP_SLM);
    const auto args = d.constants<UpMixArgs>();
    const std::byte* upWeights = d.binding<const std::byte>(0);
    const std::byte* upScales = d.binding<const std::byte>(1);
    const float* rank = d.binding<const float>(2);
    const float* normalized = d.binding<const float>(3);
    float* hidden = d.binding<float>(4);
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    queue.parallel_for(shifter_sycl::range(shifter_sycl::Groups{d.groups.x / UP_BLOCKS, 1, 1}, UP_THREADS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<UP_SLM>();
        shifter_sycl::chain::Clocked<STAMPED> clock;
        clock.start();
        const u32 group = u32(it.get_group(2)), thread = u32(it.get_local_id(2)), stream = thread % HC_S, block = thread / HC_S;
        const u32 c0 = (group * UP_BLOCKS + block) * 16;
        const VU lane(0, 1), row(args.rowOffset + stream * HC_W + c0 + lane), rowBase(row * HC_RANK);
        bool there = true;
        if constexpr (LINKED && !AHEAD) there = shifter_sycl::chain::enter(link, thread, 0);
        keep_order();
        es::simd<u32, 128> raw[8];
#pragma unroll
        for (u32 g = 0; g < 8; ++g)
            raw[g] = es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(upWeights), VU(rowBase + g * 32), es::simd_mask<16>(true), WEIGHT_HINTS);
        VU scaleWords = row_scale_words(upScales, row, es::simd_mask<16>(true));
        keep_order();
        if constexpr (LINKED && AHEAD) there = shifter_sycl::chain::enter(link, thread, 0);
        if (!there) {                                           // nothing is written; the count stays whole; no thread ends with a load outstanding
#pragma unroll
            for (u32 g = 0; g < 8; ++g) sycl::ext::intel::experimental::esimd::wait(raw[g]);
            sycl::ext::intel::experimental::esimd::wait(scaleWords);
        } else {
            clock.ready();
            keep_order();
            es::simd<float, N> x, acc(0.0f);                    // x: this thread's stream
            if constexpr (ROWS == 1) {
                constexpr auto past_l1 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
                es::simd<float, 256> r;
#pragma unroll
                for (u32 i = 0; i < 4; ++i) r.template select<64, 1>(i * 64) = es::block_load<float, 64>(rank + i * 64, past_l1);
                x = es::block_load<float, 16>(normalized + stream * HC_W + c0, past_l1);
                es::simd<half, 256> a;
                a.template select<128, 1>(0) = to_half_block<128>(es::simd<float, 128>(r.template select<128, 1>(0)));
                a.template select<128, 1>(128) = to_half_block<128>(es::simd<float, 128>(r.template select<128, 1>(128)));
#pragma unroll
                for (u32 g = 0; g < 8; ++g)
#pragma unroll
                    for (u32 j = 0; j < 2; ++j)
                        acc = xmx::dpas<8, 1, float>(acc, int8_b(raw[g].template select<64, 1>(j * 64)),
                                                     es::simd<half, 16>(a.template select<16, 1>((g * 2 + j) * 16)));
            } else {
                es::simd<float, N> tile = produced_rows<ROWS>(rank + thread * 16, args.tokens, HC_RANK * 4);
                x = produced_rows<ROWS>(normalized + stream * HC_W + c0, args.tokens, HC_S * HC_W * 4);
                es::slm_block_store<half, N>(thread * TILE, to_half_block<N>(tile));
                es::barrier();
#pragma unroll
                for (u32 g = 0; g < 8; ++g)
#pragma unroll
                    for (u32 j = 0; j < 2; ++j)
                        acc = xmx::dpas<8, ROWS, float>(acc, int8_b(raw[g].template select<64, 1>(j * 64)),
                                                        es::slm_block_load<half, N>((g * 2 + j) * TILE));
                if constexpr (ROWS == 8) es::barrier();         // every thread has read all tiles
            }
            const VF scale = row_scale_of(scaleWords, row);
            const es::simd<float, N> one(1.0f), logit = round_bf16_block<N>(acc * scale.template replicate<ROWS>());
            const es::simd<float, N> weight = round_bf16_block<N>(one / (one + es::exp(es::simd<float, N>(-logit))));
            es::simd<float, N> product = round_bf16_block<N>(weight * x);
            es::simd<std::uint16_t, N> part = product.template bit_cast_view<std::uint16_t>().template select<N, 2>(1);
            es::slm_block_store<u32, N / 2>(PARTS + thread * PART, part.template bit_cast_view<u32>().read());
            es::barrier();
#pragma unroll
            for (u32 token = stream; token < ROWS; token += HC_S)
                if (token < args.tokens) {
                    VF sum(0.0f);
#pragma unroll
                    for (u32 s = 0; s < HC_S; ++s) {
                        es::simd<u32, 8> words = es::slm_block_load<u32, 8>(PARTS + (block * HC_S + s) * PART + token * 32);
                        VU bits = words.template bit_cast_view<std::uint16_t>();
                        sum += vf(bits << 16);
                    }
                    es::block_store<float, 16>(hidden + token * HC_W + c0, round_bf16_v(sum / VF(float(HC_S))));
                }
        }
        if constexpr (LINKED) shifter_sycl::chain::signal(link, thread);
        clock.stamp(link, group, thread);
    });
}
template<bool AHEAD, bool STAMPED, bool LINKED = true> void up_mix_rows(sycl::queue& queue, const shifter_sycl::Dispatch& d, u32 tokens) {
    if (tokens == 1) up_mix_linked<1, AHEAD, STAMPED, LINKED>(queue, d);
    else if (tokens <= 4) up_mix_linked<4, AHEAD, STAMPED, LINKED>(queue, d);
    else up_mix_linked<8, AHEAD, STAMPED, LINKED>(queue, d);
}
// SHIFTER_B70_UP_PLAIN=0: unlinked launches run up_mix_fast as before.
inline bool up_plain_blocks() {
    static const bool on = [] { const char* v = shifter::host::sycl_diagnostics.up_plain.get(); return !v || std::atoi(v) != 0; }();
    return on;
}

}  // namespace

// hcf_up_mix_xmx for one to eight rows of a verification step; the narrow speculative case and wider passes stay with it.
SHIFTER_SYCL_KERNEL(hcf_up_mix_xmx_v) {
    static const shifter_sycl::Kernel plain = shifter_sycl::find("hcf_up_mix_xmx");
    const auto args = d.constants<UpMixArgs>();
    if (args.tokens > 8 || (!args.consistent && args.tokens <= 4)) { plain(queue, d); return; }
    if (d.link && d.link->counted() && up_mix_links(d.groups)) {
        const bool behind = d.link->chunk & shifter_sycl::chain::Link::kBehind;
        if (d.link->stamps) behind ? up_mix_rows<false, true>(queue, d, args.tokens) : up_mix_rows<true, true>(queue, d, args.tokens);
        else behind ? up_mix_rows<false, false>(queue, d, args.tokens) : up_mix_rows<true, false>(queue, d, args.tokens);
    }
    else if (up_plain_blocks() && up_mix_links(d.groups)) up_mix_rows<true, false, false>(queue, d, args.tokens);
    else if (args.tokens == 1) up_mix_fast<true>(queue, d);
    else up_mix_fast<false>(queue, d);
}
static const shifter_sycl::RegisterLinkUse up_mix_xmx_v_link{"hcf_up_mix_xmx_v", [](const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<UpMixArgs>();
    if (args.tokens > 8 || (!args.consistent && args.tokens <= 4) || !up_mix_links(d.groups)) return shifter_sycl::LinkUse{};
    const u32 groups = d.groups.x / UP_BLOCKS;
    return shifter_sycl::LinkUse{groups, true, groups * UP_THREADS * 16 * HC_RANK, UP_THREADS, UP_SLM, 128, groups};
}};

// Read once: the link's description is asked for at every launch of a planned pass, and reading the overrides takes about 9 us.
static u32 project_split_max() {
    static const u32 split_max = [] {
        const shifter::host::SyclOverrides options;
        const char* v = options.sycl_hcf_split_max.get();
        return v ? u32(std::atoi(v)) : 4u;
    }();
    return split_max;
}
SHIFTER_SYCL_KERNEL(hcf_project_xmx_pf) {
    static const shifter_sycl::Kernel plain = shifter_sycl::find("hcf_project_xmx");
    const u32 split_max = project_split_max();
    const auto args = d.constants<ProjectArgs>();
    // the wave kernels of the narrow speculative case and the wide passes stay with hcf_project_xmx
    if (!hc_pf || args.tokens > 8 || (!args.consistent && args.tokens <= split_max)) { plain(queue, d); return; }
    if (d.link && d.link->counted()) {
        const bool stamps = d.link->stamps, behind = d.link->chunk & shifter_sycl::chain::Link::kBehind;
        if (stamps && args.tokens == 1) throw std::invalid_argument("no projection with stamps for one row: the check of its loads in flight is open");
        if (stamps) behind ? project_xmx_pf<false, true, true, false>(queue, d) : project_xmx_pf<false, true, true>(queue, d);
        else if (args.tokens == 1) behind ? project_xmx_pf<true, true, false, false>(queue, d) : project_xmx_pf<true, true>(queue, d);
        else behind ? project_xmx_pf<false, true, false, false>(queue, d) : project_xmx_pf<false, true>(queue, d);
    }
    else if (args.tokens == 1) project_xmx_pf<true>(queue, d);
    else project_xmx_pf<false>(queue, d);
}
static const shifter_sycl::RegisterLinkUse project_xmx_pf_link{"hcf_project_xmx_pf", [](const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<ProjectArgs>();
    const u32 split_max = project_split_max();
    if (!hc_pf || args.tokens > 8 || (!args.consistent && args.tokens <= split_max)) return shifter_sycl::LinkUse{};
    const u32 groups = d.groups.x * d.groups.y * d.groups.z;
    return shifter_sycl::LinkUse{groups, true, groups * 64 * 4 * 512, 64, 64 * 512, 128, groups};
}};

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess hcf_project_xmx_pf_access{"hcf_project_xmx_pf", &hcd::access::project};
static const shifter_sycl::RegisterAccess hcf_up_mix_xmx_v_access{"hcf_up_mix_xmx_v", &hcd::access::up_mix};
