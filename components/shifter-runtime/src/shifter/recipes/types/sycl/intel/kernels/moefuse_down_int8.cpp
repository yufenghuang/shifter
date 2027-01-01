// The routed and shared down projections and the MoE join of a pass of 1 to 8 rows, after the R9700's down_sq4_xm
// (kernels/hip/pass/row-scale/routed-down-persist.cuh; adapted from radiance, Apache-2.0, see kernels/hip/pass/NOTICE).
//
// Taken from it: the arithmetic (one INT8 scale an activation row, whole sums in INT32), one read of an expert's rows for all of its
// tokens, the units a thread asks for as it becomes free, and the weights requested before the activations are needed.
// Changed for the B70:
//   - one launch does the shared expert, the routed experts and the join. A work-group is one Xe core's 32 threads (256 registers) and
//     owns 64 output rows; 32 groups cover the 2048 rows, so every thread of the card has a place at once;
//   - the ticket, the activation codes and the sums are in the group's shared local memory;
//   - a unit is one 16-row block by 128 columns of an expert (1,152 bytes). INT32 sums are exact in any order, so a row's columns may be
//     summed by several threads (atomic adds): the last units of a group are small and its threads end together;
//   - the products are INT8 DPAS: 32 columns by sixteen rows by up to eight tokens an instruction.
#include "moefuse_down_xmx.h"
#include "moefuse_common.h"
#include "../expert_lanes.h"
#include "../native/pass/linked.h"

#include <sycl/ext/intel/esimd.hpp>

#include <stdexcept>

namespace moefuse {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using u16 = std::uint16_t;
using i8 = std::int8_t;
using bf16 = sycl::ext::oneapi::bfloat16;

#define UNIT_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline

#ifndef MOEFUSE_DOWN_THREADS
#define MOEFUSE_DOWN_NAME down_join_int8
#define MOEFUSE_DOWN_THREADS 32            // a Xe core's threads with 256 registers; moefuse_down_int8_t64.cpp: 64 with 128
#define MOEFUSE_DOWN_REGISTERS 256
#endif
constexpr int ROWS = 16, THREADS = MOEFUSE_DOWN_THREADS, GROUP_BLOCKS = 4, GROUP_ROWS = ROWS * GROUP_BLOCKS, GROUPS = D / GROUP_ROWS;
constexpr int ITERATIONS = FF / 128, UNIT_WORDS = ROWS * 18, BLOCK_WORDS = ITERATIONS * UNIT_WORDS, EXPERT_BLOCKS = D / ROWS;
constexpr int JOB_UNITS = GROUP_BLOCKS * ITERATIONS;         // units of one expert in a group
constexpr int PAIRS = 72;                                   // (token, route), route 8 = the shared expert
constexpr int S_CODES = 0, S_SUMS = S_CODES + PAIRS * int(FF), S_SCALES = S_SUMS + PAIRS * GROUP_ROWS * 4, S_TICKET = S_SCALES + PAIRS * 4;
constexpr int SLM_BYTES = S_TICKET + 32;
static_assert(GROUPS == int(kDownInt8Groups) && SLM_BYTES == int(kDownInt8Slm));
// 128 registers a thread: the first 16 threads hold the shared expert's units and no routed one; with 256 a thread begins with both
constexpr bool APART = MOEFUSE_DOWN_REGISTERS == 128;
constexpr int FIRST = APART ? JOB_UNITS : 0;                 // the thread that has routed unit 0

// The device's correctly rounded reciprocal (1.f / x alone may be off by a unit in the last place, which moves codes at ties).
UNIT_INLINE float reciprocal(float x) {
    const simd<float, 1> v = x, first = es::inv<float>(v);
    const simd<float, 1> error = 1.f - v * first;                // one fused multiply-add (ffp-contract=fast)
    return simd<float, 1>(first + first * error)[0];
}

// A unit in the lane layout of each format (moefuse_lane_formats.h): dwords(FMT) a row, 1,152 bytes for SQ4 to 2,048 for SQ8.
template<int FMT> constexpr int unit_words = ROWS * int(shifter_lanes::dwords(FMT));
#ifndef DOWN_L1
#define DOWN_L1 cached
#define DOWN_L2 cached
#endif
constexpr auto WEIGHTS = es::properties{es::cache_hint_L1<es::cache_hint::DOWN_L1>, es::cache_hint_L2<es::cache_hint::DOWN_L2>, es::alignment<4>};
template<int FMT = 4, int N>
UNIT_INLINE void load_unit(simd<u32, N>& w, const u32* from) {
    constexpr int WHOLE = unit_words<FMT> / 64;
    static_assert(N >= unit_words<FMT> && (unit_words<FMT> % 64 == 0 || unit_words<FMT> % 64 == 32));
#pragma unroll
    for (int i = 0; i < WHOLE; ++i) w.template select<64, 1>(64 * i) = es::block_load<u32, 64>(from + 64 * i, WEIGHTS);
    if constexpr (unit_words<FMT> % 64 != 0) w.template select<32, 1>(64 * WHOLE) = es::block_load<u32, 32>(from + 64 * WHOLE, WEIGHTS);
}

template<int FMT = 4, int N>
UNIT_INLINE void wait_unit(simd<u32, N>& w) {                // one message each 256 bytes; the 2D loads of `shared` begin at the same registers
#pragma unroll
    for (int i = 0; i < (unit_words<FMT> + 63) / 64; ++i) esx::wait(w.template select<16, 1>(64 * i));
    if constexpr (N == 512 && unit_words<FMT> <= 384) esx::wait(w.template select<16, 1>(384));
}

// Four stored nibbles (code + 8, one a byte) and their state bits (bit 0 = b, bit 1 = h) to the signed bytes (2 code + b) << h.
UNIT_INLINE simd<u32, 64> sq4_bytes(simd<u32, 64> nibbles, simd<u32, 64> state) {
    const simd<u32, 64> high = (state >> 1u) & 1u;
    const simd<u32, 64> bias = (128u - ((16u - (state & 1u)) << high)) * 0x01010101u;
    return ((nibbles << (high + 1u)) + bias) ^ 0x80808080u;
}

// DPAS operand of the 32 columns of step s: [field 0..7][row][4 columns]
// SQ5 and SQ6 have the codes' high bits in words of their own; the arithmetic is sq_weights of sq_codes.h.
template<int FMT = 4, int N>
UNIT_INLINE simd<i8, 512> operand(simd<u32, N>& w, int s) {
    if constexpr (FMT == 8) {                                // the bytes as they are, already [field][row]
        simd<u32, 128> plain = w.template select<128, 1>(128 * s);
        return plain.template bit_cast_view<i8>();
    } else if constexpr (FMT != 4) {
        const simd<u32, 16> states = w.template select<16, 1>((16 + s / 2) * ROWS);
        simd<u32, 128> b;
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            simd<u32, 16> codes = (simd<u32, 16>(w.template select<16, 1>((4 * s + f / 2) * ROWS)) >> u32(4 * (f & 1))) & 0x0f0f0f0fu;
            if constexpr (FMT == 5) codes |= ((simd<u32, 16>(w.template select<16, 1>((18 + s) * ROWS)) >> u32(f)) & 0x01010101u) << 4u;
            else codes |= ((simd<u32, 16>(w.template select<16, 1>((18 + 2 * s + f / 4) * ROWS)) >> u32(2 * (f & 3))) & 0x03030303u) << 4u;
            const simd<u32, 16> state = states >> u32(16 * (s & 1) + 2 * f), high = (state >> 1u) & 1u;
            const simd<u32, 16> bias = (128u - (((1u << FMT) - (state & 1u)) << high)) * 0x01010101u;
            b.template select<16, 1>(16 * f) = ((codes << (high + 1u)) + bias) ^ 0x80808080u;
        }
        return b.template bit_cast_view<i8>();
    } else {
    const simd<u32, 64> codes = w.template select<64, 1>(64 * s);
    const simd<u32, 16> states = w.template select<16, 1>((16 + s / 2) * ROWS);
    const simd<u32, 64> all = states.template replicate<4>();
    simd<u32, 64> shift;
#pragma unroll
    for (int d = 0; d < 4; ++d) shift.template select<16, 1>(16 * d) = simd<u32, 16>(16u * (s & 1) + 4u * d);
    simd<u32, 64> even = sq4_bytes(codes & 0x0f0f0f0fu, all >> shift);
    simd<u32, 64> odd = sq4_bytes((codes >> 4u) & 0x0f0f0f0fu, all >> (shift + 2u));
    simd<u32, 128> b;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        b.template select<16, 1>(32 * d) = even.template select<16, 1>(16 * d);
        b.template select<16, 1>(32 * d + 16) = odd.template select<16, 1>(16 * d);
    }
    return b.template bit_cast_view<i8>();
    }
}

UNIT_INLINE simd<float, ROWS> bf16_round(simd<float, ROWS> v) {
    simd<u32, ROWS> bits = v.template bit_cast_view<u32>();
    bits = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
    return bits.template bit_cast_view<float>();
}

UNIT_INLINE simd<float, ROWS> scale_floats(simd<u16, ROWS> half) {
    simd<u32, ROWS> bits = es::convert<u32>(half);
    bits <<= 16u;
    return bits.template bit_cast_view<float>();
}

// The stored row of a pair: the gate/up kernel's floats (ROTATE), or the rotation kernel's BF16 pairs in the first 256 words.
// what another launch of a chain wrote while this one was already there
constexpr auto PAST_L1 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
UNIT_INLINE void keep_order() { es::fence<std::uint8_t(0x80)>(); }        // the compiler moves no message across it
template<bool ROTATE, bool LINKED>
UNIT_INLINE void load_row(simd<u32, 512>& row, const u32* scratch, u32 pair) {
    constexpr int BLOCKS_OF_64 = ROTATE ? 8 : 4;
    const u32* from = scratch + (ROTATE ? SCR_ACT + pair * FF : SCR_ACTR + pair * (FF / 2));
#pragma unroll
    for (int i = 0; i < BLOCKS_OF_64; ++i) row.template select<64, 1>(64 * i) = LINKED ? es::block_load<u32, 64>(from + 64 * i, PAST_L1) : es::block_load<u32, 64>(from + 64 * i);
}

UNIT_INLINE void load_signs(simd<std::uint8_t, 512>& signs, const u32* aux, u32 base) {
    const auto* from = reinterpret_cast<const std::uint8_t*>(aux) + base;
#pragma unroll
    for (int i = 0; i < 2; ++i) signs.template select<256, 1>(256 * i) = es::block_load<std::uint8_t, 256>(from + 256 * i);
}

UNIT_INLINE simd<float, 512> widen_row(simd<u32, 512>& row) {
    simd<u32, 256> raw = row.template select<256, 1>(0);
    const simd<u16, 512> half = raw.template bit_cast_view<u16>();
    simd<u32, 512> bits = es::convert<u32>(half);
    bits <<= 16u;
    return bits.template bit_cast_view<float>();
}

// Signs, Hadamard-512 and the rounding of moe_rotate_gate_output_bf16, bit for bit. A stage adds and subtracts neighbours and puts the
// sums in the lower half, the differences in the upper: nine of them take the index bits from the lowest to the highest, as that
// kernel does, and leave every element in its place. `plain` (PLAIN_SIGN): an input that is rounded only.
UNIT_INLINE simd<float, 512> rotate_row(simd<u32, 512>& bits, simd<std::uint8_t, 512>& signs, bool plain) {
    simd<float, 512> v;
    if (plain) {
        v = bits.template bit_cast_view<float>();
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            simd<u32, 128> flips = es::convert<u32>(simd<std::uint8_t, 128>(signs.template select<128, 1>(128 * i)));
            bits.template select<128, 1>(128 * i) ^= (flips >> 7u) << 31u;
        }
        v = bits.template bit_cast_view<float>();
        simd<float, 512> y;
        const auto stage = [](simd<float, 512>& to, simd<float, 512>& from) SYCL_ESIMD_FUNCTION {
            to.template select<256, 1>(0) = from.template select<256, 2>(0) + from.template select<256, 2>(1);
            to.template select<256, 1>(256) = from.template select<256, 2>(0) - from.template select<256, 2>(1);
        };
#pragma unroll
        for (int two = 0; two < 4; ++two) { stage(y, v); stage(v, y); }
        stage(y, v);
        v = y * H512;
    }
    const simd<bf16, 512> rounded = es::convert<bf16>(v);
    return es::convert<float>(rounded);
}

// A row to INT8 under its one scale (row-int8.cuh); returns the scale.
UNIT_INLINE float quantise(simd<float, 512>& v, simd<i8, 512>& codes) {
    simd<float, 128> top = es::max<float>(es::abs(simd<float, 128>(v.template select<128, 1>(0))), es::abs(simd<float, 128>(v.template select<128, 1>(128))));
    top = es::max<float>(top, es::abs(simd<float, 128>(v.template select<128, 1>(256))));
    top = es::max<float>(top, es::abs(simd<float, 128>(v.template select<128, 1>(384))));
    const float peak = es::hmax<float>(top);
    const float scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
    const float inverse = reciprocal(scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        simd<float, 128> x = v.template select<128, 1>(128 * i);
        x = es::rnde<float>(simd<float, 128>(x * inverse));          // |x| <= peak, so the code is within 127 without a clamp
        simd<int, 128> code = es::convert<int>(x);
        codes.template select<128, 1>(128 * i) = code.template bit_cast_view<i8>().template select<128, 4>(0);
    }
    return scale;
}

// The codes and scale of a pair to the group's shared memory, and its sums cleared.
UNIT_INLINE void quantise_pair(simd<float, 512> v, u32 pair) {
    simd<i8, 512> codes;
    const float scale = quantise(v, codes);
    simd<u32, 128> words = codes.template bit_cast_view<u32>();
    es::slm_block_store<u32, 64>(S_CODES + pair * FF, simd<u32, 64>(words.template select<64, 1>(0)));
    es::slm_block_store<u32, 64>(S_CODES + pair * FF + 256, simd<u32, 64>(words.template select<64, 1>(64)));
    es::slm_block_store<float, 1>(S_SCALES + pair * 4, simd<float, 1>(scale));
    es::slm_block_store<u32, 64>(S_SUMS + pair * GROUP_ROWS * 4, simd<u32, 64>(0u));
}

UNIT_INLINE simd<i8, 128> load_codes(u32 at) {
    simd<u32, 32> words = es::slm_block_load<u32, 32>(at);
    return words.template bit_cast_view<i8>();
}

UNIT_INLINE void add_sums(u32 pair, u32 block, simd<int, ROWS> v) {
    const simd<u32, ROWS> at(S_SUMS + (pair * GROUP_ROWS + block * ROWS) * 4, 4);
    es::slm_atomic_update<es::atomic_op::add, int, ROWS>(at, v);
}

#ifndef MOEFUSE_DOWN_HELPERS_ONLY
// ROTATE: the activation rows are the gate/up output, rotated here; otherwise the rotation kernel's BF16 pairs.
//
// LINKED (native/pass/linked.h): the launch may start while the gate/up launch computes. In front of the wait a thread asks for the routing
// record, its first weights (the shared expert's or a routed unit), and the L2 for `kEarlyUnits` more units. The record is an early read of state:
// the router normally ended before, by the order of the lanes; whatever the schedule, the record is read again behind the wait, past
// the L1, and if one word differs the thread's weights are asked for again. Early numbers are kept inside the bank (EXPERTS, 64 jobs).
constexpr u32 kEarlyUnits = 2;
template<int RC, bool ROTATE, bool LINKED, int FMT = 4>
void launch(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    static_assert(FMT == 4 || (APART && !LINKED));           // the wider units fit where the shared expert's 512 words do
    constexpr int UNIT = unit_words<FMT>;
    static_assert(!LINKED || (ROTATE && APART));
    const auto args = d.constants<Args>();
    const u32* down = d.binding<const u32>(2);
    const u32* shared_down = d.binding<const u32>(3) + SH_DOWN / 4;
    const u32* aux = d.binding<const u32>(4);
    const u32* scratch = d.binding<const u32>(7);
    float* out_rows = d.binding<float>(8);
    if (reinterpret_cast<std::uintptr_t>(shared_down) % 64) throw std::runtime_error("the shared down weights are not on a 64-byte boundary");
    const u32 tokens = args.tokens, rec = args.routeBase;
    shifter_sycl::chain::Link link;
    if constexpr (LINKED) link = *d.link;
    queue.parallel_for(sycl::nd_range<1>(GROUPS * THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_BYTES>();
        const u32 block0 = u32(item.get_group(0)) * GROUP_BLOCKS, tid = u32(item.get_local_id(0));
        const u32 token = tid & 7u, block = tid >> 3, row0 = (block0 + block) * ROWS;      // of the join
        const bool joins = token < tokens && block < u32(GROUP_BLOCKS);
        simd<u32, 1> count;
        simd<u32, 64> dist, masks, route_words;
        simd<u32, 8> experts;
        simd<float, 9> coef;
        const auto load_record = [&](auto hints) SYCL_ESIMD_FUNCTION {
            count = es::block_load<u32, 1>(scratch + rec + REC_NDIST, hints);
            dist = es::block_load<u32, 64>(scratch + rec + REC_DIST, hints);
        };
        const auto load_routes = [&](auto hints) SYCL_ESIMD_FUNCTION {
            masks = es::block_load<u32, 64>(scratch + rec + REC_MASK, hints);
            route_words = es::block_load<u32, 64>(scratch + rec + REC_ROUTES, hints);
            if (joins) {
                experts = es::block_load<u32, 8>(scratch + rec + REC_SEL + token * 8, hints);
                // written by the router in this pass too; nine words are two messages once a cache is named
                const float* from = reinterpret_cast<const float*>(scratch) + rec + REC_COEF + token * 9;
                if constexpr (LINKED) {
                    coef.template select<8, 1>(0) = es::block_load<float, 8>(from, hints);
                    coef.template select<1, 1>(8) = es::block_load<float, 1>(from + 8, hints);
                } else {
                    coef = es::block_load<float, 9>(from, hints);
                }
            }
        };
        constexpr auto HERE = [] { if constexpr (LINKED) return PAST_L1; else return es::properties{es::alignment<4>}; }();
        load_record(HERE);
        if constexpr (!LINKED) load_routes(HERE);
        u32 units = es::min<u32>(count[0], 64u) * JOB_UNITS;
        const auto unit_at = [&](u32 u) SYCL_ESIMD_FUNCTION {
            const u32 expert = dist[u / JOB_UNITS] & (EXPERTS - 1);
            return down + (std::size_t(expert) * EXPERT_BLOCKS + block0 + ((u / ITERATIONS) & 3u)) * (ITERATIONS * UNIT) + (u & 3u) * UNIT;
        };

        // ---- weights first: they depend on the routing alone ----
        const u32 s_block = tid / ITERATIONS, s_it = tid & 3u;     // the shared expert's units: one each for threads 0..15
        simd<u32, APART ? 512 : UNIT_WORDS> w;               // unit u's weights, on their way
        simd<u32, APART ? 16 : 512> beside;
        const auto shared = [&]() SYCL_ESIMD_FUNCTION -> auto& { if constexpr (APART) return w; else return beside; };
        const auto load_shared = [&]() SYCL_ESIMD_FUNCTION {
            // eight columns of dwords by sixteen rows a message, already [column][row]
#pragma unroll
            for (int k = 0; k < 4; ++k)
                shared().template select<128, 1>(128 * k) = es::load_2d<u32, 8, ROWS, 1, true, false>(shared_down, FF - 1, D - 1, FF - 1, s_it * 32 + 8 * k, (block0 + s_block) * ROWS);
        };
        u32 u = tid - FIRST;
        if constexpr (LINKED) {
            w = 0u;
            if (tid != 0) {                                  // the thread that polls has nothing in flight
                if (tid < JOB_UNITS) load_shared();
                else if (u < units) load_unit<FMT>(w, unit_at(u));
#pragma unroll
                for (u32 k = 0; k < kEarlyUnits; ++k) {
                    const u32 later = THREADS - FIRST + tid + THREADS * k;
                    if (later >= units) continue;
                    const u32* from = unit_at(later);
#pragma unroll
                    for (int i = 0; i < 4; ++i) es::prefetch<u32, 64>(from + 64 * i, PAST_L1);
                    es::prefetch<u32, 32>(from + 256, PAST_L1);
                }
            }
            else {
                esx::wait(count); esx::wait(dist);
            }
            keep_order();
            if (!shifter_sycl::chain::enter(link, tid, 0)) {  // nothing is written; the count stays whole
                wait_unit<FMT>(w); esx::wait(count); esx::wait(dist);
                shifter_sycl::chain::signal(link, tid);
                return;
            }
            const simd<u32, 64> early = dist;
            const u32 early_units = units;
            load_record(HERE);
            load_routes(HERE);
            units = es::min<u32>(count[0], 64u) * JOB_UNITS;
            const bool same = early_units == units && (early == dist).all();
            if (tid == 0) load_shared();
            else if (tid >= JOB_UNITS && !same) {
                wait_unit<FMT>(w);
                if (u < units) load_unit<FMT>(w, unit_at(u));
            }
        } else {
            if (tid < JOB_UNITS) load_shared();
            if (tid >= u32(FIRST) && u < units) load_unit<FMT>(w, unit_at(u));
        }

        // ---- the activation rows, while the weights are on their way ----
#pragma unroll 1
        for (u32 pair = tid; pair < tokens * 9; pair += THREADS) {
            simd<u32, 512> row;
            load_row<ROTATE, LINKED>(row, scratch, pair);
            if constexpr (ROTATE) {
                const bool shared_row = pair % 9 == 8;
                simd<std::uint8_t, 512> signs;
                load_signs(signs, aux, shared_row ? AUX_SIGN_SD : AUX_SIGN_RD);
                esx::wait(signs.template select<64, 1>(256));    // unused where the input is plain: no load may be left on its way
                quantise_pair(rotate_row(row, signs, shared_row && signs[0] == 2), pair);
            } else {
                quantise_pair(widen_row(row), pair);
            }
        }
        // the join's scales, asked for in front of the products: a cache line each, the rows of two blocks
        simd<u16, 2 * ROWS> scales[9];
        if (joins) {
            const auto line = [&](u32 base, u32 from) SYCL_ESIMD_FUNCTION {
                return es::block_load<u16, 2 * ROWS>(reinterpret_cast<const u16*>(aux) + base / 2 + from + (row0 & ~31u), es::properties{es::alignment<4>});
            };
#pragma unroll
            for (int r = 0; r < 8; ++r) scales[r] = line(AUX_SC_DOWN, u32(experts[r]) * D);
            scales[8] = line(AUX_SC_SD, 0);
        }
        if (tid == 0) es::slm_block_store<u32, 1>(S_TICKET, simd<u32, 1>(u32(THREADS - FIRST)));
        es::barrier();

        if (tid < JOB_UNITS) {
            simd<i8, RC * 128> a;
#pragma unroll
            for (int t = 0; t < RC; ++t)
                if (u32(t) < tokens)
                    a.template select<128, 1>(128 * t) = load_codes(S_CODES + (t * 9 + 8) * FF + 128 * s_it);
            simd<int, RC * ROWS> acc = 0;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                simd<i8, RC * 32> ak;
#pragma unroll
                for (int t = 0; t < RC; ++t) ak.template select<32, 1>(32 * t) = a.template select<32, 1>(128 * t + 32 * s);
                simd<u32, 128> columns = shared().template select<128, 1>(128 * s);
                acc = xmx::dpas<8, RC, int>(acc, simd<i8, 512>(columns.template bit_cast_view<i8>()), ak);
            }
#pragma unroll
            for (int t = 0; t < RC; ++t)
                if (u32(t) < tokens) add_sums(t * 9 + 8, s_block, acc.template select<ROWS, 1>(ROWS * t));
            if constexpr (APART) {
                u = es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(u32(S_TICKET)))[0];
                if (u < units) load_unit<FMT>(w, unit_at(u));
            }
        }

        // ---- the routed experts ----
#pragma unroll 1
        while (u < units) {
            const u32 job = u / JOB_UNITS, block = (u / ITERATIONS) & 3u, it = u & 3u;
            u32 left = masks[job];
            const u32 routes = route_words[job];
            const u32 n = es::cbit<u32>(left);
            u32 pair[RC];
            simd<i8, RC * 128> a;
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (u32(t) < n) {
                    const u32 token = es::fbl<u32>(left);
                    left &= left - 1u;
                    pair[t] = token * 9 + ((routes >> (4u * token)) & 15u);
                    a.template select<128, 1>(128 * t) = load_codes(S_CODES + pair[t] * FF + 128 * it);
                }
            }
            simd<int, RC * ROWS> acc = 0;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                simd<i8, RC * 32> ak;
#pragma unroll
                for (int t = 0; t < RC; ++t) ak.template select<32, 1>(32 * t) = a.template select<32, 1>(128 * t + 32 * s);
                acc = xmx::dpas<8, RC, int>(acc, operand<FMT>(w, s), ak);
            }
            // the next unit's weights are asked for before this one's sums are stored
            u = es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(u32(S_TICKET)))[0];
            if (u < units) load_unit<FMT>(w, unit_at(u));
#pragma unroll
            for (int t = 0; t < RC; ++t)
                if (u32(t) < n) add_sums(pair[t], block, acc.template select<ROWS, 1>(ROWS * t));
        }

        // a thread without a unit has not used these: no thread may end with a load on its way
        esx::wait(count); esx::wait(dist); esx::wait(masks); esx::wait(route_words); esx::wait(experts); esx::wait(coef);
        wait_unit<FMT>(w);
        if constexpr (!APART) {
#pragma unroll
            for (int k = 0; k < 4; ++k) esx::wait(beside.template select<16, 1>(128 * k));
        }
#pragma unroll
        for (int r = 0; r < 9; ++r) esx::wait(scales[r]);

        // ---- the join: one token's sixteen rows a thread, the routes in order, the shared expert last ----
        es::barrier();
        if (!joins) {
            if constexpr (LINKED) shifter_sycl::chain::signal(link, tid);
            return;
        }
        simd<int, ROWS> total[9];                            // all asked for before the first is used
#pragma unroll
        for (int r = 0; r < 9; ++r) total[r] = es::slm_block_load<int, ROWS>(S_SUMS + ((token * 9 + r) * GROUP_ROWS + block * ROWS) * 4);
        const simd<float, 16> act_scales = es::slm_block_load<float, 16>(S_SCALES + token * 9 * 4, es::properties{es::alignment<4>});    // 9 of them
        simd<float, ROWS> sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 9; ++r) {
            const float act_scale = act_scales[r], c = coef[r];
            const simd<u16, ROWS> half = (block & 1u) ? simd<u16, ROWS>(scales[r].template select<ROWS, 1>(ROWS)) : simd<u16, ROWS>(scales[r].template select<ROWS, 1>(0));
            const simd<float, ROWS> scale = scale_floats(half) * act_scale;
            const simd<float, ROWS> value = bf16_round(es::convert<float>(total[r]) * scale);
            sum = bf16_round(sum + bf16_round(value * bf16_round(simd<float, ROWS>(c))));
        }
        es::block_store(out_rows + token * D + row0, sum);
        if constexpr (LINKED) shifter_sycl::chain::signal(link, tid);
    });
}

}  // namespace

#ifdef MOEFUSE_DOWN_FORMATS
// The same launch for the other whole-number formats of the routed experts; the shared expert is SQ8.
void down_join_int8_format(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool rotate, int bits) {
    const u32 tokens = d.constants<Args>().tokens;
    const auto rows = [&]<bool ROTATE, int FMT>() {
        if (tokens == 1) launch<1, ROTATE, false, FMT>(queue, d);
        else if (tokens == 2) launch<2, ROTATE, false, FMT>(queue, d);
        else if (tokens <= 4) launch<4, ROTATE, false, FMT>(queue, d);
        else launch<8, ROTATE, false, FMT>(queue, d);
    };
    const auto run = [&]<int FMT>() { rotate ? rows.template operator()<true, FMT>() : rows.template operator()<false, FMT>(); };
    if (bits == 4) run.template operator()<4>();
    else if (bits == 5) run.template operator()<5>();
    else if (bits == 6) run.template operator()<6>();
    else if (bits == 8) run.template operator()<8>();
    else throw std::invalid_argument("moefuse down: a format without the INT8 form");
}
#endif

void MOEFUSE_DOWN_NAME(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool rotate) {
    const u32 tokens = d.constants<Args>().tokens;
    const auto run = [&]<bool ROTATE, bool LINKED>() {
        if (tokens == 1) launch<1, ROTATE, LINKED>(queue, d);
        else if (tokens == 2) launch<2, ROTATE, LINKED>(queue, d);
        else if (tokens <= 4) launch<4, ROTATE, LINKED>(queue, d);
        else launch<8, ROTATE, LINKED>(queue, d);
    };
#ifdef MOEFUSE_DOWN_LINKS
    if (d.link) {
        if (!rotate) throw std::logic_error("moefuse down: the linked form rotates");
        return run.template operator()<true, true>();
    }
#else
    if (d.link) throw std::logic_error("moefuse down: this form takes no link");
#endif
    if (rotate) run.template operator()<true, false>();
    else run.template operator()<false, false>();
}

#else
}  // namespace
#endif

}  // namespace moefuse
