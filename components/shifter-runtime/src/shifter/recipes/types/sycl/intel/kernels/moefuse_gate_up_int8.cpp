// Gate/up of a verification pass on the Xe2 XMX engines in INT8, row-major over the output: one work-group a 16-row block of the 512
// output rows (32 groups of 64 threads: a B70 core each), which holds that block of every routed expert and of the shared expert.
//
// Why another shape than moefuse_xmx.cpp (one group an expert and four blocks, one thread a block of gate or up):
//   * Work comes in pieces of 512 input columns (3.5 or 4.25 KB of weights) that the threads of a core draw from a counter in local
//     memory, so no thread waits for a slower one and all cores hold the same bytes whatever the routing is. A thread draws its next piece
//     early and has the piece's first weights in flight while it multiplies the present ones.
//   * The codebooks are repeated in local memory so that the sixteen lanes of a lookup do not meet in one bank (moe_prefill_esimd.cpp): this
//     lookup, not the multiplication, limits the FP16 kernel when the weights are in the cache.
//   * One lookup gives four INT8 weights, the operand of the DPAS, instead of FP16 pairs.
//
// Arithmetic: the weights are the integers of the codebooks. An activation row has one scale: the row's largest magnitude maps to 127 (A8), or to
// 32767 (A16, two INT8 digits: high signed, low unsigned, 256 apart). All sums are whole INT32 sums, so the split over threads does not
// change a bit. Row scales, BF16 roundings and the SwiGLU are those of moefuse_common.h.
#include "shifter/native/host/sycl_overrides.h"
#include "moefuse_gate_up_int8.h"
#include "moefuse_lane_formats.h"
#include "../expert_lanes.h"
#include "../native/pass/linked.h"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdlib>
#include <string>

namespace moefuse {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace chain = shifter_sycl::chain;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using u16 = std::uint16_t;
using i16 = std::int16_t;
using half = sycl::half;

#define GUP_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline
#define GUP_LAMBDA SYCL_ESIMD_FUNCTION __attribute__((always_inline))      // the check of the machine code follows no calls

constexpr int ROWS = 16, BLOCKS = FF / ROWS;
constexpr int ITERATIONS = D / 128, PART = 4, PARTS = ITERATIONS / PART;     // a routed piece: PART iterations of 128 columns
constexpr int SHARED_PIECES = 2 * ITERATIONS;                                // a shared piece: one iteration of gate or up

// The weights pass the first-level cache by: it keeps the activation rows, which every thread of a core reads.
#ifndef GUP_L1
#define GUP_L1 uncached
#endif
#ifndef GUP_L2
#define GUP_L2 cached
#endif
inline constexpr auto kStream = es::properties{es::cache_hint_L1<es::cache_hint::GUP_L1>, es::cache_hint_L2<es::cache_hint::GUP_L2>};

// true: two iterations of weights in flight, asked for as soon as a buffer is free. Measured in the bench: 0.3 to 1.5 us a launch slower than one.
#ifndef GUP_DEEP
#define GUP_DEEP false
#endif
constexpr bool DEEP = GUP_DEEP;

// The form for a chain (Dispatch::link) has half the threads and at most eight copies of a book, so that it finds room beside the launch it waits for.
template<bool LINKED> inline constexpr int kThreads = LINKED ? 32 : 64;

// SIQ3.50: 1024 entries of four magnitudes, eight copies (lanes l and l + 8 share one). SIQ4.25: 256 + 512 entries of two weights, sixteen.
// SQ4, SQ5: the weights are whole numbers of a signed byte (sq_codes.h): no book.
template<int GB, bool LINKED> struct Book {
    static constexpr int ENTRIES = GB < 12 ? 0 : GB == 14 ? 1024 : 768, COPIES = GB == 14 || LINKED ? 8 : 16;
};

constexpr int words_of(int bits) { return int(shifter_lanes::dwords(u32(bits))); }       // dwords of an iteration a row

template<int GB, int RC, int DIGITS, bool LINKED> struct Local {          // local memory, bytes
    static constexpr u32 THREADS = kThreads<LINKED>, TABLE = Book<GB, LINKED>::ENTRIES * Book<GB, LINKED>::COPIES * 4;
    static constexpr u32 SUMS = 2 * TABLE, SUM = ROWS * 4, PAIRS = RC * 9;
    static constexpr u32 PEAKS = SUMS + PAIRS * 2 * DIGITS * SUM, PEAK_ROW = THREADS * 4;    // [kind][row][thread]
    static constexpr u32 JOBS = PEAKS + 3 * RC * PEAK_ROW;                                   // [expert, mask, routes, 0]
    static constexpr u32 COUNTER = JOBS + RC * 8 * 16, BYTES = COUNTER + 64;
    static_assert(BYTES <= 131072);
    static constexpr u32 sum(u32 pair, u32 up, u32 digit) { return SUMS + ((pair * 2 + up) * DIGITS + digit) * SUM; }
};

// Waits for the load that writes `value` (one instruction; nothing if it has arrived).
template<int N> GUP_INLINE void settled(simd<u32, N> value) { sycl::ext::intel::experimental::esimd::wait(value); }

template<int GB, bool LINKED> GUP_INLINE void fill_book(const u32* book, u32 table, u32 tid) {
    constexpr int THREADS = kThreads<LINKED>, COPIES = Book<GB, LINKED>::COPIES;
    if constexpr (GB < 12) return;
    else if constexpr (GB == 14) {
        constexpr int EACH = Book<14, LINKED>::ENTRIES / THREADS;            // 16 or 32 entries
        const simd<u32, EACH> v = es::block_load<u32, EACH>(book + tid * EACH);
#pragma unroll
        for (int i = 0; i < EACH / 8; ++i) {
            simd<u32, 64> out;
#pragma unroll
            for (int k = 0; k < 8; ++k) out.template select<8, 1>(8 * k) = v[8 * i + k];
            es::slm_block_store<u32, 64>(table + (tid * EACH + 8 * i) * 32, out);
        }
    } else {
        // 384 words of two entries; those of the second table go to the upper half
        constexpr int EACH = 384 / THREADS;
        const simd<u32, EACH> v = es::gather<u32, EACH>(book, simd<u32, EACH>(tid * (4 * EACH), 4));
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const u32 word = v[i], at = tid * EACH + i, up = at >= 128 ? 16u : 0u;
            simd<u32, 2 * COPIES> out;
            out.template select<COPIES, 1>(0) = (word & 0xffffu) << up;
            out.template select<COPIES, 1>(COPIES) = (word >> 16) << up;
            es::slm_block_store<u32, 2 * COPIES>(table + at * (8 * COPIES), out);
        }
    }
}

// Field f (four columns) of step s of an iteration: one dword of four INT8 weights for each of the sixteen rows, the operand of the DPAS
template<int GB, bool LINKED>
GUP_INLINE simd<u32, 16> decode_field(simd<u32, words_of(GB) * 16>& w, int s, int f, u32 table, const simd<u32, 16>& copy) {
    const int half_step = f >> 2, j = f & 3;
    if constexpr (GB < 12) {
        using namespace shifter_native::ops::sycl_backend;
        const simd<u32, 16> nibbles = w.template select<16, 1>(16 * (4 * s + (f >> 1)));
        const simd<u32, 16> state = simd<u32, 16>(w.template select<16, 1>(16 * (16 + (s >> 1)))) >> u32(16 * (s & 1) + 2 * f);
        simd<u32, 16> above = 0u;
        if constexpr (GB == 5) above = w.template select<16, 1>(16 * (18 + s));
        return sq_weights<GB, simd<u32, 16>>(sq_lane_codes<GB, simd<u32, 16>>(nibbles, above, u32(f)), state);
    } else if constexpr (GB == 17) {
        simd<u32, 16> a = w.template select<16, 1>(16 * (4 * s + half_step)), b = w.template select<16, 1>(16 * (4 * s + 2 + half_step));
        const simd<u32, 16> ninth = w.template select<16, 1>(256);
        const int bit = 8 * s + f;
        // one entry: a word a copy; the ninth index bit lands 256 entries up
        constexpr u32 ENTRY = Book<17, LINKED>::COPIES * 4;
        constexpr int TOP = ENTRY == 64u ? 14 : 13;
        const simd<u32, 16> high = (bit <= TOP ? (ninth << (TOP - bit)) : (ninth >> (bit - TOP))) & (1u << TOP);
        const simd<u32, 16> first = es::slm_gather<u32, 16>(simd<u32, 16>(a.template bit_cast_view<u8>().template select<16, 4>(j)) * ENTRY + copy + table);
        const simd<u32, 16> second = es::slm_gather<u32, 16>(simd<u32, 16>(b.template bit_cast_view<u8>().template select<16, 4>(j)) * ENTRY + copy + high + (table + 256u * ENTRY));
        return first | second;
    } else {
        simd<u32, 16> d = w.template select<16, 1>(16 * (3 * s + half_step));
        const simd<u32, 16> signs = w.template select<16, 1>(16 * (3 * s + 2)), h = w.template select<16, 1>(16 * (12 + (s >> 1)));
        const int bit = 2 * f + 16 * (s & 1);                                // two high index bits to bits 13 and 14
        const simd<u32, 16> high = (bit <= 13 ? (h << (13 - bit)) : (h >> (bit - 13))) & 0x6000u;
        const simd<u32, 16> v = es::slm_gather<u32, 16>(simd<u32, 16>(d.template bit_cast_view<u8>().template select<16, 4>(j)) * 32u + copy + high + table);
        const simd<u32, 16> x = (signs >> f) & 0x01010101u;                   // the converter leaves no sign on a zero magnitude
        return (v ^ (x * 255u)) + x;
    }
}

template<int GB> GUP_INLINE void load_iteration(simd<u32, words_of(GB) * 16>& w, const u32* from) {
    constexpr int DW = words_of(GB);
#pragma unroll
    for (int i = 0; i < DW / 4; ++i) w.template select<64, 1>(64 * i) = es::block_load<u32, 64>(from + 64 * i, kStream);
    if constexpr (DW % 4 != 0) w.template select<(DW % 4) * 16, 1>(DW / 4 * 64) = es::block_load<u32, (DW % 4) * 16>(from + DW / 4 * 64, kStream);
}

// 128 activations of a row as INT8 digits
template<int DIGITS>
GUP_INLINE void quantize(const simd<float, 128>& x, float inverse, simd<i8, 128>& high, simd<u8, 128>& low) {
    const simd<float, 128> r = es::rnde<float, 128>(x * inverse);
    simd<i16, 128> v = es::convert<i16>(r);
    if constexpr (DIGITS == 1) high = v.template bit_cast_view<i8>().template select<128, 2>(0);
    else {
        high = v.template bit_cast_view<i8>().template select<128, 2>(1);
        low = v.template bit_cast_view<u8>().template select<128, 2>(0);
    }
}

GUP_INLINE simd<float, ROWS> bf16_nearest(simd<float, ROWS> v) {
    simd<u32, ROWS> bits = v.template bit_cast_view<u32>();
    bits = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
    return bits.template bit_cast_view<float>();
}
GUP_INLINE simd<float, ROWS> row_scales(const u32* aux, u32 base, u32 row) {
    simd<u32, ROWS> bits = es::convert<u32>(es::block_load<u16, ROWS>(reinterpret_cast<const u16*>(aux) + base / 2 + row));
    bits <<= 16u;
    return bits.template bit_cast_view<float>();
}

template<int GB, int RC, int DIGITS, bool LINKED>
void launch(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using L = Local<GB, RC, DIGITS, LINKED>;
    constexpr u32 THREADS = L::THREADS;
    constexpr float PEAK = DIGITS == 1 ? 127.0f : 32767.0f;
    constexpr u32 COPY_MASK = Book<GB, LINKED>::COPIES - 1;
    constexpr u32 ITER_WORDS = u32(words_of(GB)) * 16, EXPERT = u32(BLOCKS) * ITERATIONS * ITER_WORDS;
    const auto args = d.constants<Args>();
    const u32* gate_bank = d.binding<const u32>(0);
    const u32* up_bank = d.binding<const u32>(1);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    const u32 tokens = args.tokens, rec = args.routeBase;
    const chain::Link link = LINKED ? *d.link : chain::Link{};
    queue.parallel_for(sycl::nd_range<1>(std::size_t(BLOCKS) * THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<L::BYTES>();
        const u32 block = u32(item.get_group(0)), tid = u32(item.get_local_id(0));
        // The wait is the first thing the kernel does (as in Radiance's moe_iqr_kernel): all it reads of the router's comes behind it.
        if constexpr (LINKED) {
            if (!chain::enter_fresh(link, tid, 0)) {
                // Nothing is written. The kernel's arguments are loads too: used here, so that no thread ends with one in flight.
                const std::uint64_t arguments = reinterpret_cast<std::uint64_t>(gate_bank) ^ reinterpret_cast<std::uint64_t>(up_bank) ^
                    reinterpret_cast<std::uint64_t>(shared_w) ^ reinterpret_cast<std::uint64_t>(aux) ^ reinterpret_cast<std::uint64_t>(scratch) ^
                    (std::uint64_t(tokens) << 32 | rec);
                if (arguments == 0x5eed5eed5eedull) es::slm_block_store<u32, 1>(0, simd<u32, 1>(0u));
                chain::signal(link, tid);
                return;
            }
            // enter_fresh drops L1 in every thread (it may hold the routes and activations of the layers before at the same places); none reads before all have.
            es::barrier();
        }
        const bool has_shared = tid < u32(SHARED_PIECES);
        u32 piece = tid - SHARED_PIECES;
        const simd<u32, 1> job_count = es::block_load<u32, 1>(scratch + rec + REC_NDIST);
        simd<u32, 4> job = 0u;                       // expert, token mask, routes
        if (!has_shared) job.template select<1, 1>(0) = es::block_load<u32, 1>(scratch + rec + REC_DIST + piece / (2 * PARTS));
        const u32 jobs = job_count[0], pieces = jobs * 2 * PARTS;
        const simd<u32, 16> copy = (simd<u32, 16>(0, 1) & COPY_MASK) * 4u;
        const float* inputs = reinterpret_cast<const float*>(scratch) + SCR_XR;
        const half* routed_inputs = reinterpret_cast<const half*>(scratch + SCR_XR + 3 * 16384);
        const auto piece_at = [=](u32 expert, u32 piece) SYCL_ESIMD_FUNCTION {
            const u32* bank = (piece & PARTS) ? up_bank : gate_bank;
            return bank + (std::size_t(expert) * EXPERT + (block * ITERATIONS + (piece & (PARTS - 1)) * PART) * ITER_WORDS);
        };

        // ---- the first weights, before anything waits: threads 0 .. 31 one shared piece each, the others the first routed pieces ----
        simd<u32, ITER_WORDS> w[2];
        simd<u32, 512> sw;                           // a shared piece: 128 columns of 16 rows
        if (has_shared) {
            const u32* surface = shared_w + (tid >= u32(ITERATIONS) ? SH_UP / 4 : 0u) + std::size_t(block) * ROWS * (D / 4);
#pragma unroll
            for (int s = 0; s < 4; ++s)              // lane = row: [column / 4][row], transposed by the load
                sw.template select<128, 1>(128 * s) =
                    es::load_2d<u32, 8, ROWS, 1, true, false>(surface, D - 1, ROWS - 1, D - 1, int((tid % ITERATIONS) * 32 + 8 * s), 0);
        } else if (bool((piece < pieces) & (job[0] < EXPERTS))) {      // both sides always read: no thread leaves with the load in flight
            load_iteration<GB>(w[0], piece_at(job[0], piece));
            if constexpr (DEEP) load_iteration<GB>(w[1], piece_at(job[0], piece) + ITER_WORDS);
        }

        // ---- local memory: books, jobs, cleared sums, the largest magnitude of this thread's share of every activation row ----
        if constexpr (GB >= 12) {
            fill_book<GB, LINKED>(aux + AUX_BOOK_G / 4, 0, tid);
            fill_book<GB, LINKED>(aux + aux_book_u1<GB>() / 4, L::TABLE, tid);
        }
#pragma unroll 1
        for (u32 j = tid; j < jobs; j += THREADS) {
            simd<u32, 4> entry = 0u;
            entry[0] = es::block_load<u32, 1>(scratch + rec + REC_DIST + j)[0];
            entry[1] = es::block_load<u32, 1>(scratch + rec + REC_MASK + j)[0];
            entry[2] = es::block_load<u32, 1>(scratch + rec + REC_ROUTES + j)[0];
            es::slm_block_store<u32, 4>(L::JOBS + j * 16, entry);
        }
#pragma unroll 1
        for (u32 at = L::SUMS + tid * 64; at < L::PEAKS; at += THREADS * 64) es::slm_block_store<u32, 16>(at, simd<u32, 16>(0u));
        if (tid == 0) es::slm_block_store<u32, 1>(L::COUNTER, simd<u32, 1>(u32(THREADS - SHARED_PIECES)));
#pragma unroll 1
        for (u32 t = 0; t < tokens; ++t) {
            const simd<half, D / THREADS> x = es::block_load<half, D / THREADS>(routed_inputs + t * D + tid * (D / THREADS));
            constexpr int EACH = D / THREADS;
            const simd<float, EACH> g = es::block_load<float, EACH>(inputs + 16384 + t * D + tid * EACH);
            const simd<float, EACH> u = es::block_load<float, EACH>(inputs + 2 * 16384 + t * D + tid * EACH);
            const float px = float(es::hmax<half>(es::abs(x))), pg = es::hmax<float>(es::abs(g)), pu = es::hmax<float>(es::abs(u));
            es::slm_block_store<float, 1>(L::PEAKS + t * L::PEAK_ROW + tid * 4, simd<float, 1>(px));
            es::slm_block_store<float, 1>(L::PEAKS + (RC + t) * L::PEAK_ROW + tid * 4, simd<float, 1>(pg));
            es::slm_block_store<float, 1>(L::PEAKS + (2 * RC + t) * L::PEAK_ROW + tid * 4, simd<float, 1>(pu));
        }
        es::barrier();
        const auto peak_of = [=](u32 kind, u32 t) SYCL_ESIMD_FUNCTION {
            return es::hmax<float>(es::slm_block_load<float, THREADS>(L::PEAKS + (kind * RC + t) * L::PEAK_ROW));
        };
        const auto inverse_of = [=](float peak) SYCL_ESIMD_FUNCTION { return peak > 0.0f ? PEAK / peak : 0.0f; };

        // ---- one shared piece ----
        if (has_shared) {
            const u32 up = tid / ITERATIONS;
            simd<int, RC * ROWS> sums[DIGITS];
#pragma unroll
            for (int g = 0; g < DIGITS; ++g) sums[g] = 0;
            simd<i8, RC * 128> high = 0;
            simd<u8, RC * 128> low = 0;
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (u32(t) >= tokens) continue;
                simd<float, 128> x;
                const float* from = inputs + (1 + up) * 16384 + t * D + (tid % ITERATIONS) * 128;
                x.template select<64, 1>(0) = es::block_load<float, 64>(from);
                x.template select<64, 1>(64) = es::block_load<float, 64>(from + 64);
                simd<i8, 128> hi;
                simd<u8, 128> lo;
                quantize<DIGITS>(x, inverse_of(peak_of(1 + up, t)), hi, lo);
                high.template select<128, 1>(128 * t) = hi;
                if constexpr (DIGITS == 2) low.template select<128, 1>(128 * t) = lo;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                simd<u32, 128> b = sw.template select<128, 1>(128 * s);
                simd<i8, RC * 32> ah;
                simd<u8, RC * 32> al;
#pragma unroll
                for (int t = 0; t < RC; ++t) {
                    ah.template select<32, 1>(32 * t) = high.template select<32, 1>(128 * t + 32 * s);
                    if constexpr (DIGITS == 2) al.template select<32, 1>(32 * t) = low.template select<32, 1>(128 * t + 32 * s);
                }
                sums[0] = xmx::dpas<8, RC, int, int, i8, i8>(sums[0], simd<i8, 512>(b.template bit_cast_view<i8>()), ah);
                if constexpr (DIGITS == 2) sums[1] = xmx::dpas<8, RC, int, int, i8, u8>(sums[1], simd<i8, 512>(b.template bit_cast_view<i8>()), al);
            }
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (u32(t) >= tokens) continue;
#pragma unroll
                for (int g = 0; g < DIGITS; ++g)
                    es::slm_atomic_update<es::atomic_op::add, int, ROWS>(simd<u32, ROWS>(L::sum(t * 9 + 8, up, g), 4),
                                                                        simd<int, ROWS>(sums[g].template select<ROWS, 1>(ROWS * t)));
            }
            piece = es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(L::COUNTER))[0];
            if (piece < pieces) {
                job = es::slm_block_load<u32, 4>(L::JOBS + piece / (2 * PARTS) * 16);
                load_iteration<GB>(w[0], piece_at(job[0], piece));
            if constexpr (DEEP) load_iteration<GB>(w[1], piece_at(job[0], piece) + ITER_WORDS);
            }
        } else if (piece < pieces) job = es::slm_block_load<u32, 4>(L::JOBS + piece / (2 * PARTS) * 16);
        // Everything asked for above has been used; the check of the machine code does not see that two branches ask the same question.
        settled(job);
#pragma unroll
        for (int s = 0; s < 4; ++s) settled(simd<u32, 16>(sw.template select<16, 1>(128 * s)));

        // ---- routed pieces ----
        simd<float, RC> inverse;
#pragma unroll
        for (int t = 0; t < RC; ++t) inverse[t] = u32(t) < tokens ? inverse_of(peak_of(0, t)) : 0.0f;
#pragma unroll 1
        while (piece < pieces) {
            const u32 up = (piece / PARTS) & 1u, table = up ? L::TABLE : 0u, first = (piece & (PARTS - 1)) * PART;
            const u32* at = piece_at(job[0], piece);
            u32 token[RC], left = job[1];
            const int n = int(es::cbit<u32>(left));
#pragma unroll
            for (int i = 0; i < RC; ++i) { token[i] = left != 0 ? es::fbl<u32>(left) : 0u; left &= left - 1u; }
            simd<int, RC * ROWS> sums[DIGITS];
#pragma unroll
            for (int g = 0; g < DIGITS; ++g) sums[g] = 0;
            simd<u32, 1> drawn;
            simd<u32, 4> next_job = job;
            u32 next = pieces;
            const auto iteration = [&](simd<u32, ITER_WORDS>& now, simd<u32, ITER_WORDS>& ahead, int i) SYCL_ESIMD_FUNCTION {
                // the next iteration, or the next piece's first, is in flight while this one is decoded and multiplied
                if constexpr (!DEEP) {
                    if (i + 1 < PART) load_iteration<GB>(ahead, at + (i + 1) * ITER_WORDS);
                    else if (next < pieces) load_iteration<GB>(ahead, piece_at(next_job[0], next));
                }
                // the activation rows are asked for, then a step of weights is decoded while they come; quantized in place (registers)
                simd<i16, RC * 128> rows = 0;
#pragma unroll
                for (int t = 0; t < RC; ++t)
                    if (t < n) rows.template select<128, 1>(128 * t) = es::block_load<i16, 128>(reinterpret_cast<const i16*>(routed_inputs) + token[t] * D + (first + i) * 128);
                simd<u32, 128> b;
#ifdef GUP_READS       // measurement: the weights are read and folded, nothing else
#pragma unroll
                for (int k = 0; k < words_of(GB); ++k) sums[0].template select<16, 1>(0) ^= simd<u32, 16>(now.template select<16, 1>(16 * k));
                return;
#endif
                const auto decode = [&](int s) SYCL_ESIMD_FUNCTION {
#pragma unroll
                    for (int f = 0; f < 8; ++f) b.template select<16, 1>(16 * f) = decode_field<GB, LINKED>(now, s, f, table, copy);
                };
                decode(0);
#pragma unroll
                for (int t = 0; t < RC; ++t) {
                    if (t >= n) continue;
                    const float factor = inverse[token[t]];
#pragma unroll
                    for (int c = 0; c < 128; c += 32) {
                        simd<i16, 32> x = rows.template select<32, 1>(128 * t + c);
                        rows.template select<32, 1>(128 * t + c) =
                            es::convert<i16>(es::rnde<float, 32>(es::convert<float>(simd<half, 32>(x.template bit_cast_view<half>())) * factor));
                    }
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (s != 0) decode(s);
                    simd<i8, RC * 32> ah;
                    simd<u8, RC * 32> al;
#pragma unroll
                    for (int t = 0; t < RC; ++t) {
                        ah.template select<32, 1>(32 * t) = rows.template bit_cast_view<i8>().template select<32, 2>(256 * t + 64 * s + (DIGITS == 2 ? 1 : 0));
                        if constexpr (DIGITS == 2) al.template select<32, 1>(32 * t) = rows.template bit_cast_view<u8>().template select<32, 2>(256 * t + 64 * s);
                    }
                    sums[0] = xmx::dpas<8, RC, int, int, i8, i8>(sums[0], simd<i8, 512>(b.template bit_cast_view<i8>()), ah);
                    if constexpr (DIGITS == 2) sums[1] = xmx::dpas<8, RC, int, int, i8, u8>(sums[1], simd<i8, 512>(b.template bit_cast_view<i8>()), al);
                }
            };
            iteration(w[0], w[1], 0);
            drawn = es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(L::COUNTER));
            if constexpr (DEEP) load_iteration<GB>(w[0], at + 2 * ITER_WORDS);
            iteration(w[1], w[0], 1);
            if constexpr (DEEP) load_iteration<GB>(w[1], at + 3 * ITER_WORDS);
            next = drawn[0];
            if (next < pieces) next_job = es::slm_block_load<u32, 4>(L::JOBS + next / (2 * PARTS) * 16);
            iteration(w[0], w[1], 2);
            if constexpr (DEEP) if (next < pieces) load_iteration<GB>(w[0], piece_at(next_job[0], next));
            iteration(w[1], w[0], 3);
            if constexpr (DEEP) if (next < pieces) load_iteration<GB>(w[1], piece_at(next_job[0], next) + ITER_WORDS);
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (t >= n) continue;
                const u32 pair = token[t] * 9 + ((job[2] >> (4u * token[t])) & 15u);
#pragma unroll
                for (int g = 0; g < DIGITS; ++g)
                    es::slm_atomic_update<es::atomic_op::add, int, ROWS>(simd<u32, ROWS>(L::sum(pair, up, g), 4),
                                                                        simd<int, ROWS>(sums[g].template select<ROWS, 1>(ROWS * t)));
            }
            piece = next;
            job = next_job;
        }
#pragma unroll
        for (int i = 0; i < words_of(GB); i += 4) {                                                                     // as above
            settled(simd<u32, 16>(w[0].template select<16, 1>(16 * i)));
            if constexpr (DEEP) settled(simd<u32, 16>(w[1].template select<16, 1>(16 * i)));
        }
        es::barrier();

        // ---- the SwiGLU of the block, a thread a (token, route) pair ----
#pragma unroll 1
        for (u32 pair = tid; pair < tokens * 9; pair += THREADS) {
            const u32 t = pair / 9, route = pair % 9, row0 = block * ROWS;
            simd<float, ROWS> value[2], scale[2];
#pragma unroll
            for (int up = 0; up < 2; ++up) {
                value[up] = es::convert<float>(es::slm_block_load<int, ROWS>(L::sum(pair, up, 0)));
                if constexpr (DIGITS == 2) value[up] = value[up] * 256.0f + es::convert<float>(es::slm_block_load<int, ROWS>(L::sum(pair, up, 1)));
            }
            if (route < 8) {
                const u32 expert = es::block_load<u32, 1>(scratch + rec + REC_SEL + t * 8 + route)[0];
                const float step = peak_of(0, t) * (1.0f / PEAK);
                scale[0] = row_scales(aux, AUX_SC_GATE, expert * FF + row0) * step;
                scale[1] = row_scales(aux, AUX_SC_UP, expert * FF + row0) * step;
            } else {
                scale[0] = row_scales(aux, AUX_SC_SG, row0) * (peak_of(1, t) * (1.0f / PEAK));
                scale[1] = row_scales(aux, AUX_SC_SU, row0) * (peak_of(2, t) * (1.0f / PEAK));
            }
            const simd<float, ROWS> g = bf16_nearest(value[0] * scale[0]), u = bf16_nearest(value[1] * scale[1]);
            const simd<float, ROWS> gated = bf16_nearest(g * es::inv(es::exp(simd<float, ROWS>(-g)) + 1.0f));
            es::block_store<float, ROWS>(reinterpret_cast<float*>(scratch) + SCR_ACT + pair * FF + row0, bf16_nearest(gated * u));
        }
        if constexpr (LINKED) chain::signal(link, tid);
    });
}

// ---- passes of 9 to 32 rows (scratch layout moefuse::wide), SQ4 and SQ5: the arithmetic of the one-digit form above, so a row has the bits it
// has in a pass of up to eight rows. The rows of codes are made once for all groups by a launch of their own, in the place of the routed input's
// floats, which only the router's launch writes and no gate kernel reads. The work list has jobs of at most eight tokens (moefuse_common.h).
constexpr u32 WIDE_STEPS = 3 * D / 4;                        // words from a row's start: codes of the three inputs (routed, shared gate, shared up), then their steps

void quantise_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    u32* scratch = d.binding<u32>(7);
    constexpr int PARTS_ROW = 4, EACH = D / PARTS_ROW;
    queue.parallel_for(sycl::nd_range<1>(std::size_t(d.constants<Args>().tokens) * 3 * PARTS_ROW, PARTS_ROW), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<64>();
        const u32 group = u32(item.get_group(0)), t = group / 3, kind = group % 3, part = u32(item.get_local_id(0));
        simd<float, EACH> x;
        if (kind == 0) {
            const half* from = reinterpret_cast<const half*>(scratch + wide::XH) + t * D + part * EACH;
            simd<half, EACH> v;
#pragma unroll
            for (int i = 0; i < EACH; i += 128) v.template select<128, 1>(i) = es::block_load<half, 128>(from + i);
            x = es::convert<float>(v);
        } else {
            const float* from = reinterpret_cast<const float*>(scratch) + wide::XR + kind * wide::XR_KIND + t * D + part * EACH;
#pragma unroll
            for (int i = 0; i < EACH; i += 64) x.template select<64, 1>(i) = es::block_load<float, 64>(from + i);
        }
        es::slm_block_store<float, 1>(part * 4, simd<float, 1>(es::hmax<float>(simd<float, EACH>(es::abs(x)))));
        es::barrier();
        const float peak = es::hmax<float>(es::slm_block_load<float, PARTS_ROW>(0)), inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
        u32* row = scratch + wide::XR + t * D;
#pragma unroll
        for (int i = 0; i < EACH; i += 128) {
            simd<i8, 128> codes;
            simd<u8, 128> none;
            quantize<1>(simd<float, 128>(x.template select<128, 1>(i)), inverse, codes, none);
            es::block_store<u32, 32>(row + (kind * D + part * EACH + i) / 4, simd<u32, 32>(codes.template bit_cast_view<u32>()));
        }
        if (part == 0) es::block_store<float, 1>(reinterpret_cast<float*>(row) + WIDE_STEPS + kind, simd<float, 1>(peak * (1.0f / 127.0f)), es::properties{es::alignment<4>});
    });
}

// pair / 9 for the pairs of a wide pass. The compiler makes a division of several pairs a call, and the check of the machine code follows none.
GUP_INLINE u32 token_of(u32 pair) { return (pair * 7282u) >> 16; }
static_assert([] { for (u32 p = 0; p < wide::PAIRS; ++p) if ((p * 7282u) >> 16 != p / 9) return false; return true; }());

template<int GB> void launch_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    static_assert(GB < 12);
    constexpr int RC = 8;                                    // tokens of a job
    constexpr u32 THREADS = 64, SUM = ROWS * 4, SUMS = 0, JOBS = SUMS + wide::PAIRS * 2 * SUM, COUNTER = JOBS + wide::JOBS * wide::WORK_WORDS * 4, BYTES = COUNTER + 64;
    static_assert(BYTES <= 131072 && wide::JOBS == 4 * THREADS && wide::WORK_WORDS == 8);
    constexpr u32 ITER_WORDS = u32(words_of(GB)) * 16, EXPERT = u32(BLOCKS) * ITERATIONS * ITER_WORDS;
    const u32* gate_bank = d.binding<const u32>(0);
    const u32* up_bank = d.binding<const u32>(1);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    const u32 tokens = d.constants<Args>().tokens;
    quantise_wide(queue, d);
    queue.parallel_for(sycl::nd_range<1>(std::size_t(BLOCKS) * THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<BYTES>();
        const u32 block = u32(item.get_group(0)), tid = u32(item.get_local_id(0));
        const bool has_shared = tid < u32(SHARED_PIECES);
        const u32* list = scratch + wide::WORK;
        const simd<u32, 1> count = es::block_load<u32, 1>(scratch + wide::REC_NWORK);
        simd<u32, 32> first_jobs = es::block_load<u32, 32>(list);          // jobs 0 to 3: those of the first pieces
        const simd<u32, 32> mine = es::block_load<u32, 32>(list + tid * 32);     // four jobs a thread to the local memory
        const u32 pieces = es::min<u32>(count[0], wide::JOBS) * 2 * PARTS;
        const auto codes_at = [=](u32 kind, u32 token, u32 iteration) GUP_LAMBDA {
            return reinterpret_cast<const i8*>(scratch + wide::XR + token * D) + kind * D + iteration * 128;
        };
        const auto load_codes = [&](simd<i8, RC * 128>& a, int t, const i8* from) GUP_LAMBDA {
            simd<u32, 32> words = es::block_load<u32, 32>(reinterpret_cast<const u32*>(from));
            a.template select<128, 1>(128 * t) = words.template bit_cast_view<i8>();
        };
        const auto pair_of = [](const simd<u32, 8>& job, int t) GUP_LAMBDA { return (u32(job[2 + t / 2]) >> (16 * (t & 1))) & 0xffffu; };
        const auto piece_at = [=](u32 expert, u32 piece) GUP_LAMBDA {
            const u32* bank = (piece & PARTS) ? up_bank : gate_bank;
            return bank + (std::size_t(expert) * EXPERT + (block * ITERATIONS + (piece & (PARTS - 1)) * PART) * ITER_WORDS);
        };
        const auto add = [](u32 pair, u32 up, simd<int, ROWS> v) GUP_LAMBDA {
            es::slm_atomic_update<es::atomic_op::add, int, ROWS>(simd<u32, ROWS>(SUMS + (pair * 2 + up) * SUM, 4), v);
        };

        // the first weights, before anything waits
        u32 piece = tid - SHARED_PIECES;
        simd<u32, 8> job = 0u;
        simd<u32, ITER_WORDS> w[2];
        simd<u32, 512> sw;
        if (has_shared) {
            const u32* surface = shared_w + (tid >= u32(ITERATIONS) ? SH_UP / 4 : 0u) + std::size_t(block) * ROWS * (D / 4);
#pragma unroll
            for (int s = 0; s < 4; ++s)
                sw.template select<128, 1>(128 * s) =
                    es::load_2d<u32, 8, ROWS, 1, true, false>(surface, D - 1, ROWS - 1, D - 1, int((tid % ITERATIONS) * 32 + 8 * s), 0);
        } else if (piece < pieces) {
            job = first_jobs.template select<8, 1>(8 * (piece / (2 * PARTS)));
            load_iteration<GB>(w[0], piece_at(job[0] & (EXPERTS - 1), piece));
        }
        es::slm_block_store<u32, 32>(JOBS + tid * 128, mine);
#pragma unroll 1
        for (u32 pair = tid; pair < tokens * 9; pair += THREADS) es::slm_block_store<u32, 2 * ROWS>(SUMS + pair * 2 * SUM, simd<u32, 2 * ROWS>(0u));
        if (tid == 0) es::slm_block_store<u32, 1>(COUNTER, simd<u32, 1>(u32(THREADS - SHARED_PIECES)));
        es::barrier();

        simd<i8, RC * 128> a;
        if (has_shared) {
            const u32 up = tid / ITERATIONS;
#pragma unroll 1
            for (u32 token0 = 0; token0 < tokens; token0 += RC) {
                a = 0;
#pragma unroll
                for (int t = 0; t < RC; ++t) if (token0 + t < tokens) load_codes(a, t, codes_at(1 + up, token0 + t, tid % ITERATIONS));
                simd<int, RC * ROWS> sums = 0;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<u32, 128> b = sw.template select<128, 1>(128 * s);
                    simd<i8, RC * 32> ah;
#pragma unroll
                    for (int t = 0; t < RC; ++t) ah.template select<32, 1>(32 * t) = a.template select<32, 1>(128 * t + 32 * s);
                    sums = xmx::dpas<8, RC, int, int, i8, i8>(sums, simd<i8, 512>(b.template bit_cast_view<i8>()), ah);
                }
#pragma unroll
                for (int t = 0; t < RC; ++t) if (token0 + t < tokens) add((token0 + t) * 9 + 8, up, sums.template select<ROWS, 1>(ROWS * t));
            }
            piece = es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(COUNTER))[0];
            if (piece < pieces) {
                job = es::slm_block_load<u32, 8>(JOBS + piece / (2 * PARTS) * 32);
                load_iteration<GB>(w[0], piece_at(job[0] & (EXPERTS - 1), piece));
            }
        }

#pragma unroll 1
        while (piece < pieces) {
            const u32 up = (piece / PARTS) & 1u, first = (piece & (PARTS - 1)) * PART, n = job[1];
            const u32* at = piece_at(job[0] & (EXPERTS - 1), piece);
            u32 pair[RC], token[RC];
#pragma unroll
            for (int t = 0; t < RC; ++t) { pair[t] = u32(t) < n ? pair_of(job, t) : 0u; token[t] = token_of(pair[t]); }
            simd<int, RC * ROWS> sums = 0;
            simd<u32, 8> next_job = job;
            u32 next = pieces;
            const auto iteration = [&](simd<u32, ITER_WORDS>& now, simd<u32, ITER_WORDS>& ahead, int i) GUP_LAMBDA {
                // the next iteration, or the next piece's first, is in flight while this one is decoded and multiplied
                if (i + 1 < PART) load_iteration<GB>(ahead, at + (i + 1) * ITER_WORDS);
                else if (next < pieces) load_iteration<GB>(ahead, piece_at(next_job[0] & (EXPERTS - 1), next));
                a = 0;
#pragma unroll
                for (int t = 0; t < RC; ++t) if (u32(t) < n) load_codes(a, t, codes_at(0, token[t], first + i));
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<u32, 128> b;
#pragma unroll
                    for (int f = 0; f < 8; ++f) b.template select<16, 1>(16 * f) = decode_field<GB, false>(now, s, f, 0u, simd<u32, 16>(0u));
                    simd<i8, RC * 32> ah;
#pragma unroll
                    for (int t = 0; t < RC; ++t) ah.template select<32, 1>(32 * t) = a.template select<32, 1>(128 * t + 32 * s);
                    sums = xmx::dpas<8, RC, int, int, i8, i8>(sums, simd<i8, 512>(b.template bit_cast_view<i8>()), ah);
                }
            };
            iteration(w[0], w[1], 0);
            const simd<u32, 1> drawn = es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(COUNTER));
            iteration(w[1], w[0], 1);
            next = drawn[0];
            if (next < pieces) next_job = es::slm_block_load<u32, 8>(JOBS + next / (2 * PARTS) * 32);
            iteration(w[0], w[1], 2);
            iteration(w[1], w[0], 3);
#pragma unroll
            for (int t = 0; t < RC; ++t) if (u32(t) < n) add(pair[t], up, sums.template select<ROWS, 1>(ROWS * t));
            piece = next;
            job = next_job;
        }
        // a thread without a piece has not used these: no thread may end with a load on its way
        settled(count); settled(first_jobs); settled(mine); settled(job);
#pragma unroll
        for (int i = 0; i < words_of(GB); i += 4) settled(simd<u32, 16>(w[0].template select<16, 1>(16 * i)));
#pragma unroll
        for (int s = 0; s < 4; ++s) settled(simd<u32, 16>(sw.template select<16, 1>(128 * s)));
        es::barrier();

        // the SwiGLU of the block, a thread a (token, route) pair
#pragma unroll 1
        for (u32 pair = tid; pair < tokens * 9; pair += THREADS) {
            const u32 t = token_of(pair), route = pair - 9 * t, row0 = block * ROWS;
            const auto word = es::properties{es::alignment<4>};
            const float* steps = reinterpret_cast<const float*>(scratch) + wide::XR + t * D + WIDE_STEPS;
            const simd<float, 4> step = es::block_load<float, 4>(steps, word);
            simd<float, ROWS> scale[2];
            if (route < 8) {
                const u32 expert = es::block_load<u32, 1>(scratch + wide::REC_SEL + t * 8 + route)[0];
                scale[0] = row_scales(aux, AUX_SC_GATE, expert * FF + row0) * float(step[0]);
                scale[1] = row_scales(aux, AUX_SC_UP, expert * FF + row0) * float(step[0]);
            } else {
                scale[0] = row_scales(aux, AUX_SC_SG, row0) * float(step[1]);
                scale[1] = row_scales(aux, AUX_SC_SU, row0) * float(step[2]);
            }
            const simd<float, ROWS> g = bf16_nearest(es::convert<float>(es::slm_block_load<int, ROWS>(SUMS + pair * 2 * SUM)) * scale[0]);
            const simd<float, ROWS> u = bf16_nearest(es::convert<float>(es::slm_block_load<int, ROWS>(SUMS + (pair * 2 + 1) * SUM)) * scale[1]);
            const simd<float, ROWS> gated = bf16_nearest(g * es::inv(es::exp(simd<float, ROWS>(-g)) + 1.0f));
            es::block_store<float, ROWS>(reinterpret_cast<float*>(scratch) + wide::ACT + pair * FF + row0, bf16_nearest(gated * u));
        }
    });
}

enum class Mode { by_format, fp16, a8, a16 };
Mode mode() {
    static const Mode value = [] {
        const char* v = shifter::host::sycl_diagnostics.moe_gate_up.get();
        const std::string name = v ? v : "";
        return name == "a16" ? Mode::a16 : name == "a8" ? Mode::a8 : name == "fp16" ? Mode::fp16 : Mode::by_format;
    }();
    return value;
}

template<int GB, int RC> bool launch_mode(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    if constexpr (GB < 12) mode() == Mode::a16 ? launch<GB, RC, 2, false>(queue, d) : launch<GB, RC, 1, false>(queue, d);
    else if (d.link) mode() == Mode::a8 ? launch<GB, RC, 1, true>(queue, d) : launch<GB, RC, 2, true>(queue, d);
    else mode() == Mode::a8 ? launch<GB, RC, 1, false>(queue, d) : launch<GB, RC, 2, false>(queue, d);
    return true;
}
template<int GB> bool launch_rows(sycl::queue& queue, const shifter_sycl::Dispatch& d, u32 tokens) {
    if constexpr (GB < 12) if (tokens > 8) { launch_wide<GB>(queue, d); return true; }
    if (tokens <= 2) return launch_mode<GB, 2>(queue, d);
    if (tokens <= 4) return launch_mode<GB, 4>(queue, d);
    return launch_mode<GB, 8>(queue, d);
}

}  // namespace

bool gate_up_int8_takes(const shifter_sycl::Dispatch& d, int bits) {
    const u32 tokens = d.constants<Args>().tokens;
    // The plain formats need no lookup: INT8 (a layer of 8 rows and 34 experts in SQ4: 84 us against 108). The SIQ formats stay in FP16: whole rounds of
    // SQ3_K_XL gain 0.1 ms at 8 rows and nothing below. Every width of a format, one row included, has one arithmetic, so that an answer does not
    // depend on how many guesses were verified together.
    const bool wanted = mode() == Mode::by_format ? bits < 12 : mode() != Mode::fp16;
    // Above eight rows the plain formats only (launch_wide), in their one-digit form.
    const bool rows = tokens >= 1 && (tokens <= 8 || (tokens <= wide::TOKENS && bits < 12 && mode() != Mode::a16));
    return wanted && rows && reinterpret_cast<std::uintptr_t>(d.binding<const u32>(3)) % 64 == 0;      // the 2D loads of the shared rows
}

shifter_sycl::LinkUse gate_up_int8_link(const shifter_sycl::Dispatch& d, int bits) {
    if ((bits != 14 && bits != 17) || mode() == Mode::by_format || !gate_up_int8_takes(d, bits)) return {};
    return {u32(BLOCKS), true, 0, u32(kThreads<true>), bits == 14 ? Local<14, 8, 2, true>::BYTES : Local<17, 8, 2, true>::BYTES, 128, u32(BLOCKS)};
}

bool gate_up_int8(sycl::queue& queue, const shifter_sycl::Dispatch& d, int bits) {
    const u32 tokens = d.constants<Args>().tokens;
    if (!gate_up_int8_takes(d, bits)) return false;
    if (bits != 4 && bits != 5 && bits != 14 && bits != 17) return false;
    if (bits < 12 && d.constants<Args>().sharedBits % 8 != 0) return false;          // the shared pieces are read as SQ8
    if (bits == 4) return launch_rows<4>(queue, d, tokens);
    if (bits == 5) return launch_rows<5>(queue, d, tokens);
    if (bits == 14) return launch_rows<14>(queue, d, tokens);
    if (bits == 17) return launch_rows<17>(queue, d, tokens);
    return false;
}

}  // namespace moefuse
