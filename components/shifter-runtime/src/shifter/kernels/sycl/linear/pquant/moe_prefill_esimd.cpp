#include "shifter/kernels/sycl/linear/pquant/moe_prefill.h"

#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <stdexcept>

// ESIMD prefill GEMM for the SIQ expert banks ("lane layout"). One hardware thread owns up to 64 sorted tokens by 32
// weight rows. The signed INT8 weights it decodes feed the INT8 DPAS straight from registers, so each weight is
// decoded once for all of those tokens:
//
//   * lane = weight row.  Rows are stored interleaved in blocks of 16: per 128 columns ("iteration") a block holds a
//     few dwords per row, arranged [dword][row in block], so one 64-byte block load gives a register that holds the
//     same dword of sixteen rows (layouts below).
//   * A codebook lookup is a conflict-free gather from a sixteen-fold replicated table in SLM (lane l reads copy l).
//     Its result is exactly one dword (four weights) of the VNNI B operand of the DPAS.
//   * Signs (SIQ300/SIQ350) are applied with a carry-free SWAR negation (m ^ M) + x, where x holds 1 in the negated
//     bytes and M = 255 * x. This needs nonzero magnitudes in negated positions; the repack clears the sign of a zero
//     magnitude.
//   * The thread software-pipelines its work: while the DPAS of step s run, the ALU decodes step s + 1 and the loads
//     of the weights of step s + 2 and of the activations of step s + 1 are in flight.
//
// Lane layouts, dwords per row of one 128-column iteration (32 fields of four weights; step = 8 fields):
//   SIQ300 (12 bits): per step D0 D1 S: eight 8-bit codebook indices (D0: fields 0-3, D1: fields 4-7) and the signs
//                     S (bit 8*b+f = sign of weight b of field f).
//   SIQ350 (14 bits): the twelve SIQ300 dwords, then H0 H1: the two high index bits of each field, two steps per dword
//                     (bits 2*f + 16*(step&1)).
//   SQ4 (18 dwords):  sixteen dwords of biased code nibbles (step s, field f: dword 4*s + f/2, high halves when f is odd), then two
//                     dwords of states (two bits a field, two steps a dword).
//   SQ5 (22), SQ6 (26): as SQ4, then the codes' bits above the nibble: SQ5 one dword a step (bit 8*b+f), SQ6 two (bits 8*b+2*(f%4)).
//   SQ8 (32):         the operand of the matrix engine itself, dword 8*s + f: nothing to decode, the loads feed the DPAS.
//   SIQ425 (17 bits): per step A0 A1 B0 B1: eight 8-bit first-book pair indices and the low 8 bits of eight second-book
//                     pair indices; then H: bit 8*step+f is the ninth bit of the second index of field f.
//
// The grid is persistent: every thread loops over (group of 64 sorted tokens, slice of 32 weight rows) items. The
// replicated codebook table lives in SLM for the lifetime of the work group.

namespace shifter_native::ops::sycl_backend {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using BF = sycl::ext::oneapi::bfloat16;
using u32x16 = simd<std::uint32_t, 16>;

constexpr int kStep = 32;
constexpr int kIteration = 128;
constexpr int kThreadRows = 32;
constexpr int kGroupTokens = 64;

template<int Bits> struct Lane;
template<> struct Lane<12> {      // SIQ300 gate/up
    static constexpr int words = 12, regs = 3, table_dwords = 256 * 16, width = 2048, threads = 8, per_core = 4;
};
template<> struct Lane<14> {      // SIQ350 down
    static constexpr int words = 14, regs = 4, table_dwords = 1024 * 16, width = 512, threads = 16, per_core = 2;
};
template<> struct Lane<17> {      // SIQ425 down
    static constexpr int words = 17, regs = 5, table_dwords = 768 * 16, width = 512, threads = 16, per_core = 2;
};

// SQ3 prefill. The existing SIQ down kernels use the same encodings at K512.
// Separate specialization tags keep their layouts and compile-time K loops intact.
template<> struct Lane<114> : Lane<14> { static constexpr int width=2048; };
template<> struct Lane<117> : Lane<17> { static constexpr int width=2048; };
template<> struct Lane<18> {
    static constexpr int words=18, regs=5, table_dwords=1024, width=512, threads=16, per_core=2;
};
template<> struct Lane<22> : Lane<18> { static constexpr int words=22, regs=6; };     // SQ5
template<> struct Lane<26> : Lane<18> { static constexpr int words=26, regs=7; };     // SQ6
template<> struct Lane<32> : Lane<18> { static constexpr int words=32, regs=8; };     // SQ8
template<> struct Lane<118> : Lane<18> { static constexpr int width=2048; };          // gate/up
template<> struct Lane<122> : Lane<22> { static constexpr int width=2048; };
template<> struct Lane<126> : Lane<26> { static constexpr int width=2048; };
template<> struct Lane<132> : Lane<32> { static constexpr int width=2048; };

// Code bits of the SQ formats with states (0: another format).
template<int Bits> inline constexpr int sq_bits = Bits % 100 == 18 ? 4 : Bits % 100 == 22 ? 5 : Bits % 100 == 26 ? 6 : 0;
template<int Bits> inline constexpr bool sq8 = Bits % 100 == 32;

constexpr int bits_of(PackedRowEncoding encoding) {
    if (encoding == PackedRowEncoding::SQ5) return 22;
    if (encoding == PackedRowEncoding::SQ6) return 26;
    if (encoding == PackedRowEncoding::SQ8) return 32;
    return encoding == PackedRowEncoding::SQ4 ? 18 : encoding == PackedRowEncoding::SIQ300 ? 12 : encoding == PackedRowEncoding::SIQ350 ? 14 : 17;
}

inline std::uint32_t bit_field(const std::uint8_t* row, std::int64_t bit, int count) {
    const std::int64_t first = bit >> 3;
    const std::uint32_t value = std::uint32_t(row[first]) | (std::uint32_t(row[first + 1]) << 8) | (std::uint32_t(row[first + 2]) << 16);
    return (value >> (bit & 7)) & ((1u << count) - 1u);
}

// ---- weights of one 32-column step of a 16-row tile: loads and decode -----------------------------------------------

template<int Bits>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void load_step(
    simd<std::uint32_t, Lane<Bits>::regs * 16>& w, const std::uint32_t* iteration, int step) {
    if constexpr (sq_bits<Bits> != 0) {
        w.template select<64, 1>(0) = es::block_load<std::uint32_t, 64>(iteration + step * 64);
        w.template select<16, 1>(64) = es::block_load<std::uint32_t, 16>(iteration + (16 + step/2)*16);
        if constexpr (sq_bits<Bits> == 5) w.template select<16, 1>(80) = es::block_load<std::uint32_t, 16>(iteration + (18 + step)*16);
        if constexpr (sq_bits<Bits> == 6) w.template select<32, 1>(80) = es::block_load<std::uint32_t, 32>(iteration + (18 + 2*step)*16);
    } else if constexpr (Bits == 17 || Bits == 117) {
        w.template select<64, 1>(0) = es::block_load<std::uint32_t, 64>(iteration + step * 64);
        w.template select<16, 1>(64) = es::block_load<std::uint32_t, 16>(iteration + 16 * 16);
    } else {
        w.template select<32, 1>(0) = es::block_load<std::uint32_t, 32>(iteration + step * 48);
        w.template select<16, 1>(32) = es::block_load<std::uint32_t, 16>(iteration + step * 48 + 32);
        if constexpr (Bits == 14 || Bits == 114) w.template select<16, 1>(48) = es::block_load<std::uint32_t, 16>(iteration + (12 + (step >> 1)) * 16);
    }
}

// An SQ8 step is the DPAS operand.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void load_operand(simd<std::uint32_t, 128>& bits, const std::uint32_t* iteration, int step) {
    bits.template select<64, 1>(0) = es::block_load<std::uint32_t, 64>(iteration + step * 128);
    bits.template select<64, 1>(64) = es::block_load<std::uint32_t, 64>(iteration + step * 128 + 64);
}

// Field f (0..7) of the step: one VNNI dword (four signed weights) for each of the sixteen rows.
template<int Bits, int STEP>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void decode_field(
    simd<std::uint32_t, Lane<Bits>::regs * 16>& w, int f, simd<std::uint32_t, 128>& bits, const u32x16& lane4) {
    if constexpr (constexpr int N = sq_bits<Bits>; N != 0) {
        u32x16 n = w.template select<16,1>(16*(f/2));
        u32x16 h = w.template select<16,1>(64);
        u32x16 high = 0;
        if constexpr (N != 4) high = w.template select<16,1>(80 + (N == 6 ? 16*(f>>2) : 0));
        bits.template select<16,1>(16*f)=sq_weights<N, u32x16>(sq_lane_codes<N, u32x16>(n, high, f), u32x16(h>>(16*(STEP&1)+2*f)));
    } else if constexpr (Bits == 17 || Bits == 117) {
        u32x16 a = w.template select<16, 1>(16 * (f >> 2));
        u32x16 b = w.template select<16, 1>(32 + 16 * (f >> 2));
        const u32x16 h = w.template select<16, 1>(64);
        const int shift = 8 * STEP + f;       // ninth index bit of the second pair, moved to bit 14 (x 16384 = 256 pairs)
        const u32x16 high = (shift <= 14 ? (h << (14 - shift)) : (h >> (shift - 14))) & 0x4000u;
        const u32x16 first = es::slm_gather<std::uint32_t, 16>(
            u32x16(a.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4);
        const u32x16 second = es::slm_gather<std::uint32_t, 16>(
            u32x16(b.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4 + high + 16384u);
        bits.template select<16, 1>(16 * f) = first | second;
    } else {
        u32x16 d = w.template select<16, 1>(f < 4 ? 0 : 16);
        const u32x16 s = w.template select<16, 1>(32);
        u32x16 offset = u32x16(d.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4;
        if constexpr (Bits == 14 || Bits == 114) {
            const u32x16 h = w.template select<16, 1>(48);
            const int shift = 2 * f + 16 * (STEP & 1);     // two high index bits, moved to bits 14-15 (x 16384 = 256 entries)
            offset += (shift <= 14 ? (h << (14 - shift)) : (h >> (shift - 14))) & 0xC000u;
        }
        const u32x16 magnitude = es::slm_gather<std::uint32_t, 16>(offset);
        const u32x16 x = (s >> f) & 0x01010101u;
        bits.template select<16, 1>(16 * f) = (magnitude ^ (x * 255u)) + x;
    }
}

// Signed weight of every row of a 16-row tile at one column (protected-activation corrections).
template<int Bits>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, 16> column_weight(
    const std::uint32_t* tile, int column, const u32x16& lane4) {
    constexpr int words = Lane<Bits>::words;
    const int iteration = column >> 7, step = (column >> 5) & 3, field = (column >> 2) & 7, b = column & 3;
    const std::uint32_t* base = tile + iteration * words * 16;
    if constexpr (constexpr int N = sq_bits<Bits>; N != 0 || sq8<Bits>) {
        u32x16 word;
        if constexpr (N == 0) word = es::block_load<std::uint32_t,16>(base+(step*8+field)*16);
        else {
            u32x16 n=es::block_load<std::uint32_t,16>(base+(step*4+field/2)*16);
            u32x16 h=es::block_load<std::uint32_t,16>(base+(16+step/2)*16);
            u32x16 high=0;
            if constexpr (N == 5) high=es::block_load<std::uint32_t,16>(base+(18+step)*16);
            if constexpr (N == 6) high=es::block_load<std::uint32_t,16>(base+(18+2*step+(field>>2))*16);
            word=sq_weights<N, u32x16>(sq_lane_codes<N, u32x16>(n,high,field),u32x16(h>>(16*(step&1)+2*field)));
        }
        simd<std::int32_t,16> value=simd<std::int32_t,16>(word<<(24-8*b));
        value >>= 24;
        return simd<float,16>(value);
    } else if constexpr (Bits == 17 || Bits == 117) {
        const u32x16 a = es::block_load<std::uint32_t, 16>(base + (4 * step + (field >> 2)) * 16);
        const u32x16 c = es::block_load<std::uint32_t, 16>(base + (4 * step + 2 + (field >> 2)) * 16);
        const u32x16 h = es::block_load<std::uint32_t, 16>(base + 16 * 16);
        const u32x16 first = (a >> (8 * (field & 3))) & 0xffu;
        const u32x16 second = ((c >> (8 * (field & 3))) & 0xffu) | (((h >> (8 * step + field)) & 1u) << 8);
        const u32x16 word = es::slm_gather<std::uint32_t, 16>(first * 64u + lane4) |
                            es::slm_gather<std::uint32_t, 16>(16384u + second * 64u + lane4);
        simd<std::int32_t, 16> value = simd<std::int32_t, 16>(word << (24 - 8 * b));
        value >>= 24;
        return simd<float, 16>(value);
    } else {
        const u32x16 d = es::block_load<std::uint32_t, 16>(base + (3 * step + (field >> 2)) * 16);
        const u32x16 s = es::block_load<std::uint32_t, 16>(base + (3 * step + 2) * 16);
        u32x16 index = (d >> (8 * (field & 3))) & 0xffu;
        if constexpr (Bits == 14 || Bits == 114) {
            const u32x16 h = es::block_load<std::uint32_t, 16>(base + (12 + (step >> 1)) * 16);
            index |= ((h >> (2 * field + 16 * (step & 1))) & 3u) << 8;
        }
        const u32x16 word = es::slm_gather<std::uint32_t, 16>(index * 64u + lane4);
        simd<std::int32_t, 16> magnitude = simd<std::int32_t, 16>(word << (24 - 8 * b));
        magnitude >>= 24;
        const simd<std::int32_t, 16> negative = simd<std::int32_t, 16>((s >> (8 * b + field)) & 1u);
        return simd<float, 16>(magnitude - negative * magnitude * 2);
    }
}

// ---- the K loop ------------------------------------------------------------------------------------------------------

// One step (32 columns) of the software pipeline. P is the step's position in its iteration. The DPAS of this step use
// bits[P & 1]; the next step is decoded into bits[(P + 1) & 1] from w[(P + 1) & 1]; the words of the step after that are
// loaded into w[P & 1], whose previous content was consumed during the previous step.
// SQ8 has no decode: its loads fill the operand buffer of the step after the next, one of four (the registers of bits and w together).
template<int Bits> inline constexpr int kOperands = sq8<Bits> ? 4 : 2;
template<int Bits, int MT, int P>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void kstep(
    simd<std::int32_t, 128> (&acc)[MT][2], simd<std::uint32_t, 128> (&bits)[kOperands<Bits>][2],
    simd<std::uint32_t, sq8<Bits> ? 16 : Lane<Bits>::regs * 16> (&w)[2][2], simd<std::int8_t, 256 * (MT / 2)> (&a)[2],
    const std::uint32_t* const (&tile)[2], const std::int8_t* a_base, unsigned a_rows, int row0, const u32x16& lane4, int it) {
    using L = Lane<Bits>;
    constexpr int kIters = L::width / kIteration, kHalf = MT / 2, kSlots = MT * 2, kFields = 16 / kSlots;
    constexpr int kCur = P & (kOperands<Bits> - 1), kNext = (P + 1) & 1;
    {
        constexpr int add = (P + 2) >> 2, next_step = (P + 2) & 3;
        const int next_iteration = it + add < kIters ? it + add : kIters - 1;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const std::uint32_t* from = tile[n] + next_iteration * (L::words * 16);
            if constexpr (sq8<Bits>) load_operand(bits[(P + 2) & 3][n], from, next_step);
            else load_step<Bits>(w[kCur][n], from, next_step);
        }
    }
    const int k_next = P < 3 ? it * kIteration + (P + 1) * kStep : (it + 1 < kIters ? (it + 1) * kIteration : it * kIteration + 3 * kStep);
    #pragma unroll
    for (int slot = 0; slot < kSlots; ++slot) {
        const int m = slot / 2, n = slot % 2;
        acc[m][n] = xmx::dpas<8, 8, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(
            acc[m][n], bits[kCur][n].template bit_cast_view<std::int8_t>().read(),
            a[m / kHalf].template select<256, 1>(256 * (m % kHalf)).read());
        if constexpr (!sq8<Bits>) {
            #pragma unroll
            for (int q = 0; q < kFields; ++q) {
                const int g = slot * kFields + q;
                decode_field<Bits, (P + 1) & 3>(w[kNext][g / 8], g % 8, bits[kNext][g / 8], lane4);
            }
        }
        if ((slot + 1) % (kSlots / 2) == 0) {
            const int half = slot / (kSlots / 2);
            a[half] = es::load_2d<std::int8_t, 32, 4 * MT, 1>(a_base, unsigned(L::width) - 1, a_rows, unsigned(L::width) - 1,
                                                              k_next, row0 + 4 * MT * half);
        }
    }
}

template<int Bits, int MT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void kloop(
    simd<std::int32_t, 128> (&acc)[MT][2], const std::uint32_t* const (&tile)[2], const std::int8_t* a_base, unsigned a_rows,
    int row0, const u32x16& lane4) {
    using L = Lane<Bits>;
    constexpr int kIters = L::width / kIteration, kHalf = MT / 2;
    simd<std::uint32_t, sq8<Bits> ? 16 : L::regs * 16> w[2][2];
    simd<std::uint32_t, 128> bits[kOperands<Bits>][2];
    simd<std::int8_t, 256 * kHalf> a[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            if constexpr (sq8<Bits>) load_operand(bits[j][n], tile[n], j);
            else load_step<Bits>(w[j][n], tile[n], j);
        }
    #pragma unroll
    for (int half = 0; half < 2; ++half)
        a[half] = es::load_2d<std::int8_t, 32, 4 * MT, 1>(a_base, unsigned(L::width) - 1, a_rows, unsigned(L::width) - 1,
                                                          0, row0 + 4 * MT * half);
    if constexpr (!sq8<Bits>)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            #pragma unroll
            for (int f = 0; f < 8; ++f) decode_field<Bits, 0>(w[0][n], f, bits[0][n], lane4);
    #pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
        kstep<Bits, MT, 0>(acc, bits, w, a, tile, a_base, a_rows, row0, lane4, it);
        kstep<Bits, MT, 1>(acc, bits, w, a, tile, a_base, a_rows, row0, lane4, it);
        kstep<Bits, MT, 2>(acc, bits, w, a, tile, a_base, a_rows, row0, lane4, it);
        kstep<Bits, MT, 3>(acc, bits, w, a, tile, a_base, a_rows, row0, lane4, it);
    }
}

// ---- one work item: 64 sorted tokens (up to MT blocks of 8 are live) x 32 weight rows ---------------------------------

inline constexpr auto kCachedHint = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};

// Cache prefetches that hide the latency of an item's boundaries (measured per encoding, layer-20 routes, 2,048 tokens):
// the epilogue operands (token scales, correction counts, row scales) help both down banks (SIQ425 473 -> 415 us, SIQ350
// 371 -> 369) and cost the gate/up bank 4%; the first weight steps and activation tile of the thread's next item help
// SIQ350 (369 -> 358 us with the above) and hurt gate/up by 18%.
template<int Bits> inline constexpr bool kPrefetchEpilogue = Bits != 12;
template<int Bits> inline constexpr bool kPrefetchNextItem = Bits == 14;

template<int Bits, int MT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void item_run(
    const std::uint32_t* const (&tile)[2], const std::uint16_t* row_scales, const ProtectedA8Input& input,
    unsigned a_rows, std::uint16_t* output, int rows_per_expert, int row0, int first_row, int blocks,
    const std::uint32_t* const (&next_tile)[2], int next_row0, bool has_next) {
    if constexpr (kPrefetchEpilogue<Bits>) {
        es::prefetch<float, MT * 8>(input.scales + row0, kCachedHint);
        es::prefetch<int, MT * 8>(input.correction_counts + row0, kCachedHint);
        es::prefetch<std::uint32_t, 16>(reinterpret_cast<const std::uint32_t*>(row_scales + first_row), kCachedHint);
    }
    simd<std::int32_t, 128> acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;
    const u32x16 lane4(0, 4);
#ifndef LANES_NO_LOOP
    kloop<Bits, MT>(acc, tile, input.codes, a_rows, row0, lane4);
#endif
    if constexpr (kPrefetchNextItem<Bits>) {
        if (has_next) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                es::prefetch<std::uint32_t, 64>(next_tile[n], kCachedHint);
                es::prefetch<std::uint32_t, 64>(next_tile[n] + 64, kCachedHint);
            }
            es::prefetch_2d<std::int8_t, 32, 32, 1>(input.codes, unsigned(Lane<Bits>::width) - 1, a_rows, unsigned(Lane<Bits>::width) - 1,
                                                    0, next_row0, kCachedHint);
        }
    }
#ifdef LANES_NO_EPILOGUE
    {
        simd<std::int32_t, 128> total = acc[0][0];
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                if (m != 0 || n != 0) total ^= acc[m][n];
        if (total[0] == 12345) output[0] = 1;
        return;
    }
#endif

    // Epilogue: token scale, row scale, BF16 store.
    simd<float, MT * 8> token_scale = es::block_load<float, MT * 8>(input.scales + row0);
    simd<float, 16> row_scale[2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        u32x16 raw = es::block_load<std::uint16_t, 16>(row_scales + first_row + 16 * n);
        raw <<= 16;
        row_scale[n] = raw.template bit_cast_view<float>().read();
    }
#ifdef LANES_DUMP_SUMS
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        if (m < blocks)
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                es::store_2d<std::int32_t, 16, 8>(reinterpret_cast<std::int32_t*>(output), unsigned(rows_per_expert) * 4 - 1, a_rows,
                                                  unsigned(rows_per_expert) * 4 - 1, first_row + 16 * n, row0 + 8 * m, acc[m][n]);
    return;
#endif
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < blocks) {
            simd<std::uint16_t, 256> packed_out;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                simd<float, 128> f = acc[m][n];
                f *= token_scale.template select<8, 1>(8 * m).template replicate_vs_w_hs<8, 1, 16, 0>(0);
                f *= row_scale[n].template replicate<8>();
                simd<BF, 128> narrow = f;
                simd<std::uint16_t, 128> raw = narrow.template bit_cast_view<std::uint16_t>().read();
                #pragma unroll
                for (int j = 0; j < 8; ++j) packed_out.template select<16, 1>(32 * j + 16 * n) = raw.template select<16, 1>(16 * j);
            }
            es::store_2d<std::uint16_t, 32, 8>(output, unsigned(rows_per_expert) * 2 - 1, a_rows, unsigned(rows_per_expert) * 2 - 1,
                                               first_row, row0 + 8 * m, packed_out);
        }
    }

    // Protected-activation corrections (rare: tokens whose quantizer kept outlier columns in floating point). The
    // contribution of a token's outliers is added to its already stored row segment; the stored value is rounded to BF16
    // once more, which only affects the rows of such tokens.
    simd<int, MT * 8> counts = es::block_load<int, MT * 8>(input.correction_counts + row0);
    int pending = 0;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) pending |= counts[8 * m + j];
    if (pending != 0) {
        es::fence<es::fence_mask::global_coherent_fence>();
        #pragma unroll 1
        for (int t = 0; t < blocks * 8; ++t) {
            const int listed = counts[t];
            const int count = listed > protected_a8_correction_slots ? protected_a8_correction_slots : listed;
            if (count <= 0) continue;
            const std::size_t row = std::size_t(row0 + t);
            simd<int, 32> columns = es::block_load<int, 32>(input.correction_columns + row * input.correction_stride);
            simd<float, 32> values = es::block_load<float, 32>(input.correction_values + row * input.correction_stride);
            simd<float, 16> corrections[2] = {simd<float, 16>(0.0f), simd<float, 16>(0.0f)};
            #pragma unroll 1
            for (int c = 0; c < count; ++c) {
                const int column = columns[c];
                const float value = values[c];
                #pragma unroll
                for (int n = 0; n < 2; ++n) corrections[n] += column_weight<Bits>(tile[n], column, lane4) * value;
            }
            std::uint16_t* segment = output + row * std::size_t(rows_per_expert) + first_row;
            simd<std::uint16_t, 32> stored = es::block_load<std::uint16_t, 32>(segment);
            simd<std::uint16_t, 32> updated;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                u32x16 raw = stored.template select<16, 1>(16 * n);
                raw <<= 16;
                simd<float, 16> value = raw.template bit_cast_view<float>().read();
                value += corrections[n] * row_scale[n];
                simd<BF, 16> narrow = value;
                updated.template select<16, 1>(16 * n) = narrow.template bit_cast_view<std::uint16_t>().read();
            }
            es::block_store<std::uint16_t, 32>(segment, updated);
        }
    }
}

// ---- down projection with the expert reduction in the epilogue ----------------------------------------------------------
//
// Instead of storing bf16 rows in sorted order (for a later pass that gathers the eight experts of a token), the epilogue
// adds every row, scaled by its router coefficient, straight into a per-token fp32 accumulator with atomic adds:
//
//   accumulator[token][row] += bf16(bf16(value) * bf16(coefficient))
//
// Every term is a BF16 number, so the fp32 sums are exact (and order independent) unless the terms differ by more than 2^16.
// Protected-activation corrections are added to the integer accumulators before the epilogue (as in the SwiGLU kernel).

struct ScatterTarget {
    const int* sorted_path = nullptr;          // plan.sorted_path
    const float* coefficients = nullptr;       // [paths] router weights, by path index
    float* accumulator = nullptr;              // [tokens][rows_per_expert] fp32, all zero on entry
};

template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, N> bf16_round_n(simd<float, N> value) {
    simd<BF, N> narrow = value;
    return simd<float, N>(narrow);
}

template<int Bits, int MT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void item_run_scatter(
    const std::uint32_t* const (&tile)[2], const std::uint16_t* row_scales, const ProtectedA8Input& input,
    unsigned a_rows, int rows_per_expert, int row0, int first_row, int blocks,
    const std::uint32_t* const (&next_tile)[2], int next_row0, bool has_next, const ScatterTarget& target) {
    if constexpr (kPrefetchEpilogue<Bits>) {
        es::prefetch<float, MT * 8>(input.scales + row0, kCachedHint);
        es::prefetch<int, MT * 8>(input.correction_counts + row0, kCachedHint);
        es::prefetch<std::uint32_t, 16>(reinterpret_cast<const std::uint32_t*>(row_scales + first_row), kCachedHint);
    }
    simd<std::int32_t, 128> acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;
    const u32x16 lane4(0, 4);
    // The runtime-opaque condition (always true) makes the SIQ425 loop 13% faster (1,619 -> 1,409 us per layer at 7,691 tokens): with
    // the loop unconditional, IGC schedules the two-gather decode differently and the code runs slower despite being shorter.
    if (Bits != 17 || a_rows != ~0u) kloop<Bits, MT>(acc, tile, input.codes, a_rows, row0, lane4);
    if constexpr (kPrefetchNextItem<Bits>) {
        if (has_next) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                es::prefetch<std::uint32_t, 64>(next_tile[n], kCachedHint);
                es::prefetch<std::uint32_t, 64>(next_tile[n] + 64, kCachedHint);
            }
            es::prefetch_2d<std::int8_t, 32, 32, 1>(input.codes, unsigned(Lane<Bits>::width) - 1, a_rows, unsigned(Lane<Bits>::width) - 1,
                                                    0, next_row0, kCachedHint);
            es::prefetch<int, 64>(target.sorted_path + next_row0, kCachedHint);
        }
    }

    simd<float, MT * 8> token_scale = es::block_load<float, MT * 8>(input.scales + row0);
    simd<int, MT * 8> counts = es::block_load<int, MT * 8>(input.correction_counts + row0);
    const bool pending = (counts != 0).any();
    if (pending) {
        #pragma unroll 1
        for (int t = 0; t < blocks * 8; ++t) {
            const int listed = counts[t];
            const int count = listed > protected_a8_correction_slots ? protected_a8_correction_slots : listed;
            if (count <= 0) continue;
            const std::size_t row = std::size_t(row0 + t);
            simd<int, 32> columns = es::block_load<int, 32>(input.correction_columns + row * input.correction_stride);
            simd<float, 32> values = es::block_load<float, 32>(input.correction_values + row * input.correction_stride);
            simd<float, 16> corrections[2] = {simd<float, 16>(0.0f), simd<float, 16>(0.0f)};
            #pragma unroll 1
            for (int c = 0; c < count; ++c) {
                const int column = columns[c];
                const float value = values[c];
                #pragma unroll
                for (int n = 0; n < 2; ++n) corrections[n] += column_weight<Bits>(tile[n], column, lane4) * value;
            }
            const float scale = token_scale[t];
            if (!(scale > 0.0f)) continue;
            const float inverse = 1.0f / scale;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if ((t >> 3) == m) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        simd<float, 16> units = corrections[n] * inverse;
                        units = es::min(es::max(units, simd<float, 16>(-1.0e9f)), simd<float, 16>(1.0e9f));
                        const simd<float, 16> nearest = es::rnde<float>(units);
                        acc[m][n].template select<16, 1>(16 * (t & 7)) += simd<std::int32_t, 16>(nearest);
                    }
                }
            }
        }
    }

    simd<float, 16> row_scale[2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        u32x16 raw = es::block_load<std::uint16_t, 16>(row_scales + first_row + 16 * n);
        raw <<= 16;
        row_scale[n] = raw.template bit_cast_view<float>().read();
    }
    // token scale x router coefficient: one multiplier per token row
    const simd<std::uint32_t, 16> lane_offsets(0, 4);
    simd<int, MT * 8> path = es::block_load<int, MT * 8>(target.sorted_path + row0);
    // Byte offset of every path's accumulator row segment, computed for all paths at once in 32-bit vector arithmetic (the
    // per-path 64-bit pointer arithmetic took ~45 scalar instructions per path, more than the vector math of the epilogue).
    const simd<std::uint32_t, MT * 8> destination_bytes =
        ((simd<std::uint32_t, MT * 8>(path) >> 3) * std::uint32_t(rows_per_expert) + std::uint32_t(first_row)) * 4u;
    // Router coefficient of every row: one gather per 32 rows (issued before the arithmetic needs it).
    simd<float, MT * 8> coefficient;
    {
        constexpr int kGather = MT * 8 < 32 ? MT * 8 : 32;
        #pragma unroll
        for (int c = 0; c < MT * 8; c += kGather) {
            const simd<int, kGather> rows = path.template select<kGather, 1>(c);
            coefficient.template select<kGather, 1>(c) =
                es::gather<float, kGather>(target.coefficients, simd<std::uint32_t, kGather>(rows) * 4u, rows >= 0, simd<float, kGather>(0.0f));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < blocks) {
            const simd<float, 8> scale8 = token_scale.template select<8, 1>(8 * m) * coefficient.template select<8, 1>(8 * m);
            simd<float, 128> f[2];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                f[n] = acc[m][n];
                f[n] *= scale8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                f[n] *= row_scale[n].template replicate<8>();
                // Every term is rounded to BF16, so the fp32 sum of the (at most eight) terms of an element is exact and the
                // result does not depend on the order in which the atomic adds land.
                f[n] = bf16_round_n<128>(f[n]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int p = path[8 * m + j];
                if (p >= 0) {
                    const std::uint32_t offset = destination_bytes[8 * m + j];
                    // Two 16-lane messages (one 64-byte line each): 12% faster than one 32-lane message on the SIQ350 bank.
                    simd<float, 16> low = f[0].template select<16, 1>(16 * j);
                    simd<float, 16> high = f[1].template select<16, 1>(16 * j);
                    es::atomic_update<es::atomic_op::fadd, float, 16>(target.accumulator, lane_offsets + offset, low);
                    es::atomic_update<es::atomic_op::fadd, float, 16>(target.accumulator, lane_offsets + (offset + 64u), high);
                }
            }
        }
    }
}

template<int Bits, int MT, bool Scatter>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void run_item(
    const std::uint32_t* const (&tile)[2], const std::uint16_t* row_scales, const ProtectedA8Input& input,
    unsigned a_rows, std::uint16_t* output, int rows_per_expert, int row0, int first_row, int blocks,
    const std::uint32_t* const (&next_tile)[2], int next_row0, bool has_next, const ScatterTarget& target) {
    if constexpr (Scatter)
        item_run_scatter<Bits, MT>(tile, row_scales, input, a_rows, rows_per_expert, row0, first_row, blocks, next_tile, next_row0,
                                   has_next, target);
    else
        item_run<Bits, MT>(tile, row_scales, input, a_rows, output, rows_per_expert, row0, first_row, blocks, next_tile, next_row0,
                           has_next);
}

// Maps a persistent-grid item to (token group, 32-row slice). Items of one group are adjacent (a group's weights are used by
// all of its slices at the same time). With `passes` > 1 (power of two) the output rows are processed in that many bands, one
// after the other: every weight is still read exactly once, but the scattered fp32 accumulator band that is live at any time
// is 1/passes of the whole, which keeps the atomic read-modify-writes inside the L2 cache.
struct ItemDecode {
    int slices, slice_shift, slice_mask;
    bool pow2;
    int passes, items_per_pass, band_shift, band_mask, band;
};
template<bool Banded>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void decode_item(const ItemDecode& d, int i, int& group, int& slice) {
    if (!Banded || d.passes == 1) {
        group = d.pow2 ? (i >> d.slice_shift) : i / d.slices;
        slice = d.pow2 ? (i & d.slice_mask) : i - group * d.slices;
    } else {
        const int pass = i / d.items_per_pass;
        const int r = i - pass * d.items_per_pass;
        group = r >> d.band_shift;
        slice = (r & d.band_mask) + pass * d.band;
    }
}

// D72: where an expert's rows start when the experts are not one contiguous bank. `sources[expert * parts + part]` holds the
// address of the part's first 16-row lane block and the part's BF16 row scales (a bank of `parts` equal parts per expert stacks
// them: gate/up is [gate rows | up rows]). The experts of a full card, the resident slots of a capped card and a layer's staged
// misses are all read this way, in place.
template<int BlockDwords>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void locate(const LaneSource* sources, int parts, int part_shift, unsigned expert,
                                                                    unsigned first_row, const std::uint32_t* (&tile)[2],
                                                                    const std::uint16_t*& row_scales) {
    const unsigned part = first_row >> part_shift;
    const LaneSource source = sources[expert * unsigned(parts) + part];
    const unsigned in_part = first_row - (part << part_shift);
    tile[0] = reinterpret_cast<const std::uint32_t*>(source.codes) + std::size_t((in_part >> 4) * unsigned(BlockDwords));
    tile[1] = tile[0] + BlockDwords;
    row_scales = reinterpret_cast<const std::uint16_t*>(source.scales) - std::ptrdiff_t(part << part_shift);   // the item adds first_row
}

inline int part_shift_of(int rows_per_expert, int parts) {
    const int rows = parts > 0 ? rows_per_expert / parts : 0;
    if (parts < 1 || rows * parts != rows_per_expert || rows < 32 || (rows & (rows - 1)))
        throw std::invalid_argument("lane GEMM sources need equal power-of-two parts");
    int shift = 0;
    while ((1 << shift) < rows) ++shift;
    return shift;
}

template<int Bits, bool Scatter = false>
sycl::event launch(sycl::queue& queue, const std::uint32_t* packed, const std::uint32_t* table, const std::uint16_t* scales,
                   int rows_per_expert, ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output,
                   const sycl::event& dependency, ScatterTarget target = {}, const LaneSource* sources = nullptr, int parts = 1) {
    using L = Lane<Bits>;
    const int part_shift = sources ? part_shift_of(rows_per_expert, parts) : 0;
    constexpr int T = L::threads;
    constexpr int kBlockDwords = L::width / kIteration * L::words * 16;      // dwords of one 16-row block
    const int slices = rows_per_expert / kThreadRows;
    int slice_shift = 0;
    while ((1 << slice_shift) < slices) ++slice_shift;
    const bool pow2_slices = (1 << slice_shift) == slices;
    const int groups = (plan.tile_capacity + 1) / 2;
    const std::int64_t items = std::int64_t(groups) * slices;
    const int cores = std::max(1, int(queue.get_device().get_info<sycl::info::device::max_compute_units>()) / 8);
#ifdef LANES_NO_PERSIST
    const std::int64_t work_groups = (items + T - 1) / T;
#else
    const std::int64_t work_groups = std::min<std::int64_t>((items + T - 1) / T, std::int64_t(cores) * L::per_core);
#endif
    ItemDecode decode{slices, slice_shift, slices - 1, pow2_slices, 1, 0, 0, 0, 0};
    if constexpr (Scatter) {
        static const int requested = std::getenv("SHIFTER_B70_SCATTER_PASSES") ? std::atoi(std::getenv("SHIFTER_B70_SCATTER_PASSES")) : 0;
        // A band of the fp32 accumulator is the working set of the atomics: 8-16 MB stays in the L2 (63 MB at 7,691 tokens does not):
        // down GEMM 2,048 / 4,096 / 7,691 tokens = 494 / 843 / 1,476 us per layer with 2 / 2 / 4 bands (1,663 us with 2 at 7,691).
        static const std::int64_t band_target = (std::getenv("SHIFTER_B70_SCATTER_BAND_MB") ? std::atoll(std::getenv("SHIFTER_B70_SCATTER_BAND_MB")) : 20) << 20;
        int passes = 1;
        if (requested > 0) {
            passes = requested >= 16 ? 16 : requested >= 8 ? 8 : requested >= 4 ? 4 : requested >= 2 ? 2 : 1;
        } else {
            const std::int64_t accumulator_bytes = std::int64_t(plan.paths) / 8 * rows_per_expert * 4;   // fp32 [token][row], eight paths per token
            passes = 2;
            while (passes < 16 && accumulator_bytes / passes > band_target) passes *= 2;
        }
        if (!pow2_slices || slices < 4 * passes) passes = 1;
        if (passes > 1) {
            decode.passes = passes;
            decode.band = slices / passes;
            decode.band_mask = decode.band - 1;
            while ((1 << decode.band_shift) < decode.band) ++decode.band_shift;
            decode.items_per_pass = groups * decode.band;
        }
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(work_groups) * T, T}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<L::table_dwords * 4>();
            const int thread = int(item.get_local_linear_id());
            {
                constexpr int kChunks = L::table_dwords / (64 * T);
                simd<std::uint32_t, 64> staged[kChunks];
                #pragma unroll
                for (int i = 0; i < kChunks; ++i) staged[i] = es::block_load<std::uint32_t, 64>(table + (i * T + thread) * 64);
                #pragma unroll
                for (int i = 0; i < kChunks; ++i) es::slm_block_store<std::uint32_t, 64>((i * T + thread) * 256, staged[i]);
            }
            es::barrier();
            const std::int64_t stride = std::int64_t(item.get_global_range(0));
            const unsigned a_rows = unsigned(plan.tile_capacity * moe_tile_tokens) - 1;
            // 32-bit index arithmetic: a 64-bit division or remainder per item costs about 4 us of the item's latency.
            const int items32 = int(items), stride32 = int(stride);
            #pragma unroll 1
            for (int i = int(item.get_global_linear_id()); i < items32; i += stride32) {
                int group, slice;
                decode_item<Scatter>(decode, i, group, slice);
                const int row0 = group * kGroupTokens;
                const int expert = plan.tile_expert[2 * group];
                if (expert < 0) continue;
                const simd<int, 32> first_tile = es::block_load<int, 32>(plan.sorted_path + row0);
                int blocks = 0;
                #pragma unroll
                for (int m = 0; m < 4; ++m) blocks += first_tile[8 * m] >= 0 ? 1 : 0;
                if (blocks == 0) continue;
                if (blocks == 4 && 2 * group + 1 < plan.tile_capacity) {
                    const simd<int, 32> second_tile = es::block_load<int, 32>(plan.sorted_path + row0 + 32);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) blocks += second_tile[8 * m] >= 0 ? 1 : 0;
                }
                const int first_row = slice * kThreadRows;
                // 32-bit index arithmetic (the banks have fewer than 2^32 dwords): 64-bit products cost ~10 scalar instructions each.
                const std::uint32_t* tile[2];
                const std::uint16_t* row_scales;
                if (sources) {
                    locate<kBlockDwords>(sources, parts, part_shift, unsigned(expert), unsigned(first_row), tile, row_scales);
                } else {
                    const unsigned block0 = (unsigned(expert) * unsigned(rows_per_expert) + unsigned(first_row)) >> 4;
                    tile[0] = packed + std::size_t(block0 * unsigned(kBlockDwords));
                    tile[1] = packed + std::size_t((block0 + 1) * unsigned(kBlockDwords));
                    row_scales = scales + std::size_t(unsigned(expert) * unsigned(rows_per_expert));
                }
                const std::uint32_t* next_tile[2] = {tile[0], tile[1]};
                int next_row0 = row0;
                bool has_next = false;
                if constexpr (kPrefetchNextItem<Bits>) {
                    const int inext = i + stride32;
                    if (inext < items32) {
                        int group_n, slice_n;
                        decode_item<Scatter>(decode, inext, group_n, slice_n);
                        const int expert_n = plan.tile_expert[2 * group_n];
                        if (expert_n >= 0) {
                            if (sources) {
                                const std::uint16_t* unused;
                                locate<kBlockDwords>(sources, parts, part_shift, unsigned(expert_n), unsigned(slice_n * kThreadRows), next_tile, unused);
                            } else {
                                const unsigned block_n = (unsigned(expert_n) * unsigned(rows_per_expert) + unsigned(slice_n * kThreadRows)) >> 4;
                                next_tile[0] = packed + std::size_t(block_n * unsigned(kBlockDwords));
                                next_tile[1] = packed + std::size_t((block_n + 1) * unsigned(kBlockDwords));
                            }
                            next_row0 = group_n * kGroupTokens;
                            has_next = true;
                        }
                    }
                }
#ifdef LANES_FORCE_MT
                run_item<Bits, LANES_FORCE_MT, Scatter>(tile, row_scales, input, a_rows, output, rows_per_expert, row0, first_row, blocks, next_tile, next_row0, has_next, target);
#else
                if (blocks > 4) run_item<Bits, 8, Scatter>(tile, row_scales, input, a_rows, output, rows_per_expert, row0, first_row, blocks, next_tile, next_row0, has_next, target);
                else if (blocks > 2) run_item<Bits, 4, Scatter>(tile, row_scales, input, a_rows, output, rows_per_expert, row0, first_row, blocks, next_tile, next_row0, has_next, target);
                else run_item<Bits, 2, Scatter>(tile, row_scales, input, a_rows, output, rows_per_expert, row0, first_row, blocks, next_tile, next_row0, has_next, target);
#endif
            }
        });
    });
}

// ---- gate/up projection with the SwiGLU in the epilogue ---------------------------------------------------------------------
//
// A work item owns 64 sorted tokens by one 16-row block of the gate rows and the matching block of the up rows of the
// SIQ300 gate/up bank ([gate: mid rows][up: mid rows] per expert), so a token's gate and up sums meet in the same lane of
// the two accumulators and the epilogue can finish the activation in registers:
//
//   g = bf16(gate), u = bf16(up), mid = bf16(bf16(g * sigmoid(g)) * u)
//
// Only `mid` ([sorted row][mid], half the bytes of the gate/up rows) is stored. Protected-activation corrections are
// added to the integer accumulators before the epilogue (rounded to the accumulator's unit, which is far below the BF16
// resolution of the result), so a corrected row is rounded once instead of twice.

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, 128> bf16_round(simd<float, 128> value) {
    simd<BF, 128> narrow = value;
    return simd<float, 128>(narrow);
}

template<int Bits, int MT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void item_run_swiglu(
    const std::uint32_t* const (&tile)[2], const std::uint16_t* gate_scales, const std::uint16_t* up_scales,
    const ProtectedA8Input& input, unsigned a_rows, std::uint16_t* mid_out, int mid, int column0, int row0, int blocks) {
    simd<std::int32_t, 128> acc[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = 0;
    const u32x16 lane4(0, 4);
    kloop<Bits, MT>(acc, tile, input.codes, a_rows, row0, lane4);

    simd<float, MT * 8> token_scale = es::block_load<float, MT * 8>(input.scales + row0);
    simd<int, MT * 8> counts = es::block_load<int, MT * 8>(input.correction_counts + row0);
    int pending = 0;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) pending |= counts[8 * m + j];
    if (pending != 0) {
        #pragma unroll 1
        for (int t = 0; t < blocks * 8; ++t) {
            const int listed = counts[t];
            const int count = listed > protected_a8_correction_slots ? protected_a8_correction_slots : listed;
            if (count <= 0) continue;
            const std::size_t row = std::size_t(row0 + t);
            simd<int, 32> columns = es::block_load<int, 32>(input.correction_columns + row * input.correction_stride);
            simd<float, 32> values = es::block_load<float, 32>(input.correction_values + row * input.correction_stride);
            simd<float, 16> corrections[2] = {simd<float, 16>(0.0f), simd<float, 16>(0.0f)};
            #pragma unroll 1
            for (int c = 0; c < count; ++c) {
                const int column = columns[c];
                const float value = values[c];
                #pragma unroll
                for (int n = 0; n < 2; ++n) corrections[n] += column_weight<Bits>(tile[n], column, lane4) * value;
            }
            const float scale = token_scale[t];
            if (!(scale > 0.0f)) continue;
            const float inverse = 1.0f / scale;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if ((t >> 3) == m) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        simd<float, 16> units = corrections[n] * inverse;
                        units = es::min(es::max(units, simd<float, 16>(-1.0e9f)), simd<float, 16>(1.0e9f));
                        const simd<float, 16> nearest = es::rnde<float>(units);
                        acc[m][n].template select<16, 1>(16 * (t & 7)) += simd<std::int32_t, 16>(nearest);
                    }
                }
            }
        }
    }

    simd<float, 16> row_scale[2];
    {
        u32x16 raw = es::block_load<std::uint16_t, 16>(gate_scales + column0);
        raw <<= 16;
        row_scale[0] = raw.template bit_cast_view<float>().read();
        raw = es::block_load<std::uint16_t, 16>(up_scales + column0);
        raw <<= 16;
        row_scale[1] = raw.template bit_cast_view<float>().read();
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < blocks) {
            const simd<float, 128> scale = token_scale.template select<8, 1>(8 * m).template replicate_vs_w_hs<8, 1, 16, 0>(0);
            simd<float, 128> g = acc[m][0];
            simd<float, 128> u = acc[m][1];
            g *= scale;
            u *= scale;
            g *= row_scale[0].template replicate<8>();
            u *= row_scale[1].template replicate<8>();
            g = bf16_round(g);
            u = bf16_round(u);
            const simd<float, 128> gate = es::inv(1.0f + es::exp(-g));
            const simd<float, 128> silu = bf16_round(g * gate);
            simd<BF, 128> result = silu * u;
            es::store_2d<std::uint16_t, 16, 8>(mid_out, unsigned(mid) * 2 - 1, a_rows, unsigned(mid) * 2 - 1, column0, row0 + 8 * m,
                                               result.template bit_cast_view<std::uint16_t>().read());
        }
    }
}

template<int Bits>
sycl::event launch_swiglu(sycl::queue& queue, const std::uint32_t* packed, const std::uint32_t* table, const std::uint16_t* scales,
                          int mid, ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output, const sycl::event& dependency,
                          const std::uint32_t* up_packed = nullptr, const std::uint16_t* up_scale_base = nullptr,
                          const LaneSource* sources = nullptr) {
    using L = Lane<Bits>;
    constexpr int T = L::threads;
    constexpr int kBlockDwords = L::width / kIteration * L::words * 16;      // dwords of one 16-row block
    constexpr int kPairs = 32;                                               // gate/up block pairs per expert (mid = 512)
    const int rows_per_expert = 2 * mid;
    const int groups = (plan.tile_capacity + 1) / 2;
    const std::int64_t items = std::int64_t(groups) * kPairs;
    const int cores = std::max(1, int(queue.get_device().get_info<sycl::info::device::max_compute_units>()) / 8);
    const std::int64_t work_groups = std::min<std::int64_t>((items + T - 1) / T, std::int64_t(cores) * L::per_core);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(work_groups) * T, T}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<L::table_dwords * 4>();
            const int thread = int(item.get_local_linear_id());
            {
                constexpr int kChunks = L::table_dwords / (64 * T);
                simd<std::uint32_t, 64> staged[kChunks];
                #pragma unroll
                for (int i = 0; i < kChunks; ++i) staged[i] = es::block_load<std::uint32_t, 64>(table + (i * T + thread) * 64);
                #pragma unroll
                for (int i = 0; i < kChunks; ++i) es::slm_block_store<std::uint32_t, 64>((i * T + thread) * 256, staged[i]);
            }
            es::barrier();
            const std::int64_t stride = std::int64_t(item.get_global_range(0));
            const unsigned a_rows = unsigned(plan.tile_capacity * moe_tile_tokens) - 1;
            const int items32 = int(items), stride32 = int(stride);
            #pragma unroll 1
            for (int i = int(item.get_global_linear_id()); i < items32; i += stride32) {
                const int group = i / kPairs, pair = i % kPairs;
                const int row0 = group * kGroupTokens;
                const int expert = plan.tile_expert[2 * group];
                if (expert < 0) continue;
                const simd<int, 32> first_tile = es::block_load<int, 32>(plan.sorted_path + row0);
                int blocks = 0;
                #pragma unroll
                for (int m = 0; m < 4; ++m) blocks += first_tile[8 * m] >= 0 ? 1 : 0;
                if (blocks == 0) continue;
                if (blocks == 4 && 2 * group + 1 < plan.tile_capacity) {
                    const simd<int, 32> second_tile = es::block_load<int, 32>(plan.sorted_path + row0 + 32);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) blocks += second_tile[8 * m] >= 0 ? 1 : 0;
                }
                const std::uint32_t* tile[2];
                const std::uint16_t* gate_scales;
                const std::uint16_t* up_scales;
                if (sources) {
                    // D72: the expert's gate part and up part wherever they are (sources[2 * expert], sources[2 * expert + 1])
                    const LaneSource gate = sources[unsigned(expert) * 2u], up = sources[unsigned(expert) * 2u + 1u];
                    tile[0] = reinterpret_cast<const std::uint32_t*>(gate.codes) + std::int64_t(pair) * kBlockDwords;
                    tile[1] = reinterpret_cast<const std::uint32_t*>(up.codes) + std::int64_t(pair) * kBlockDwords;
                    gate_scales = reinterpret_cast<const std::uint16_t*>(gate.scales);
                    up_scales = reinterpret_cast<const std::uint16_t*>(up.scales);
                } else {
                    const std::int64_t block0 = std::int64_t(expert) * (rows_per_expert / 16);
                    // interleaved bank: [gate blocks | up blocks] per expert; split banks (the store's): gate and up of one expert are 32 blocks each
                    const std::int64_t split0 = std::int64_t(expert) * kPairs;
                    tile[0] = up_packed ? packed + (split0 + pair) * kBlockDwords : packed + (block0 + pair) * kBlockDwords;
                    tile[1] = up_packed ? up_packed + (split0 + pair) * kBlockDwords : packed + (block0 + kPairs + pair) * kBlockDwords;
                    gate_scales = scales + std::int64_t(expert) * (up_packed ? mid : rows_per_expert);
                    up_scales = up_packed ? up_scale_base + std::int64_t(expert) * mid : gate_scales + mid;
                }
                const int column0 = 16 * pair;
                if (blocks > 4) item_run_swiglu<Bits, 8>(tile, gate_scales, up_scales, input, a_rows, output, mid, column0, row0, blocks);
                else if (blocks > 2) item_run_swiglu<Bits, 4>(tile, gate_scales, up_scales, input, a_rows, output, mid, column0, row0, blocks);
                else item_run_swiglu<Bits, 2>(tile, gate_scales, up_scales, input, a_rows, output, mid, column0, row0, blocks);
            }
        });
    });
}

}  // namespace

static bool plain(PackedRowEncoding encoding) {          // integers, no book
    return encoding == PackedRowEncoding::SQ4 || encoding == PackedRowEncoding::SQ5 || encoding == PackedRowEncoding::SQ6 ||
           encoding == PackedRowEncoding::SQ8;
}

bool moe_gemm_lanes_swiglu_supported(PackedRowView bank, PackedRowEncoding encoding, int mid) {
    return moe_lane_table_words(encoding) && mid == 512 && bank.width == Lane<12>::width &&
           moe_gemm_lanes_supported(bank, encoding, 2 * mid);
}

int moe_lane_table_words(PackedRowEncoding encoding) {
    switch (encoding) {
        case PackedRowEncoding::SQ4:
        case PackedRowEncoding::SQ5:
        case PackedRowEncoding::SQ6:
        case PackedRowEncoding::SQ8: return Lane<18>::table_dwords;
        case PackedRowEncoding::SIQ300: return Lane<12>::table_dwords;
        case PackedRowEncoding::SIQ350: return Lane<14>::table_dwords;
        case PackedRowEncoding::SIQ425: return Lane<17>::table_dwords;
        default: return 0;
    }
}

std::int64_t moe_lane_packed_words(PackedRowEncoding encoding, int width, std::int64_t rows) {
    if (!moe_lane_table_words(encoding) || width % kIteration) return 0;
    return rows * (width / kIteration) * bits_of(encoding);
}

bool moe_gemm_lanes_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert) {
    if (bank.tiled) return false;
    if (bank.width==2048 && rows_per_expert==1024 &&
        moe_lane_table_words(encoding)) return true;
    if (plain(encoding)) return bank.width==512 && rows_per_expert==2048;
    switch (encoding) {
        case PackedRowEncoding::SIQ300: return bank.width == Lane<12>::width && rows_per_expert % kThreadRows == 0;
        case PackedRowEncoding::SIQ350: return bank.width == Lane<14>::width && rows_per_expert % kThreadRows == 0;
        case PackedRowEncoding::SIQ425: return bank.width == Lane<17>::width && rows_per_expert % kThreadRows == 0;
        default: return false;
    }
}

sycl::event moe_build_lane_table(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::uint32_t* table,
                                 const sycl::event& dependency) {
    const int words = moe_lane_table_words(encoding);
    if (plain(encoding) && table)
        return queue.memset(table,0,words*sizeof(*table),dependency);
    if (!words || !bank.first_book || !table || (encoding == PackedRowEncoding::SIQ425 && !bank.second_book))
        throw std::invalid_argument("Invalid lane table operands");
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        const std::int8_t* first = bank.first_book;
        const std::int8_t* second = bank.second_book;
        const bool pairs = encoding == PackedRowEncoding::SIQ425;
        h.parallel_for(sycl::range<1>{std::size_t(words)}, [=](sycl::id<1> i) {
            const unsigned index = unsigned(i[0]) / 16;
            std::uint32_t word = 0;
            if (!pairs) {
                for (int j = 0; j < 4; ++j) word |= std::uint32_t(std::uint8_t(first[index * 4 + j])) << (8 * j);
            } else if (index < 256) {
                word = std::uint32_t(std::uint8_t(first[index * 2])) | (std::uint32_t(std::uint8_t(first[index * 2 + 1])) << 8);
            } else {
                const unsigned k = index - 256;
                word = (std::uint32_t(std::uint8_t(second[k * 2])) | (std::uint32_t(std::uint8_t(second[k * 2 + 1])) << 8)) << 16;
            }
            table[i] = word;
        });
    });
}

// Row-major bit-packed fields -> lane layout [block of 16 rows][iteration][dword][row in block].
// Neighbouring work-items take the 16 rows of one block, so each store is one contiguous 64-byte line, and
// each row's source dwords are loaded once into registers. The capped prefill repacks every layer per prompt.
namespace {
template<int Bits>
inline std::uint32_t lane_field(const std::uint32_t (&words)[Bits], int bit) {
    const int word = bit >> 5, shift = bit & 31;
    std::uint64_t value = words[word];
    if (word + 1 < Bits) value |= std::uint64_t(words[word + 1]) << 32;
    return std::uint32_t(value >> shift) & ((1u << Bits) - 1u);
}

// Interleaved: SQ4, SQ5 and SQ6 sources are checkpoint rows of blocks of 32 codes, then 2 state bytes.
template<int Bits, bool Interleaved = false>
struct RepackWords {
    static constexpr int count = Bits == 18 ? (Interleaved ? 18 : 16) : Bits;
};

template<int Bits, bool Interleaved>
inline void repack_words(const std::uint32_t (&words)[RepackWords<Bits, Interleaved>::count], const std::uint32_t (&state)[2],
                         const std::int8_t* book, std::uint32_t (&out)[Bits]) {
    const auto byte_of = [&](int byte) { return (words[byte >> 2] >> (8 * (byte & 3))) & 255u; };
    if constexpr (sq8<Bits>) {
#pragma unroll
        for (int i = 0; i < Bits; ++i) out[i] = words[i];
    } else if constexpr (constexpr int N = sq_bits<Bits>; N != 0) {
        constexpr int block = Interleaved ? 4 * N + 2 : 4 * N;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int byte = step * block + N * j / 8, shift = N * j % 8, b = j % 4, f = j / 4;
                unsigned code = byte_of(byte) >> shift;
                if (shift + N > 8) code |= byte_of(byte + 1) << (8 - shift);
                code = (code & ((1u << N) - 1u)) ^ (1u << (N - 1));
                out[4 * step + j / 8] |= (code & 15u) << (8 * b + 4 * (f & 1));
                if constexpr (N == 5) out[18 + step] |= (code >> 4) << (8 * b + f);
                if constexpr (N == 6) out[18 + 2 * step + (f >> 2)] |= (code >> 4) << (8 * b + 2 * (f & 3));
            }
            const unsigned pair = Interleaved ? (byte_of(step * block + 4 * N) | (byte_of(step * block + 4 * N + 1) << 8))
                                              : (state[step >> 1] >> (16 * (step & 1))) & 0xffffu;
            out[16 + step / 2] |= pair << (16 * (step % 2));
        }
    } else {
#pragma unroll
                for (int f = 0; f < 32; ++f) {
                    const std::uint32_t field = lane_field<Bits>(words, f * Bits);
                    const int step = f >> 3, in_step = f & 7;
                    if constexpr (Bits == 12 || Bits == 14) {
                        constexpr unsigned index_bits = Bits == 12 ? 8u : 10u;
                        const unsigned index = field & ((1u << index_bits) - 1u);
                        unsigned signs = (field >> index_bits) & 15u;
                        const std::uint32_t magnitudes = reinterpret_cast<const std::uint32_t*>(book)[index];
#pragma unroll
                        for (int b = 0; b < 4; ++b)
                            if (((magnitudes >> (8 * b)) & 255u) == 0) signs &= ~(1u << b);   // zero magnitudes carry no sign
                        out[3 * step + (in_step >> 2)] |= (index & 255u) << (8 * (in_step & 3));
#pragma unroll
                        for (int b = 0; b < 4; ++b) out[3 * step + 2] |= ((signs >> b) & 1u) << (8 * b + in_step);
                        if constexpr (Bits == 14) out[12 + (step >> 1)] |= (index >> 8) << (2 * in_step + 16 * (step & 1));
                    } else {
                        const unsigned first = field & 255u, second = (field >> 8) & 511u;
                        out[4 * step + (in_step >> 2)] |= first << (8 * (in_step & 3));
                        out[4 * step + 2 + (in_step >> 2)] |= (second & 255u) << (8 * (in_step & 3));
                        out[16] |= (second >> 8) << (8 * step + in_step);
                    }
                }
    }
}

template<int Bits>
sycl::event repack_lanes(sycl::queue& queue, const std::uint8_t* codes, const std::uint8_t* states, const std::int8_t* book,
                         std::int64_t rows, int iterations, std::uint32_t* packed, const sycl::event& dependency) {
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(rows) * iterations}, [=](sycl::id<1> id) {
            const int lane = int(id[0] % 16);
            const std::int64_t rest = std::int64_t(id[0] / 16);
            const int iteration = int(rest % iterations);
            const std::int64_t block = rest / iterations;
            const std::int64_t row = block * 16 + lane;
            constexpr int source_words = RepackWords<Bits>::count;
            const auto* source = reinterpret_cast<const std::uint32_t*>(codes) + (row * iterations + iteration) * source_words;
            std::uint32_t words[source_words];
#pragma unroll
            for (int w = 0; w < source_words; ++w) words[w] = source[w];
            std::uint32_t state[2] = {};
            if constexpr (Bits == 18) {
                const auto* st = reinterpret_cast<const std::uint32_t*>(states) + (row * iterations + iteration) * 2;
                state[0] = st[0];
                state[1] = st[1];
            }
            std::uint32_t out[Bits] = {};
            repack_words<Bits, false>(words, state, book, out);
            std::uint32_t* target = packed + (block * iterations + iteration) * Bits * 16 + lane;
#pragma unroll
            for (int d = 0; d < Bits; ++d) target[d * 16] = out[d];
        });
    });
}

template<int Bits>
sycl::event repack_lanes_sources(sycl::queue& queue, int experts, int rows_per_expert, int parts, std::size_t row_stride,
                                 const LaneSource* sources, const std::int8_t* book, int iterations, std::uint32_t* packed,
                                 std::uint16_t* scales, const sycl::event& dependency) {
    const std::int64_t rows = std::int64_t(experts) * rows_per_expert;
    const int rows_per_part = rows_per_expert / parts;
    auto repacked = queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(rows) * iterations}, [=](sycl::id<1> id) {
            const int lane = int(id[0] % 16);
            const std::int64_t rest = std::int64_t(id[0] / 16);
            const int iteration = int(rest % iterations);
            const std::int64_t block = rest / iterations;
            const std::int64_t row = block * 16 + lane;
            const int expert = int(row / rows_per_expert), inner = int(row % rows_per_expert);
            const LaneSource part = sources[expert * parts + inner / rows_per_part];
            constexpr bool interleaved = sq_bits<Bits> != 0;
            constexpr int source_words = RepackWords<Bits, interleaved>::count;
            const auto* source = reinterpret_cast<const std::uint32_t*>(
                part.codes + std::uint64_t(inner % rows_per_part) * row_stride + std::uint64_t(iteration) * source_words * 4);
            std::uint32_t words[source_words];
#pragma unroll
            for (int w = 0; w < source_words; ++w) words[w] = source[w];
            const std::uint32_t state[2] = {};
            std::uint32_t out[Bits] = {};
            repack_words<Bits, interleaved>(words, state, book, out);
            std::uint32_t* target = packed + (block * iterations + iteration) * Bits * 16 + lane;
#pragma unroll
            for (int d = 0; d < Bits; ++d) target[d * 16] = out[d];
        });
    });
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(repacked);
        h.parallel_for(sycl::range<1>{std::size_t(rows)}, [=](sycl::id<1> id) {
            const int expert = int(id[0] / rows_per_expert), inner = int(id[0] % rows_per_expert);
            const LaneSource part = sources[expert * parts + inner / rows_per_part];
            scales[id[0]] = reinterpret_cast<const std::uint16_t*>(part.scales)[inner % rows_per_part];
        });
    });
}
}  // namespace

sycl::event moe_repack_lanes(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::int64_t rows,
                             std::uint32_t* packed, const sycl::event& dependency) {
    // SQ5, SQ6 and SQ8 banks reach this file as the lane store's own or through moe_repack_lanes_sources.
    if (!moe_lane_table_words(encoding) || (plain(encoding) && encoding != PackedRowEncoding::SQ4) || rows % 16 || !packed || !bank.codes || (!bank.first_book && encoding!=PackedRowEncoding::SQ4) || bank.width % kIteration)
        throw std::invalid_argument("Invalid lane repack operands");
    const int bits = bits_of(encoding);
    const int iterations = bank.width / kIteration;
    if (bits == 18 && !bank.groups) throw std::invalid_argument("SQ4 requires separate group states");
    if ((reinterpret_cast<std::uintptr_t>(bank.codes) | reinterpret_cast<std::uintptr_t>(bank.groups) |
         reinterpret_cast<std::uintptr_t>(bank.first_book)) & 3u)
        throw std::invalid_argument("lane repack needs 4-byte aligned fields");
    const auto* states = reinterpret_cast<const std::uint8_t*>(bank.groups);
    switch (bits) {
        case 12: return repack_lanes<12>(queue, bank.codes, states, bank.first_book, rows, iterations, packed, dependency);
        case 14: return repack_lanes<14>(queue, bank.codes, states, bank.first_book, rows, iterations, packed, dependency);
        case 17: return repack_lanes<17>(queue, bank.codes, states, bank.first_book, rows, iterations, packed, dependency);
        case 18: return repack_lanes<18>(queue, bank.codes, states, bank.first_book, rows, iterations, packed, dependency);
        default: throw std::invalid_argument("unsupported lane repack width");
    }
}

sycl::event moe_repack_lanes_sources(sycl::queue& queue, PackedRowEncoding encoding, int width, int experts, int rows_per_expert,
                                     int parts, std::size_t row_stride, const LaneSource* sources, const std::int8_t* book,
                                     std::uint32_t* packed, std::uint16_t* scales, const sycl::event& dependency) {
    const int bits = bits_of(encoding);
    if (!moe_lane_table_words(encoding) || width % kIteration || parts < 1 || rows_per_expert % (16 * parts) || !sources ||
        !packed || !scales || (!book && !plain(encoding)) || row_stride % 4 || (reinterpret_cast<std::uintptr_t>(book) & 3u))
        throw std::invalid_argument("Invalid lane repack sources");
    const int iterations = width / kIteration;
    if (row_stride < std::size_t(iterations) * (bits * 4)) throw std::invalid_argument("lane repack row stride too small");
    switch (bits) {
        case 12: return repack_lanes_sources<12>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        case 14: return repack_lanes_sources<14>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        case 17: return repack_lanes_sources<17>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        case 18: return repack_lanes_sources<18>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        case 22: return repack_lanes_sources<22>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        case 26: return repack_lanes_sources<26>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        case 32: return repack_lanes_sources<32>(queue, experts, rows_per_expert, parts, row_stride, sources, book, iterations, packed, scales, dependency);
        default: throw std::invalid_argument("unsupported lane repack width");
    }
}

// body.template operator()<Bits>() for the Lane of an encoding and width
template<class Body>
static sycl::event with_lane(PackedRowEncoding encoding, int width, const Body& body) {
    const bool wide = width == 2048;
    switch (encoding) {
        case PackedRowEncoding::SQ4: return wide ? body.template operator()<118>() : body.template operator()<18>();
        case PackedRowEncoding::SQ5: return wide ? body.template operator()<122>() : body.template operator()<22>();
        case PackedRowEncoding::SQ6: return wide ? body.template operator()<126>() : body.template operator()<26>();
        case PackedRowEncoding::SQ8: return wide ? body.template operator()<132>() : body.template operator()<32>();
        case PackedRowEncoding::SIQ350: return wide ? body.template operator()<114>() : body.template operator()<14>();
        case PackedRowEncoding::SIQ425: return wide ? body.template operator()<117>() : body.template operator()<17>();
        default: return body.template operator()<12>();
    }
}

sycl::event moe_gemm_lanes(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, const std::uint32_t* packed,
                           const std::uint32_t* table, int rows_per_expert, ProtectedA8Input input, MoeRoutePlan plan,
                           std::uint16_t* output, const sycl::event& dependency, const LaneSource* sources, int parts) {
    if (!moe_gemm_lanes_supported(bank, encoding, rows_per_expert) || !table || (!sources && (!packed || !bank.scales)) || !input.codes ||
        !input.scales || !input.correction_counts || !input.correction_columns || !input.correction_values ||
        input.correction_stride != protected_a8_correction_slots || !output)
        throw std::invalid_argument("Invalid lane GEMM operands");
    return with_lane(encoding, bank.width, [&]<int Bits>() {
        return launch<Bits>(queue, packed, table, bank.scales, rows_per_expert, input, plan, output, dependency, {}, sources, parts);
    });
}

bool moe_gemm_lanes_scatter_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert) {
    return bank.width==512 && encoding != PackedRowEncoding::SIQ300 &&
           moe_gemm_lanes_supported(bank, encoding, rows_per_expert);
}

sycl::event moe_gemm_lanes_scatter(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, const std::uint32_t* packed,
                                   const std::uint32_t* table, int rows_per_expert, ProtectedA8Input input, MoeRoutePlan plan,
                                   const float* coefficients, float* accumulator, const sycl::event& dependency,
                                   const LaneSource* sources, int parts) {
    if (!moe_gemm_lanes_scatter_supported(bank, encoding, rows_per_expert) || !table || (!sources && (!packed || !bank.scales)) || !input.codes ||
        !input.scales || !input.correction_counts || !input.correction_columns || !input.correction_values ||
        input.correction_stride != protected_a8_correction_slots || !coefficients || !accumulator)
        throw std::invalid_argument("Invalid lane GEMM scatter operands");
    const ScatterTarget target{plan.sorted_path, coefficients, accumulator};
    return with_lane(encoding, bank.width, [&]<int Bits>() -> sycl::event {
        if constexpr (Lane<Bits>::width == 512)
            return launch<Bits, true>(queue, packed, table, bank.scales, rows_per_expert, input, plan, nullptr, dependency, target, sources, parts);
        else throw std::invalid_argument("Invalid lane GEMM scatter width");
    });
}

sycl::event moe_gemm_lanes_swiglu(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, const std::uint32_t* packed,
                                  const std::uint32_t* table, int mid, ProtectedA8Input input, MoeRoutePlan plan,
                                  std::uint16_t* mid_output, const sycl::event& dependency, const std::uint32_t* up_packed,
                                  const std::uint16_t* up_scales, const LaneSource* sources) {
    if (!moe_gemm_lanes_swiglu_supported(bank, encoding, mid) || !table || (!sources && (!packed || !bank.scales)) || !input.codes || (up_packed && !up_scales) ||
        !input.scales || !input.correction_counts || !input.correction_columns || !input.correction_values ||
        input.correction_stride != protected_a8_correction_slots || !mid_output)
        throw std::invalid_argument("Invalid lane GEMM + SwiGLU operands");
    return with_lane(encoding, bank.width, [&]<int Bits>() -> sycl::event {
        if constexpr (Lane<Bits>::width == 2048)
            return launch_swiglu<Bits>(queue, packed, table, bank.scales, mid, input, plan, mid_output, dependency, up_packed, up_scales, sources);
        else throw std::invalid_argument("Invalid lane GEMM + SwiGLU width");
    });
}

}  // namespace shifter_native::ops::sycl_backend
