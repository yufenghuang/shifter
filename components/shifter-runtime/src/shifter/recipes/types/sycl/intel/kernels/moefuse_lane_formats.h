#pragma once
// Reading the expert formats: the fields (four columns of a row) of the lane layout, and the checkpoint rows of the shared expert.
// A step is 32 columns, eight fields. LaneFormat<bits>::at(step, i) is the dword of an iteration that holds word i of a step. The four
// fields of one half of a step use QUARTER of those words, quarter(half, q) (a half chosen at run time only moves addresses and shifts).
// Every format is exact in int8 (SQ9 in f16).
//   SQ4  4s .. 4s+3: biased code nibbles (field f: dword f / 2, high half of each byte when f is odd); 16 + s/2: two state bits a field
//   SQ5  as SQ4, and 18 + s: the fifth bit of column b of field f at bit 8b + f
//   SQ6  as SQ4, and 18 + 2s + f/4: the two high bits of column b of field f at bit 8b + 2 (f % 4)
//   SQ8  8s + f: the four bytes of field f
// The shared expert may also be plain BF16: unit scales and PLAIN_SIGN in aux.
//   SIQ  see kernels/sycl/linear/pquant/moe_prefill_esimd.cpp
#include "../expert_lanes.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"
#include "moefuse_common.h"

namespace moefuse {

template<int FMT> struct LaneFormat {
    static constexpr u32 DW = shifter_lanes::dwords(FMT);
    static constexpr u32 WORDS = FMT == 4 ? 5 : FMT == 5 ? 6 : FMT == 6 ? 7 : FMT == 8 ? 8 : FMT == 12 ? 3 : FMT == 14 ? 4 : 5;
    static constexpr u32 at(u32 step, u32 i) {
        if (FMT == 8) return 8 * step + i;
        if (FMT == 17) return i < 4 ? 4 * step + i : 16;
        if (FMT >= 12) return i < 3 ? 3 * step + i : 12 + (step >> 1);
        return i < 4 ? 4 * step + i : i == 4 ? 16 + (step >> 1) : FMT == 5 ? 18 + step : 18 + 2 * step + (i - 5);
    }
    static constexpr u32 QUARTER = FMT == 5 || FMT == 6 || FMT == 8 ? 4 : FMT == 12 ? 2 : 3;
    static constexpr u32 quarter(u32 half, u32 q) {
        if (FMT == 8) return 4 * half + q;
        if (FMT == 17) return q < 2 ? 2 * q + half : 4;
        if (FMT >= 12) return q == 0 ? half : q + 1;
        return q < 2 ? 2 * half + q : q == 2 ? 4 : FMT == 5 ? 5 : 5 + half;
    }
};

// SQ4, SQ5, SQ6, SQ8: the four weights of field 4 * half + j of a step as bytes biased by 128.
// weight = (2 * code + low state bit) << high state bit; with the biased code no byte carries into the next.
template<int FMT> inline u32 biased_bytes(const u32 (&w)[LaneFormat<FMT>::QUARTER], u32 step, u32 half, u32 j) {
    if constexpr (FMT == 8) return w[j] ^ 0x80808080u;
    else {
        const u32 f = 4 * half + j;
        u32 above = 0;
        if constexpr (FMT != 4) above = w[3];
        using namespace shifter_native::ops::sycl_backend;
        return sq_weights<FMT, u32>(sq_lane_codes<FMT, u32>(w[j >> 1], above, f), w[2] >> (16 * (step & 1) + 2 * f)) ^ 0x80808080u;
    }
}

inline f4 bytes4(u32 w) {
    return {float(i32(w << 24) >> 24), float(i32(w << 16) >> 24), float(i32(w << 8) >> 24), float(i32(w) >> 24)};
}

// The weights of field 4 * half + j of a step from the words of the half; `table`: the byte offset of the bank's book in aux
template<int FMT> inline f4 lane_weights(const u32* aux, u32 table, const u32 (&w)[LaneFormat<FMT>::QUARTER], u32 step, u32 half, u32 j) {
    const u32 f = 4 * half + j;
    if constexpr (FMT < 12) {
        return bytes4(biased_bytes<FMT>(w, step, half, j) ^ 0x80808080u);
    } else if constexpr (FMT == 17) {
        const u32 a = (w[0] >> (8 * j)) & 255u, b = ((w[1] >> (8 * j)) & 255u) | (((w[2] >> (8 * step + f)) & 1u) << 8);
        const u32 lo = ld(aux, table + (a >> 1) * 4) >> ((a & 1) * 16), hi = ld(aux, table + 512 + (b >> 1) * 4) >> ((b & 1) * 16);
        return {float(i32(lo << 24) >> 24), float(i32(lo << 16) >> 24), float(i32(hi << 24) >> 24), float(i32(hi << 16) >> 24)};
    } else {
        u32 index = (w[0] >> (8 * j)) & 255u;
        if constexpr (FMT == 14) index |= ((w[2] >> (2 * f + 16 * (step & 1))) & 3u) << 8;
        const u32 v = ld(aux, table + index * 4), signs = w[1] >> f;
        const auto value = [&](u32 b) { return asf(asu(float((v >> (8 * b)) & 255u)) | (((signs >> (8 * b)) & 1u) << 31)); };
        return {value(0), value(1), value(2), value(3)};
    }
}

// ---- the shared expert's checkpoint rows (row-major, in the pack: gate, up, down one after the other) ----
constexpr u32 shared_row(u32 bits, u32 columns) { return bits >= 8 ? columns / 8 * bits : columns / 32 * (4 * bits + 2); }
constexpr u32 shared_up(u32 bits) { return FF * shared_row(bits, D); }
constexpr u32 shared_down(u32 bits) { return 2 * FF * shared_row(bits, D); }
static_assert(shared_up(8) == SH_UP && shared_down(8) == SH_DOWN);

// The four weights of columns 128 n + 4 l .. + 3 of the row at byte `row` (4-aligned)
template<int BITS> inline f4 shared_field(const u32* rows, u32 row, u32 n, u32 l) {
    if constexpr (BITS == 8) {
        return bytes4(ld(rows, row + 128 * n + 4 * l));
    } else if constexpr (BITS == 16) {
        const u32 x = ld(rows, row + 256 * n + 8 * l), y = ld(rows, row + 256 * n + 8 * l + 4);
        return {asf(x << 16), asf(x & 0xffff0000u), asf(y << 16), asf(y & 0xffff0000u)};
    } else if constexpr (BITS == 9) {
        const u32 bit = 36 * (32 * n + l), shift = bit & 31u, at = row + (bit >> 5) * 4;      // shift is a multiple of 4: 36 bits fit two words
        const u32 x = ld(rows, at), y = ld(rows, at + 4);
        const u32 low = shift == 0 ? x : (x >> shift) | (y << (32 - shift)), last = (low >> 27) | ((y >> shift) << 5);
        return {float(i32(low << 23) >> 23), float(i32(low << 14) >> 23), float(i32(low << 5) >> 23), float(i32(last << 23) >> 23)};
    } else {
        const u32 block = (4 * n + (l >> 3)) * (4 * BITS + 2), g = l & 7u, bit = block * 8 + g * 4 * BITS, shift = bit & 31u;
        const u32 at = row + (bit >> 5) * 4;
        const bool straddles = shift + 4 * BITS > 32;
        const u32 next = ld(rows, straddles ? at + 4 : at);
        const u32 f = (ld(rows, at) >> shift) | (straddles ? next << (32 - shift) : 0u);
        const u32 state_byte = block + 4 * BITS + (g >> 2);
        const u32 state = ld(rows, row + (state_byte & ~3u)) >> (8 * (state_byte & 3u) + 2 * (g & 3u));
        const float step = (state & 2u) ? 4.0f : 2.0f, low = (state & 1u) ? 0.5f * step : 0.0f;
        const auto code = [&](u32 i) { return float(i32(f << (32 - BITS * (i + 1))) >> (32 - BITS)); };
        return {sycl::fma(code(0), step, low), sycl::fma(code(1), step, low), sycl::fma(code(2), step, low), sycl::fma(code(3), step, low)};
    }
}

// Runs body.template operator()<bits>() for the shared expert's format: fixed by the kernel, or (BITS = 0) the host's constant.
template<int BITS, class Body> inline void with_shared(u32 bits, const Body& body) {
    if constexpr (BITS != 0) body.template operator()<BITS>();
    else if (bits == 5) body.template operator()<5>();
    else if (bits == 9) body.template operator()<9>();
    else if (bits == 4) body.template operator()<4>();
    else if (bits == 6) body.template operator()<6>();
    else if (bits == 16) body.template operator()<16>();
    else body.template operator()<8>();
}

}  // namespace moefuse
