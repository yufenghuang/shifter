#pragma once
// Shared helpers of the "hcdense" group (HyperConnection, dense projections, Engram/PLE, LM head):
// the arithmetic of hcf_common / hyperconnection / packed_projection, written so the IGC lowering of the
// SYCL kernel is the same as that of the SPIR-V (same rounding points, same native math where the original lowering uses it).
#include "../kernel.h"

namespace hcd {

using u32 = std::uint32_t;
using i32 = std::int32_t;

inline float asf(u32 bits) { return sycl::bit_cast<float>(bits); }
inline u32 asu(float value) { return sycl::bit_cast<u32>(value); }

// roundBF16 of the original kernels: round to nearest even on the bit pattern (no NaN handling).
inline float round_bf16(float value) {
    const u32 bits = asu(value);
    return asf((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}

// The exponential of the reference results: exp2(x * log2(e)) on the math box -- the native exp of OpenCL.
#ifndef HCD_EXP
#define HCD_EXP 0
#endif
inline float vexp(float x) {
#if HCD_EXP == 1
    return sycl::native::exp2(x * 1.4426950408889634f);
#elif HCD_EXP == 2
    return sycl::exp(x);
#elif HCD_EXP == 3
    return sycl::native::exp2(x * 1.44269502162933349609375f);
#else
    return sycl::native::exp(x);
#endif
}
// The division of the reference results.
inline float vdiv(float a, float b) {
#if HCD_DIV_NATIVE
    return sycl::native::divide(a, b);
#else
    return a / b;
#endif
}
inline float vrsqrt(float x) { return sycl::native::rsqrt(x); }

inline float sigmoid(float value) { return vdiv(1.0f, 1.0f + vexp(-value)); }

// Four int8 codes of one packed word, in column order (x = lowest byte).
struct f4 { float x, y, z, w; };
inline f4 decode_i8x4(u32 packed) {
    return {float(i32(packed << 24) >> 24), float(i32(packed << 16) >> 24), float(i32(packed << 8) >> 24),
            float(i32(packed) >> 24)};
}

// Four consecutive columns of a row, q = column / 4: SQ8 bytes, SQ9 fields of nine bits, or plain BF16.
template<int BITS> struct Columns4 { u32 w[BITS == 8 ? 1 : 2]; };
template<int BITS> inline Columns4<BITS> load_columns4(const std::byte* weights, u32 row_byte, u32 q);
template<int BITS> inline f4 decode_columns4(const Columns4<BITS>& c, u32 q) {
    if constexpr (BITS == 8) return decode_i8x4(c.w[0]);
    else if constexpr (BITS == 9) {
        const std::uint64_t v = (c.w[0] | (std::uint64_t(c.w[1]) << 32)) >> (4 * (q & 7u));
        const auto field = [&](u32 i) { return float(i32(u32(v >> (9 * i)) << 23) >> 23); };
        return {field(0), field(1), field(2), field(3)};
    } else return {asf(c.w[0] << 16), asf(c.w[0] & 0xffff0000u), asf(c.w[1] << 16), asf(c.w[1] & 0xffff0000u)};
}

// bf16 per-row scale (2 bytes per row) of row `row`, scales addressed as bytes.
inline float row_scale(const std::byte* scales, u32 row) {
    const u32 word = *reinterpret_cast<const u32*>(scales + (row >> 1) * 4);
    return asf(((row & 1u) != 0 ? (word >> 16) : (word & 0xffffu)) << 16);
}

inline u32 load32(const std::byte* base, u32 byte_offset) { return *reinterpret_cast<const u32*>(base + byte_offset); }

template<int BITS> inline Columns4<BITS> load_columns4(const std::byte* weights, u32 row_byte, u32 q) {
    if constexpr (BITS == 8) return {{load32(weights, row_byte + 4 * q)}};
    const u32 at = row_byte + (BITS == 9 ? ((36 * q) >> 5) * 4 : 8 * q);
    if constexpr (BITS != 8) return {{load32(weights, at), load32(weights, at + 4)}};
}
template<int BITS> inline float format_scale(const std::byte* scales, u32 row) {        // BF16 rows have none
    if constexpr (BITS == 16) return 1.0f;
    else return row_scale(scales, row);
}

// carrierTouch of hcf_common (prefetch carrier: XOR of everything read).
inline u32 carrier_touch(const std::byte* region, std::uint64_t bytes, u32 carrier, u32 carriers, u32 tid) {
    const u32 chunks = u32(bytes / 2048);
    u32 acc = 0;
    for (u32 c = carrier; c < chunks; c += carriers * 8) {
        sycl::uint4 v[8];
#pragma unroll
        for (u32 k = 0; k < 8; ++k) {
            const u32 cc = c + k * carriers;
            v[k] = cc < chunks ? *reinterpret_cast<const sycl::uint4*>(region + std::uint64_t(cc) * 2048 + tid * 16) : sycl::uint4(0);
        }
#pragma unroll
        for (u32 k = 0; k < 8; ++k) acc ^= v[k].x() ^ v[k].y() ^ v[k].z() ^ v[k].w();
    }
    return acc;
}

template<class T> inline T wave_sum(const sycl::sub_group& sg, T x) { return sycl::reduce_over_group(sg, x, sycl::plus<T>()); }
// WaveActiveSum of a 32-lane wave as the IGC lowering of the SPIR-V evaluates it: adjacent lanes first (lane distance 1, 2,
// 4, 8, 16), every lane ends with the same total.
inline float wave_sum_tree32(const sycl::sub_group& sg, float x) {
#pragma unroll
    for (u32 m = 1; m < 32; m <<= 1) x += sycl::permute_group_by_xor(sg, x, m);
    return x;
}
inline float wave_sum_tree16(const sycl::sub_group& sg, float x) {
#pragma unroll
    for (u32 m = 1; m < 16; m <<= 1) x += sycl::permute_group_by_xor(sg, x, m);
    return x;
}

}  // namespace hcd
