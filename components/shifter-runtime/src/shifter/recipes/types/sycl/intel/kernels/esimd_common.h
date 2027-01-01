#pragma once
// Pieces shared by the ESIMD kernels of the Xe2 XMX kernels (16-lane subgroup, 8x16x16 fp16 DPAS): register-vector aliases and
// the conversions of the original kernels. An ESIMD work-item is one hardware thread = one subgroup, a cooperative matrix is a plain register
// vector, and xmx::dpas takes the fragments as the original built them (see hcdense_xmx.cpp).
#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>

namespace esx {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using sycl::half;
using U32 = std::uint32_t;
using VU = es::simd<U32, 16>;
using VF = es::simd<float, 16>;
using VH = es::simd<half, 16>;
using VI16 = es::simd<std::uint16_t, 16>;

SYCL_ESIMD_FUNCTION inline VF vf(VU bits) { return bits.template bit_cast_view<float>(); }
SYCL_ESIMD_FUNCTION inline VU vu(VF value) { return value.template bit_cast_view<U32>(); }

// mask ? a : b
SYCL_ESIMD_FUNCTION inline VU pick(const es::simd_mask<16>& mask, VU a, VU b) {
    b.merge(a, mask);
    return b;
}
SYCL_ESIMD_FUNCTION inline VF pick(const es::simd_mask<16>& mask, VF a, VF b) {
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

// Two fp16 per dword as the original kernels' half(hLo(w)) / half(hHi(w)) give them to a DPAS on the B70: subnormal halves flushed to signed zero
template<int N>
SYCL_ESIMD_FUNCTION inline es::simd<U32, N> flush_f16_pairs(es::simd<U32, N> w) {
    w.merge(es::simd<U32, N>(w & 0xffff8000u), (w & 0x00007c00u) == 0);
    w.merge(es::simd<U32, N>(w & 0x8000ffffu), (w & 0x7c000000u) == 0);
    return w;
}

// D2_BF16_ROUND: the float rounded to bf16 precision (round to nearest even), kept as a float
SYCL_ESIMD_FUNCTION inline VF round_bf16_v(const VF& x) {
    const VU bits = vu(x);
    return vf((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// bf16 pairs (one dword per k pair, lane = row) -> B halves: B[2w][lane] = half(lo), B[2w+1][lane] = half(hi)
SYCL_ESIMD_FUNCTION inline void bf16_b_pair(es::simd<half, 256>& b, U32 w, const VU& v) {
    b.template select<16, 2>(w * 32 + 0) = to_half(vf(v << 16));
    b.template select<16, 2>(w * 32 + 1) = to_half(vf(v & 0xffff0000u));
}

// 16 rows (n) of 16 consecutive k values, tmp[n * 16 + k], as a VNNI B fragment B[(k / 2) * 32 + n * 2 + k % 2] through the original's
// half(x) (subnormals flushed)
SYCL_ESIMD_FUNCTION inline es::simd<half, 256> vnni_b(es::simd<float, 256> tmp) {
    es::simd<half, 256> b;
#pragma unroll
    for (U32 kp = 0; kp < 8; ++kp) {
        b.template select<16, 2>(kp * 32 + 0) = to_half(VF(tmp.template select<16, 16>(2 * kp)));
        b.template select<16, 2>(kp * 32 + 1) = to_half(VF(tmp.template select<16, 16>(2 * kp + 1)));
    }
    return b;
}

// WaveActiveSum of a 16-lane subgroup on the B70: lanes at distance 1, 2, 4, 8 in that order (every lane ends with the total)
SYCL_ESIMD_FUNCTION inline VF wave_sum16(VF v) {
    const VI16 lane(0, 1);
    v += v.iselect(VI16(lane ^ 1));
    v += v.iselect(VI16(lane ^ 2));
    v += v.iselect(VI16(lane ^ 4));
    v += v.iselect(VI16(lane ^ 8));
    return v;
}

// Waits for every load behind `v`, one register in two: no thread may end while a load of it is outstanding, on any path the compiler sees.
template<class T, int N> ESIMD_INLINE void settle(es::simd<T, N>& v) SYCL_ESIMD_FUNCTION {
    constexpr int PART = 128 / int(sizeof(T));
    if constexpr (N <= PART) sycl::ext::intel::experimental::esimd::wait(v);
    else
#pragma unroll
        for (int i = 0; i < N; i += PART) {
            es::simd<T, PART> part = v.template select<PART, 1>(i);
            sycl::ext::intel::experimental::esimd::wait(part);
        }
}
}  // namespace esx
