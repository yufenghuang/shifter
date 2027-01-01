#pragma once
// Shared helpers of the GDN kernels (gdn_*.cpp): the original kernels' bf16 rounding and the transcendental functions as IGC
// lowers them in the reference results. Measured on the B70 (131k-value sweeps): GLSL Exp/Log/InverseSqrt match the native
// hardware functions (sycl::native::*; the accurate sycl::exp differs in ~10% of values), `1.0 / x` matches native::recip
// (and plain `/`, which IGC also lowers to inv + mul), and dot(float4) is a multiply of the LAST components followed by
// multiply-adds towards the first.
#include "../kernel.h"

namespace shifter_sycl::gdn {

using std::uint32_t;

// Rule 7 in a linked form (native/pass/linked.h): an argument is a load of the thread's, and a way out that never looks at it can end with that load
// in flight (seen in the machine code of the ingress and of the recurrence). So a linked kernel ORs all of its arguments in front of its first way
// out and tests that for zero, with a store behind the test that never runs (a pointer is not zero).
inline std::uint64_t word(const void* p) { return std::uint64_t(reinterpret_cast<std::uintptr_t>(p)); }
inline std::uint64_t word(uint32_t v) { return v; }
inline std::uint64_t word(std::int32_t v) { return uint32_t(v); }        // bool too
inline std::uint64_t word(float v) { return sycl::bit_cast<uint32_t>(v); }
inline std::uint64_t word(const shifter_sycl::chain::Link& l) {
    return word(l.arrived) | word(l.failed) | word(l.stamps) | word(l.target) | word(l.polls) | word(l.ticks) | word(l.pause) | word(l.stamp_groups) |
           word(l.chunk) | word(l.miss_every);
}
template <class... T> inline std::uint64_t argument_bits(const T&... v) { return (word(v) | ...); }

// roundBF16 of the original kernels: round to nearest even at bit 16, keep the float.
inline float round_bf16(float value) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(value);
    return sycl::bit_cast<float>((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}

inline float vexp(float x) { return sycl::native::exp(x); }
inline float vlog(float x) { return sycl::native::log(x); }
inline float vrsqrt(float x) { return sycl::native::rsqrt(x); }
inline float vdiv(float a, float b) { return sycl::native::divide(a, b); }
inline float vrecip(float x) { return sycl::native::recip(x); }

// sigmoid of the original kernels: 1.0 / (1.0 + exp(-value)).
inline float sigmoid(float value) { return vrecip(1.0f + vexp(-value)); }

// dot(float4 a, float4 b) as IGC expands it (bit-exact on the B70).
inline float dot4(float a0, float a1, float a2, float a3, float b0, float b1, float b2, float b3) {
    return sycl::fma(a0, b0, sycl::fma(a1, b1, sycl::fma(a2, b2, a3 * b3)));
}

// WaveActiveSum of a 32-lane wave as the graphics driver evaluates it: lane distance 1, 2, 4, 8, 16; every lane ends
// with the total (reduce_over_group adds in another order).
inline float wave_sum32(const sycl::sub_group& sg, float x) {
#pragma unroll
    for (uint32_t m = 1; m < 32; m <<= 1) x += sycl::permute_group_by_xor(sg, x, m);
    return x;
}

}  // namespace shifter_sycl::gdn
