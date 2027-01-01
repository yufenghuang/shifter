#pragma once
// Shared helpers of the "moerouter" group (routers, top-8, joins, expert staging / packing): the arithmetic of
// moe_router_fused / moe_decode / moe_join8 / moe_pack / packed_projection, written so that
// the IGC lowering of the SYCL kernel matches that of the SPIR-V (same rounding points, same native math).
#include "../kernel.h"

namespace mr {

using u32 = std::uint32_t;
using i32 = std::int32_t;

inline float asf(u32 bits) { return sycl::bit_cast<float>(bits); }
inline u32 asu(float value) { return sycl::bit_cast<u32>(value); }

// roundBF16 of the original kernels (round to nearest even on the bit pattern, no NaN handling).
inline float round_bf16(float value) {
    const u32 bits = asu(value);
    return asf((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}
inline u32 bf16_bits(float value) {
    const u32 bits = asu(value);
    return (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
}

// SPIR-V Exp (GLSL.std.450) on IGC: exp2(x * log2 e) on the math unit, the OpenCL native exp.
inline float vexp(float x) { return sycl::native::exp(x); }
// OpFDiv without a precision decoration on IGC.
inline float vdiv(float a, float b) {
#if MR_DIV_PRECISE
    return a / b;
#else
    return sycl::native::divide(a, b);
#endif
}
inline float vsqrt(float x) {
#if MR_SQRT_PRECISE
    return sycl::sqrt(x);
#else
    return sycl::native::sqrt(x);
#endif
}

// f32tof16 of original (round to nearest even), low 16 bits.
inline u32 f32tof16(float x) { return u32(sycl::bit_cast<std::uint16_t>(sycl::half(x))); }

template<class T> inline T* at(const shifter_sycl::Dispatch& d, int binding) { return d.binding<T>(binding); }

using sg_t = sycl::sub_group;
template<class T> inline T lane_read(const sg_t& sg, T x, u32 lane) { return sycl::select_from_group(sg, x, lane); }
template<class T> inline T lane_xor(const sg_t& sg, T x, u32 mask) { return sycl::permute_group_by_xor(sg, x, mask); }

}  // namespace mr

#define MR_SG(n) [[sycl::reqd_sub_group_size(n)]]
