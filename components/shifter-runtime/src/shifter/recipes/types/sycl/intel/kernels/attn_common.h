#pragma once
// Helpers of the "attn" group of (attention + QSA index decode kernels).
//
// The originals run on ANV (Mesa brw), not IGC, so the float operations follow NIR's lowering, not OpenCL's:
//   a / b      -> a * rcp(b)               (lower_fdiv; a constant divisor folds to the correctly rounded reciprocal)
//   exp(x)     -> exp2(x * log2(e))         (hardware EXP)
//   rsqrt      -> hardware RSQ, sin/cos -> hardware SIN/COS, pow -> hardware POW
//   a * b + c  -> ffma only where NIR fuses (fadd of a single-use fmul); every file of this group compiles with contraction
//                 OFF and writes each fused multiply-add explicitly.
//   WaveActiveSum (SIMD32) -> brw's scan: a balanced tree over adjacent lanes == the xor butterfly 1, 2, 4, 8, 16.
#include "shifter/native/host/window_tree.h"
#include "../kernel.h"

#include <cstdint>
#include <limits>

// contraction off: every fused multiply-add of the original kernels is written with sycl::fma
#pragma clang fp contract(off)

namespace attn {

using u32 = std::uint32_t;
using i32 = std::int32_t;

constexpr float LOG2E = 1.44269504088896340736f;  // M_LOG2E as float (0x3fb8aa3b)
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline float as_float(u32 v) { return sycl::bit_cast<float>(v); }
inline u32 as_uint(float v) { return sycl::bit_cast<u32>(v); }

inline float bf(float value) {
    const u32 bits = as_uint(value);
    return as_float((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}

inline float rcp(float x) { return sycl::native::recip(x); }
inline float div(float a, float b) { return a * rcp(b); }
inline float vexp(float x) { return sycl::native::exp2(x * LOG2E); }

inline int quantize(float value, float scale) {
    return scale > 0 ? int(sycl::clamp(sycl::rint(value * rcp(scale)), -127.0f, 127.0f)) : 0;
}

inline float f16tof32(u32 bits) { return float(sycl::bit_cast<sycl::half>(std::uint16_t(bits & 0xffffu))); }
inline u32 f32tof16(float v) { return u32(sycl::bit_cast<std::uint16_t>(sycl::half(v))); }

// The packed int8 dot product with accumulate (the DP4A of the original's dot4add_i8packed). Written as the byte loop IGC unpacks both operands
// byte by byte (7 SIMD32 instructions per dot); IGC's own builtin is the single dp4a instruction. Integer arithmetic: identical result.
#ifdef __SYCL_DEVICE_ONLY__
extern "C" __DPCPP_SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int, int, int);
#endif
inline int dot4add_i8(u32 a, u32 b, int acc) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_dp4a_ss(acc, int(a), int(b));
#else
    int sum = acc;
    for (int i = 0; i < 4; ++i) sum += int(std::int8_t(a >> (8 * i))) * int(std::int8_t(b >> (8 * i)));
    return sum;
#endif
}

template<class SG> inline float wave_max(const SG& sg, float x) { return sycl::reduce_over_group(sg, x, sycl::maximum<float>()); }
template<class SG> inline u32 wave_min(const SG& sg, u32 x) { return sycl::reduce_over_group(sg, x, sycl::minimum<u32>()); }
template<class SG> inline u32 wave_max_u(const SG& sg, u32 x) { return sycl::reduce_over_group(sg, x, sycl::maximum<u32>()); }

// WaveActiveSum of a 32-lane subgroup: balanced tree over adjacent lanes.
template<class SG> inline float wave_sum32(const SG& sg, float x) {
#pragma unroll
    for (u32 step = 1; step < 32; step <<= 1) x = x + sycl::permute_group_by_xor(sg, x, step);
    return x;
}
template<class SG> inline float wave_sum16(const SG& sg, float x) {
#pragma unroll
    for (u32 step = 1; step < 16; step <<= 1) x = x + sycl::permute_group_by_xor(sg, x, step);
    return x;
}

template<class SG, class T> inline T lane_at(const SG& sg, T x, u32 lane) { return sycl::select_from_group(sg, x, lane); }
template<class SG, class T> inline T first_lane(const SG& sg, T x) { return sycl::group_broadcast(sg, x, 0); }

// ---- chained forms (native/pass/linked.h): the wait is the first statement, the body is the plain one.
// A wait that gave up skips the body, so nothing has waited for the loads that brought the kernel's arguments: that way out uses
// every value the kernel holds (rule 7). held(): their XOR.
inline u32 held_bits(u32 x) { return x; }
inline u32 held_bits(float x) { return as_uint(x); }
inline u32 held_bits(const void* p) {
    const auto a = reinterpret_cast<std::uint64_t>(p);
    return u32(a) ^ u32(a >> 32);
}
template<class... T> inline u32 held(const T&... x) { return (held_bits(x) ^ ...); }

// kernel.h LinkUse of a launch whose groups all wait at their start and each count themselves once; no weights in front.
inline shifter_sycl::LinkUse waits_first(const shifter_sycl::Dispatch& d, u32 threads, u32 slm_bytes) {
    if (d.indirect) return {};
    const u32 groups = d.groups.x * d.groups.y * d.groups.z;
    return {groups, true, 0, threads, slm_bytes, 128, groups};
}

// rotateAttentionH256 of qsa_h128: element lane + 32 i in item i, 5 shuffle stages then 3 register stages, * 1/16.
template<class SG> inline void rotate_h256(const SG& sg, float (&values)[8], u32 lane) {
#pragma unroll
    for (u32 step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            const float value = values[i];
            const float peer = sycl::permute_group_by_xor(sg, value, step);
            values[i] = (lane & step) != 0 ? peer - value : value + peer;
        }
    }
#pragma unroll
    for (u32 step = 1; step < 8; step <<= 1) {
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const float a = values[i], b = values[i + step];
                values[i] = a + b;
                values[i + step] = a - b;
            }
        }
    }
#pragma unroll
    for (u32 i = 0; i < 8; ++i) values[i] *= 0.0625f;
}

// rotateIndexH128 of qsa_h128.
template<class SG> inline void rotate_h128(const SG& sg, float (&values)[4], u32 lane) {
#pragma unroll
    for (u32 step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const float current = values[i];
            const float peer = sycl::permute_group_by_xor(sg, current, step);
            values[i] = (lane & step) != 0 ? peer - current : current + peer;
        }
    }
#pragma unroll
    for (u32 step = 1; step < 4; step <<= 1) {
#pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            if ((i & step) == 0) {
                const float a = values[i], b = values[i + step];
                values[i] = a + b;
                values[i + step] = a - b;
            }
        }
    }
#pragma unroll
    for (u32 i = 0; i < 4; ++i) values[i] *= 0.08838834764831844f;
}

template<class SG> inline u32 gather_index_word(const SG& sg, int code, u32 lane) {
    const u32 byte_code = u32(code) & 255u;
    const u32 first = lane & ~3u;
    return sycl::select_from_group(sg, byte_code, first) | (sycl::select_from_group(sg, byte_code, first + 1) << 8) |
           (sycl::select_from_group(sg, byte_code, first + 2) << 16) | (sycl::select_from_group(sg, byte_code, first + 3) << 24);
}

// Rotary positions of a prompt with images: pair i of a cell turns by the cell's position on axis i % 3 (t, h, w). Word 0 of
// the table is the number of prompt cells, then three words a cell; a later cell has its own index on every axis.
// The position of a window's row: `tree` is the window as a draft tree (window_tree.h), 0 a line. Keys and values stay at the places of the rows.
inline u32 window_position(u32 tree, u32 frontier, u32 row) { return frontier + (tree ? shifter::window_tree::depth(tree, row) : row); }
inline u32 rope_position(const u32* axes, u32 cell, u32 pair) { return cell < axes[0] ? axes[1 + cell * 3 + pair % 3] : cell; }

}  // namespace attn
