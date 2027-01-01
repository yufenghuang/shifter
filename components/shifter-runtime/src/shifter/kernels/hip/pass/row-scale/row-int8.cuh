// The INT8 arithmetic of every projection in this directory. Shifter's, in place of the experiment's scale per 128 columns:
//
//     s = max |x| / 127 over the whole row of the rotated activation,   a = rint(x / s)
//     y = float(sum over all K columns of w a, in INT32) * (s * r),      r the weight row's scale
//
// The sum is exact and its order is free, so a row's result does not depend on the kernel's shape or on the other rows of a launch.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r4d_common.h"

namespace shifter_row_int8 {

// |a| <= 127 and every weight code is a signed byte: SQ8 as stored; SIQ3.50 and SIQ4.25 as their books hold them (magnitudes of at
// most 127 with a sign, or signed pairs); SQ4 with its group state applied is (2 n + state bit) << state bit, n in -8..7, so at most 32.
// SIQ3.50 also subtracts twice the sum over the negative columns: its intermediate values stay below three times the bound.
template <int K, int Weight = 128, int Terms = 1>
inline constexpr bool kFitsInt32 = static_cast<long long>(K) * 127 * Weight * Terms <= 0x7fffffffll;
static_assert(kFitsInt32<4096>, "the widest SQ8 projection");
static_assert(kFitsInt32<2048, 127, 3>, "SIQ3.50 gate/up with its sign correction");

__device__ __forceinline__ float activation_scale(float peak) { return peak > 0.f ? peak * (1.f / 127.f) : 1.f; }

// The one conversion and the one scaling of a dot product.
__device__ __forceinline__ float scaled_dot(int sum, float activation, float weight) {
    return static_cast<float>(sum) * (activation * weight);
}

// Four codes as a word, the first in the low byte.
__device__ __forceinline__ unsigned quantise4(const float* v, float inverse) {
    unsigned packed = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, v[i] * inverse)));
        packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * i);
    }
    return packed;
}

template <int N>
__device__ __forceinline__ int xor_add(int v) {
    return v + static_cast<int>(r4d_xor_lane_u32<N>(static_cast<uint32_t>(v)));
}
__device__ __forceinline__ int pick(bool c, int x, int y) { return c ? x : y; }

// r4d_common.h's red16 on integers: lane l ends with the sum of value red16_row(l), over its half-wave or the whole wave.
__device__ __forceinline__ int red16_half(int (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    int b[8], c[4], d[2];
    #pragma unroll
    for (int q = 0; q < 16; ++q) a[q] = xor_add<1>(a[q]);
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = xor_add<2>(pick(l1, a[8 + j], a[j]));
    #pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = xor_add<4>(pick(l2, b[4 + j], b[j]));
    #pragma unroll
    for (int j = 0; j < 2; ++j) d[j] = xor_add<8>(pick(l4, c[2 + j], c[j]));
    return pick(l8, d[1], d[0]);
}
__device__ __forceinline__ int red16_wave(int (&a)[16], uint32_t lane) { return xor_add<16>(red16_half(a, lane)); }

// Sums the V per-lane values over the 32 lanes. Halving steps leave each lane the V/32 (or one) values it owns:
// index = lane >> (5 - log2 V) for V <= 32, lane * (V / 32) + j above.
template <int V, int Count, int D>
__device__ __forceinline__ void scatter_steps(int (&cur)[V], int lane) {
    if constexpr (Count > 1 && D >= 1) {
        constexpr int half = Count / 2;
        const bool upper = (lane & D) != 0;
        #pragma unroll
        for (int i = 0; i < half; ++i) {
            const int send = pick(upper, cur[i], cur[i + half]);
            const int keep = pick(upper, cur[i + half], cur[i]);
            cur[i] = keep + static_cast<int>(r4d_xor_lane_u32<D>(static_cast<uint32_t>(send)));
        }
        scatter_steps<V, half, D / 2>(cur, lane);
    } else if constexpr (Count == 1 && D >= 1) {
        cur[0] = xor_add<D>(cur[0]);
        scatter_steps<V, 1, D / 2>(cur, lane);
    }
}

// A 512-column row of BF16 values held by sixteen lanes, 32 columns each (`raw`, two values a word): the row's scale and the lane's codes.
struct RowCodes { unsigned act[8]; float scale; };
__device__ __forceinline__ RowCodes quantise_bf16_row(const unsigned (&raw)[16]) {
    RowCodes r;
    float v[32], peak = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        v[2 * k] = __uint_as_float(raw[k] << 16);
        v[2 * k + 1] = __uint_as_float(raw[k] & 0xffff0000u);
        peak = fmaxf(peak, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    r.scale = activation_scale(r4d_xor_max<16>(peak));
    const float inverse = 1.f / r.scale;
    #pragma unroll
    for (int j = 0; j < 8; ++j) r.act[j] = quantise4(v + 4 * j, inverse);
    return r;
}

}  // namespace shifter_row_int8
