#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/common/numeric/convert.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace shifter_native::ops::common {

struct Int8Fp16Scale {
    __half scale;
    float inverse_scale;
};

// Exact persistent group-scale boundary shared by standalone and fused append. The stored scale is
// FP16-RNE(absmax/127); codes always use the reciprocal of that represented FP16 value.
__device__ __forceinline__ Int8Fp16Scale int8_fp16_scale(float absmax) {
    const __half scale            = __float2half_rn(absmax > 0.0f ? absmax / 127.0f : 0.0f);
    const float represented_scale = __half2float(scale);
    return {
        .scale         = scale,
        .inverse_scale = represented_scale > 0.0f ? 1.0f / represented_scale : 0.0f,
    };
}

__device__ __forceinline__ std::int8_t int8_quant_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return static_cast<std::int8_t>(0); }
    int q = __float2int_rn(x * inv_scale);
    q     = max(-127, min(127, q));
    return static_cast<std::int8_t>(q);
}

__device__ __forceinline__ int4 int8_dequant_bf16x8(const std::int8_t* codes8, float s) {
    const int2 raw       = load_vec<int2>(codes8);
    const std::int8_t* c = reinterpret_cast<const std::int8_t*>(&raw);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x0 = static_cast<float>(c[2 * i]) * s;
        const float x1 = static_cast<float>(c[2 * i + 1]) * s;
        packed[i]      = pack_bf16x2(x0, x1);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

// Eight code bytes share one represented FP16 scale; expansion multiplies in FP16.
__device__ __forceinline__ int4 int8_dequant_f16x8(const std::int8_t* codes8, __half scale) {
    const int2 raw = load_vec<int2>(codes8);
    // Sign-bit bias maps [-128,127] to [0,255]. FP16 bits 0x6400|u
    // represent 1024+u exactly; subtracting 1152 recovers the signed code
    // exactly. Packed byte permutes avoid scalar integer/float conversions.
    const unsigned words[2] = {unsigned(raw.x) ^ 0x80808080U,
                               unsigned(raw.y) ^ 0x80808080U};
    const __half2 bias = half2_from_bits(0x64806480U);
    const __half2 s2 = __halves2half2(scale, scale);
    unsigned packed[4];
#pragma unroll
    for (int word = 0; word < 2; ++word) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const unsigned selector = pair == 0 ? 0x4140U : 0x4342U;
            const unsigned bits = __byte_perm(words[word], 0x64646464U, selector);
            const __half2 code2 = __hsub2(half2_from_bits(bits), bias);
            const __half2 value2 = __hmul2(code2, s2);
            packed[word * 2 + pair] = load_vec<unsigned>(&value2);
        }
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

} // namespace shifter_native::ops::common
