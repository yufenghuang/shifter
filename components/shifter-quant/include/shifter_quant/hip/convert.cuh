#include "hip/hip_runtime.h"
#pragma once

#include "shifter_quant/hip/memory.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace shifter_native::ops::common {

template <int Width>
struct alignas(2 * Width) Bf16Vector {
    __hip_bfloat16 word[Width];

    __device__ static Bf16Vector load(const __hip_bfloat16* p) {
        return *reinterpret_cast<const Bf16Vector*>(p);
    }

    __device__ void store(__hip_bfloat16* p) const { *reinterpret_cast<Bf16Vector*>(p) = *this; }
};

template <int Pairs>
struct alignas(Pairs* static_cast<int>(sizeof(__hip_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __hip_bfloat162 pair[Pairs];
};

using Bf16x4Pack = Bf16PairPack<2>;
using Bf16x8Pack = Bf16PairPack<4>;

union alignas(16) Bf16x8Bits {
    uint4 raw;
    __hip_bfloat162 pair[4];
};

static_assert(sizeof(Bf16x8Bits) == 16);

static_assert(sizeof(Bf16x4Pack) == 8);
static_assert(sizeof(Bf16x8Pack) == 16);

__device__ __forceinline__ unsigned subtract_bf16x2_bits(unsigned value_bits, unsigned bias_bits) {
    union PairBits {
        __hip_bfloat162 pair;
        unsigned bits;
    };

    PairBits biased;
    biased.bits = value_bits;
    PairBits bias;
    bias.bits = bias_bits;
    PairBits result;
    result.pair = __hsub2_rn(biased.pair, bias.pair);
    return result.bits;
}

// Exact widening of the two signed bytes in the low 16 bits.
__device__ __forceinline__ unsigned int8x2_to_bf16x2_bits(unsigned values) {
    const auto biased = __byte_perm(values, 0x43004300u, 0x7150) & 0xff7fff7fu;
    const auto signs = (values & 0x80u) | ((values & 0x8000u) << 8);
    return subtract_bf16x2_bits(biased, 0x43004300u | signs);
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    // Round to nearest even, canonical NaN, as cvt.rn.bf16x2.f32.
    auto round = [](std::uint32_t bits) -> std::uint32_t {
        if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
        return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    };
    return round(__float_as_uint(lo)) | (round(__float_as_uint(hi)) << 16);
}

// Exact BF16 expansion for consumers that need FP32 operand bits, including TF32 MMA.
__device__ __forceinline__ void unpack_bf16x2_to_fp32_bits(unsigned packed, unsigned& low,
                                                           unsigned& high) {
    low  = packed << 16;
    high = packed & 0xffff0000U;
}

__device__ __forceinline__ std::uint32_t pack_f16x2(float lo, float hi) {
    const __half2 packed = __floats2half2_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
}

__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const __hip_bfloat162 source = load_vec<__hip_bfloat162>(&bits);
    const __half2 converted =
        __floats2half2_rn(__low2float(source), __high2float(source));
    return load_vec<std::uint32_t>(&converted);
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

__device__ __forceinline__ float2 bf16x2_to_float2(__hip_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__hip_bfloat162>(&bits));
}

__device__ __forceinline__ void load_bf16x4(float (&values)[4], const __hip_bfloat16* source) {
    // The source must be 8-byte aligned. A built-in vector keeps one 64-bit load;
    // loading a pair-of-pairs struct can scalarize into two 32-bit requests.
    const uint2 packed = load_vec<uint2>(source);
    const float2 low   = bf16x2_bits_to_float2(packed.x);
    const float2 high  = bf16x2_bits_to_float2(packed.y);
    values[0]          = low.x;
    values[1]          = low.y;
    values[2]          = high.x;
    values[3]          = high.y;
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

__device__ __forceinline__ float load_fp16_unaligned(const std::uint8_t* source) {
    const auto bits =
        static_cast<std::uint16_t>(source[0]) | (static_cast<std::uint16_t>(source[1]) << 8);
    return __half2float(__ushort_as_half(static_cast<std::uint16_t>(bits)));
}

} // namespace shifter_native::ops::common
