#pragma once
// Rows computed in BF16 on tensor cores: SQ9 and plain BF16. An SQ9 row packs 32 signed 9-bit codes in nine words. Every code is exact in BF16, so kernels
// decode their own fragments to BF16 as they compute and take the floating-point MMA.
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include <cuda_bf16.h>
#include <cstdint>

namespace shifter_native::ops::float_rows {

// Bytes of `columns` codes (a multiple of 32).
template<PackedRowEncoding E>
__host__ __device__ constexpr std::int64_t bytes(std::int64_t columns) {
    return columns / 32 * (E == PackedRowEncoding::BF16 ? 64 : E == PackedRowEncoding::SQ8 ? 32 : 36);
}
// The output scale of a row; BF16 rows have none.
__device__ __forceinline__ float scale(const void* scales, std::int64_t row) {
    return scales ? __bfloat162float(static_cast<const __nv_bfloat16*>(scales)[row]) : 1.f;
}

// 32 consecutive codes of one row. pair(i) is codes i and i + 1 (i even) as two BF16 values.
template<PackedRowEncoding E> struct Codes;

template<> struct Codes<PackedRowEncoding::BF16> {
    unsigned w[16];
    __device__ __forceinline__ void load(const void* from) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = static_cast<const uint4*>(from)[i];
            w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w;
        }
    }
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (auto& v : w) v = 0;
    }
    __device__ __forceinline__ unsigned pair(int i) const { return w[i / 2]; }
};
// 32 consecutive activations.
using Values = Codes<PackedRowEncoding::BF16>;

// Four INT8 codes of a word as two BF16 pairs (codes 0 and 1, codes 2 and 3), exact, with byte permutes and BF16
// subtractions at full rate (int-to-float conversions run on the narrow unit): the exponent byte of 128 over a code's low
// seven bits is 128 plus those bits, over its sign bit alone 128, or 256 for a negative code; the difference is the code.
__device__ __forceinline__ void s8x4_to_bf16(unsigned four, unsigned& low, unsigned& high) {
    constexpr unsigned kExponent = 0x43434343u;
    const unsigned value = four & 0x7f7f7f7fu, sign = four & 0x80808080u;
    const auto pair = [&](unsigned select) {
        const unsigned a = __byte_perm(value, kExponent, select), b = __byte_perm(sign, kExponent, select);
        const __nv_bfloat162 r = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
        return *reinterpret_cast<const unsigned*>(&r);
    };
    low = pair(0x4140u);
    high = pair(0x4342u);
}

// SQ8 codes are exact in BF16 too. They are converted once, when loaded.
template<> struct Codes<PackedRowEncoding::SQ8> {
    unsigned w[16];
    // `from` is 16-byte aligned.
    __device__ __forceinline__ void load(const std::uint8_t* from) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 v = reinterpret_cast<const uint4*>(from)[i];
            s8x4_to_bf16(v.x, w[8 * i], w[8 * i + 1]);
            s8x4_to_bf16(v.y, w[8 * i + 2], w[8 * i + 3]);
            s8x4_to_bf16(v.z, w[8 * i + 4], w[8 * i + 5]);
            s8x4_to_bf16(v.w, w[8 * i + 6], w[8 * i + 7]);
        }
    }
    __device__ __forceinline__ unsigned pair(int i) const { return w[i / 2]; }
};

template<> struct Codes<PackedRowEncoding::SQ9> {
    unsigned w[9];
    // `from` is word aligned; reads whole 8-byte words, of which the outer half may belong to the neighbouring codes.
    __device__ __forceinline__ void load(const std::uint8_t* from) {
        const bool odd = reinterpret_cast<std::uintptr_t>(from) & 4;
        const auto* at = reinterpret_cast<const uint2*>(from - (odd ? 4 : 0));
        unsigned v[10];
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            const uint2 two = at[i];   // not __ldg: the compiler moves read-only-cache loads past a kernel's dependency wait
            v[2 * i] = two.x;
            v[2 * i + 1] = two.y;
        }
        #pragma unroll
        for (int i = 0; i < 9; ++i) w[i] = odd ? v[i + 1] : v[i];
    }
    __device__ __forceinline__ unsigned pair(int i) const {
        const int bit = 9 * i, word = bit >> 5, shift = bit & 31;
        const unsigned two = shift + 18 > 32 ? __funnelshift_r(w[word], w[word + 1], shift) : w[word] >> shift;
        // Adding 2^23 + 256 puts a code in the low mantissa bits. The difference is exact, also in BF16, so its upper half
        // is the value: only full-rate instructions, where conversions would take the narrow unit.
        constexpr float Bias = 8388608.f + 256.f;
        const float low = __uint_as_float(((two & 511u) ^ 256u) | 0x4b000000u) - Bias;
        const float high = __uint_as_float(((two >> 9 & 511u) ^ 256u) | 0x4b000000u) - Bias;
        return __byte_perm(__float_as_uint(low), __float_as_uint(high), 0x7632);
    }
};

// 128 columns of K: lane t of a quad holds columns 32t..32t+31 of its two weight rows and of its activation column.
template<PackedRowEncoding E>
__device__ __forceinline__ void multiply(float (&acc)[4], const Codes<E>& a, const Codes<E>& b, const Values& x) {
    #pragma unroll
    for (int m = 0; m < 8; ++m)
        common::mma_bf16(acc[0], acc[1], acc[2], acc[3], a.pair(4 * m), b.pair(4 * m), a.pair(4 * m + 2), b.pair(4 * m + 2),
                         x.w[2 * m], x.w[2 * m + 1]);
}

// One token leaves seven of the tile's eight activation columns empty. Here a warp takes two rows instead of sixteen and cuts
// them into eight chunks: weight rows g and g + 8 of the tile are chunk g of the two rows, activation column g is chunk g of
// the token, and only the tile's diagonal counts. A lane's quad is g = lane / 4 and it holds columns 32 (lane % 4) onwards of
// every 128. Every lane gets both dot products.
__device__ __forceinline__ float2 diagonal_sums(const float (&acc)[4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool mine = g >> 1 == t;
    // The reduction leaves the whole sum in lane 0 only.
    return {__shfl_sync(0xffffffffu, common::warp_reduce_sum(mine ? acc[g & 1] : 0.f), 0),
            __shfl_sync(0xffffffffu, common::warp_reduce_sum(mine ? acc[2 + (g & 1)] : 0.f), 0)};
}

// Two consecutive rows of K columns for one token, by one warp.
template<PackedRowEncoding E, int K>
struct RowPair {
    static constexpr int Chunk = K / 8, Steps = Chunk / 128;
    Codes<E> a[Steps], b[Steps];
    __device__ __forceinline__ static int column(int step) {
        const int lane = threadIdx.x & 31;
        return (lane >> 2) * Chunk + step * 128 + (lane & 3) * 32;
    }
    __device__ __forceinline__ void load(const std::uint8_t* codes, int row) {
        const auto* from = codes + std::int64_t(row) * bytes<E>(K);
        #pragma unroll
        for (int s = 0; s < Steps; ++s) {
            a[s].load(from + bytes<E>(column(s)));
            b[s].load(from + bytes<E>(K) + bytes<E>(column(s)));
        }
    }
    __device__ __forceinline__ float2 dot(const __nv_bfloat16* x) const {
        float acc[4]{};
        #pragma unroll
        for (int s = 0; s < Steps; ++s) {
            Values values;
            values.load(x + column(s));
            multiply(acc, a[s], b[s], values);
        }
        return diagonal_sums(acc);
    }
};

}  // namespace shifter_native::ops::float_rows
