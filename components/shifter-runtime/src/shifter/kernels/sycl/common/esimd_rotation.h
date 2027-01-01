#pragma once

// Building blocks shared by the ESIMD kernels that rotate (signed H512), round and quantize activation rows. A thread
// holds a row in registers as BF16 and works on 512-element vectors, so elementwise steps are full-width vector
// instructions and the Walsh-Hadamard transform is nine passes of vector adds instead of sub-group shuffles.

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>
#include <functional>

namespace shifter_native::ops::sycl_backend::esimd_rows {

namespace es = sycl::ext::intel::esimd;
using es::simd;
using BF = sycl::ext::oneapi::bfloat16;

inline constexpr int kChunk = 512;                          // rotation block and vector width
inline constexpr float kRotationScale = 0.04419417382415922f;   // 1 / sqrt(512)

template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, N> widen(simd<std::uint16_t, N> raw) {
    simd<std::uint32_t, N> wide = raw;
    wide <<= 16;
    return wide.template bit_cast_view<float>().read();
}

template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, N> round_bf16(simd<float, N> value) {
    simd<BF, N> narrow = value;
    return simd<float, N>(narrow);
}

template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<std::uint16_t, N> bf16_raw(simd<float, N> value) {
    simd<BF, N> narrow = value;
    return narrow.template bit_cast_view<std::uint16_t>().read();
}

// Natural-order Walsh-Hadamard transform of 512 values: nine passes that read the even and odd elements and write the
// sums to the low half and the differences to the high half. The sequence of additions per output is the same as that
// of the in-place butterflies with strides 1, 2, 4, ... 256.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void hadamard512(simd<float, 512>& v) {
    #pragma unroll
    for (int pass = 0; pass < 9; ++pass) {
        const simd<float, 256> even = v.template select<256, 2>(0);
        const simd<float, 256> odd = v.template select<256, 2>(1);
        v.template select<256, 1>(0) = even + odd;
        v.template select<256, 1>(256) = even - odd;
    }
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float sum_all(simd<float, 512> value) {
    simd<float, 256> a = value.template select<256, 1>(0) + value.template select<256, 1>(256);
    simd<float, 128> b = a.template select<128, 1>(0) + a.template select<128, 1>(128);
    simd<float, 64> c = b.template select<64, 1>(0) + b.template select<64, 1>(64);
    simd<float, 32> d = c.template select<32, 1>(0) + c.template select<32, 1>(32);
    simd<float, 16> e = d.template select<16, 1>(0) + d.template select<16, 1>(16);
    return es::reduce<float>(e, std::plus<>());
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float max_all(simd<float, 512> value) {
    simd<float, 256> a = es::max(value.template select<256, 1>(0).read(), value.template select<256, 1>(256).read());
    simd<float, 128> b = es::max(a.template select<128, 1>(0).read(), a.template select<128, 1>(128).read());
    simd<float, 64> c = es::max(b.template select<64, 1>(0).read(), b.template select<64, 1>(64).read());
    simd<float, 32> d = es::max(c.template select<32, 1>(0).read(), c.template select<32, 1>(32).read());
    simd<float, 16> e = es::max(d.template select<16, 1>(0).read(), d.template select<16, 1>(16).read());
    simd<float, 8> f = es::max(e.template select<8, 1>(0).read(), e.template select<8, 1>(8).read());
    simd<float, 4> g = es::max(f.template select<4, 1>(0).read(), f.template select<4, 1>(4).read());
    simd<float, 2> h = es::max(g.template select<2, 1>(0).read(), g.template select<2, 1>(2).read());
    return h[0] > h[1] ? h[0] : h[1];
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float larger(float a, float b) { return a > b ? a : b; }

// Correctly rounded scalar square root and reciprocal.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float sqrt_ieee(float value) {
    simd<float, 8> v = value;
    return es::sqrt_ieee(v)[0];
}
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float reciprocal_ieee(float value) {
    simd<float, 8> one = 1.0f, v = value;
    return es::div_ieee(one, v)[0];
}

// ---- outlier handling (the rare path of the protected quantization) -------------------------------------------------
// Rows whose rotated values exceed the outlier threshold are the exception, but real activations have a few of them
// in every layer and one such row used to cost its work-group about 100 microseconds, which made the whole kernel
// that much slower. Both steps therefore stay in vector form: the statistics of a round are accumulated lane-wise
// and reduced once, and the outliers of a block are found by scanning the bits of its comparison mask.

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, 16> reduce16_sum(simd<float, 512> value) {
    simd<float, 256> a = value.template select<256, 1>(0) + value.template select<256, 1>(256);
    simd<float, 128> b = a.template select<128, 1>(0) + a.template select<128, 1>(128);
    simd<float, 64> c = b.template select<64, 1>(0) + b.template select<64, 1>(64);
    simd<float, 32> d = c.template select<32, 1>(0) + c.template select<32, 1>(32);
    return d.template select<16, 1>(0) + d.template select<16, 1>(16);
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, 16> reduce16_max(simd<float, 512> value) {
    simd<float, 256> a = es::max(value.template select<256, 1>(0).read(), value.template select<256, 1>(256).read());
    simd<float, 128> b = es::max(a.template select<128, 1>(0).read(), a.template select<128, 1>(128).read());
    simd<float, 64> c = es::max(b.template select<64, 1>(0).read(), b.template select<64, 1>(64).read());
    simd<float, 32> d = es::max(c.template select<32, 1>(0).read(), c.template select<32, 1>(32).read());
    return es::max(d.template select<16, 1>(0).read(), d.template select<16, 1>(16).read());
}

// Adds the number of values of `row` above `threshold` and the largest magnitude at or below it to lane-wise accumulators.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void accumulate_outlier_statistics(
    simd<float, 512> row, float threshold, simd<float, 16>& count_lanes, simd<float, 16>& kept_lanes) {
    const simd<float, 512> magnitude = es::abs(row);
    const es::simd_mask<512> above = magnitude > threshold;
    simd<float, 512> kept = magnitude;
    kept.merge(0.0f, above);
    simd<float, 512> ones = 0.0f;
    ones.merge(1.0f, above);
    count_lanes += reduce16_sum(ones);
    kept_lanes = es::max(kept_lanes, reduce16_max(kept));
}

// Writes the values of `row` above `threshold` and their columns, in ascending order, to `columns` / `values`; returns
// how many there were. The caller offsets the destinations by the number of outliers of the preceding columns.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline int record_outliers(
    simd<float, 512> row, float threshold, int first_column, int* columns, float* values) {
    es::simd_mask<512> outlier = es::abs(row) > threshold;
    int recorded = 0;
    #pragma unroll
    for (int word = 0; word < 16; ++word) {
        es::simd_mask<32> part = outlier.template select<32, 1>(32 * word);
        unsigned bits = es::pack_mask(part);
        while (bits != 0) {
            const int lane = 32 * word + int(es::fbl(bits));
            bits &= bits - 1;
            columns[recorded] = first_column + lane;
            values[recorded] = row[lane];
            ++recorded;
        }
    }
    return recorded;
}

}  // namespace shifter_native::ops::sycl_backend::esimd_rows
