// The rotation and quantisation of a row in shared memory: signed H512 of every 512 columns, then INT8 codes under one scale for the
// whole row (row-int8.cuh).
//
// A wave holds sixteen CONSECUTIVE columns a lane (index = lane * 16 + register): two 16-byte loads of the row, one of the signs, one
// 16-byte store of the codes. The butterfly's first four stages are in registers, its last five cross lanes on DPP. The rounding is fixed
// by the order of the stages (ascending index bit).
//
// Changed for Shifter: the experiment gave every 128 columns a scale of their own. A row's scale needs the peak of all its waves: each
// keeps its rotated values in registers, leaves its peak in shared memory, and quantises behind a barrier.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r4d_common.h"
#include "r4d_fwht.h"
#include "row-int8.cuh"

namespace shifter_gdn_out_a8 {
constexpr int RotationWidth = 512;
constexpr float kH512Norm = 0.04419417382415922f;

// One lane's sixteen columns of a row.
struct PrepareIn { uint4 x0, x1; };

__device__ __forceinline__ bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

__device__ __forceinline__ PrepareIn prepare_load(const std::uint16_t* row, int base) {
    if (aligned16(row)) return {*reinterpret_cast<const uint4*>(row + base), *reinterpret_cast<const uint4*>(row + base + 8)};
    unsigned w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = row[base + 2 * i] | static_cast<unsigned>(row[base + 2 * i + 1]) << 16;
    return {make_uint4(w[0], w[1], w[2], w[3]), make_uint4(w[4], w[5], w[6], w[7])};
}

__device__ __forceinline__ uint4 prepare_signs(const std::int8_t* signs, int base) {
    if (aligned16(signs)) return *reinterpret_cast<const uint4*>(signs + base);
    unsigned w[4] = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i / 4] |= static_cast<unsigned>(static_cast<std::uint8_t>(signs[base + i])) << (8 * (i % 4));
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// The unsigned H512 of v, normalised.
__device__ __forceinline__ void rotate16(float (&v)[16], int lane) {
    r4d_fwht_wave<RotationWidth>(v, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= kH512Norm;
}

// Loaded values times their signs, rotated.
__device__ __forceinline__ void rotate_loaded(const PrepareIn& in, const uint4& sg, float (&v)[16], int lane) {
    const unsigned xw[8] = {in.x0.x, in.x0.y, in.x0.z, in.x0.w, in.x1.x, in.x1.y, in.x1.z, in.x1.w};
    const unsigned sw[4] = {sg.x, sg.y, sg.z, sg.w};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const unsigned s = sw[w / 2] >> ((w % 2) * 16);
        v[2 * w] = __uint_as_float(xw[w] << 16) * static_cast<float>(static_cast<std::int8_t>(s));
        v[2 * w + 1] = __uint_as_float(xw[w] & 0xffff0000u) * static_cast<float>(static_cast<std::int8_t>(s >> 8));
    }
    rotate16(v, lane);
}

__device__ __forceinline__ float peak16(const float (&v)[16]) {
    float peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
    return r4d_wave_max(peak);
}

// The codes of a lane's sixteen columns at `to` (16-byte aligned).
__device__ __forceinline__ void store_codes(const float (&v)[16], float scale, std::int8_t* to) {
    const float inverse = 1.f / scale;
    unsigned w[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) w[q] = shifter_row_int8::quantise4(v + 4 * q, inverse);
    *reinterpret_cast<uint4*>(to) = make_uint4(w[0], w[1], w[2], w[3]);
}

template <int Groups>
__device__ __forceinline__ float scale_of_peaks(const float* peaks) {
    float peak = peaks[0];
    #pragma unroll
    for (int g = 1; g < Groups; ++g) peak = fmaxf(peak, peaks[g]);
    return shifter_row_int8::activation_scale(peak);
}

// Rows m0, m0 + step, ... (U of them, those below `rows`) of K columns, their group `group` by the calling wave, for a block whose waves
// cover every group of those rows: codes[m * K], one scale a row, peaks[m][K / 512] in shared memory. All loads are in flight before
// the first rotation. Holds one barrier, which every wave of the block has to pass; the codes are complete behind the caller's next one.
template <int U, int K>
__device__ __forceinline__ void prepare_rows(const std::uint16_t* x, std::size_t pitch, const std::int8_t* signs, std::int8_t* codes,
                                             float* scales, float (*peaks)[K / RotationWidth], int m0, int step, int group, int rows) {
    constexpr int Groups = K / RotationWidth;
    const int lane = threadIdx.x & 31, base = group * RotationWidth + lane * 16;
    const uint4 sg = prepare_signs(signs, base);
    PrepareIn in[U];
    float v[U][16];
    #pragma unroll
    for (int u = 0; u < U; ++u)
        if (m0 + u * step < rows) in[u] = prepare_load(x + (m0 + u * step) * pitch, base);
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        const int m = m0 + u * step;
        asm volatile("" ::: "memory");      // one row at a time: a scheduler that mixes the rows' stages needs many more registers
        if (m >= rows) continue;
        rotate_loaded(in[u], sg, v[u], lane);
        const float peak = peak16(v[u]);
        if constexpr (Groups == 1) {
            const float scale = shifter_row_int8::activation_scale(peak);
            if (lane == 0) scales[m] = scale;
            store_codes(v[u], scale, codes + static_cast<std::size_t>(m) * K + base);
        } else if (lane == 0) peaks[m][group] = peak;
    }
    if constexpr (Groups > 1) {
        lds_barrier();
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int m = m0 + u * step;
            asm volatile("" ::: "memory");
            if (m >= rows) continue;
            const float scale = scale_of_peaks<Groups>(peaks[m]);
            if (group == 0 && lane == 0) scales[m] = scale;
            store_codes(v[u], scale, codes + static_cast<std::size_t>(m) * K + base);
        }
    }
}

// One row of K columns by the first K / 512 of a block's (or a route's) waves: wave `wave` takes group `wave`, the others only pass the
// barrier inside. `mine` false: a row that is not to be prepared. The codes are complete behind the caller's next barrier.
template <int K>
__device__ __forceinline__ void prepare_row(const std::uint16_t* x, const std::int8_t* signs, std::int8_t* codes, float* scale,
                                            float* peaks, int wave, bool mine) {
    constexpr int Groups = K / RotationWidth;
    const int lane = threadIdx.x & 31, base = wave * RotationWidth + lane * 16;
    const bool works = mine && wave < Groups;
    float v[16] = {};
    if (works) {
        rotate_loaded(prepare_load(x, base), prepare_signs(signs, base), v, lane);
        const float peak = peak16(v);
        if (lane == 0) peaks[wave] = peak;
    }
    lds_barrier();
    if (works) {
        const float s = scale_of_peaks<Groups>(peaks);
        if (wave == 0 && lane == 0) *scale = s;
        store_codes(v, s, codes + base);
    }
}

} // namespace shifter_gdn_out_a8
