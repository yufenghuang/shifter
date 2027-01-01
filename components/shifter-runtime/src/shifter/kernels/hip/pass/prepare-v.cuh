// Shifter: the experiment's form, an activation scale per 128 columns. row-scale/ holds the production one (row-scale/README.md).
#if SHIFTER_HIP_ROW_SCALES
#include "row-scale/prepare-v.cuh"
#else
// prepare_group, bit for bit, in about a third of the instructions.
//
// prepare_group (gdn-out-a8-width1-epilogue.cuh) is the width-one rotation of one 512-column group: signed H512, then
// an int8 code and a float scale for every 128 columns. It holds a column a lane (index = register * 32 + lane), which
// costs sixteen two-byte loads of the row, sixteen one-byte loads of the signs, sixteen one-byte stores of the codes,
// and a __shfl_xor (a ds_bpermute on gfx1201, through the LDS crossbar) for each of the five lane stages and the five
// steps of every group's peak.
//
// Here a lane holds sixteen CONSECUTIVE columns (index = lane * 16 + register): two 16-byte loads of the row, one of the
// signs, one 16-byte store of the codes. The butterfly's first four stages are then in registers and its last five
// cross lanes on DPP, and a 128-column group is eight lanes, so its peak takes three steps. The rounding is fixed by the
// ORDER of the stages (ascending index bit, each stage the same `a + b` / `a - b` of the same two values), and that order
// is unchanged, so the codes and scales are identical to prepare_group's. A row or sign pointer that is not 16-byte
// aligned takes the original function.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "gdn-out-a8-width1-epilogue.cuh"
#include "r4d_common.h"
#include "r4d_fwht.h"

namespace shifter_gdn_out_a8 {

// One lane's sixteen columns of a row, as the two 16-byte loads of prepare_group_v.
struct PrepareIn { uint4 x0, x1; };

__device__ __forceinline__ PrepareIn prepare_load_v(const std::uint16_t* bf16_row, int base) {
    return PrepareIn{*reinterpret_cast<const uint4*>(bf16_row + base), *reinterpret_cast<const uint4*>(bf16_row + base + 8)};
}

// The rotation and quantisation of a loaded row slice: prepare_group_v after its loads.
__device__ __forceinline__ void prepare_compute_v(
    const PrepareIn in, const uint4 sg, std::int8_t* codes, float* scales, int base, int lane) {
    const unsigned xw[8] = {in.x0.x, in.x0.y, in.x0.z, in.x0.w, in.x1.x, in.x1.y, in.x1.z, in.x1.w};
    const unsigned sw[4] = {sg.x, sg.y, sg.z, sg.w};
    float v[16];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const unsigned s = sw[w / 2] >> ((w % 2) * 16);
        v[2 * w] = __uint_as_float(xw[w] << 16) * static_cast<float>(static_cast<std::int8_t>(s));
        v[2 * w + 1] = __uint_as_float(xw[w] & 0xffff0000u) * static_cast<float>(static_cast<std::int8_t>(s >> 8));
    }
    #pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            if (!(i & h)) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
    }
    r4d_fwht_xstage<16, 1>(v, lane);
    r4d_fwht_xstage<16, 2>(v, lane);
    r4d_fwht_xstage<16, 4>(v, lane);
    r4d_fwht_xstage<16, 8>(v, lane);
    r4d_fwht_xstage<16, 16>(v, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.04419417382415922f;

    float peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
    peak = fmaxf(peak, r4d_xor_lane<4>(peak));
    peak = fmaxf(peak, r4d_xor_lane<2>(peak));
    peak = fmaxf(peak, r4d_xor_lane<1>(peak));
    const float scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
    const float inverse = 1.f / scale;
    if ((lane & 7) == 0) scales[base / HeadWidth] = scale;
    unsigned word[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        unsigned packed = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float scaled = v[q * 4 + b] * inverse;
            const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, scaled)));
            packed |= (static_cast<unsigned>(code) & 0xffu) << (8 * b);
        }
        word[q] = packed;
    }
    *reinterpret_cast<uint4*>(codes + base) = make_uint4(word[0], word[1], word[2], word[3]);
}

__device__ __forceinline__ void prepare_group_v(
    const std::uint16_t* bf16_row, const std::int8_t* signs, std::int8_t* codes, float* scales, int group) {
    if (((reinterpret_cast<std::uintptr_t>(bf16_row) | reinterpret_cast<std::uintptr_t>(signs) |
          reinterpret_cast<std::uintptr_t>(codes)) & 15u) != 0) {
        prepare_group(bf16_row, signs, codes, scales, group);
        return;
    }
    const int lane = threadIdx.x % 32;
    const int base = group * RotationWidth + lane * 16;
    const PrepareIn in = prepare_load_v(bf16_row, base);
    const uint4 sg = *reinterpret_cast<const uint4*>(signs + base);
    prepare_compute_v(in, sg, codes, scales, base, lane);
}

// Group `group` of rows 0..rows-1 (row t at bf16_rows + t * in_stride, codes at codes + t * code_stride, scales at
// scales + t * scale_stride): prepare_group_v for each row, the loads of U rows in flight together. The serial loop over
// rows waits for each row's two loads before it requests the next row's (a global round trip a row, eight of them at eight
// rows); the codes and scales are the same.
template <int U>
__device__ __forceinline__ void prepare_rows_v(
    const std::uint16_t* bf16_rows, int in_stride, const std::int8_t* signs, std::int8_t* codes, int code_stride,
    float* scales, int scale_stride, int group, unsigned rows) {
    if (((reinterpret_cast<std::uintptr_t>(bf16_rows) | reinterpret_cast<std::uintptr_t>(signs) |
          reinterpret_cast<std::uintptr_t>(codes)) & 15u) != 0 || ((in_stride * 2) & 15) != 0 || (code_stride & 15) != 0) {
        for (unsigned t = 0; t < rows; ++t)
            prepare_group(bf16_rows + static_cast<std::size_t>(t) * in_stride, signs, codes + t * code_stride,
                          scales + t * scale_stride, group);
        return;
    }
    const int lane = threadIdx.x % 32;
    const int base = group * RotationWidth + lane * 16;
    const uint4 sg = *reinterpret_cast<const uint4*>(signs + base);
    #pragma unroll 1
    for (unsigned t0 = 0; t0 < rows; t0 += U) {
        PrepareIn in[U];
        #pragma unroll
        for (int u = 0; u < U; ++u)
            if (t0 + u < rows) in[u] = prepare_load_v(bf16_rows + static_cast<std::size_t>(t0 + u) * in_stride, base);
        #pragma unroll
        for (int u = 0; u < U; ++u)
            if (t0 + u < rows) prepare_compute_v(in[u], sg, codes + (t0 + u) * code_stride, scales + (t0 + u) * scale_stride, base, lane);
    }
}

} // namespace shifter_gdn_out_a8
#endif  // SHIFTER_HIP_ROW_SCALES
