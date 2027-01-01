// Copyright 2026 Deadcode and the radiance contributors. Licensed under the Apache License, Version 2.0.
// From Radiance 2.13.0 (libr4d), modified for Shifter: only the wave reductions, lane exchanges and BF16 conversions the narrow kernels use.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "shifter/recipes/types/hip/native/core/pdl.cuh"

namespace shifter_native::ops::narrow {

using ::shifter_native::pdl::ChainToken;

// Round half away from zero: one add. The gated residual's own narrowing.
__device__ __forceinline__ unsigned short f2bf(float f) { return (unsigned short)((__float_as_uint(f) + 0x8000u) >> 16); }
// Round to nearest even.
__device__ __forceinline__ unsigned short f2bf_even(float f) {
    const unsigned u = __float_as_uint(f);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float bf2f(unsigned short h) { return __uint_as_float((unsigned)h << 16); }

// The wait and the count of a chain link. The scalar data cache is emptied too: a value every lane shares is loaded through it.
__device__ __forceinline__ void link_wait(const ChainToken& chain, int level = 0) {
    if (!chain.control) return;
    pdl::chain_wait(chain, level);
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
}
using pdl::chain_signal;

// `lane ^ N` without the LDS pipe. `__shfl_xor` lowers to `ds_bpermute_b32` plus `s_wait_dscnt`,
// an LDS round trip that dominates a dependency chain (e.g. a dot product closed in a token loop).
// gfx10+ DPP16 has ROW_XMASK (0x160 | N), so for N < 16 the partner read is a modifier on the
// consuming VALU op (`v_add_f32_dpp ... row_xmask:2`). N = 16 crosses the two 16-lane rows of a
// wave32 and uses v_permlanex16, still one VALU op. Same lane mapping and value as the shuffle,
// provided all lanes are active, which every caller's whole-wave butterfly guarantees.
template <int N>
__device__ __forceinline__ uint32_t r4d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "a lane xor within the wave");
    if constexpr (N < 16)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x160 | N, 0xf, 0xf, true);
    else
        return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u,
                                                      false, false);
}

template <int N>
__device__ __forceinline__ float r4d_xor_lane(float v) {
    return __uint_as_float(r4d_xor_lane_u32<N>(__float_as_uint(v)));
}

// A wave32 sum on DPP instead of the LDS crossbar. `__shfl_xor` is a `ds_bpermute_b32` on gfx1201
// at any offset, queued behind other LDS traffic; where little arithmetic separates reductions, a
// five-stage shuffle butterfly dominates the run. Offsets 8..1 use row_xmask (dpp_ctrl 0x160 | N)
// as a modifier on the add; 16 uses v_permlanex16_b32 (see swap16).
//
// The lanes exchanged and the order of the adds match the shuffle loop, so this is bit-identical
// and a kernel can move onto it without its output changing. Row and bank masks are all-ones since
// every lane participates; `bound_ctrl` is moot because every lane has a partner.
template <int CTRL>
__device__ __forceinline__ float r4d_dpp_xor_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

__device__ __forceinline__ float r4d_wave_sum(float v) {
    v += r4d_xor_lane<16>(v);                        /* xor 16 -- crosses the two rows of sixteen */
    v = r4d_dpp_xor_add<0x168>(v);         /* xor  8 -- row_xmask from here down */
    v = r4d_dpp_xor_add<0x164>(v);         /* xor  4 */
    v = r4d_dpp_xor_add<0x162>(v);         /* xor  2 */
    v = r4d_dpp_xor_add<0x161>(v);         /* xor  1 */
    return v;
}

// Sixteen values a lane, each summed over the wave: after a level's exchange both lanes of a pair
// hold the same sums, so one keeps the first half of them and the other the second, and the next
// level adds half as many. 47 instructions where sixteen r4d_wave_sum take 96; lane l ends with the
// wave's sum of value red16_row(l). The levels run from offset 1 up, so a sum's rounding differs
// from r4d_wave_sum's.
// `x` where `c`, else `y`, by value: a conditional over two elements of one array is an lvalue, which
// the compiler turns into one indexed read and then into a compare and select per element.
__device__ __forceinline__ float r4d_pick(bool c, float x, float y) { return c ? x : y; }
__device__ __forceinline__ float red16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r4d_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r4d_dpp_xor_add<0x162>(r4d_pick(l1, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r4d_dpp_xor_add<0x164>(r4d_pick(l2, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r4d_dpp_xor_add<0x168>(r4d_pick(l4, c[2 + j], c[j]));
    const float v = r4d_pick(l8, d[1], d[0]);
    return v + r4d_xor_lane<16>(v);
}
__device__ __forceinline__ uint32_t red16_row(uint32_t lane) {
    return (lane & 1u) << 3 | (lane & 2u) << 1 | (lane & 4u) >> 1 | (lane & 8u) >> 3;
}

// The same butterfly over a group of W lanes (W a power of two up to the wave): the exchanges of
// `for (o = W / 2; o; o >>= 1) v = op(v, __shfl_xor(v, o))`, in its order, so bit-identical to
// that loop.
template <int W>
__device__ __forceinline__ float r4d_xor_sum(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v += r4d_xor_lane<16>(v);
    if constexpr (W >= 16) v += r4d_xor_lane<8>(v);
    if constexpr (W >= 8)  v += r4d_xor_lane<4>(v);
    if constexpr (W >= 4)  v += r4d_xor_lane<2>(v);
    if constexpr (W >= 2)  v += r4d_xor_lane<1>(v);
    return v;
}

template <int W>
__device__ __forceinline__ float r4d_xor_max(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v = fmaxf(v, r4d_xor_lane<16>(v));
    if constexpr (W >= 16) v = fmaxf(v, r4d_xor_lane<8>(v));
    if constexpr (W >= 8)  v = fmaxf(v, r4d_xor_lane<4>(v));
    if constexpr (W >= 4)  v = fmaxf(v, r4d_xor_lane<2>(v));
    if constexpr (W >= 2)  v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ float r4d_wave_max(float v) { return r4d_xor_max<32>(v); }


// Eight BF16 elements of the gated residual's write: h[s] += 2 sigmoid(gate[s] / streams) * y for every stream s, `stride` elements apart.
__device__ __forceinline__ void add_gated_word(const unsigned short* gates, unsigned short* h, int stride, int streams, const int4& y) {
    const unsigned short* const ye = reinterpret_cast<const unsigned short*>(&y);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = bf2f(ye[j]);
    for (int s = 0; s < streams; ++s) {
        const float g = 2.f * bf2f(f2bf_even(1.f / (1.f + __expf(-0.25f * bf2f(gates[s])))));
        int4* const at = reinterpret_cast<int4*>(h + (long)s * stride);
        int4 word = *at;
        unsigned short* const e = reinterpret_cast<unsigned short*>(&word);
        #pragma unroll
        for (int j = 0; j < 8; ++j) e[j] = f2bf_even(bf2f(e[j]) + bf2f(f2bf_even(g * v[j])));
        *at = word;
    }
}

} // namespace shifter_native::ops::narrow
