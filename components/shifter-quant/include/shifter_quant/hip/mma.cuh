#pragma once

// gfx12 equivalents of the CUDA warp-level matrix instructions used by the shared kernels.
//
// Each function keeps the per-lane register contract of the PTX instruction it replaces
// (ldmatrix.m8n8, mma.sync m16n8k{8,16,32,64}, movmatrix), so mirrored kernels keep their
// fragment indexing unchanged. Fragments are exchanged with cross-lane permutes; 16-bit and
// integer products run on WMMA, TF32 products on FMA. Integer results are exact, floating-point
// results accumulate in FP32 in a different order than tensor cores.
// Hot kernels are replaced by native WMMA kernels instead of relying on these helpers.

#include "shifter_quant/hip/memory.cuh"

namespace shifter_native::ops::common {

namespace mma_detail {

__device__ __forceinline__ unsigned lane() { return __lane_id(); }

__device__ __forceinline__ unsigned from_lane(unsigned value, unsigned source) {
    return static_cast<unsigned>(__builtin_amdgcn_ds_bpermute(static_cast<int>(source << 2),
                                                              static_cast<int>(value)));
}

__device__ __forceinline__ unsigned shared_u32(unsigned address) {
    return shifter_hip_compat::shared_load<unsigned>(address);
}

__device__ __forceinline__ unsigned shared_u16(unsigned address) {
    return shifter_hip_compat::shared_load<unsigned short>(address);
}

} // namespace mma_detail

// --- ldmatrix.sync.aligned.m8n8.{x2,x4}[.trans].shared.b16 --------------------------------
// Lanes 8i..8i+7 hold the row addresses of matrix i.

__device__ __forceinline__ unsigned ldmatrix_row(unsigned addr, unsigned matrix) {
    const unsigned l = mma_detail::lane();
    const unsigned row_address = mma_detail::from_lane(addr, matrix * 8 + (l >> 2));
    return mma_detail::shared_u32(row_address + (l & 3) * 4);
}

__device__ __forceinline__ unsigned ldmatrix_column(unsigned addr, unsigned matrix) {
    const unsigned l = mma_detail::lane();
    const unsigned r0 = mma_detail::from_lane(addr, matrix * 8 + 2 * (l & 3));
    const unsigned r1 = mma_detail::from_lane(addr, matrix * 8 + 2 * (l & 3) + 1);
    const unsigned column = 2 * (l >> 2);
    return mma_detail::shared_u16(r0 + column) | (mma_detail::shared_u16(r1 + column) << 16);
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    r0 = ldmatrix_row(addr, 0);
    r1 = ldmatrix_row(addr, 1);
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    r0 = ldmatrix_row(addr, 0);
    r1 = ldmatrix_row(addr, 1);
    r2 = ldmatrix_row(addr, 2);
    r3 = ldmatrix_row(addr, 3);
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
    r0 = ldmatrix_column(addr, 0);
    r1 = ldmatrix_column(addr, 1);
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
    r0 = ldmatrix_column(addr, 0);
    r1 = ldmatrix_column(addr, 1);
    r2 = ldmatrix_column(addr, 2);
    r3 = ldmatrix_column(addr, 3);
}

// --- movmatrix.sync.aligned.m8n8.trans.b16 ----------------------------------------------
__device__ __forceinline__ unsigned movmatrix_trans(unsigned x) {
    const unsigned l = mma_detail::lane();
    const unsigned column = l >> 2;
    const unsigned source0 = (2 * (l & 3)) * 4 + column / 2;
    const unsigned source1 = (2 * (l & 3) + 1) * 4 + column / 2;
    const unsigned shift = (column & 1) * 16;
    const unsigned v0 = (mma_detail::from_lane(x, source0) >> shift) & 0xffffu;
    const unsigned v1 = (mma_detail::from_lane(x, source1) >> shift) & 0xffffu;
    return v0 | (v1 << 16);
}

// --- WMMA-backed mma.sync shapes ------------------------------------------------------------
// gfx12 multiplies 16x16 tiles: a wave32 WMMA A operand lane (l & 15, half l >> 4) holds one row
// and half of K, a B operand lane one column and half of K, and result element e of lane l is
// D[8 * (l >> 4) + e][l & 15] (measured on gfx1201). The K order inside a half only has to agree
// between the two operands. An m16n8 product is formed as E = B^T A^T, so every lane receives a
// whole row of the m16n8 result, and the PTX fragment registers are exchanged with four permutes
// per operand and four for the result. The B^T rows 8..15 repeat rows 0..7, so lanes 16..31
// carry the same rows as lanes 0..15 and the result exchange never contends for one source.
namespace mma_detail {
typedef short v8s __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));

__device__ __forceinline__ unsigned pick4(unsigned index, unsigned x0, unsigned x1, unsigned x2,
                                          unsigned x3) {
    const unsigned low = (index & 1) ? x1 : x0;
    const unsigned high = (index & 1) ? x3 : x2;
    return (index & 2) ? high : low;
}

// One K group per round for the m16n8k16 shape: a{0,1,2,3} = A[row g / g+8][K low / high pair t],
// b{0,1} = B[K low / high pair t][column g]. WMMA lane (r = l & 15, h = l >> 4) receives K pair
// j ^ 2h of half h in round j, for both operands.
__device__ __forceinline__ void operands_k16(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1, unsigned (&wa)[4],
                                             unsigned (&wb)[4]) {
    const unsigned l = lane(), t = l & 3, r = l & 15, s = r >> 3, h = (l >> 4) & 1;
    unsigned rows[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        rows[j] = from_lane(pick4(t ^ j, a0, a1, a2, a3), (r & 7) * 4 + (j ^ (2 * h + s)));
        wa[j] = from_lane(((t ^ j) & 2) ? b1 : b0, (r & 7) * 4 + (j ^ (2 * h)));
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) wb[j] = s ? rows[j ^ 1] : rows[j];
}

// The 8-bit (k32) and 4-bit (k64) shapes run two WMMAs, one per K half held in a{0,1} / a{2,3}
// and b0 / b1. Round j feeds WMMA j >> 1, word j & 1: K group 2h + (j & 1) of that half.
__device__ __forceinline__ void operands_two_halves(unsigned a0, unsigned a1, unsigned a2,
                                                    unsigned a3, unsigned b0, unsigned b1,
                                                    unsigned (&wa)[4], unsigned (&wb)[4]) {
    const unsigned l = lane(), t = l & 3, r = l & 15, s = r >> 3, h = (l >> 4) & 1;
    unsigned rows[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned half = j >> 1, word = j & 1;
        const unsigned row_half = (t ^ j) & 1;
        rows[j] = from_lane(half ? (row_half ? a3 : a2) : (row_half ? a1 : a0),
                            (r & 7) * 4 + ((2 * h + word) ^ s));
        wa[j] = from_lane(half ? b1 : b0, (r & 7) * 4 + 2 * h + word);
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) wb[j] = s ? rows[j ^ 1] : rows[j];
}

// Lane l holds row l & 15 of the m16n8 result as e[0..7]; return the PTX registers
// c{0,1,2,3} = D[g / g+8][2t / 2t+1].
__device__ __forceinline__ void result_fragment(const unsigned (&e)[8], unsigned (&c)[4]) {
    const unsigned l = lane(), g = l >> 2, t = l & 3;
    const unsigned own = 2 * ((l >> 3) & 1) + (l >> 4);  // (row half, copy) this lane serves
    const unsigned copy = l >> 4;
    unsigned pairs[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) pairs[i] = copy ? e[2 * i + 1] : e[2 * i];
    unsigned v[4];
#pragma unroll
    for (unsigned round = 0; round < 4; ++round) {
        const unsigned k = t ^ round;
        const unsigned provide = pick4(round ^ own, pairs[0], pairs[1], pairs[2], pairs[3]);
        v[round] = from_lane(provide, g + 8 * (k >> 1) + 16 * (k & 1));
    }
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) c[k] = pick4(t ^ k, v[0], v[1], v[2], v[3]);
}
} // namespace mma_detail

// --- mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32 ---------------------
template <bool Bf16>
__device__ __forceinline__ void mma_16bit(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                          unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                          unsigned b1) {
    using namespace mma_detail;
    unsigned wa[4], wb[4];
    operands_k16(a0, a1, a2, a3, b0, b1, wa, wb);
    v8f product = {};
    if constexpr (Bf16) {
        product = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            __builtin_bit_cast(v8s, wa), __builtin_bit_cast(v8s, wb), product);
    } else {
        product = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            __builtin_bit_cast(v8h, wa), __builtin_bit_cast(v8h, wb), product);
    }
    unsigned e[8], c[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) e[i] = __float_as_uint(product[i]);
    result_fragment(e, c);
    c0 += __uint_as_float(c[0]);
    c1 += __uint_as_float(c[1]);
    c2 += __uint_as_float(c[2]);
    c3 += __uint_as_float(c[3]);
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    mma_16bit<true>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
    mma_16bit<false>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

template <bool Nibbles>
__device__ __forceinline__ void mma_integer(int& c0, int& c1, int& c2, int& c3, unsigned a0,
                                            unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    using namespace mma_detail;
    unsigned wa[4], wb[4];
    operands_two_halves(a0, a1, a2, a3, b0, b1, wa, wb);
    v8i product = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const v2i x = {static_cast<int>(wa[2 * half]), static_cast<int>(wa[2 * half + 1])};
        const v2i y = {static_cast<int>(wb[2 * half]), static_cast<int>(wb[2 * half + 1])};
        if constexpr (Nibbles)
            product = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, x, true, y, product, false);
        else
            product = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y, product, false);
    }
    unsigned e[8], c[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) e[i] = static_cast<unsigned>(product[i]);
    result_fragment(e, c);
    c0 += static_cast<int>(c[0]);
    c1 += static_cast<int>(c[1]);
    c2 += static_cast<int>(c[2]);
    c3 += static_cast<int>(c[3]);
}

// --- mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 -------------------------------------
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    mma_integer<false>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

// --- mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 -------------------------------------
__device__ __forceinline__ void mma_s4(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    mma_integer<true>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

// --- mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 ----------------------------------
// A lane holds one TF32 element per register: a0 = A[g][t], a1 = A[g+8][t], a2 = A[g][t+4],
// a3 = A[g+8][t+4]; b0 = B[t][g], b1 = B[t+4][g]. Operands are truncated to TF32 as on
// tensor cores.
__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    const unsigned l = mma_detail::lane();
    const unsigned g = l >> 2;
    const unsigned t = l & 3;
    auto tf32 = [](unsigned bits) { return __uint_as_float(bits & 0xffffe000u); };
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned row = g * 4 + j, col0 = (2 * t) * 4 + j, col1 = (2 * t + 1) * 4 + j;
        const float x0 = tf32(mma_detail::from_lane(a0, row)), x4 = tf32(mma_detail::from_lane(a2, row));
        const float y0 = tf32(mma_detail::from_lane(a1, row)), y4 = tf32(mma_detail::from_lane(a3, row));
        const float p0 = tf32(mma_detail::from_lane(b0, col0)), p4 = tf32(mma_detail::from_lane(b1, col0));
        const float q0 = tf32(mma_detail::from_lane(b0, col1)), q4 = tf32(mma_detail::from_lane(b1, col1));
        c0 = fmaf(x4, p4, fmaf(x0, p0, c0));
        c1 = fmaf(x4, q4, fmaf(x0, q0, c1));
        c2 = fmaf(y4, p4, fmaf(y0, p0, c2));
        c3 = fmaf(y4, q4, fmaf(y0, q0, c3));
    }
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}

// The E0M3 product exists only on the specialized SM120a build. Host plans reject it on
// every other target, including HIP.
__device__ __forceinline__ void mma_e0m3(float&, float&, float&, float&, unsigned, unsigned,
                                         unsigned, unsigned, unsigned, unsigned, unsigned,
                                         unsigned) {
    __builtin_trap();
}

} // namespace shifter_native::ops::common
