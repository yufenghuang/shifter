#include "hip/hip_runtime.h"
// Same code and state bits as canonical SQ2-G8A3S1. This private tile layout
// interleaves pairs of eight-code groups in the low/high bits of each nibble.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail::compact_products {

// G4 stores eight two-bit code bytes followed by eight two-bit group states.
// Each block reconstructs 32 signed INT4 weights.
__device__ __forceinline__ unsigned g4_signed_nibbles(unsigned codes, unsigned state) {
    unsigned packed = 0;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int q = int(((codes >> (2 * lane)) & 3) ^ 2) - 2;
        const int z = (2 * q + int(state & 1)) * (1 << (state >> 1));
        packed |= (unsigned(z) & 15) << (4 * lane);
    }
    return packed;
}

__device__ __forceinline__ unsigned g4_int8_quad_fields(unsigned q, unsigned state) {
    // Permute the four signed codes from a byte lookup table. The low state
    // bit adds a common offset and the high bit doubles each signed code.
    const unsigned selector = (q & 3u) | ((q & 12u) << 2) |
                              ((q & 48u) << 4) | ((q & 192u) << 6);
    const unsigned bias = (state & 1u) * 0x01010101u;
    const unsigned values = 0xfefc0200u + bias;
    const unsigned doubled = (values & 0x7f7f7f7fu) << 1;
    return __byte_perm((state & 2u) ? doubled : values, 0u, selector);
}

__device__ __forceinline__ unsigned g4_int8_quad(const unsigned char* bank, std::size_t column) {
    const auto* block = bank + column / 32 * 10;
    const unsigned group = (column % 32) / 4;
    const unsigned state = (block[8 + group / 4] >> (2 * (group % 4))) & 3;
    const unsigned q = block[group];
    return g4_int8_quad_fields(q, state);
}

// The private K256 layout supplies eight nibble-spaced two-bit codes at a
// time and two shared G4 states. Expand with independent shifts per halfword.
__device__ __forceinline__ unsigned interleaved_g4_main8(unsigned q, unsigned states) {
    q &= 0x33333333u;
    const unsigned append = (states & 1u) * 0x1111u | ((states >> 2) & 1u) * 0x11110000u;
    const unsigned shifted = ((states >> 1) & 1u) * 0xffffu | ((states >> 3) & 1u) * 0xffff0000u;
    const unsigned z = (q << 1) | ((q & 0x22222222u) << 2) | append;
    return (z & ~shifted) | ((z << 1) & shifted & 0xeeeeeeeeu);
}

__device__ __forceinline__ uint4 unpack_interleaved_g4(uint2 q, unsigned states) {
    return make_uint4(interleaved_g4_main8(q.x, states), interleaved_g4_main8(q.x >> 2, states >> 4),
                      interleaved_g4_main8(q.y, states >> 8), interleaved_g4_main8(q.y >> 2, states >> 12));
}

template<int K>
__device__ __forceinline__ uint4 load_interleaved_g4(const unsigned char* bank, int row, int vector) {
    const auto* panel = bank + std::size_t(row / 128) * (128 * K * 5 / 16);
    const int index = vector / 8 * 128 + row % 128;
    const auto q = reinterpret_cast<const uint2*>(panel + index * 64)[vector % 8];
    const auto* states = reinterpret_cast<const unsigned short*>(panel + 128 * K / 4 + index * 16);
    return unpack_interleaved_g4(q, states[vector % 8]);
}

__device__ __forceinline__ unsigned interleaved_g4_int8_quad_fields(unsigned codes, unsigned states) {
    // The low nibble of each byte-pick selector holds one interleaved code.
    const unsigned selector = codes & 0x3333u;
    const unsigned table = (states & 2u) ? 0xfcf80400u : 0xfefc0200u;
    const unsigned offset = (states & 1u) << ((states >> 1) & 1u);
    return __byte_perm(table + offset * 0x01010101u, 0u, selector);
}

__device__ __forceinline__ unsigned interleaved_g4_int8_quad(const unsigned char* bank, int k, int row, int col) {
    const auto* panel = bank + std::size_t(row / 128) * (128 * k * 5 / 16);
    const int vector = col / 32, block = vector % 8;
    const int index = vector / 8 * 128 + row % 128;
    const int group = col % 32 / 4;
    const auto* codes = reinterpret_cast<const unsigned*>(panel + index * 64 + block * 8);
    const auto* states = reinterpret_cast<const unsigned short*>(panel + 128 * k / 4 + index * 16);
    const unsigned q = codes[group / 4] >> ((group / 2 % 2) * 2 + (group % 2) * 16);
    return interleaved_g4_int8_quad_fields(q, states[block] >> (2 * group));
}

__device__ __forceinline__ unsigned sq2_int8_quad(const unsigned char* panel, int k, int row, int column) {
    const int vector = column / 32, block = vector % 8;
    const int index = vector / 8 * 128 + row;
    const auto* codes = reinterpret_cast<const unsigned*>(panel + index * 64 + block * 8);
    const int group = (column % 32) / 8;
    const auto* states = reinterpret_cast<const unsigned short*>(panel + 128 * k / 4 + index * 16);
    const unsigned state = (states[block] >> (group * 4)) & 15;
    const unsigned word = codes[group / 2] >> ((group % 2) * 2 + (column % 8) * 4);
    unsigned output = 0;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int code = int((word >> (lane * 4) & 3) ^ 2) - 2;
        const int value = (8 * code + int(state & 7)) * (1 << (state >> 3));
        output |= (unsigned(value) & 255u) << (lane * 8);
    }
    return output;
}

__device__ __forceinline__ unsigned interleaved_main8(unsigned q, unsigned state) {
    q &= 0x33333333u;
    const unsigned sign = q & 0x22222222u;
    if (!(state & 8)) return q | (sign * 6u);
    return (q << 1) | (sign << 2) | ((state & 4) ? 0x11111111u : 0u);
}

template<int K>
__device__ __forceinline__ uint4 load_interleaved_main(const unsigned char* bank, int row, int vector) {
    const auto* panel = bank + size_t(row / 128) * (128 * K * 5 / 16);
    const int index = (vector / 8) * 128 + row % 128;
    const int block = vector % 8;
    const auto codes = reinterpret_cast<const uint2*>(panel + index * 64)[block];
    const auto* states = reinterpret_cast<const unsigned short*>(panel + 128 * K / 4 + index * 16);
    const unsigned state = states[block];
    return make_uint4(interleaved_main8(codes.x, state), interleaved_main8(codes.x >> 2, state >> 4),
                      interleaved_main8(codes.y, state >> 8), interleaved_main8(codes.y >> 2, state >> 12));
}

__device__ __forceinline__ unsigned interleaved_correction8(unsigned states) {
    const unsigned shifts = ((states >> 3) & 0x11111111u) * 7u;
    const unsigned append = states & 0x77777777u;
    return ((append & ~shifts) | ((append & shifts) << 1)) & 0x77777777u;
}

template<int K>
__device__ __forceinline__ uint4 load_interleaved_correction(const unsigned char* bank, int row, int vector) {
    const auto* panel = bank + size_t(row / 128) * (128 * K * 5 / 16);
    const int index = vector * 128 + row % 128;
    const auto states = reinterpret_cast<const uint4*>(panel + 128 * K / 4)[index];
    return make_uint4(interleaved_correction8(states.x), interleaved_correction8(states.y),
                      interleaved_correction8(states.z), interleaved_correction8(states.w));
}
}
