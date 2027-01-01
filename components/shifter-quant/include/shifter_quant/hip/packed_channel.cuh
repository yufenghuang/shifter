#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/compact_sq2.cuh"
#include "shifter_quant/hip/packed_channel_layout.h"
#include <cstdint>

namespace shifter_native::ops::detail {
__device__ __forceinline__ unsigned shi4_decode_four(unsigned q,int r) {
 // Select the high nibble of q<<4, q, q<<4 byte1, q byte1.
 // This places all four signed INT4*16 operands directly in signed bytes.
 const unsigned base=__byte_perm(q<<4,q,0x5140)&0xf0f0f0f0u;
 // The base is a multiple of 16 and r is in [-8,7]. After removing
 // each sign bit, adding r+128 cannot carry between bytes (sum <=247).
 // Only negative saturation is possible: base=-128 and r<0.
 const unsigned sum=(base&0x7f7f7f7fu)+unsigned(r+128)*0x01010101u;
 const unsigned overflow=shifter_byte_signs(base&~sum);
 const unsigned value=sum^((~base)&0x80808080u);
 return (value&~overflow)|(0x80808080u&overflow);
}

__device__ __forceinline__ unsigned g4_a1s1_nibbles(unsigned q, unsigned state) {
    const unsigned nibbles = __byte_perm(q, q >> 4, 0x5140) & 0x0f0f0f0fu;
    const unsigned signed_codes = nibbles | ((nibbles & 0x08080808u) * 30u);
    // Clear each high bit before shifting so the signed bytes stay independent.
    const unsigned appended = ((signed_codes & 0x7f7f7f7fu) << 1) | ((state & 1u) * 0x01010101u);
    return (state & 2u) ? (appended & 0x7f7f7f7fu) << 1 : appended;
}

struct CoalescedG4Fields {
    const unsigned short* codes;
    unsigned state;
};

__device__ __forceinline__ CoalescedG4Fields coalesced_g4_fields(
        const unsigned char* panel, int columns, int row, int block) {
    const int index = block * 128 + row;
    const auto* data = panel + kCoalescedPanelHeaderBytes;
    const auto* states = reinterpret_cast<const unsigned short*>(data + 64 * columns);
    return {reinterpret_cast<const unsigned short*>(data + index * 16), states[index]};
}

__device__ __forceinline__ unsigned coalesced_g4_channel_four(
        const unsigned char* panel, int columns, int row, int column) {
    const auto [codes, state] = coalesced_g4_fields(panel, columns, row, column / 32);
    const int quad = column % 32 / 4;
    if (panel[2] == kCoalescedSignedPanel)
        return shi4_decode_four(codes[quad], int(((state >> (4 * (quad / 2))) & 15u) ^ 8u) - 8);
    return g4_a1s1_nibbles(codes[quad], state >> (2 * quad));
}

// The four selector nibbles address signed three-bit source values in
// a pair of byte tables. Apply the shared A1S1 state before permuting.
__device__ __forceinline__ unsigned g4_a1s1_three_bit_quad(unsigned codes, unsigned state) {
    const unsigned selector = (codes & 7u) | ((codes & 56u) << 1) |
                              ((codes & 448u) << 2) | ((codes & 3584u) << 3);
    const bool doubled = state & 2u;
    const unsigned offset = ((state & 1u) << int(doubled)) * 0x01010101u;
    const unsigned low = doubled ? 0x0c080400u : 0x06040200u;
    const unsigned high = doubled ? 0xfcf8f4f0u : 0xfefcfaf8u;
    return __byte_perm(low + offset, high + offset, selector);
}

template<int Bits, int Group, int Append, int Shift, bool Signed = false>
__device__ __forceinline__ unsigned extended_channel_four(const unsigned char* panel, int index) {
    constexpr int block_bytes = 4 * Bits + 4 * (Append + Shift) / Group;
    const auto* block = panel + 4 + (index / 32) * block_bytes;
    const int position = index % 32;
    const int base_bit = position * Bits;
    const auto* base = block + base_bit / 8;
    unsigned codes = unsigned(base[0]) | (unsigned(base[1]) << 8);
    if constexpr (Bits == 5)
        codes |= unsigned(base[2]) << 16;
    codes >>= base_bit % 8;

    // The aligned quad fits in either a four- or an eight-weight scale group.
    const int state_bit = (position / Group) * (Append + Shift);
    const unsigned state = (block[4 * Bits + state_bit / 8] >> (state_bit % 8)) &
                           ((1u << (Append + Shift)) - 1);
    if constexpr (Bits == 3 && Group == 4 && Append == 1 && Shift == 1 && !Signed)
        return g4_a1s1_three_bit_quad(codes, state);
    if constexpr (Bits == 4 && Group == 4 && Append == 1 && Shift == 1 && !Signed)
        return g4_a1s1_nibbles(codes, state);
    if constexpr (Bits == 4 && Group == 8 && Append == 4 && Shift == 0 && Signed)
        return shi4_decode_four(codes, int(state ^ 8u) - 8);

    const int shift = 1 << (state >> Append);
    const int multiplier = (1 << Append) * shift;
    const int offset = Signed ? int(state ^ 8) - 8
                              : int(state & ((1u << Append) - 1)) * shift;
    constexpr unsigned sign = 1u << (Bits - 1);
    constexpr unsigned mask = 2 * sign - 1;
    unsigned values = 0;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const auto field = (codes >> (lane * Bits)) & mask;
        int value = (int(field ^ sign) - int(sign)) * multiplier + offset;
        if constexpr (Signed)
            value = max(-128, min(127, value));
        values |= (unsigned(value) & 255u) << (lane * 8);
    }
    return values;
}

__device__ __forceinline__ unsigned extended_channel_four(const unsigned char* panel, int index) {
    switch (panel[2]) {
        case 1: return extended_channel_four<3,4,1,1>(panel,index);
        case 2: return extended_channel_four<3,8,2,2>(panel,index);
        case 3: return extended_channel_four<3,8,3,1>(panel,index);
        case 4: return extended_channel_four<4,4,1,1>(panel,index);
        case 5: return extended_channel_four<4,8,4,0,true>(panel,index);
        case 6: return extended_channel_four<5,4,1,1>(panel,index);
        default: return 0;
    }
}

__device__ __forceinline__ unsigned packed_channel_panel_four(
        const unsigned char* panel, unsigned encoding, int columns,
        int row, int column, bool interleaved_sq2) {
    const int begin = row * columns + column;
    if (!encoding) {
        return *reinterpret_cast<const unsigned*>(panel + begin);
    }
    if (encoding == 3 && panel[0] == 0) {
        if (panel[2] == kCoalescedA1S1Panel || panel[2] == kCoalescedSignedPanel)
            return coalesced_g4_channel_four(panel, columns, row, column);
        return extended_channel_four(panel, begin);
    }
    if (encoding == 3) {
        const unsigned radix = panel[0];
        const auto* data = panel + 4 + std::int64_t(row) * (columns * 9 / 16);
        const auto* correction = data + columns / 2;
        const int off = column / 8;
        const int corr = int(((correction[off/2] >> (off%2*4)) & 15) ^ 8) - 8;
        const unsigned main = unsigned(data[column/2]) | unsigned(data[column/2+1]) << 8;
        if (radix == 16) return shi4_decode_four(main, corr);
        unsigned values = 0;
        for (int lane = 0; lane < 4; ++lane) {
            const int base = int(((main >> (lane * 4)) & 15) ^ 8) - 8;
            const int value = max(-128, min(127, int(radix) * base + corr));
            values |= (static_cast<unsigned>(value) & 255) << (lane * 8);
        }
        return values;
    }
    if (encoding == 2 && interleaved_sq2) {
        return compact_products::sq2_int8_quad(panel, columns, row, column);
    }
    if (encoding == 1) {
        return interleaved_sq2
            ? compact_products::interleaved_g4_int8_quad(panel, columns, row, column)
            : compact_products::g4_int8_quad(panel, begin);
    }
    const auto* block = panel + (begin / 32) * 10;
    const int position = begin % 32;
    const unsigned base = block[position / 4];
    const unsigned states = unsigned(block[8]) | unsigned(block[9]) << 8;
    constexpr int append = 3;
    const int group = position / 8;
    const unsigned state = (states >> (group * (append + 1))) & ((2u << append) - 1);
    unsigned values = 0;
    for (int lane = 0; lane < 4; ++lane) {
        const int field = (base >> (lane * 2)) & 3;
        const int code = field < 2 ? field : field - 4;
        const int shifted = (code * (1 << append) + int(state & ((1u << append) - 1))) *
                            (1 << (state >> append));
        values |= (static_cast<unsigned>(shifted) & 255) << (lane * 8);
    }
    return values;
}

__device__ __forceinline__ unsigned packed_channel_four(
        const unsigned char* codes, const unsigned int* panels, int columns,
        int row, int column, bool interleaved_sq2) {
    const auto descriptor = panels[row / 128];
    return packed_channel_panel_four(codes + (descriptor >> 2), descriptor & 3,
                                     columns, row % 128, column, interleaved_sq2);
}
} // namespace shifter_native::ops::detail
