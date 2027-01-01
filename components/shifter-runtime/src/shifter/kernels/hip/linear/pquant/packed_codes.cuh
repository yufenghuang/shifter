#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include <hip/hip_runtime.h>

namespace shifter_native::ops::packed {

__device__ __forceinline__ std::int64_t tile_element(PackedRows bank, std::int64_t row, int col, int width) {
    constexpr int tile = 128;
    if (!bank.tile_columns) return row * width + col;
    return (row & ~std::int64_t(15)) * width + (col / tile * tile) * 16
           + (row % 16) * tile + col % tile;
}

__device__ __forceinline__ void map_tile(PackedRows bank, std::int64_t& row, int& col, int& width) {
    constexpr int tile = 128;
    if (bank.tile_columns) {
        row = tile_element(bank, row, col, width) / tile;
        col %= tile;
        width = tile;
    }
}

// SIQ3.00 / SIQ3.50: four INT8 magnitudes, each negated where its sign bit (the low four bits of
// `signs`, higher bits ignored) is set. Spreading bit i to bit 8i builds the byte masks; per-byte
// negation cannot carry between bytes.
__device__ __forceinline__ unsigned signed_quad(unsigned magnitudes, unsigned signs) {
    const unsigned mask = (((signs & 15u) * 0x00204081u) & 0x01010101u) * 0xffu;
    return __vsub4(magnitudes ^ mask, mask);
}

// SIQ3.00 / SIQ3.50: the 12- or 14-bit field of the quad holding `col`.
template<PackedRowEncoding Encoding>
__device__ __forceinline__ unsigned magnitude_field(PackedRows bank, std::int64_t row, int col, int width) {
    constexpr int bits = static_cast<int>(Encoding);
    const auto row_bytes = code_bytes(Encoding, width);
    const int bit = (col / 4) * bits;
    const auto* cursor = bank.codes + row * row_bytes + bit / 8;
    const int byte = bit / 8;
    unsigned word = cursor[0];
    if (byte + 1 < row_bytes) word |= unsigned(cursor[1]) << 8;
    if (byte + 2 < row_bytes) word |= unsigned(cursor[2]) << 16;
    return (word >> (bit % 8)) & ((1u << bits) - 1);
}

// The field of four weights in the wave layouts (PackedRows::tile_columns == kWaveTiles), one gate/up matrix of 1,024 rows by 2,048
// columns after another. SIQ3.50: tiles of 8 gate and the 8 matching up rows by 128 columns, seven words a lane. SIQ4.25: rows of
// 16-bit fields, then every row's 17th bits.
template<PackedRowEncoding Encoding>
__device__ __forceinline__ unsigned wave_field(PackedRows bank, std::int64_t row, int col) {
    const auto* codes = bank.codes + (row >> 10) * code_bytes(Encoding, 2048) * 1024;
    const int r = int(row & 1023);
    if constexpr (Encoding == PackedRowEncoding::SIQ350) {
        const int bit = ((r & 7) + (r >= 512 ? 8 : 0)) * 14, shift = bit & 31;
        const auto* words = reinterpret_cast<const unsigned*>(codes) + (((r & 511) >> 3) * 16 + col / 128) * 224 + col % 128 / 4 + (bit >> 5) * 32;
        return __funnelshift_r(words[0], shift > 18 ? words[32] : 0u, shift) & 0x3fffu;
    } else {
        const int quad = col / 4;
        return reinterpret_cast<const unsigned short*>(codes)[r * 512 + quad]
            | ((codes[(1 << 20) + r * 64 + quad / 8] >> (quad & 7)) & 1u) << 16;
    }
}
template<PackedRowEncoding Encoding>
constexpr bool kHasWaveTiles = Encoding == PackedRowEncoding::SIQ350 || Encoding == PackedRowEncoding::SIQ425;
template<PackedRowEncoding Encoding>
__device__ __forceinline__ unsigned wave_four(PackedRows bank, std::int64_t row, int col) {
    const unsigned field = wave_field<Encoding>(bank, row, col);
    if constexpr (Encoding == PackedRowEncoding::SIQ425)
        return unsigned(reinterpret_cast<const unsigned short*>(bank.first_book)[field & 255])
            | unsigned(reinterpret_cast<const unsigned short*>(bank.second_book)[field >> 8]) << 16;
    else return signed_quad(reinterpret_cast<const unsigned*>(bank.first_book)[field & 1023], field >> 10);
}

template<PackedRowEncoding Encoding>
__device__ __forceinline__ int packed_code(PackedRows bank, std::int64_t row, int col, int width) {
    if constexpr (kHasWaveTiles<Encoding>)
        if (bank.tile_columns == kWaveTiles) return std::int8_t(wave_four<Encoding>(bank, row, col) >> (8 * (col & 3)));
    map_tile(bank, row, col, width);
    if constexpr (Encoding == PackedRowEncoding::SQ8) {
        return reinterpret_cast<const std::int8_t*>(bank.codes)[row * width + col];
    } else if constexpr (Encoding == PackedRowEncoding::SQ9) {
        const auto* field = bank.codes + row * code_bytes(Encoding, width) + col / 8 * 9 + col % 8;
        return int((field[0] | unsigned(field[1]) << 8) << (23 - col % 8)) >> 23;
    } else if constexpr (Encoding == PackedRowEncoding::SIQ300 || Encoding == PackedRowEncoding::SIQ350) {
        constexpr int index_bits = magnitude_index_bits(Encoding);
        const unsigned field = magnitude_field<Encoding>(bank, row, col, width);
        const int magnitude = bank.first_book[(field & ((1u << index_bits) - 1)) * 4 + (col & 3)];
        return (field >> (index_bits + (col & 3))) & 1 ? -magnitude : magnitude;
    } else if constexpr (Encoding == PackedRowEncoding::SIQ425) {
        const int row_bytes = width * 17 / 32;
        const int bit = (col / 4) * 17;
        const int byte = bit / 8;
        const auto* fields = bank.codes + row * row_bytes;
        unsigned word = fields[byte];
        if (byte + 1 < row_bytes) word |= unsigned(fields[byte + 1]) << 8;
        if (byte + 2 < row_bytes) word |= unsigned(fields[byte + 2]) << 16;
        const int field = (word >> (bit % 8)) & 131071;
        if (col & 2) return bank.second_book[(field >> 8) * 2 + (col & 1)];
        return bank.first_book[(field & 255) * 2 + (col & 1)];
    } else {
        constexpr int bits = static_cast<int>(Encoding);
        const int row_bytes = width * bits / 8;
        const int bit = col * bits;
        const int byte = bit / 8;
        const auto* fields = bank.codes + row * row_bytes;
        unsigned word = fields[byte];
        if constexpr (bits != 4) {
            if (byte + 1 < row_bytes) word |= unsigned(fields[byte + 1]) << 8;
        }
        const int sign = 1 << (bits - 1);
        const int q = (int((word >> (bit % 8)) & ((1 << bits) - 1)) ^ sign) - sign;
        const int state = (bank.groups[row * (width / 16) + col / 16] >> (2 * ((col / 4) % 4))) & 3;
        return (2 * q + (state & 1)) * (1 << (state >> 1));
    }
}

template<int bits, bool offset_binary = false>
__device__ __forceinline__ unsigned packed_group(unsigned word, unsigned state) {
    constexpr unsigned mask = (1u << bits) - 1;
    constexpr unsigned ones = 0x01010101u;
    unsigned bytes;
    if constexpr (bits == 4) bytes = __byte_perm(word, word >> 4, 0x5140) & 0x0f0f0f0fu;
    else bytes = (word & mask) | ((word >> bits & mask) << 8)
                | ((word >> (2 * bits) & mask) << 16) | ((word >> (3 * bits) & mask) << 24);
    if constexpr (offset_binary) {
        // Each lane stays within [0,255] during the scalar add, so carries
        // cannot cross byte boundaries. PRMT broadcasts the selected offset.
        constexpr unsigned bias = 128 - (1u << bits);
        constexpr unsigned doubled = 128 - (2u << bits);
        constexpr unsigned offsets = bias | ((bias + 1) << 8)
                                   | (doubled << 16) | ((doubled + 2) << 24);
        const unsigned offset = __byte_perm(offsets, 0, state * 0x1111);
        const unsigned positive = bytes ^ ((1u << (bits - 1)) * ones);
        return ((positive << (1 + (state >> 1))) + offset) ^ 0x80808080u;
    }
    const unsigned shift = state >> 1;
    const unsigned negative = (bytes >> (bits - 1)) & ones;
    // Each reconstructed unsigned field still fits in its byte. Extend
    // the original sign without cross-byte arithmetic.
    const unsigned field_mask = (1u << (bits + 1 + shift)) - 1;
    const unsigned append = (state & 1) * ones;
    return (((bytes << 1) | append) << shift) | (negative * (255u ^ field_mask));
}

// SQ5/SQ6 decode of one group of four fields (the low 4*Bits bits of `word`; higher bits are ignored),
// bitwise equal to packed_group<Bits> in both modes (checked over every word and state): two
// shift-and-merge steps spread the fields to bytes, then the offset-binary map (x2 or x4 by state, plus
// a per-state offset; no byte overflows past 254).
template<int Bits>
__device__ __forceinline__ unsigned packed_group_spread(unsigned word, unsigned state) {
    static_assert(Bits == 5 || Bits == 6);
    constexpr unsigned m = (1u << Bits) - 1, pair = (1u << (2 * Bits)) - 1;
    const unsigned halves = (word & pair) | ((word << (16 - 2 * Bits)) & (pair << 16));
    const unsigned bytes = (halves & (m | m << 16)) | ((halves << (8 - Bits)) & (m << 8 | m << 24));
    constexpr unsigned bias = 128 - (1u << Bits), doubled = 128 - (2u << Bits);
    constexpr unsigned offsets = bias | ((bias + 1) << 8) | (doubled << 16) | ((doubled + 2) << 24);
    const unsigned positive = bytes ^ ((1u << (Bits - 1)) * 0x01010101u);
    return (positive * (2u + (state & 2u)) + __byte_perm(offsets, 0, state * 0x1111u)) ^ 0x80808080u;
}

template<PackedRowEncoding Encoding>
__device__ __forceinline__ unsigned packed_four(PackedRows bank, std::int64_t row, int col, int width) {
    if constexpr (kHasWaveTiles<Encoding>)
        if (bank.tile_columns == kWaveTiles) return wave_four<Encoding>(bank, row, col);
    map_tile(bank, row, col, width);
    if constexpr (Encoding == PackedRowEncoding::SQ8) {
        return *reinterpret_cast<const unsigned*>(bank.codes + row * width + col);
    } else if constexpr (Encoding == PackedRowEncoding::SIQ300 || Encoding == PackedRowEncoding::SIQ350) {
        constexpr int index_bits = magnitude_index_bits(Encoding);
        const unsigned field = magnitude_field<Encoding>(bank, row, col, width);
        const unsigned magnitudes = reinterpret_cast<const unsigned*>(bank.first_book)[field & ((1u << index_bits) - 1)];
        return signed_quad(magnitudes, field >> index_bits);
    } else if constexpr (Encoding == PackedRowEncoding::SIQ425) {
        const int bit = col / 4 * 17;
        const auto* cursor = bank.codes + row * (width * 17 / 32) + bit / 8;
        const unsigned field = (cursor[0] | unsigned(cursor[1]) << 8 | unsigned(cursor[2]) << 16)
                               >> (bit % 8);
        const auto q = reinterpret_cast<const unsigned short*>(bank.first_book)[field & 255];
        const auto r = reinterpret_cast<const unsigned short*>(bank.second_book)[(field >> 8) & 511];
        return unsigned(q) | unsigned(r) << 16;
    } else {
        constexpr int bits = static_cast<int>(Encoding);
        const int feature = col * bits;
        const auto* cursor = bank.codes + row * (width * bits / 8) + feature / 8;
        unsigned word;
        if constexpr (bits == 4) word = *reinterpret_cast<const unsigned short*>(cursor);
        else {
            word = (cursor[0] | unsigned(cursor[1]) << 8 | unsigned(cursor[2]) << 16)
                    >> (feature % 8);
        }
        const unsigned state = (bank.groups[row * (width / 16) + col / 16] >> (col % 16 / 2)) & 3;
        return packed_group<static_cast<int>(Encoding)>(word, state);
    }
}

template<PackedRowEncoding Encoding>
__device__ __forceinline__ uint2 packed_octet_words(PackedRows bank, std::int64_t row, int col, int width) {
    if constexpr (kHasWaveTiles<Encoding>)
        if (bank.tile_columns == kWaveTiles) return make_uint2(wave_four<Encoding>(bank, row, col), wave_four<Encoding>(bank, row, col + 4));
    unsigned low, high;
    if constexpr (Encoding == PackedRowEncoding::SQ4) {
        // An aligned octet stays inside one tile and shares one group-state byte.
        map_tile(bank, row, col, width);
        constexpr int bits = static_cast<int>(Encoding);
        const auto* cursor = bank.codes + (row * width + col) * bits / 8;
        const unsigned states = bank.groups[row * (width / 16) + col / 16] >> (col % 16 / 2);
        const auto word = *reinterpret_cast<const unsigned*>(cursor);
        low = packed_group<bits>(word, states & 3);
        high = packed_group<bits>(word >> 16, (states >> 2) & 3);
    } else if constexpr (Encoding == PackedRowEncoding::SQ5 || Encoding == PackedRowEncoding::SQ6) {
        // An aligned octet (40 or 48 bits) is two aligned word loads: rows are whole words (80 or 96 bytes
        // per 128 columns in tiles; the loader keeps untiled SQ5 widths a multiple of 32), so the second word
        // never passes the row's end, and the octet starts at most 24 (SQ5) or 16 (SQ6) bits into the first.
        map_tile(bank, row, col, width);
        constexpr int bits = static_cast<int>(Encoding);
        const std::int64_t byte = (row * width + col) * bits / 8;
        const auto* words = reinterpret_cast<const unsigned*>(bank.codes + (byte & ~std::int64_t(3)));
        const std::uint64_t octet = (std::uint64_t(words[1]) << 32 | words[0]) >> (8 * (byte & 3));
        const unsigned states = bank.groups[row * (width / 16) + col / 16] >> (col % 16 / 2);
        low = packed_group_spread<bits>(unsigned(octet), states & 3);
        high = packed_group_spread<bits>(unsigned(octet >> (4 * bits)), (states >> 2) & 3);
    } else if constexpr (Encoding == PackedRowEncoding::SIQ300 || Encoding == PackedRowEncoding::SIQ350 ||
                         Encoding == PackedRowEncoding::SIQ425) {
        // An aligned octet is two adjacent fields. Rows are whole 32-bit words in every layout
        // (code_bytes of 128 columns: 48, 56 or 68), so the pair takes one or two word loads; the
        // second only when the fields reach into it, which never passes the row's end.
        map_tile(bank, row, col, width);
        constexpr int bits = static_cast<int>(Encoding);
        const int bit = (col / 4) * bits;
        const auto* words = reinterpret_cast<const unsigned*>(bank.codes + row * code_bytes(Encoding, width)) + bit / 32;
        const int shift = bit % 32;
        const unsigned lo = words[0], hi = shift + 2 * bits > 32 ? words[1] : 0u;
        const unsigned first = __funnelshift_r(lo, hi, shift);
        const unsigned second = shift + bits < 32 ? __funnelshift_r(lo, hi, shift + bits) : hi >> (shift + bits - 32);
        if constexpr (Encoding == PackedRowEncoding::SIQ425) {
            const auto pair = [&](unsigned field) {
                const auto q = reinterpret_cast<const unsigned short*>(bank.first_book)[field & 255];
                const auto r = reinterpret_cast<const unsigned short*>(bank.second_book)[(field >> 8) & 511];
                return unsigned(q) | unsigned(r) << 16;
            };
            low = pair(first);
            high = pair(second);
        } else {
            constexpr int index_bits = magnitude_index_bits(Encoding);
            const auto quad = [&](unsigned field) {
                const unsigned magnitudes = reinterpret_cast<const unsigned*>(bank.first_book)[field & ((1u << index_bits) - 1)];
                return signed_quad(magnitudes, field >> index_bits);
            };
            low = quad(first & ((1u << bits) - 1));
            high = quad(second & ((1u << bits) - 1));
        }
    } else {
        low = packed_four<Encoding>(bank, row, col, width);
        high = packed_four<Encoding>(bank, row, col + 4, width);
    }
    return make_uint2(low, high);
}

// Eight SQ9 codes: 72 bits from a byte boundary, inside three aligned words of the row.
__device__ __forceinline__ void sq9_octet(const std::uint8_t* row, int col, int (&codes)[8]) {
    const auto* from = row + col / 8 * 9;
    const int shift = 8 * int(reinterpret_cast<std::uintptr_t>(from) & 3);
    const auto* words = reinterpret_cast<const unsigned*>(from - shift / 8);
    const unsigned a = __funnelshift_r(words[0], words[1], shift), b = __funnelshift_r(words[1], words[2], shift);
    const unsigned c = words[2] >> shift, middle = __funnelshift_r(a, b, 27), last = __funnelshift_r(b, c, 31);
    codes[0] = int(a << 23) >> 23;
    codes[1] = int(a << 14) >> 23;
    codes[2] = int(a << 5) >> 23;
    codes[3] = int(middle << 23) >> 23;
    codes[4] = int(b << 19) >> 23;
    codes[5] = int(b << 10) >> 23;
    codes[6] = int(b << 1) >> 23;
    codes[7] = int(last << 23) >> 23;
}

// The octets of one row at columns col + i * step for a step that is a multiple of the 128-column
// tile, decoded as packed_octet_words decodes them (SQ4, SQ5 and SQ6). In either layout the
// element of such a column is affine in i, so the word address, the octet's bit offset in its first
// word and the group-state byte and shift are computed once instead of for every octet.
template<PackedRowEncoding Encoding>
struct PackedOctetCursor {
    static_assert(Encoding == PackedRowEncoding::SQ4 || Encoding == PackedRowEncoding::SQ5 ||
                  Encoding == PackedRowEncoding::SQ6);
    static constexpr int kBits = static_cast<int>(Encoding);
    const unsigned* words;
    const std::uint8_t* groups;
    int shift, word_step, group_step, group_shift;

    __device__ __forceinline__ PackedOctetCursor(PackedRows bank, std::int64_t row, int col, int width, int step) {
        const auto first = tile_element(bank, row, col, width);
        const auto stride = tile_element(bank, row, col + step, width) - first;
        const std::int64_t byte = first * kBits / 8;
        words = reinterpret_cast<const unsigned*>(bank.codes + (byte & ~std::int64_t(3)));
        shift = int(8 * (byte & 3));
        word_step = int(stride * kBits / 32);
        groups = bank.groups + first / 16;
        group_step = int(stride / 16);
        group_shift = col % 16 / 2;
    }

    __device__ __forceinline__ uint2 operator[](int i) const {
        const auto* at = words + i * word_step;
        const unsigned states = groups[i * group_step] >> group_shift;
        if constexpr (Encoding == PackedRowEncoding::SQ4) {
            const unsigned word = at[0];
            return make_uint2(packed_group<kBits>(word, states & 3), packed_group<kBits>(word >> 16, (states >> 2) & 3));
        } else {
            const std::uint64_t octet = (std::uint64_t(at[1]) << 32 | at[0]) >> shift;
            return make_uint2(packed_group_spread<kBits>(unsigned(octet), states & 3),
                              packed_group_spread<kBits>(unsigned(octet >> (4 * kBits)), (states >> 2) & 3));
        }
    }
};

template<PackedRowEncoding Encoding>
__device__ __forceinline__ void packed_octet(PackedRows bank, std::int64_t row, int col, int width, int (&codes)[8]) {
    if constexpr (Encoding == PackedRowEncoding::SQ9) {
        map_tile(bank, row, col, width);
        return sq9_octet(bank.codes + row * code_bytes(Encoding, width), col, codes);
    } else {
    const uint2 words = packed_octet_words<Encoding>(bank, row, col, width);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        codes[i] = static_cast<std::int8_t>(words.x >> (8 * i));
        codes[i + 4] = static_cast<std::int8_t>(words.y >> (8 * i));
    }
    }
}

} // namespace shifter_native::ops::packed
