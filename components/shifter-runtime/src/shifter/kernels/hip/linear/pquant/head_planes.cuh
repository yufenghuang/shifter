#pragma once
// The output head's SQ6 or SQ8 rows in bit planes (PackedRows::tile_columns == kHeadPlanes): the block drafter scores the vocabulary from the
// top two bits of every code and the target from all planes, so neither needs a copy of its own.
//
// A tile holds 16 rows of 2,048 columns in the bytes it had as rows: eight units of 256 columns with the top two bits, for SQ8 eight more with
// the next two, then eight with the low four. A unit is two blocks (two bits) or four (four bits) of 32 lanes by 16 bytes: lane l has row
// l % 16 and the 128 columns from l / 16 * 128, as the matrix cores take them. Word d of a lane's two-bit plane holds codes 16 d to 16 d + 15:
// code e of the first eight in bits 8 (e % 4) + 2 (e / 4), those of the second eight four bits higher. Word d of the four-bit plane holds
// codes 8 d to 8 d + 7: code e in bits 8 (e % 4) + 4 (e / 4). The group states of SQ6 stay rows.
#include "hip/hip_runtime.h"
#include <cstdint>

namespace shifter_native::ops::head_planes {

typedef unsigned Words __attribute__((vector_size(16)));

constexpr int kWidth = 2048, kUnits = 8, kUnitColumns = 256, kLaneColumns = 128, kBlock = 512;
template<int Bits> constexpr int kTwos = Bits / 2 - 2;                          // two-bit planes
template<int Bits> constexpr int kBlocks = 2 * kTwos<Bits> + 4;                  // blocks of a unit in all planes
template<int Bits> constexpr int kTile = kUnits * kBlocks<Bits> * kBlock;

// Block `block` of a lane's 128 columns: the two-bit planes from the top, then the low plane.
template<int Bits>
__device__ __forceinline__ const Words* block_of(const std::uint8_t* codes, std::int64_t tile, int unit, int lane, int block) {
    const int plane = block < 2 * kTwos<Bits> ? block / 2 : kTwos<Bits>, first = plane * 2 * kUnits, blocks = plane < kTwos<Bits> ? 2 : 4;
    return reinterpret_cast<const Words*>(codes + tile * kTile<Bits> + (first + unit * blocks + block - 2 * plane) * kBlock + lane * 16);
}

// The words of a lane's 128 columns, block after block, from the same columns of a row.
template<int Bits>
__device__ __forceinline__ void split_lane(const unsigned* row, unsigned* words) {
#pragma unroll
    for (int i = 0; i < 4 * kBlocks<Bits>; ++i) words[i] = 0;
#pragma unroll
    for (int i = 0; i < kLaneColumns; ++i) {
        const int bit = i * Bits, word = bit / 32, shift = bit % 32, step = i / 8, e = i % 8, two = 8 * (e % 4) + 2 * (e / 4) + 4 * (step % 2);
        unsigned code = row[word] >> shift;
        if (shift + Bits > 32) code |= row[word + 1] << (32 - shift);
#pragma unroll
        for (int plane = 0; plane < kTwos<Bits>; ++plane) words[8 * plane + step / 2] |= (code >> (Bits - 2 - 2 * plane) & 3) << two;
        words[8 * kTwos<Bits> + step] |= (code & 15) << (8 * (e % 4) + 4 * (e / 4));
    }
}

// Codes 8 `step` to 8 `step` + 7 of a lane as offset binary, a byte each: four in `low`, four in `high`.
template<int Bits>
__device__ __forceinline__ void eight_codes(const unsigned* words, int step, unsigned& low, unsigned& high) {
    const int shift = step % 2 * 4;
    unsigned top = words[step / 2] >> shift;
    low = (top & 0x03030303u) ^ 0x02020202u;
    high = (top >> 2 & 0x03030303u) ^ 0x02020202u;
    if constexpr (Bits == 8) {
        const unsigned next = words[8 + step / 2] >> shift;
        low = low << 2 | (next & 0x03030303u);
        high = high << 2 | (next >> 2 & 0x03030303u);
    }
    const unsigned rest = words[8 * kTwos<Bits> + step];
    low = low << 4 | (rest & 0x0F0F0F0Fu);
    high = high << 4 | (rest >> 4 & 0x0F0F0F0Fu);
}

// Their values as floats: value = 2^(state / 2) (2 code + state % 2) for SQ6, the code for SQ8.
template<int Bits>
__device__ __forceinline__ void four_floats(unsigned codes, unsigned state, float (&v)[4]) {
    float gain = 1, offset = -128;
    if constexpr (Bits == 6) {
        const unsigned shift = state >> 1 & 1;
        gain = __uint_as_float(0x40000000u + (shift << 23));
        offset = float((int(state & 1) - 64) << shift);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(float(codes >> 8 * i & 0xFFu), gain, offset);
}

} // namespace shifter_native::ops::head_planes
