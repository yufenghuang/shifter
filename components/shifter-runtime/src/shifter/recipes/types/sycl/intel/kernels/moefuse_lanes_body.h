#pragma once
// D67/D72: the bank -> lane re-encoding of ONE 16-row block, shared by the in-place conversion kernels (moefuse_lanes_convert.cpp) and
// the fused stage kernels (moerouter_stage_lanes.cpp: gather from the RAM chunk and re-encode in one pass).
// Lane layout of a block: [iteration of 128 columns][dword][row in block]; the fields are split into the index
// bytes, the sign bits (zero magnitudes carry none) and the high index bits (the bridge's repack_words).
#include "../expert_lanes.h"
#include "moefuse_common.h"

namespace moefuse {

template<int FMT, int COLUMNS>
struct LaneGeometry {
    static constexpr u32 DW = shifter_lanes::dwords(FMT);                       // dwords of one 128-column iteration
    static constexpr u32 IT = COLUMNS / 128;                                    // iterations of a row
    static constexpr u32 ROWDW = IT * DW;                                       // dwords of a row
    static constexpr u32 THREADS = IT * 16;                                     // one work-item per (row, iteration)
    static constexpr u32 BLOCK = 16 * ROWDW;                                    // dwords of a 16-row block
};

// `blk`: the block's BLOCK dwords in the row-major (checkpoint) layout, staged in local memory; `base`: where the lane layout goes
// (the block's own bytes for the in-place conversion, a slot of a capped bank for the fused stage). Every work-item of the group
// calls it with its own `item` (0..THREADS-1) after the group barrier that follows the staging.
template<int FMT, int COLUMNS, class Local>
inline void lane_encode(u32 item, const Local& blk, const u32* book, u32* base) {
    using G = LaneGeometry<FMT, COLUMNS>;
    constexpr u32 ROWDW = G::ROWDW, DW = G::DW;
    const u32 r = item & 15u, iter = item >> 4;
    u32 out[DW];
#pragma unroll
    for (u32 i = 0; i < DW; ++i) out[i] = 0;
    if constexpr (FMT == 8) {
#pragma unroll
        for (u32 i = 0; i < DW; ++i) out[i] = blk[r * ROWDW + iter * DW + i];
    } else if constexpr (FMT < 8) {
        constexpr u32 STEP = 4 * FMT + 2;                                       // bytes of 32 columns: the codes, then two state bytes
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&blk[0]) + r * ROWDW * 4 + iter * DW * 4;
#pragma unroll
        for (u32 step = 0; step < 4; ++step) {
#pragma unroll
            for (u32 j = 0; j < 32; ++j) {
                const u32 at = step * STEP + (FMT * j) / 8, shift = (FMT * j) % 8;
                u32 code = u32(bytes[at]) >> shift;
                if (shift + FMT > 8) code |= u32(bytes[at + 1]) << (8 - shift);
                code = (code & ((1u << FMT) - 1u)) ^ (1u << (FMT - 1));          // biased
                const u32 b = j % 4, f = j / 4;
                out[4 * step + j / 8] |= (code & 15u) << (8 * b + 4 * (f & 1));
                if constexpr (FMT == 5) out[18 + step] |= (code >> 4) << (8 * b + f);
                if constexpr (FMT == 6) out[18 + 2 * step + (f >> 2)] |= (code >> 4) << (8 * b + 2 * (f & 3));
            }
            const u32 pair = u32(bytes[step * STEP + STEP - 2]) | (u32(bytes[step * STEP + STEP - 1]) << 8);
            out[16 + step / 2] |= pair << (16 * (step % 2));
        }
    } else {
        const u32* row = &blk[r * ROWDW + iter * DW];
#pragma unroll
        for (u32 f = 0; f < 32; ++f) {
            const u32 bit = FMT * f, word = bit >> 5, shift = bit & 31u;
            u32 v = row[word] >> shift;
            if (shift + FMT > 32) v |= row[word + 1] << (32 - shift);
            v &= (1u << FMT) - 1u;
            const u32 step = f >> 3, in_step = f & 7u;
            if constexpr (FMT != 17) {
                constexpr u32 INDEX = FMT - 4;
                const u32 index = v & ((1u << INDEX) - 1u);
                u32 signs = (v >> INDEX) & 15u;
                const u32 magnitudes = book[index];
#pragma unroll
                for (u32 k = 0; k < 4; ++k)
                    if (((magnitudes >> (8 * k)) & 255u) == 0) signs &= ~(1u << k);   // zero magnitudes carry no sign
                out[3 * step + (in_step >> 2)] |= (index & 255u) << (8 * (in_step & 3u));
                out[3 * step + 2] |= ((signs * 0x00204081u) & 0x01010101u) << in_step;
                if constexpr (FMT == 14) out[12 + (step >> 1)] |= (index >> 8) << (2 * in_step + 16 * (step & 1u));
            } else {
                const u32 first = v & 255u, second = (v >> 8) & 511u;
                out[4 * step + (in_step >> 2)] |= first << (8 * (in_step & 3u));
                out[4 * step + 2 + (in_step >> 2)] |= (second & 255u) << (8 * (in_step & 3u));
                out[16] |= (second >> 8) << (8 * step + in_step);
            }
        }
    }
    u32* target = base + iter * DW * 16 + r;
#pragma unroll
    for (u32 i = 0; i < DW; ++i) target[i * 16] = out[i];
}

// The inverse of lane_encode for one (row, iteration): `base` is the block in the lane layout, `out` the block in the row-major layout.
// They must not overlap. SIQ300 and SIQ350 signs of zero magnitudes were dropped by the encoding and come back as zero, which decodes to the same
// weights. The other formats return the original bytes.
template<int FMT, int COLUMNS>
inline void lane_decode(u32 item, const u32* base, u32* out) {
    using G = LaneGeometry<FMT, COLUMNS>;
    constexpr u32 ROWDW = G::ROWDW, DW = G::DW;
    const u32 r = item & 15u, iter = item >> 4;
    u32 in[DW], row[DW];
#pragma unroll
    for (u32 i = 0; i < DW; ++i) { in[i] = base[(iter * DW + i) * 16 + r]; row[i] = 0; }
    if constexpr (FMT == 8) {
#pragma unroll
        for (u32 i = 0; i < DW; ++i) row[i] = in[i];
    } else if constexpr (FMT < 8) {
        constexpr u32 STEP = 4 * FMT + 2;
        const auto put = [&](u32 byte, u32 value) { row[byte >> 2] |= (value & 255u) << (8 * (byte & 3u)); };
#pragma unroll
        for (u32 step = 0; step < 4; ++step) {
#pragma unroll
            for (u32 j = 0; j < 32; ++j) {
                const u32 b = j % 4, f = j / 4;
                u32 code = (in[4 * step + j / 8] >> (8 * b + 4 * (f & 1))) & 15u;
                if constexpr (FMT == 5) code |= ((in[18 + step] >> (8 * b + f)) & 1u) << 4;
                if constexpr (FMT == 6) code |= ((in[18 + 2 * step + (f >> 2)] >> (8 * b + 2 * (f & 3))) & 3u) << 4;
                code ^= 1u << (FMT - 1);
                const u32 at = step * STEP + (FMT * j) / 8, shift = (FMT * j) % 8;
                put(at, code << shift);
                if (shift + FMT > 8) put(at + 1, code >> (8 - shift));
            }
            const u32 pair = in[16 + step / 2] >> (16 * (step % 2));
            put(step * STEP + STEP - 2, pair);
            put(step * STEP + STEP - 1, pair >> 8);
        }
    } else {
#pragma unroll
        for (u32 f = 0; f < 32; ++f) {
            const u32 step = f >> 3, in_step = f & 7u;
            u32 v;
            if constexpr (FMT != 17) {
                v = (in[3 * step + (in_step >> 2)] >> (8 * (in_step & 3u))) & 255u;
                if constexpr (FMT == 14) v |= ((in[12 + (step >> 1)] >> (2 * in_step + 16 * (step & 1u))) & 3u) << 8;
                const u32 signs = in[3 * step + 2] >> in_step;
#pragma unroll
                for (u32 k = 0; k < 4; ++k) v |= ((signs >> (8 * k)) & 1u) << (FMT - 4 + k);
            } else {
                v = (in[4 * step + (in_step >> 2)] >> (8 * (in_step & 3u))) & 255u;
                v |= ((in[4 * step + 2 + (in_step >> 2)] >> (8 * (in_step & 3u))) & 255u) << 8;
                v |= ((in[16] >> (8 * step + in_step)) & 1u) << 16;
            }
            const u32 bit = FMT * f, word = bit >> 5, shift = bit & 31u;
            row[word] |= v << shift;
            if (shift + FMT > 32) row[word + 1] |= v >> (32 - shift);
        }
    }
    u32* target = out + r * ROWDW + iter * DW;
#pragma unroll
    for (u32 i = 0; i < DW; ++i) target[i] = row[i];
}

}  // namespace moefuse
