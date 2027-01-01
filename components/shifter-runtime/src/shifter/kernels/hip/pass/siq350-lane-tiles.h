#pragma once

#include <cstdint>
#include <cstring>

namespace siq350_lane_tiles {
constexpr int Rows = 1024, Columns = 2048, TileRows = 16, TileColumns = 128;
constexpr int Lanes = 32, WordsPerLane = 7, FieldBits = 14;
constexpr int TileWords = Lanes * WordsPerLane, RowWords = Columns * FieldBits / (4 * 32);
constexpr unsigned FieldMask = (1u << FieldBits) - 1;

#if defined(__HIP__)
__host__ __device__
#endif
constexpr int logical_row(int tiled) {
    return tiled / TileRows * (TileRows / 2) + tiled % (TileRows / 2) +
        (tiled % TileRows >= TileRows / 2 ? Rows / 2 : 0);
}

#if defined(__HIP__)
template<bool Paired = false>
__device__ inline unsigned read(const uint8_t* codes, int row, int column) {
    constexpr int groups = Columns / TileColumns;
    if constexpr (Paired)
        row = row % (Rows / 2) / (TileRows / 2) * TileRows +
            row % (TileRows / 2) + row / (Rows / 2) * (TileRows / 2);
    const int tile = row / TileRows * groups + column / TileColumns;
    const int lane = column % TileColumns / 4;
    const int bit = row % TileRows * FieldBits;
    const int word = bit / 32, shift = bit % 32;
    const auto* base = reinterpret_cast<const unsigned*>(codes) + tile * TileWords + lane;
    unsigned value = base[word * Lanes] >> shift;
    if (shift > 32 - FieldBits) value |= base[(word + 1) * Lanes] << (32 - shift);
    return value & FieldMask;
}
#endif

inline unsigned field(const unsigned* words, int stride, int index) {
    const int bit = index * FieldBits;
    const int word = bit / 32, shift = bit % 32;
    unsigned value = words[word * stride] >> shift;
    if (shift > 32 - FieldBits) value |= words[(word + 1) * stride] << (32 - shift);
    return value & FieldMask;
}

inline void set(unsigned* words, int stride, int index, unsigned value) {
    const int bit = index * FieldBits;
    const int word = bit / 32, shift = bit % 32;
    words[word * stride] |= value << shift;
    if (shift > 32 - FieldBits) words[(word + 1) * stride] |= value >> (32 - shift);
}

template<bool ToLaneTiles, bool Paired = false>
void convert(const void* source, void* destination) {
    const auto* src = static_cast<const uint8_t*>(source);
    auto* dst = static_cast<uint8_t*>(destination);
    constexpr int groups = Columns / TileColumns, row_part_words = Lanes * FieldBits / 32;
    for (int ro = 0; ro < Rows; ro += TileRows) {
        for (int group = 0; group < groups; ++group) {
            unsigned tile[TileWords]{};
            const size_t tile_offset = (ro / TileRows * groups + group) * sizeof(tile);
            if constexpr (!ToLaneTiles) std::memcpy(tile, src + tile_offset, sizeof(tile));
            for (int row = 0; row < TileRows; ++row) {
                unsigned canonical[row_part_words]{};
                const int canonical_row = Paired ? logical_row(ro + row) : ro + row;
                const size_t row_offset = (canonical_row * RowWords + group * row_part_words) * sizeof(unsigned);
                if constexpr (ToLaneTiles) std::memcpy(canonical, src + row_offset, sizeof(canonical));
                for (int lane = 0; lane < Lanes; ++lane) {
                    if constexpr (ToLaneTiles) set(tile + lane, Lanes, row, field(canonical, 1, lane));
                    else set(canonical, 1, lane, field(tile + lane, Lanes, row));
                }
                if constexpr (!ToLaneTiles) std::memcpy(dst + row_offset, canonical, sizeof(canonical));
            }
            if constexpr (ToLaneTiles) std::memcpy(dst + tile_offset, tile, sizeof(tile));
        }
    }
}
}
