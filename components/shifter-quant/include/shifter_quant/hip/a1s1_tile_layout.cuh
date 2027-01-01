#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter_quant/hip/memory.cuh"
#include "shifter_quant/hip/channel_int.cuh"

#include <cstdint>

namespace shifter_native::ops::detail {

// Each 16-row, 512-column tile stores the base codes and group states
// together. Tiles within a row panel are consecutive in K.
template<int Bits>
struct A1s1TileLayout {
    static_assert(Bits >= 4 && Bits <= 6);
    static constexpr int rows = 16;
    static constexpr int columns = 512;
    static constexpr int code_bytes = columns * Bits / 8;
    static constexpr int state_bytes = columns / 32;
    static constexpr int stride = code_bytes + state_bytes;

    __host__ __device__ static constexpr bool fits(int n, int k) {
        return n > 0 && k > 0 && n % rows == 0 && k % columns == 0;
    }

    __host__ __device__ static constexpr std::int64_t tile_offset(int panel, int tile, int k) {
        return (std::int64_t(panel) * (k / columns) + tile) * rows * stride;
    }
};

template<int Bits, bool ToTiled>
__global__ void a1s1_convert_tile_layout(const unsigned char* source_codes,
                                         const unsigned char* source_states,
                                         unsigned char* destination_codes,
                                         unsigned char* destination_states, int k) {
    using Layout = A1s1TileLayout<Bits>;
    constexpr int VectorBytes = sizeof(uint4);
    constexpr int Vectors = Layout::stride / VectorBytes;
    static_assert(Layout::code_bytes % VectorBytes == 0 && Layout::stride % VectorBytes == 0);

    const auto tile_offset = Layout::tile_offset(blockIdx.x, blockIdx.y, k);
    for (int i = threadIdx.x; i < Layout::rows * Vectors; i += blockDim.x) {
        const int row = i / Vectors;
        const int byte = (i % Vectors) * VectorBytes;
        const auto row_index = std::int64_t(blockIdx.x) * Layout::rows + row;
        const auto tiled_offset = tile_offset + row * Layout::stride + byte;
        const bool is_code = byte < Layout::code_bytes;
        const auto row_offset = is_code
            ? row_index * k * Bits / 8 + blockIdx.y * Layout::code_bytes + byte
            : row_index * k / 32 + blockIdx.y * Layout::state_bytes + byte - Layout::code_bytes;

        if constexpr (ToTiled) {
            const auto* source = is_code ? source_codes : source_states;
            common::store_vec(destination_codes + tiled_offset,
                              common::load_vec<uint4>(source + row_offset));
        } else {
            auto* destination = is_code ? destination_codes : destination_states;
            common::store_vec(destination + row_offset,
                              common::load_vec<uint4>(source_codes + tiled_offset));
        }
    }
}

// Feed the existing wide-token INT8 contraction from tiled weights using
// its usual signed-byte workspace. No intermediate packed plane is needed.
template<int Bits>
__global__ void a1s1_decode_tiled(const unsigned char* source, signed char* output, int k) {
    using Layout = A1s1TileLayout<Bits>;
    constexpr int CodesPerGroup = 8;
    constexpr int GroupsPerRow = Layout::columns / CodesPerGroup;
    const auto* tile = source + Layout::tile_offset(blockIdx.x, blockIdx.y, k);
    auto* output_tile = output + std::int64_t(blockIdx.x) * Layout::rows * k +
                        blockIdx.y * Layout::columns;

    for (int i = threadIdx.x; i < Layout::rows * GroupsPerRow; i += blockDim.x) {
        const int row = i / GroupsPerRow;
        const int col = (i % GroupsPerRow) * CodesPerGroup;
        const auto* codes = tile + row * Layout::stride;
        const auto value = channel_eight(codes, codes + Layout::code_bytes,
                                         0, col, Layout::columns, Bits, true, false);
        common::store_vec(output_tile + std::int64_t(row) * k + col, value);
    }
}

} // namespace shifter_native::ops::detail
