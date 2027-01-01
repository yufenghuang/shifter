#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace shifter_native::ops::detail {

// The base and G8 correction planes use the same permutation of logical
// elements. A 16 x 128 tile occupies 1,024 base bytes and 128 correction bytes.
struct BalancedTile {
    static constexpr int Rows = 16;
    static constexpr int Columns = 128;

    __host__ __device__ static constexpr std::int64_t index(int row, int col, int k) {
        const auto tile = std::int64_t(row / Rows) * (k / Columns) + col / Columns;
        return (tile * Rows + row % Rows) * Columns + col % Columns;
    }
};

template<int ElementsPerByte>
static __global__ void pack_balanced_tiles(const unsigned char* source,
                                          unsigned char* destination, int k) {
    constexpr int RowBytes = BalancedTile::Columns / ElementsPerByte;
    constexpr int Vectors = RowBytes / sizeof(uint2);
    const int tile_row = blockIdx.x * BalancedTile::Rows;
    const int col = blockIdx.y * BalancedTile::Columns;
    for (int i = threadIdx.x; i < BalancedTile::Rows * Vectors; i += blockDim.x) {
        const int row = tile_row + i / Vectors;
        const int column = col + (i % Vectors) * sizeof(uint2) * ElementsPerByte;
        const auto from = (std::int64_t(row) * k + column) / ElementsPerByte;
        const auto to = BalancedTile::index(row, column, k) / ElementsPerByte;
        *reinterpret_cast<uint2*>(destination + to) = *reinterpret_cast<const uint2*>(source + from);
    }
}
} // namespace shifter_native::ops::detail
