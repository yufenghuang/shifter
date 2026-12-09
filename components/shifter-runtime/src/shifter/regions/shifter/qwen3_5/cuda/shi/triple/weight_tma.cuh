// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/kernels/cuda/linear/kernels/e0m3/e0m3_tma.cuh"
#include "shifter/kernels/cuda/linear/pquant/balanced_tile.cuh"

namespace shifter_native::ops::detail {

struct ShiTmaDescriptors : E0m3TmaDescriptors {
    bool tiled_base = false;
};

inline CUtensorMap shi_weight_tma(const unsigned char* weights, int columns, int rows,
                                  int block_rows, const char* label, bool tiled) {
    constexpr int tile_rows = BalancedTile::Rows;
    constexpr int tile_columns = BalancedTile::Columns;
    constexpr int tile_row_bytes = tile_columns / 2;
    constexpr auto swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
    constexpr auto promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    auto* address = const_cast<unsigned char*>(weights);
    if (!tiled)
        return make_tma_2d(address, CU_TENSOR_MAP_DATA_TYPE_UINT8, columns / 2, rows,
                           columns / 2, tile_row_bytes, block_rows, swizzle, label, promotion);

    if (columns % tile_columns || rows % tile_rows || block_rows % tile_rows)
        throw std::invalid_argument("SHI tiled base geometry does not fit the TMA descriptor");
    const std::uint64_t column_tiles = columns / tile_columns;
    const std::uint64_t dimensions[] = {tile_row_bytes, tile_rows, column_tiles,
                                       static_cast<std::uint64_t>(rows / tile_rows)};
    const std::uint64_t strides[] = {tile_row_bytes, tile_row_bytes * tile_rows,
                                    tile_row_bytes * tile_rows * column_tiles};
    const std::uint32_t box[] = {tile_row_bytes, tile_rows, 1,
                                 static_cast<std::uint32_t>(block_rows / tile_rows)};
    const std::uint32_t steps[] = {1, 1, 1, 1};
    CUtensorMap map{};
    check_cu_result(cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, address, dimensions, strides, box, steps,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), label);
    return map;
}

template<class Schedule>
__device__ __forceinline__ void shi_load_weight(void* output, const ShiTmaDescriptors& descriptors,
                                                int k_tile, int row, std::uint64_t* barrier) {
    constexpr int main_tiles = Schedule::kMainK / Schedule::kBlockK;
    static_assert(Schedule::kBlockK == BalancedTile::Columns);
    if (k_tile >= main_tiles) {
        common::tma_load_2d(output, &descriptors.b_scales,
                            (k_tile - main_tiles) * Schedule::kCodeRowBytes, row, barrier);
    } else if (descriptors.tiled_base) {
        // A rank-four box gathers successive 16-row panels into the same
        // shared-memory tile consumed by the row-major MMA schedule.
        common::tma_load_4d(output, &descriptors.b_codes, 0, 0, k_tile,
                            row / BalancedTile::Rows, barrier);
    } else {
        common::tma_load_2d(output, &descriptors.b_codes,
                            k_tile * Schedule::kCodeRowBytes, row, barrier);
    }
}

} // namespace shifter_native::ops::detail
