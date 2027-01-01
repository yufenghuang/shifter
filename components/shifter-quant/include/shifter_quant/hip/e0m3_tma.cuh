#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/pipeline.cuh"
#include "shifter_quant/hip/mma.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
namespace shifter_native::ops::detail {
struct alignas(128) E0m3TmaDescriptors {
    CUtensorMap a_codes;
    CUtensorMap b_codes;
    CUtensorMap a_scales;
    CUtensorMap b_scales;
};

inline void check_cu_result(hipError_t status, const char* operation) {
    if (status == hipSuccess) { return; }
    const char* name = nullptr;
    (void)hipDrvGetErrorName(status, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name != nullptr ? name : "CUDA error"));
}

inline CUtensorMap
make_tma_2d(void* address, CUtensorMapDataType data_type, std::uint64_t columns,
            std::uint64_t rows, std::uint64_t row_stride_bytes, std::uint32_t box_columns,
            std::uint32_t box_rows, CUtensorMapSwizzle swizzle, const char* operation,
            CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    CUtensorMap map{};
    const std::uint64_t global_dim[]     = {columns, rows};
    const std::uint64_t global_stride[]  = {row_stride_bytes};
    const std::uint32_t box_dim[]        = {box_columns, box_rows};
    const std::uint32_t element_stride[] = {1, 1};
    check_cu_result(cuTensorMapEncodeTiled(&map, data_type, 2, address, global_dim,
                                           global_stride, box_dim, element_stride,
                                           CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promotion,
                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
                    operation);
    return map;
}

template <class Schedule, class Rows>
struct E0m3TmaTensorStorage {
    alignas(128)
        std::uint8_t a_codes[Schedule::kStages][Schedule::kBlockTokens * Schedule::kCodeRowBytes];
    alignas(128)
        std::uint8_t b_codes[Schedule::kStages][Schedule::kBlockRows * Schedule::kCodeRowBytes];
    alignas(16) std::uint32_t
        a_scale4[Schedule::kScaleSlots][Schedule::kBlockTokens * Schedule::kScaleWordsPerRow];
    alignas(16) std::uint8_t b_scales[Schedule::kStages][Rows::kPaired ? 2 : 1]
                                     [Schedule::kBlockRows * Schedule::kK64PerStage * 4];
};

template <class Schedule, class Rows, class Epilogue>
union alignas(128) E0m3TmaScratch {
    E0m3TmaTensorStorage<Schedule, Rows> tensors;
    static constexpr int kEpilogueBytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
            return Epilogue::template kSharedBytes<Schedule>;
        else
            return 1;
    }();
    unsigned char epilogue_scratch[kEpilogueBytes];
    __hip_bfloat16 output[Schedule::kBlockTokens * (Schedule::kBlockRows + 8)];
};

template <class Schedule, class Rows, class Epilogue>
struct E0m3TmaSharedStorage {
    E0m3TmaScratch<Schedule, Rows, Epilogue> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
};

// The work distributor hands CTAs to SMs in linear order with blockIdx.x fastest, so the
// stock grid -- x over weight-row tiles, y over token tiles -- puts a different weight tile
// in every CTA that runs at the same time, and the whole weight matrix is re-read from
// memory once per token tile. Walking the token index fastest instead makes the CTAs that
// share a weight tile run together, and the matrix is read once. bf16_a16_mma_kernel
// already makes this choice; Bf16MmaRaster::TokenFast is the default for every bf16
// schedule in the tree.
__device__ __forceinline__ void tma_raster_blocks(int& block_x, int& block_y) {
    const int rows = static_cast<int>(gridDim.y);
    const int linear =
        static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    block_y = linear % rows;
    block_x = linear / rows;
}

}
