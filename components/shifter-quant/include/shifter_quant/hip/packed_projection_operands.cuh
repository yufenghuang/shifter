#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_bf16.h>
#include <cstdint>

namespace shifter_native::ops::detail {
struct PquantOperands {
    const __hip_bfloat16* x;
    const float* rotated;
    const unsigned char* codes;
    const unsigned char* high;
    const __hip_bfloat16* scales;
    int rows, k, tokens;
    const __hip_bfloat16 *correction_scales=nullptr,*offsets=nullptr;
    bool wide_correction=false;
    bool compact_output_scales=false;
    bool balanced_tiled=false;
    bool tiled=false;       // INT8 codes in tiles (channel_code_offset<true>)
};

// Byte of an INT8 code: rows of `width` bytes, or tiles of 16 rows by 128 columns, 2 KiB each, with plain rows inside.
template<bool Tiled>
__host__ __device__ __forceinline__ constexpr std::int64_t channel_code_offset(std::int64_t row, int column, int width) {
    if constexpr (Tiled) return (row & ~std::int64_t(15)) * width + std::int64_t(column & ~127) * 16 + (row & 15) * 128 + (column & 127);
    else return row * width + column;
}

template<bool AllowCompact = false>
__device__ __forceinline__ const __hip_bfloat16* pquant_output_scales(PquantOperands p, int row) {
    if constexpr (AllowCompact) {
        if (p.compact_output_scales) return p.scales + row;
    }
    return p.scales + std::int64_t(row / 128) * (128 + p.k) + row % 128;
}
}
