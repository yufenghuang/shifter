#include "hip/hip_runtime.h"
#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shifter_native::ops::detail {
struct AxialRope64Arguments {
    const std::int32_t* positions;
    const __hip_bfloat16 *q_weight, *k_weight;
    __hip_bfloat16 *q, *k;
    std::int64_t q_stride, k_stride;
    int tokens, q_heads, k_heads;
    float frequency_exponent, epsilon;
};

void launch_normalized_axial64(AxialRope64Arguments arguments, hipStream_t stream);
} // namespace shifter_native::ops::detail
