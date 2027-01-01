#include "hip/hip_runtime.h"
#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail::fused_rmsnorm {
struct Arguments {
    const __hip_bfloat16 *first, *second, *gain_first, *gain_second;
    const int* enabled;
    __hip_bfloat16 *out, *residual;
    int dimension, columns;
    float epsilon;
};

void launch_paired(Arguments arguments, bool vector_aligned, hipStream_t stream);
void launch_residual(Arguments arguments, bool vector_aligned, hipStream_t stream);
} // namespace shifter_native::ops::detail::fused_rmsnorm
