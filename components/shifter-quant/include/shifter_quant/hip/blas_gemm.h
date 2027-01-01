// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hipblas/hipblas.h>

namespace shifter_native::ops::detail::packed_blas {

// Handle, stream, and workspace binding are supplied by the caller.
inline hipblasStatus_t bf16_gemm(hipblasHandle_t handle, const void* weight, const void* input,
                               void* output, hipDataType output_type,
                               int rows, int columns, int tokens, int output_stride) {
    const float alpha = 1.f, beta = 0.f;
    return hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, rows, tokens, columns, &alpha,
                        weight, HIP_R_16BF, columns, input, HIP_R_16BF, columns,
                        &beta, output, output_type, output_stride, HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT);
}

} // namespace shifter_native::ops::detail::packed_blas
