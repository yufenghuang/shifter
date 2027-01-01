#pragma once
#include <hip/hip_runtime.h>

namespace shifter_native::ops {

// BF16 weight rows times a prefill window without the BLAS: out[token * stride + row] = weights[row] . input[token], summed in FP32
// and rounded once to BF16. `weights` [rows, width] and `input` [tokens, width] are contiguous. Padding of an output row up to
// `stride` is not written.
bool supports_float_gemm(int rows, int width, int tokens, int stride);
hipError_t float_gemm(const void* weights, const void* input, void* output, int rows, int width, int tokens, int stride,
                      hipStream_t stream);

// INT8 weight rows times INT8 tokens, as exact INT32 sums: out[token * stride + row]. Both operands are contiguous.
bool supports_int8_gemm(int rows, int width, int tokens, int stride);
hipError_t int8_gemm(const void* weights, const void* input, int* output, int rows, int width, int tokens, int stride,
                     hipStream_t stream);

}  // namespace shifter_native::ops
