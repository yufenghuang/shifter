#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

namespace shifter_native::ops {

// Multiply contiguous BF16 weights [input, output] with contiguous BF16
// activations [input, token]. Accumulate in FP32 and store [output, token]
// as BF16 or FP32 according to output.dtype. Output is disjoint from inputs.
// Initialize the device binding eagerly before CUDA Graph capture.
void bf16_matrix_product(const Tensor& weight, const Tensor& input, Tensor& output,
                         CudaExecutionView execution);

} // namespace shifter_native::ops
