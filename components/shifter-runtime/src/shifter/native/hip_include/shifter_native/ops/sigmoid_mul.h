#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"


namespace shifter_native::ops {

/**
 * Elementwise sigmoid gate:
 *
 *   ideal[i] = x[i] * (1 / (1 + exp(-gate[i]))).
 *
 * gate/x are same-shaped, contiguous, non-overlapping BF16 tensors.
 * Updates x in place and preserves gate. Empty tensors perform no device work.
 */
void sigmoid_mul(const Tensor& gate, Tensor& x, CudaExecutionView execution);

} // namespace shifter_native::ops
