#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"


namespace shifter_native::ops {

/**
 * x[i] = x[i] + y[i].
 *
 * x/y are same-shaped, contiguous, non-overlapping BF16 tensors.
 * Updates x in place and preserves y. Empty tensors perform no device work.
 */
void residual_add(const Tensor& y, Tensor& x, CudaExecutionView execution);

} // namespace shifter_native::ops
