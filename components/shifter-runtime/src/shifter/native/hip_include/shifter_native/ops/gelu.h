#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"


namespace shifter_native::ops {

enum class GeluMode {
    Exact,
    Tanh,
};

/**
 * Applies GELU elementwise in place. For z=x[i]:
 *
 *   Exact: ideal[i] = 0.5*z*(1 + erf(z/sqrt(2)))
 *   Tanh:  ideal[i] = 0.5*z*(1 + tanh(sqrt(2/pi)*(z + 0.044715*z^3))).
 *
 * x is a contiguous BF16 tensor. Updates only x; empty tensors perform no device work.
 */
void gelu(Tensor& x, GeluMode mode, CudaExecutionView execution);

} // namespace shifter_native::ops
