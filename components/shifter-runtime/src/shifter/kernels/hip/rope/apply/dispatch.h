#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail {

void rope_dispatch(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
                   CudaExecutionView execution);

void rope_dispatch(const Tensor& positions, int rotary_dim, float theta, Tensor& x,
                   CudaExecutionView execution);

} // namespace shifter_native::ops::detail
