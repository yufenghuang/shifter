#pragma once

#include "shifter/kernels/hip/normalization/rmsnorm/operands.h"
#include "shifter/recipes/types/hip/native/core/device.h"

namespace shifter_native::ops::detail::rmsnorm {

void dispatch(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps, Epilogue kind,
              Tensor& out, Operands operands, CudaExecutionView execution);

} // namespace shifter_native::ops::detail::rmsnorm
