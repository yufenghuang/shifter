#pragma once

#include "shifter/kernels/hip/gated_residual/mix/operands.h"

namespace shifter_native::ops::detail::hc::mix {

void execute(Weights weights, const Tensor& normalized, MemoryArena& workspace, Tensor& output,
             Tensor* injection, CudaExecutionView execution);
std::size_t capacity(Weights weights, std::int32_t first, std::int32_t last);

} // namespace shifter_native::ops::detail::hc::mix
