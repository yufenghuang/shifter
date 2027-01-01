#pragma once

#include "shifter/kernels/hip/gated_residual/mix/workspace.h"
#include "shifter/kernels/hip/gated_residual/mix/select.h"

namespace shifter_native::ops::detail::hc::mix {
void launch(Kind kind, Operands operands, Plan plan, Scratch scratch, CudaExecutionView execution);
} // namespace shifter_native::ops::detail::hc::mix
