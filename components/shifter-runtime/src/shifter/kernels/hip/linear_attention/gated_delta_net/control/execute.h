#pragma once

#include "shifter/kernels/hip/linear_attention/gated_delta_net/control/workspace.h"

namespace shifter_native::ops::detail::gdn_control {

void execute_projection(const Tensor& x, const Weights& weights, const Tensor& a_log,
                        const Tensor& dt_bias, GdnControlOutputs out, Plan plan, Scratch scratch,
                        CudaExecutionView execution);
void execute_norm(const Tensor& x, const Tensor& norm_weight, float eps, const Weights& weights,
                  const Tensor& a_log, const Tensor& dt_bias, GdnNormControlOutputs out,
                  NormPlan plan, Scratch scratch, CudaExecutionView execution);

} // namespace shifter_native::ops::detail::gdn_control
