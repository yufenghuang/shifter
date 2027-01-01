#include "hip/hip_runtime.h"
#pragma once

#include "shifter/native/hip_include/shifter_native/ops/moe.h"

namespace shifter_native::ops {

// Select descending (sigmoid(logit)+bias), breaking ties by lower expert ID.
// Normalize the selected sigmoid probabilities in log space and scale their
// sum to route_scale. The correction bias influences selection only.
// Logits are FP32 [expert, token]; bias is FP32 [expert]. Inputs must be finite
// and disjoint from both outputs. The outputs follow ExpertRoutes.
void sigmoid_topk(const Tensor& logits, const Tensor& bias, float route_scale,
                  ExpertRoutes& output, CudaExecutionView execution);

} // namespace shifter_native::ops
