#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

namespace shifter_native::ops {

// Rows of BF16 [channel, token, depth] are mixed with FP32 [channel, query]
// vectors, already scaled by 1/sqrt(channel). Optional BF16 [channel, token]
// addend is summed in FP32 with the final depth row. The attention score is
// dot(query, source)/sqrt(mean(source^2)+epsilon). Normalize values by the
// same factor when requested. With BF16 [channel, query] norm weights, apply
// RMSNorm and write BF16. Otherwise write FP32. Output is [channel, token,
// query] and disjoint from the inputs.
void residual_mix(const Tensor& stack, const Tensor* addend, const Tensor& queries,
                  float epsilon, bool normalize_values, const Tensor* norm_weights,
                  float norm_epsilon, Tensor& output, CudaExecutionView execution);

} // namespace shifter_native::ops
