#pragma once
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail {

using LinearPairLaunch = void (*)(const Tensor&, const Weight&, const Weight&, Tensor&, Tensor&,
                                  hipStream_t);

LinearPairLaunch select_linear_pair(int k, int tokens);
void launch_bf16_pair(const Tensor&, const Tensor&, const Weight&, const Weight&, Tensor&, Tensor&,
                      hipStream_t);
void validate_pair_weights(const Weight& first, const Weight& second, int max_tokens);
} // namespace shifter_native::ops::detail
