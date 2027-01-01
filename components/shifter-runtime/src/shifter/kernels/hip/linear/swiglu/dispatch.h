#pragma once
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/arena.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail {

void validate_swiglu_geometry(QType type, int rows, int k, bool clamped = false);

void launch_bf16_swiglu_n2048_k4096(const Tensor&, const Weight&, Tensor&, float limit,
                                    bool clamped, hipStream_t);
void launch_bf16_swiglu_n20480_k4096(const Tensor&, const Weight&, Tensor&, float limit,
                                     bool clamped, hipStream_t);
void launch_bf16_bias_swiglu_n8192_k1024(const Tensor&, const Weight&, const Tensor&, Tensor&,
                                         float limit, hipStream_t);
void bf16_linear_swiglu_dispatch(const Tensor&, const Weight&, Tensor&, float limit, bool clamped,
                                 hipStream_t);
} // namespace shifter_native::ops::detail
