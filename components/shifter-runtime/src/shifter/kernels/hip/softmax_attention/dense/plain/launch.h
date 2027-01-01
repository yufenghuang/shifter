#pragma once
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail {
void launch_plain_attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                            hipStream_t stream);
} // namespace shifter_native::ops::detail
