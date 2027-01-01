#pragma once

#include "shifter/recipes/types/hip/native/core/tensor.h"

#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail {

void launch_packed_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& cu_seqlens, Tensor* tiles, Tensor& out,
                             hipStream_t stream);

void launch_packed_attention_uniform(const Tensor& q, const Tensor& k, const Tensor& v,
                                     std::int32_t segment_length, Tensor& out, hipStream_t stream);

} // namespace shifter_native::ops::detail
