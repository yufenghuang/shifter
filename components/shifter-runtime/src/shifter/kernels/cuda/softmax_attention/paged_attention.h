#pragma once

#include "shifter/recipes/types/cuda/native/core/paged_kv_cache.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

namespace shifter_native::ops {

// Read an existing BF16-key / FP16-value cache. Optional shortlist columns
// contain absolute positions followed by the valid count. The causal mask
// applies whether or not a shortlist is supplied.
void paged_attention(const Tensor& q, const Tensor& positions, const Tensor* shortlist,
                     float scale, ConstPagedKVLayerView cache, Tensor& out,
                     CudaExecutionView execution);

} // namespace shifter_native::ops
