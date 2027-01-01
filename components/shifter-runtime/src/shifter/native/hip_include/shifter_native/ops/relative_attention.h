#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/paged_kv_cache.h"

namespace shifter_native::ops {

// One contiguous chunk for one sequence. Q, staged K/V, gate, and output are
// BF16 [channel, head, token]. Bias is BF16 [distance, query head, token] in
// natural-log units; distance outside its extent contributes zero. Sink is
// BF16 [query head, token] and positions are consecutive absolute I32 positions.
// Cache planes contain the BF16 prefix and share one sequence's page table.
// Every visible prefix page is live. Staged K/V stay separate until attention
// finishes, so later rows in the chunk cannot overwrite a visible older key.
// A zero window means full causal attention. Optional FP32 scratch has shape
// [channel + 2, query head, token, split]. Each split sees only its own key range.
void relative_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                        const Tensor& bias, const Tensor& sink, const Tensor& gate,
                        const Tensor& positions, const ConstPagedPlaneView& prefix_key,
                        const ConstPagedPlaneView& prefix_value, int window,
                        Tensor& output, CudaExecutionView execution, Tensor* split_scratch = nullptr);

} // namespace shifter_native::ops
