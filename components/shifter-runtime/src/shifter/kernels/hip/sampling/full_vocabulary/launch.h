#pragma once

#include "shifter/native/hip_include/shifter_native/ops/sampling.h"

namespace shifter_native::ops::full_vocabulary {

struct FilterPlan {
    std::size_t sort_bytes = 0;
    std::size_t scan_bytes = 0;
};

FilterPlan plan_filters(int domain);
std::size_t workspace_bytes(int domain, int columns, int batch, const FilterPlan* filters = nullptr);

// All operands are device-resident. An optional filter plan prepares the exact
// candidate support before the same ordinary or speculative draw.
void launch(const Tensor& logits, int domain, const SamplingConfig* configs,
            const Tensor& positions, int purpose, const Tensor* drafts,
            const Tensor* extents, Tensor& tokens, Tensor* counts,
            MemoryArena& workspace, CudaExecutionView execution, const FilterPlan* filters = nullptr);

} // namespace shifter_native::ops::full_vocabulary
