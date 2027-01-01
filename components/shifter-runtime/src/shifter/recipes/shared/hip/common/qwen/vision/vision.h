#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/shared/hip/common/qwen/vision/control.h"
#include "shifter/recipes/shared/hip/common/vision/resources.h"

namespace shifter_native::models::qwen {

class VisionContext {
public:
    VisionContext(CudaExecutionView, const VisionConfig&, const VisionParameters&);

    [[nodiscard]] static vision::Capacity plan_resources(const VisionConfig&, const VisionProfile&,
                                                         std::uint32_t max_features,
                                                         std::size_t memory_budget);
    // Inputs and pinned staging outlive the submitted execution. Output is disjoint from scratch.
    [[nodiscard]] std::size_t encode(const VisionEncoderBatch&, Tensor& output,
                                     MemorySpan workspace, MemorySpan staging) const;

private:
    CudaExecutionView execution_;
    const VisionConfig& config_;
    const VisionParameters& parameters_;
};

} // namespace shifter_native::models::qwen
