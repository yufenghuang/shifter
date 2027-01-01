#pragma once

#include "shifter/native/hip_include/shifter_native/ops/activation_policy.h"
#include "shifter/regions/shared/hip/gdn_input/operands.h"

namespace shifter_native::ops::detail::gdn_input {

using Compute = ProjectionActivation;
enum class ConvKernel {
    Materialized,
    PquantFused,
};
enum class ProjectedConvKernel { Sequential, TokenParallel, TokenParallel8 };

struct ProjectionPlan {
    Compute compute = Compute::BF16;
};

struct ConvPlan {
    ProjectionPlan projection;
    ConvKernel kernel        = ConvKernel::Materialized;
    ProjectedConvKernel post = ProjectedConvKernel::Sequential;

    [[nodiscard]] bool materialized() const { return kernel == ConvKernel::Materialized; }
};

ProjectionPlan select_projection_plan(const WeightProfile& weights, std::int32_t columns);
// Publication does not select arithmetic. Snapshot and record consume the same physical block.
ConvPlan select_conv_plan(const WeightProfile& weights, Batch batch);
std::size_t convolution_capacity(const WeightProfile& weights, Publication publication,
                                 std::int32_t batch, std::int32_t first, std::int32_t last);

} // namespace shifter_native::ops::detail::gdn_input
