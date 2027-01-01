#include "hip/hip_runtime.h"
#include "shifter/regions/shared/hip/gdn_input/plan.h"
#include "shifter/regions/shared/hip/gdn_input/workspace.h"
#include <algorithm>
#include "shifter/kernels/hip/linear/pquant/a16_policy.h"

namespace shifter_native::ops::detail::gdn_input {

ProjectionPlan select_projection_plan(const WeightProfile& weights, std::int32_t columns) {
    int a8_min_columns = 0;
    if (weights.format == Format::PquantInt8 && !pquant_prefer_mid_a16(
                   weights.geometry.channels() + weights.geometry.value_rows,
                   weights.geometry.input_rows, columns)) {
        a8_min_columns = !weights.signed_h512 && columns == 1 ? 1 : 17;
    }
    return {select_projection_activation(weights.policy, columns, a8_min_columns)};
}

ConvPlan select_conv_plan(const WeightProfile& weights, Batch batch) {
    ConvPlan plan{select_projection_plan(weights, batch.columns())};
    switch (weights.format) {
    case Format::Library: case Format::LibraryPair: case Format::PquantPair: break;
    case Format::PquantInt8:
        if (!weights.signed_h512 && weights.geometry.input_rows==5120 && batch.rows == 1 && batch.tokens <= 3)
            plan.kernel = ConvKernel::PquantFused;
        break;
    }
    if (!plan.materialized() && !(plan.kernel == ConvKernel::PquantFused && batch.columns() == 1))
        plan.projection.compute = Compute::BF16;
    return plan;
}

std::size_t convolution_capacity(const WeightProfile& weights, Publication publication,
                                 std::int32_t batch, std::int32_t first, std::int32_t last) {
    validate_batch_interval(publication, batch, first, last);
    const auto at = [&](std::int32_t tokens) {
        const auto plan = select_conv_plan(weights, {tokens, batch});
        return workspace_bytes(weights, plan.projection, tokens * batch,
                               publication == Publication::Snapshot && plan.materialized());
    };
    std::size_t capacity = 0;
    // Short-window and medium integer routes are not monotone. Beyond 64
    // tokens all allocation recipes grow monotonically.
    for (int tokens = first; tokens <= std::min(last, 64); ++tokens)
        capacity = std::max(capacity, at(tokens));
    if (last > 64) capacity = std::max(capacity, at(last));
    return capacity;
}

} // namespace shifter_native::ops::detail::gdn_input
