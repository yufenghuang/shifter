#pragma once

#include "shifter/regions/shared/hip/gdn_input/plan.h"

#include "shifter/recipes/types/hip/native/core/tensor.h"
#include <hip/hip_runtime.h>

namespace shifter_native::ops::detail {

void launch_gdn_projected_conv_snapshot(const Tensor& projected, const Tensor& conv_weight,
                                        const ConstStateFieldView& conv_states,
                                        const Tensor& valid_columns,
                                        const gdn_input::HistoryDestination& destination,
                                        Tensor& query, Tensor& key, Tensor& value,
                                        hipStream_t stream);

void launch_gdn_projected_conv_record(const Tensor& conv_record, const Tensor& conv_weight,
                                      const ConstStateFieldView& conv_states,
                                      const Tensor& valid_columns, Tensor& query, Tensor& key,
                                      Tensor& value, hipStream_t stream);

void launch_gdn_projected_conv_parallel_snapshot(
    const Tensor& projected, const Tensor& conv_weight, const ConstStateFieldView& conv_states,
    const Tensor& valid_columns, const gdn_input::HistoryDestination& destination, Tensor& query,
    Tensor& key, Tensor& value, gdn_input::ProjectedConvKernel kernel, hipStream_t stream);

void launch_gdn_projected_conv_parallel_record(const Tensor& conv_record, const Tensor& conv_weight,
                                               const ConstStateFieldView& conv_states,
                                               const Tensor& valid_columns, Tensor& query,
                                               Tensor& key, Tensor& value,
                                               gdn_input::ProjectedConvKernel kernel,
                                               hipStream_t stream);

} // namespace shifter_native::ops::detail
