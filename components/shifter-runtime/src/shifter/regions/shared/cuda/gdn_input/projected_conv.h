#pragma once

#include "shifter/regions/shared/cuda/gdn_input/plan.h"

#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/types/cuda/native/core/window_tree_rows.h"
#include <cuda_runtime.h>

namespace shifter_native::ops::detail {

void launch_gdn_projected_conv_snapshot(const Tensor& projected, const Tensor& conv_weight,
                                        const ConstStateFieldView& conv_states,
                                        const Tensor& valid_columns,
                                        const gdn_input::HistoryDestination& destination,
                                        Tensor& query, Tensor& key, Tensor& value,
                                        cudaStream_t stream);

// `trees`: on the card, one for each window of at most eight columns, which are then the rows of a draft tree: each follows its ancestors.
void launch_gdn_projected_conv_record(const Tensor& conv_record, const Tensor& conv_weight,
                                      const ConstStateFieldView& conv_states,
                                      const Tensor& valid_columns, Tensor& query, Tensor& key,
                                      Tensor& value, cudaStream_t stream, const WindowTreeRows* trees = nullptr);

void launch_gdn_projected_conv_parallel_snapshot(
    const Tensor& projected, const Tensor& conv_weight, const ConstStateFieldView& conv_states,
    const Tensor& valid_columns, const gdn_input::HistoryDestination& destination, Tensor& query,
    Tensor& key, Tensor& value, gdn_input::ProjectedConvKernel kernel, cudaStream_t stream);

void launch_gdn_projected_conv_parallel_record(const Tensor& conv_record, const Tensor& conv_weight,
                                               const ConstStateFieldView& conv_states,
                                               const Tensor& valid_columns, Tensor& query,
                                               Tensor& key, Tensor& value,
                                               gdn_input::ProjectedConvKernel kernel,
                                               cudaStream_t stream);

} // namespace shifter_native::ops::detail
