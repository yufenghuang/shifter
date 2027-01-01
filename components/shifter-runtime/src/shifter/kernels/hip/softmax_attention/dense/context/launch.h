#pragma once

#include "shifter/kernels/hip/softmax_attention/dense/context/plan.h"

namespace shifter_native::ops::detail {

void launch_context_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& context_lengths, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale,
                              const ConstPagedKVBatchLayerView& context,
                              const ContextAttentionPlan& plan, Tensor& partial_acc,
                              Tensor& partial_m, Tensor& partial_l, Tensor& out,
                              hipStream_t stream);

} // namespace shifter_native::ops::detail
