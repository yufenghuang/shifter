#pragma once

#include "shifter/kernels/hip/linear_attention/causal_conv/plan.h"
#include <hip/hip_runtime.h>
#include "shifter/recipes/types/hip/native/core/record_view.h"

namespace shifter_native::ops::detail {
void launch_causal_conv(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                        Tensor& state_out, Tensor& out, CausalConvRoute route, hipStream_t stream);
void launch_causal_conv_split(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                              Tensor& state_out, Tensor& out0, Tensor& out1, Tensor& out2,
                              CausalConvSplitGeometry geometry, hipStream_t stream);
void launch_causal_conv_split_normalized_qk(const Tensor& x, const Tensor& weight, Tensor& state,
                                            Tensor& q, Tensor& k, Tensor& v, float epsilon, hipStream_t stream);
void launch_causal_conv_state(const Tensor& x, const Tensor& state_in, Tensor& state_out,
                              hipStream_t stream);
void launch_causal_conv_split_10240(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                                    Tensor& state_out, Tensor& out0, Tensor& out1, Tensor& out2,
                                    hipStream_t stream);
void launch_causal_conv_split_5120(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                                   Tensor& state_out, Tensor& out0, Tensor& out1, Tensor& out2,
                                   hipStream_t stream);
void launch_causal_conv_snapshot(const Tensor& x, const Tensor& weight, ConstStateFieldView source,
                                 Tensor& snapshots, const Tensor& valid,
                                 const Tensor& snapshot_slots, Tensor& out,
                                 CausalConvSnapshotPlan plan, hipStream_t stream);
} // namespace shifter_native::ops::detail
