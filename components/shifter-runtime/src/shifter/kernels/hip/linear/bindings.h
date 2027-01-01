// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/native/hip_include/shifter_native/ops/linear.h"
#include "shifter/native/hip_include/shifter_native/ops/linear_add.h"
#include "shifter/native/hip_include/shifter_native/ops/linear_swiglu.h"
namespace shifter_native::ops {
// Prepared narrow operation bindings. Implementations perform their own codec,
// numerical-policy, shape and workspace dispatch; callers supply all scratch.
struct ProjectionKernels {
    using Linear = void (*)(const Tensor&, const Weight&, Tensor&, LinearPolicy, MemoryArena&, CudaExecutionView);
    Linear linear = static_cast<Linear>(&ops::linear);
    Linear add = static_cast<Linear>(&ops::linear_add);
    Linear swiglu = static_cast<Linear>(&ops::linear_swiglu);
    decltype(&linear_swiglu_rmsnorm) norm_swiglu = &linear_swiglu_rmsnorm;
};
// A prepared verifier can use static SHI4 A4 for eligible projections.
bool supports_static_three_product(const Weight&, LinearPolicy, int operation);
ProjectionKernels static_shi4_a4_projection_kernels();

inline const ProjectionKernels& default_projection_kernels() {
    static const ProjectionKernels value;
    return value;
}
}
