#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/arena.h"
#include "shifter/kernels/hip/linear/bindings.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/native/hip_include/shifter_native/ops/projection_weights.h"

namespace shifter_native::models::qwen3_5::execution {

struct DenseProfile {
    ops::LinearProfile gate_up, down;
};

struct DenseParameters {
    ops::SingleProjectionWeight gate_up;
    ops::SingleProjectionWeight down;
};

enum class DenseMlpUse { Text, Mtp };

[[nodiscard]] std::size_t dense_mlp_workspace_bytes(const DenseProfile& parameters,
                                                    std::int32_t first, std::int32_t last,
                                                    DenseMlpUse use);
void dense_mlp(const Tensor& hidden, const DenseParameters& parameters, Tensor& residual,
               DenseMlpUse use, MemoryArena& workspace, CudaExecutionView execution,
               const Tensor* norm=nullptr,Tensor* normalized_scratch=nullptr,float epsilon=0, const ops::ProjectionKernels* kernels=nullptr);

} // namespace shifter_native::models::qwen3_5::execution
