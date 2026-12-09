#pragma once

#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace shifter_native::ops::detail {

using LinearAddLaunch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

LinearAddLaunch select_bf16_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens);

} // namespace shifter_native::ops::detail
