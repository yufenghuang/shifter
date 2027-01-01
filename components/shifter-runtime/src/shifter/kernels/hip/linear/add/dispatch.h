#pragma once

#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace shifter_native::ops::detail {

using LinearAddLaunch = void (*)(const Tensor&, const Weight&, Tensor&, hipStream_t);

LinearAddLaunch select_bf16_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens);

} // namespace shifter_native::ops::detail
