#pragma once

#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shifter_native::ops::detail {

using Bf16Launch = void (*)(const Tensor&, const Weight&, Tensor&, hipStream_t);

} // namespace shifter_native::ops::detail
