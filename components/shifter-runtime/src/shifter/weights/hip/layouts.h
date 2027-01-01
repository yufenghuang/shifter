#pragma once

#include "shifter/recipes/types/hip/native/core/weight_view.h"

namespace shifter_native::artifact {

struct TensorObject;

// Interpret and validate a requested tensor's complete encoded parent.
[[nodiscard]] WeightGeometry describe_tensor(const TensorObject& object);

} // namespace shifter_native::artifact
