#pragma once

#include "shifter/weights/hip/binder.h"
#include "shifter/weights/hip/materializer.h"
#include "shifter/recipes/types/hip/native/core/weight_view.h"

namespace shifter_native::artifact {

[[nodiscard]] WeightView bind_view(const ParameterReference& reference,
                                   const MaterializedArtifact& materialized, Device device);

} // namespace shifter_native::artifact
