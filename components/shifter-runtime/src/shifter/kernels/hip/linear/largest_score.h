#pragma once
#include <hip/hip_runtime.h>

namespace shifter_native::ops {

// The first largest of `rows` FP32 scores as {float score, int row} in device memory.
hipError_t largest_score(const float* logits, int rows, void* out, hipStream_t stream);

}  // namespace shifter_native::ops
