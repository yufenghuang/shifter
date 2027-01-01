#pragma once
#include <cuda_runtime.h>

namespace shifter_native::ops {

// The first largest of `rows` FP32 scores as {float score, int row} in device memory.
cudaError_t largest_score(const float* logits, int rows, void* out, cudaStream_t stream);

}  // namespace shifter_native::ops
