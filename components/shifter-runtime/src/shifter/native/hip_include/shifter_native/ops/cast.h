#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

namespace shifter_native::ops {

/**
 * destination[i] = round_to_bf16_rne(source[i]).
 *
 * Source is FP32 and destination is BF16, with identical shapes and contiguous, non-null
 * storage. They do not overlap. Converts every element independently with round-to-nearest-even,
 * writes all of destination and preserves source. No workspace or other state is used.
 */
void cast_fp32_to_bf16(const Tensor& source, Tensor& destination, CudaExecutionView execution);

} // namespace shifter_native::ops
