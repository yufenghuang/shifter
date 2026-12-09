#pragma once

#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/native/include/shifter_native/ops/linear.h"

#include "shifter/recipes/types/cuda/native/core/device.h"

#include <cstddef>
#include <cstdint>

namespace shifter_native::ops {

// Capacity for every extent in the inclusive interval; invalid profiles or intervals throw.
[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * residual[:,t] += W * x[:,t].
 *
 * x [K,T] and residual [N,T] are contiguous, 16-byte-aligned BF16 matrices, T > 0.
 * W [N,K] uses a registered BF16, SHI, SQ, INT or SIQ geometry and its native stored
 * representation.
 * x and weight storage must not overlap residual. Updates the entire residual in place.
 *
 * BF16 uses A16. The overload without a policy uses A16Only.
 * Caller workspace is scoped to the call; A16 requires no scratch. No persistent state.
 */
void linear_add(const Tensor& x, const Weight& w, Tensor& residual, MemoryArena& ws,
                CudaExecutionView execution);

void linear_add(const Tensor& x, const Weight& w, Tensor& residual, LinearPolicy policy,
                MemoryArena& ws, CudaExecutionView execution);

} // namespace shifter_native::ops
