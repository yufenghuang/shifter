#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/arena.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/native/hip_include/shifter_native/ops/linear.h"

#include "shifter/recipes/types/hip/native/core/device.h"

#include <cstddef>
#include <cstdint>

namespace shifter_native::ops {

// Capacity for every extent in the inclusive interval; invalid profiles or intervals throw.
[[nodiscard]] std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype,
                                                                 std::int32_t gate_up_rows,
                                                                 std::int32_t input_rows,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens);

[[nodiscard]] std::size_t
linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                       std::int32_t input_rows, LinearPolicy policy,
                                       std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * out[i,t] = SiLU((W_gate * x)[i,t]) * (W_up * x)[i,t].
 *
 * x [K,T] and out [M,T] are contiguous, 16-byte-aligned BF16 matrices.
 * gate_up_weight [2*M,K] stores all M gate rows followed by their matching M up rows.
 * Registered BF16, SHI, SQ, INT and SIQ geometries use their native stored
 * representation. Inputs and weight storage must not overlap out.
 * Writes the entire output and has no persistent state.
 *
 * BF16 uses A16 under every policy, and every positive T is admitted. The overload without a policy uses A16Only.
 * Caller workspace covers the complete operation and is scoped to the call.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   MemoryArena& ws, CudaExecutionView execution);

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, MemoryArena& ws,
                   CudaExecutionView execution);

// Explicit clamped product: SiLU(min(gate, limit)) * clamp(up, -limit, limit).
// limit must be finite and positive. Clamping is supported by registered BF16 and Q8-G32/FP16
// geometries; unsupported combinations throw. Gate/up accumulators feed the product without
// an intermediate BF16 rounding boundary. Other operands/effects follow linear_swiglu.
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, float limit,
                   LinearPolicy policy, MemoryArena& ws, CudaExecutionView execution);

/**
 * g = W_gate*x + bias_gate; u = W_up*x + bias_up;
 * out[i,t] = SiLU(min(g[i,t],limit)) * clamp(u[i,t],-limit,limit).
 *
 * Registered contiguous BF16 [2*M,K] weights and naturally aligned BF16 bias [2*M]
 * both use [gate;up] row order. Uses A16 computation with finite positive limit.
 * The projection and bias feed the product without intermediate BF16 rounding.
 * x/out follow linear_swiglu's matrix and alias requirements; out also overlaps no bias.
 * Inputs are preserved. No workspace, hidden allocation or persistent state;
 * supports CUDA Graph replay.
 */
void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, const Tensor& bias, Tensor& out,
                   float limit, CudaExecutionView execution);

/** RMSNorm with unit-offset weights and a BF16 boundary, followed by SwiGLU.
 * normalized_scratch is caller-owned temporary BF16 [K,T]; its final contents are
 * unspecified. Uses the existing linear_swiglu workspace capacity and policy.
 */
void linear_swiglu_rmsnorm(const Tensor&,const Tensor&,float,const Weight&,Tensor&,Tensor&,
                         LinearPolicy,MemoryArena&,CudaExecutionView);

} // namespace shifter_native::ops
