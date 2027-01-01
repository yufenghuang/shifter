#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/arena.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/recipes/types/hip/native/core/record_view.h"


#include <cstddef>
#include <cstdint>

namespace shifter_native::ops {

// A caller may assert a non-positive decay gate when its gate construction
// guarantees that property for every token and value head.
enum class GdnGateRange { Unrestricted, NonPositive };

/**
 * Returns an arena capacity for the tuned Dk=Dv=128 implementation. Other head dimensions
 * use the recurrent implementation with no transient storage. The query covers every T in
 * the inclusive interval and throws for an invalid head grouping or interval.
 */
[[nodiscard]] std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                                   std::int32_t value_heads,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

/**
 * Applies the Gated DeltaNet recurrence independently for each value head h. Let
 * G=value_heads/qk_heads; its Q/K head is qh=floor(h/G). Starting from S_h, for t in increasing
 * order:
 *
 *   alpha       = exp(g[h,t])
 *   delta       = beta[h,t] * (v[:,h,t] - alpha * S_h * k[:,qh,t])
 *   S_h         = alpha * S_h + outer(delta, k[:,qh,t])
 *   ideal[:,h,t] = scale * S_h * q[:,qh,t].
 *
 * Shapes/dtypes are contiguous q/k BF16 [Dk,Hqk,T], v/out BF16 [Dv,Hv,T], g/beta FP32 [Hv,T],
 * and state FP32 [Dk,Dv,Hv], with positive dimensions and Hv divisible by Hqk.
 * `scale` must be finite and positive. The tuned Dk=Dv=128 binding requires 1/sqrt(128).
 * When `normalize_qk` is true, apply x / sqrt(sum(x^2) + 1e-6) to each Q/K vector. When false,
 * q/k are consumed as supplied. The outputs approximate the complete recurrence above from
 * represented inputs. The master state is FP32; output storage is BF16. Scratch capacity is
 * independent of normalize_qk.
 * `execution` supplies the stream and physical SM count for launch decomposition.
 * Inputs and out do not overlap state or one another. `ws` supplies transient storage reported by
 * gated_delta_net_workspace_capacity_bytes; scratch is scoped to the call. T may be any positive
 * value.
 *
 * This overload reads and writes the same `ssm_state`, publishing the state after all T tokens.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, MemoryArena& ws,
                     Tensor& ssm_state, Tensor& out, CudaExecutionView execution);

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, MemoryArena& ws,
                     Tensor& ssm_state, Tensor& out, CudaExecutionView execution,
                     GdnGateRange gate_range);

/**
 * Distinct-state form of the same recurrence. `ssm_state_out` receives the final state;
 * `ssm_state_in` and `ssm_state_out` may be disjoint or exactly the same storage. No other
 * arguments may overlap either state. A disjoint contiguous output [Dk,Dv,Hv,T]
 * saves the corresponding state after each token for speculative prefix commits.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, MemoryArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     CudaExecutionView execution);

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, MemoryArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     CudaExecutionView execution, GdnGateRange gate_range);

/**
 * One-token update for B independent records. q/k are contiguous BF16 [Dk,Hqk,1,B],
 * v/out BF16 [Dv,Hv,1,B], and g/beta FP32 [Hv,1,B]. Source and destination fields are dense
 * FP32 [Dk,Dv,Hv] within caller-owned records, selected by device I64 [B] arena-relative byte
 * offsets. B is in [1,32]. Each selected field must be inside its arena and aligned to 16 bytes
 * for the tuned binding or four bytes for the shape-flexible binding.
 * A row may update in place. Destinations are distinct and do not overwrite other active sources.
 * Input/output tensors do not overlap selected state fields. This form uses no arena allocation.
 */
void gated_delta_net_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  bool normalize_qk, ConstStateFieldView source_state,
                                  StateFieldView destination_state, Tensor& out,
                                  CudaExecutionView execution);

struct GdnRecurrenceRecords {
    Tensor key;   // BF16 [128,Hq,T,B], raw represented key words.
    Tensor value; // BF16 [128,Hv,T,B], raw represented value words.
    Tensor gate;  // FP32 [2,Hv,T,B], raw {g,beta} words.
};

/**
 * Evaluates B independent normalized Gated DeltaNet recurrences without modifying initial state.
 * q/k are BF16 [128,Hq,T,B], v/out BF16 [128,Hv,T,B], and g/beta FP32 [Hv,T,B].
 * initial_state selects dense FP32 [128,128,Hv] fields using device I64 [B] record byte offsets.
 * Every selected field is 16-byte aligned and in bounds. B=1..8, T=2..16; (Hq,Hv) is one of
 * (16,32), (16,48), (8,24). scale is 1/sqrt(128).
 *
 * valid_columns is empty for dense rows or device I32 [B] with values in [1,T]. Each valid
 * transition copies raw k, v and {g,beta} into the corresponding record fields. Invalid record
 * suffixes remain unchanged; invalid output suffixes are exact BF16 zero. Inputs, selected state
 * fields, records and output do not overlap. Valid outputs are bit-identical to normalized
 * recurrent one-token execution from the same represented inputs and initial FP32 state.
 */
void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   GdnRecurrenceRecords records, Tensor& out,
                                   CudaExecutionView execution);

// Publish an earlier accepted prefix in place, then record the new four-column
// verifier window from that updated state. The two record sets must be disjoint.
void gated_delta_net_replay_commit_and_record(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
    const Tensor& beta, float scale, StateFieldView state, const Tensor& valid_columns,
    GdnRecurrenceRecords previous, const Tensor& previous_offsets,
    const Tensor& committed_columns,
    GdnRecurrenceRecords records, Tensor& out, CudaExecutionView execution);

} // namespace shifter_native::ops
