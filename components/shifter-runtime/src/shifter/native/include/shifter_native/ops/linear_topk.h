#pragma once

#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"


#include <cstddef>
#include <cstdint>

namespace shifter_native::ops {

// Capacity for every extent in the inclusive interval; invalid profiles or intervals throw.
[[nodiscard]] std::size_t linear_topk_workspace_capacity_bytes(QType qtype, std::int32_t head_rows,
                                                               std::int32_t input_rows,
                                                               std::int32_t min_columns,
                                                               std::int32_t max_columns);

/**
 * scores[:,t], ids[:,t] = top16({(W[v,:] * hidden[:,t], v) : v < valid_rows}).
 *
 * hidden [K,T] is contiguous BF16, T > 0. W [N,K] uses a registered full-head
 * per-channel INT8 geometry with BF16 row scales; valid_rows must be 248077.
 * Physical rows at or beyond valid_rows never participate.
 * candidate_scores is contiguous FP32 [16,T]; candidate_ids is contiguous I32 [16,T].
 * Input and output tensors require 16-byte alignment. Rank is the fastest-moving axis.
 * Candidates are ordered by descending computed score, with ties resolved by lower global id.
 * Projection uses A16; scores are published in FP32.
 *
 * Overwrites both outputs and preserves all inputs. Inputs, outputs, weight planes and caller
 * workspace must not overlap. Workspace is scoped to the call; no persistent state or allocation.
 */
void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, MemoryArena& workspace,
                 CudaExecutionView execution);

/**
 * Mapped-head form: use every row of a head and map its local row through contiguous I32
 * row_to_global_ids [N]. Its only profile was RowSplit Q4-G64, which is outside Shifter's tensor
 * types, so this overload currently throws.
 */
void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, MemoryArena& workspace,
                 CudaExecutionView execution);

} // namespace shifter_native::ops
