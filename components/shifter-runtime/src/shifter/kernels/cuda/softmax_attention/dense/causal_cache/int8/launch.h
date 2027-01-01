#pragma once

#include "shifter/recipes/types/cuda/native/core/window_tree_rows.h"
#include "shifter/native/include/shifter_native/ops/softmax_attention.h"

namespace shifter_native::ops::detail {

void int8_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid, const Tensor& rows,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                              Tensor& out, CudaExecutionView execution);

void int8_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const ConstPagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                              Tensor& out, CudaExecutionView execution);

void int8_vector_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid, const Tensor& rows,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                              Tensor& out, CudaExecutionView execution);

// `tree`: the queries are the rows of a draft tree.
void int8_vector_kv_verify_cached(const Tensor& q, const Tensor& positions, float scale,
                                  const ConstPagedKVLayerView& cache,
                                  CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                                  Tensor& out, CudaExecutionView execution, const WindowTreeRows* tree = nullptr);

void int8_vector_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const ConstPagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                              Tensor& out, CudaExecutionView execution);

} // namespace shifter_native::ops::detail
