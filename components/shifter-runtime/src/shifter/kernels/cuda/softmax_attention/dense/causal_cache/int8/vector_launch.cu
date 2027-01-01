// SPDX-License-Identifier: Apache-2.0
// Whole-vector INT8 KV reuses the same attention scheduling and mathematical boundaries.
#include "shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/launch.h"
#include "shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/instances.h"
#include "shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/plan.h"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/template_launch.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/vector_tiled_mma.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/vector_warp_mma.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/tiled_merge.cuh"

namespace shifter_native::ops::detail {
namespace {

template <class G, int Tokens, class Input, bool Writable>
void grouped(const CausalAttentionOperands& p, Int8KvCacheView<Writable> cache, Input input,
             CausalKvPartition partition, CausalPartialView partial, bool protect_query, cudaStream_t stream) {
    using Instance    = Int8KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_int8_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked, Writable, Input, false, true>(
            p, cache, input, partition, partial, stream, protect_query);
        launch_causal_natural_merge<G, Int8KvMergeSchedule<256>, MultiBatch, Masked, true>(
            p, cache.valid_columns, partition, partial, stream);
    };
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

template <class G, class Input, bool Writable>
void grouped_instance(const CausalAttentionOperands& p, Int8KvCacheView<Writable> cache,
                      Input input, CausalKvPartition partition, CausalPartialView partial,
                      bool protect_query, cudaStream_t stream) {
    if constexpr (std::is_same_v<Input, CausalTreeInput>) {
        if (p.width != 1) throw std::logic_error("a draft tree takes one query a row");
        return grouped<G, 1>(p, cache, input, partition, partial, protect_query, stream);
    } else
    switch (p.width) {
#define SHIFTER_NATIVE_INT8_GROUPED(T)                                                                     \
    case T:                                                                                        \
        return grouped<G, T>(p, cache, input, partition, partial, protect_query, stream)
        SHIFTER_NATIVE_INT8_GROUPED(1);
        SHIFTER_NATIVE_INT8_GROUPED(2);
        SHIFTER_NATIVE_INT8_GROUPED(3);
        SHIFTER_NATIVE_INT8_GROUPED(4);
        SHIFTER_NATIVE_INT8_GROUPED(5);
        SHIFTER_NATIVE_INT8_GROUPED(6);
        SHIFTER_NATIVE_INT8_GROUPED(7);
        SHIFTER_NATIVE_INT8_GROUPED(8);
#undef SHIFTER_NATIVE_INT8_GROUPED
    }
    throw std::logic_error("INT8 grouped plan exceeds the selected token tile");
}

template <class Input, class Cache>
void execute_grouped(const Tensor& q, const Tensor& positions, float scale, Cache cache,
                     const Tensor* valid, const Tensor* rows, Input input,
                     const Int8KvCausalPlan& plan, MemoryArena& workspace, Tensor& out,
                     cudaStream_t stream) {
    const auto view =
        make_quantized_causal_cache_view<Int8KvCacheView<Input::writes_cache>>(cache, valid, rows);
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    const auto p = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys);
    if (plan.query_heads == 24)
        grouped_instance<CausalD256H24Kv4>(p, view, input, plan.partition, partial.view(), plan.envelope.protect_int8_query, stream);
    else
        grouped_instance<CausalD256H16Kv2>(p, view, input, plan.partition, partial.view(), plan.envelope.protect_int8_query, stream);
}

template <class G, int Tokens>
void parallel_grouped(const CausalAttentionOperands& p, Int8KvReadView cache,
                      CausalKvPartition partition, CausalPartialView partial, bool protect_query, cudaStream_t stream) {
    using Instance    = Int8KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_int8_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked, false,
                                   CausalCachedInput, true, true>(p, cache, {}, partition, partial,
                                                            stream, protect_query);
        launch_causal_natural_merge<G, Int8KvMergeSchedule<256>, MultiBatch, Masked, true>(
            p, cache.valid_columns, partition, partial, stream);
    };
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

void execute_parallel(const CausalAttentionOperands& p, Int8KvReadView cache,
                      const Int8KvCausalPlan& plan, MemoryArena& workspace, cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    if (plan.query_heads == 24)
        parallel_grouped<CausalD256H24Kv4, Int8KvCausalPlan::kTokenTile>(p, cache, plan.partition,
                                                                         partial.view(), plan.envelope.protect_int8_query, stream);
    else
        parallel_grouped<CausalD256H16Kv2, Int8KvCausalPlan::kTokenTile>(p, cache, plan.partition,
                                                                         partial.view(), plan.envelope.protect_int8_query, stream);
}

template <class G, class S, bool Split = false>
void vector_tiled(const CausalAttentionOperands& p, Int8KvReadView cache, cudaStream_t stream, Int8VectorKvPartition partition = {},
                  CausalPartialView partial = {}) {
    validate_quantized_causal_operands<G>(p, cache);
    if (p.batch != 1) throw std::invalid_argument("vector tiled attention requires one query sequence");
    const auto invoke = [&]<class Metadata>(Metadata metadata) {
        constexpr auto kernel = [] {
            if constexpr (S::kWarpOwned) return int8_vector_warp_mma_kernel<G, S, Metadata, Split, Int8VectorKvPartition>;
            else return int8_vector_tiled_mma_kernel<G, S, Metadata>;
        }();
        const int shared = common::prepare_shared<S::kSharedBytes, kernel, true>();
        // Group neighbouring query heads first for the warp-owned implementation;
        // grouped-query heads then reuse the same KV rows close together.
        const dim3 grid(S::kWarpOwned ? G::QHeads : common::div_up(p.width, S::kQueryRows),
                        S::kWarpOwned ? common::div_up(p.width, S::kQueryRows) : G::QHeads,
                        Split ? partition.capacity : 1);
        if constexpr (S::kWarpOwned)
            kernel<<<grid,S::kThreads,shared,stream>>>(p.q,cache.keys,cache.values,
                cache.key_scales,cache.value_scales,metadata,p.positions,p.scale,p.out,p.width,
                partition,partial);
        else
            kernel<<<grid,S::kThreads,shared,stream>>>(p.q,cache.keys,cache.values,
                cache.key_scales,cache.value_scales,metadata,p.positions,p.scale,p.out,p.width);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!cache.table_rows) invoke(kv::DirectMetadata{cache.tables});
    else if (cache.valid_columns) invoke(kv::BatchMetadata<true>{cache.tables,
        cache.valid_columns, cache.table_rows, cache.table_stride});
    else invoke(kv::BatchMetadata<false>{cache.tables, nullptr, cache.table_rows, cache.table_stride});
}

template <class G>
void tiled_geometry(const CausalAttentionOperands& p, Int8KvReadView cache,
                    int multiprocessor_count, MemoryArena& workspace, cudaStream_t stream) {
    if (int8_vector_uses_warp(p.width,G::QHeads,multiprocessor_count)) {
        const auto partition=select_int8_vector_tiled_partition(G::QHeads,p.width,
            p.visible_capacity,multiprocessor_count);
        const auto launch = [&]<class Schedule>() {
            if (partition.capacity > 1) {
                auto scope = workspace.scope();
                const auto partial = allocate_causal_partials(
                    workspace, G::QHeads, p.width, partition.capacity, 1);
                vector_tiled<G, Schedule, true>(p, cache, stream, partition, partial.view());
                launch_causal_tiled_merge<G, true>(
                    p, cache.valid_columns, partition, partial.view(), stream);
            } else vector_tiled<G, Schedule>(p, cache, stream);
        };
        if (p.width >= 512) launch.template operator()<Int8VectorWarpSchedule<128,64>>();
        else launch.template operator()<Int8VectorWarpSchedule<64,32>>();
    } else if (prefer_int8_vector_wide_tile(p.width,G::QHeads,multiprocessor_count))
        vector_tiled<G,Int8VectorTiledSchedule<128,128,32,2>>(p,cache,stream);
    else vector_tiled<G,Int8VectorTiledSchedule<64,128,64,4>>(p,cache,stream);
}

void tiled(const CausalAttentionOperands& p, Int8KvReadView cache,
           int multiprocessor_count, MemoryArena& workspace, cudaStream_t stream) {
    if (p.query_heads==24) tiled_geometry<CausalD256H24Kv4>(p,cache,multiprocessor_count,workspace,stream);
    else tiled_geometry<CausalD256H16Kv2>(p,cache,multiprocessor_count,workspace,stream);
}

} // namespace

void int8_vector_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid, const Tensor& rows,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                              Tensor& out, CudaExecutionView execution) {
    const cudaStream_t stream = execution.stream();
    const auto plan           = select_int8_kv_causal_plan(q.ne[1], q.ne[2], q.ne[3], envelope,
                                                           execution.multiprocessor_count());
    // The vector writer is shared by prefill, decode and masked batches. It
    // publishes one scale for the entire transformed K/V head, never G64 scales.
    kv::launch_paged_write(select_int8_kv_write(k.ne[1], k.ne[2], k.ne[3]), k, v, positions,
                           valid, rows, cache, stream);
    const auto p = make_causal_operands(q, positions, out, scale, envelope.max_visible_keys);
    const auto view = make_quantized_causal_cache_view<Int8KvCacheView<false>>(cache, &valid, &rows);
    if(plan.family==Int8KvFamily::Tiled)
        tiled(p,view,execution.multiprocessor_count(),workspace,stream);
    else if(plan.family==Int8KvFamily::ParallelGrouped)execute_parallel(p,view,plan,workspace,stream);
    else execute_grouped(q,positions,scale,cache,&valid,&rows,CausalCachedInput{},plan,workspace,out,stream);
}

void int8_vector_kv_verify_cached(const Tensor& q, const Tensor& positions, float scale,
                                  const ConstPagedKVLayerView& cache,
                                  CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                                  Tensor& out, CudaExecutionView execution, const WindowTreeRows* tree) {
    // All queries share one sequence. Put independent width-one reductions in
    // the grid's batch dimension so each uses its own position and split count.
    auto plan = select_int8_kv_causal_plan(q.ne[1], 1, 1, envelope, execution.multiprocessor_count());
    plan.batch = q.ne[2];
    auto shape = q.view({q.ne[0], q.ne[1], 1, plan.batch});
    auto output = out.view({out.ne[0], out.ne[1], 1, plan.batch});
    const auto run = [&](auto input) {
        execute_grouped(shape, positions, scale, single_row_paged_kv_batch_view(cache),
                        nullptr, nullptr, input, plan, workspace, output, execution.stream());
    };
    if (tree) run(CausalTreeInput{tree});
    else run(CausalCachedInput{});
}

void int8_vector_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const ConstPagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, MemoryArena& workspace,
                              Tensor& out, CudaExecutionView execution) {
    const cudaStream_t stream = execution.stream();
    const auto plan =
        select_int8_kv_causal_plan(q.ne[1], q.ne[2], 1, envelope, execution.multiprocessor_count());
    const auto view = single_row_paged_kv_batch_view(cache);
    if (plan.family == Int8KvFamily::Tiled)
        tiled(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
              make_quantized_causal_cache_view<Int8KvCacheView<false>>(view),
              execution.multiprocessor_count(), workspace, stream);
    else if (plan.family == Int8KvFamily::ParallelGrouped)
        execute_parallel(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
                         make_quantized_causal_cache_view<Int8KvCacheView<false>>(view), plan,
                         workspace, stream);
    else
        execute_grouped(q, positions, scale, view, nullptr, nullptr, CausalCachedInput{}, plan,
                        workspace, out, stream);
}

} // namespace shifter_native::ops::detail
