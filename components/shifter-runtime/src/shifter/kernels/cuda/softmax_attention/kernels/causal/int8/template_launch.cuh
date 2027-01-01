#pragma once

#include "shifter/kernels/cuda/kv_cache/kernels/layout.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/kernels/cuda/common/host/launch.h"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/grouped_mma.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/tiled_mma.cuh"
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/merge.cuh"
#include <stdexcept>

namespace shifter_native::ops::detail {

template <class G, class S, bool MultiBatch, bool Masked, bool Writable, class Input,
          bool ParallelQueries = false, bool Vector = false>
void launch_int8_kv_grouped_mma(const CausalAttentionOperands& p, Int8KvCacheView<Writable> cache,
                                Input input, CausalKvPartition partition, CausalPartialView partial,
                                cudaStream_t stream, bool protect_query = false) {
    static_assert(Writable == Input::writes_cache);
    validate_quantized_causal_operands<G>(p, cache);
    if ((!ParallelQueries && p.width != S::kTokenTile) || MultiBatch != (p.batch > 1) ||
        Masked != (cache.valid_columns != nullptr) || partition.capacity < 1 ||
        partition.target > CausalKvPartition::kMaxSplits || partition.target < 1 ||
        partition.key_shift < 6 || partition.key_shift > 12 ||
        partition.capacity != partition.active(p.visible_capacity) || !partial.acc ||
        !partial.maximum || !partial.sum)
        throw std::invalid_argument("INT8 grouped attention: invalid schedule/partials");
    if constexpr (Input::writes_cache)
        if (!input.k || !input.v) throw std::invalid_argument("INT8 append requires K/V");
    constexpr auto kernel =
        int8_kv_grouped_mma_kernel<G, S, MultiBatch, Masked, Input, ParallelQueries, Vector>;
    constexpr int bytes = S::kDynamicArena ? S::kArenaBytes : 0;
    (void)common::prepare_shared<bytes, kernel, true>();
    const dim3 grid(G::KVHeads * (ParallelQueries ? common::div_up(p.width, S::kTokenTile) : 1),
                    partition.capacity, p.batch);
    CUDA_CHECK(pdl::launch_overlapped({grid, S::kThreads, std::size_t(bytes), stream}, kernel,
        p.q, input, p.positions, cache.keys, cache.values, cache.key_scales, cache.value_scales,
        cache.tables, cache.valid_columns, cache.table_rows, cache.table_stride, p.width,
        p.visible_capacity, partition, p.scale, partial.acc, partial.maximum, partial.sum, protect_query));
}

template <class G, class S>
void launch_int8_kv_tiled_mma(const CausalAttentionOperands& p, Int8KvReadView cache,
                              cudaStream_t stream) {
    validate_quantized_causal_operands<G>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("INT8 tiled attention requires a complete single query row");
    const auto invoke = [&]<class Metadata>(Metadata metadata) {
        constexpr auto kernel = int8_kv_tiled_mma_kernel<G, S, Metadata>;
        const int shared      = common::prepare_shared<S::kSharedBytes, kernel, true>();
        const dim3 grid(common::div_up(p.width, S::kQueryRows), G::QHeads);
        kernel<<<grid, S::kThreads, shared, stream>>>(
            p.q, cache.keys, cache.values, cache.key_scales, cache.value_scales, metadata,
            p.positions, p.scale, p.out, p.width);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!cache.table_rows)
        invoke(kv::DirectMetadata{cache.tables});
    else if (cache.valid_columns)
        invoke(kv::BatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                       cache.table_stride});
    else
        invoke(
            kv::BatchMetadata<false>{cache.tables, nullptr, cache.table_rows, cache.table_stride});
}

} // namespace shifter_native::ops::detail
