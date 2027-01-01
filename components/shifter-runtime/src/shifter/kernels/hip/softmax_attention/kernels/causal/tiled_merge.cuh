#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/kv_cache/kernels/hadamard.cuh"

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/epilogue.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/operands.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/partition.h"
#include <hip/hip_math_constants.h>
#include <stdexcept>

namespace shifter_native::ops::detail {

// One warp combines up to 32 partitions for a complete D256 row, including the
// int8-hadamard profile's inverse value rotation in FP32.
template <class G, bool InverseRotation, class Partition = CausalKvPartition>
__launch_bounds__(256) __global__
    void causal_tiled_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                   const std::int32_t* valid_columns, int width,
                                   Partition partition, __hip_bfloat16* out) {
    const int lane  = threadIdx.x & 31;
    const int row   = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int head  = row % G::QHeads;
    const int token = row / G::QHeads;
    if (token >= width) return;
    if (valid_columns && token >= valid_columns[0]) {
#pragma unroll
        for (int d = lane; d < 256; d += 32)
            causal_store_output(out + causal_q_index<G>(head, d, token), 0.0F);
        return;
    }
    const int splits        = partition.active(positions[width - 1] + 1);
    const auto stat         = causal_stat_index<G>(head, token, lane, width);
    const float m           = lane < splits ? partial.maximum[stat] : -HIP_INF_F;
    const float l           = lane < splits ? partial.sum[stat] : 0.0F;
    const float maximum     = common::warp_max(m);
    const float weight      = l > 0.0F ? expf(m - maximum) : 0.0F;
    const float denominator = common::warp_sum(l * weight);
    float values[8]{};
    for (int split = 0; split < splits; ++split) {
        const float w     = __shfl_sync(0xffffffffU, weight, split);
        const auto offset = causal_partial_index<G>(head, lane, token, split, width);
#pragma unroll
        for (int i = 0; i < 8; ++i) values[i] += partial.acc[offset + i * 32] * w;
    }
    const float inverse = denominator > 0.0F ? __frcp_rn(denominator) : 0.0F;
#pragma unroll
    for (float& value : values) value *= inverse;
    if constexpr (InverseRotation) kv::normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        causal_store_output(out + causal_q_index<G>(head, lane + i * 32, token), values[i]);
}

template <class G, bool InverseRotation, class Partition = CausalKvPartition>
void launch_causal_tiled_merge(const CausalAttentionOperands& p, const std::int32_t* valid_columns,
                               Partition partition, CausalPartialView partial,
                               hipStream_t stream) {
    if (partition.capacity < 1 || partition.capacity > common::kWarpSize)
        throw std::invalid_argument("tiled attention merge: partitions exceed one warp");
    causal_tiled_merge_kernel<G, InverseRotation, Partition>
        <<<common::div_up(p.width * G::QHeads, 8), 256, 0, stream>>>(
            partial, p.positions, valid_columns, p.width, partition, p.out);
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops::detail
