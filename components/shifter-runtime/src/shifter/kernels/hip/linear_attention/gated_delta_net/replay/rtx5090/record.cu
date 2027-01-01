#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/linear/pquant/verifier_schedule.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/replay/fold_io.cuh"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/replay/record_io.cuh"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include <hip/hip_bf16.h>
#include <cstdint>

namespace shifter_native::ops::detail::gated_delta_net {
namespace {
using InPlaceFold = FoldAccess<FoldGeometry48x48, GdnReplayFoldDeviceRows>;

// Each layer streams a full state image. Cache streaming reduces eviction
// of the smaller projection and replay operands between state tiles.
__device__ __forceinline__ void load_streaming_state(
    float (&state)[kDvPerWarp][kQkPerLane], const float* source, const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const auto* lane = source + (coord.dv_base + r) * kStateDim + coord.dqk_base;
        ([&] { const float4 v_ = shifter_hip_compat::load<float4>((lane), true); (state[r][0]) = v_.x; (state[r][1]) = v_.y; (state[r][2]) = v_.z; (state[r][3]) = v_.w; }());
    }
}

__device__ __forceinline__ void store_streaming_state(
    const float (&state)[kDvPerWarp][kQkPerLane], float* destination,
    const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        auto* lane = destination + (coord.dv_base + r) * kStateDim + coord.dqk_base;
        __stcs(reinterpret_cast<float4*>((lane)), make_float4((state[r][0]), (state[r][1]), (state[r][2]), (state[r][3])));
    }
}

__global__ __launch_bounds__(common::kWarpSize * kNumWarps, 2)
void recurrent_commit_and_record(InPlaceFold previous, RecordAccess<true> current) {
    const auto coord = current.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_streaming_state(state, current.state_read_base(coord), coord);
    // The scheduler can rotate the batch between consecutive rounds.
    const auto offset = current.initial_offsets[coord.batch];
    auto prior = coord;
    prior.batch = coord.batch + 1;
    if (prior.batch == previous.record_capacity) prior.batch = 0;
    if (previous.rows.sources[prior.batch] != offset) {
        for (prior.batch = 0; prior.batch < previous.record_capacity; ++prior.batch)
            if (previous.rows.sources[prior.batch] == offset) break;
    }
    if (prior.batch < previous.record_capacity) {
        const int committed = previous.active_columns(prior);
        if (committed > 0) {
            run_recurrent_sequence<true, FoldEffects>(state, previous, prior, committed);
            store_streaming_state(state, previous.state_write_base(prior), prior);
        }
    }
    const int valid = current.active_columns(coord);
    if (valid == 4) {
        __shared__ __align__(16) float keys[4][kStateDim];
        __shared__ __align__(16) float queries[4][kStateDim];
        current.width = 4;
        record_four_columns(state, current, coord, keys, queries);
    } else {
        run_recurrent_sequence<true, RecordEffects>(state, current, coord, valid);
        zero_output_suffix(current, coord, valid, current.width);
    }
}

template <bool Masked>
RecordAccess<Masked> record_access(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  ConstStateFieldView state, const Tensor& valid_columns,
                                  Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                                  Tensor& out) {
    return {
        static_cast<const __hip_bfloat16*>(q.data),
        static_cast<const __hip_bfloat16*>(k.data),
        static_cast<const __hip_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        common::operand::state_field_base<const float>(state),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int64_t*>(state.records.byte_offsets.data),
        static_cast<__hip_bfloat16*>(key_record.data),
        static_cast<__hip_bfloat16*>(value_record.data),
        reinterpret_cast<uint2*>(gate_record.data),
        static_cast<__hip_bfloat16*>(out.data),
        HeadMap::of(q.ne[1], v.ne[1]), q.ne[2], scale,
    };
}

template <bool Masked>
void launch_recurrent_record_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                                   Tensor& out, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(v.ne[1]), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    const auto access = record_access<Masked>(q, k, v, g, beta, scale, initial_state,
                                               valid_columns, key_record, value_record,
                                               gate_record, out);
    if (verifier_schedule().gdn_shared_qk && access.width == 4 && grid.y <= 2 &&
        access.heads.H_qk == 16 && access.heads.H_v == 32) {
        CUDA_CHECK(pdl::launch_overlapped({grid, block, 0, stream}, recurrent_record_kernel<Masked, true>, access));
    } else {
        CUDA_CHECK(pdl::launch_overlapped({grid, block, 0, stream}, recurrent_record_kernel<Masked, false>, access));
    }
}

} // namespace

void launch_recurrent_commit_and_record(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
    const Tensor& beta, float scale, StateFieldView state, const Tensor& valid_columns,
    const Tensor& previous_key, const Tensor& previous_value, const Tensor& previous_gate,
    const Tensor& previous_offsets, const Tensor& committed_columns,
    Tensor& key_record, Tensor& value_record,
    Tensor& gate_record, Tensor& out, hipStream_t stream) {
    const auto current = record_access<true>(q, k, v, g, beta, scale, state, valid_columns,
                                              key_record, value_record, gate_record, out);
    const auto* offsets = static_cast<const std::int64_t*>(previous_offsets.data);
    const InPlaceFold previous{
        static_cast<const __hip_bfloat16*>(previous_key.data),
        static_cast<const __hip_bfloat16*>(previous_value.data),
        reinterpret_cast<const uint2*>(previous_gate.data),
        nullptr, common::operand::state_field_base<float>(state), nullptr, 0, 0, q.ne[3], 4,
        {offsets, offsets, static_cast<const std::int32_t*>(committed_columns.data)},
    };
    const dim3 grid(v.ne[1], q.ne[3], kStateDim / kBlockDv);
    const dim3 block(common::kWarpSize, kNumWarps);
    recurrent_commit_and_record<<<grid, block, 0, stream>>>(previous, current);
    CUDA_CHECK(hipGetLastError());
}

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, ConstStateFieldView initial_state,
                             const Tensor& valid_columns, Tensor& key_record, Tensor& value_record,
                             Tensor& gate_record, Tensor& out, hipStream_t stream) {
    if (valid_columns.data == nullptr) {
        launch_recurrent_record_fixed<false>(q, k, v, g, beta, scale, initial_state, valid_columns,
                                             key_record, value_record, gate_record, out, stream);
    } else {
        launch_recurrent_record_fixed<true>(q, k, v, g, beta, scale, initial_state, valid_columns,
                                            key_record, value_record, gate_record, out, stream);
    }
}

} // namespace shifter_native::ops::detail::gated_delta_net
