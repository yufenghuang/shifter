#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/linear/pquant/verifier_schedule.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/fold_io.cuh"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/record_io.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/kernels/cuda/common/host/operands.h"
#include <cuda_bf16.h>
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
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(state[r][0]), "=f"(state[r][1]), "=f"(state[r][2]), "=f"(state[r][3])
                     : "l"(lane));
    }
}

__device__ __forceinline__ void store_streaming_state(
    const float (&state)[kDvPerWarp][kQkPerLane], float* destination,
    const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        auto* lane = destination + (coord.dv_base + r) * kStateDim + coord.dqk_base;
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::
                     "l"(lane), "f"(state[r][0]), "f"(state[r][1]),
                     "f"(state[r][2]), "f"(state[r][3]) : "memory");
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
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        common::operand::state_field_base<const float>(state),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int64_t*>(state.records.byte_offsets.data),
        static_cast<__nv_bfloat16*>(key_record.data),
        static_cast<__nv_bfloat16*>(value_record.data),
        reinterpret_cast<uint2*>(gate_record.data),
        static_cast<__nv_bfloat16*>(out.data),
        HeadMap::of(q.ne[1], v.ne[1]), q.ne[2], scale,
    };
}

template <bool Masked>
void launch_recurrent_record_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                                   Tensor& out, cudaStream_t stream) {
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
    Tensor& gate_record, Tensor& out, cudaStream_t stream) {
    const auto current = record_access<true>(q, k, v, g, beta, scale, state, valid_columns,
                                              key_record, value_record, gate_record, out);
    const auto* offsets = static_cast<const std::int64_t*>(previous_offsets.data);
    const InPlaceFold previous{
        static_cast<const __nv_bfloat16*>(previous_key.data),
        static_cast<const __nv_bfloat16*>(previous_value.data),
        reinterpret_cast<const uint2*>(previous_gate.data),
        nullptr, common::operand::state_field_base<float>(state), nullptr, 0, 0, q.ne[3], 4,
        {offsets, offsets, static_cast<const std::int32_t*>(committed_columns.data)},
    };
    const dim3 grid(v.ne[1], q.ne[3], kStateDim / kBlockDv);
    const dim3 block(common::kWarpSize, kNumWarps);
    recurrent_commit_and_record<<<grid, block, 0, stream>>>(previous, current);
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, ConstStateFieldView initial_state,
                             const Tensor& valid_columns, Tensor& key_record, Tensor& value_record,
                             Tensor& gate_record, Tensor& out, cudaStream_t stream,
                             const WindowTreeRows* trees) {
    if (trees) {
        // The columns of each window are the rows of a draft tree.
        if (valid_columns.data || q.ne[2] > int(window_tree::kRows)) throw std::invalid_argument("invalid draft trees of a GDN recurrence");
        CUDA_CHECK(pdl::launch_overlapped({dim3(unsigned(v.ne[1]), unsigned(q.ne[3]), unsigned(kStateDim / kBlockDv)), dim3(common::kWarpSize, kNumWarps, 1), 0, stream},
            recurrent_record_tree_kernel, record_access<false>(q, k, v, g, beta, scale, initial_state, valid_columns, key_record, value_record, gate_record, out), trees));
        return;
    }
    if (valid_columns.data == nullptr) {
        launch_recurrent_record_fixed<false>(q, k, v, g, beta, scale, initial_state, valid_columns,
                                             key_record, value_record, gate_record, out, stream);
    } else {
        launch_recurrent_record_fixed<true>(q, k, v, g, beta, scale, initial_state, valid_columns,
                                            key_record, value_record, gate_record, out, stream);
    }
}

} // namespace shifter_native::ops::detail::gated_delta_net
