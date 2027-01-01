#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/replay/launch.h"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/replay/fold_io.cuh"
#include <type_traits>
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace shifter_native::ops::detail::gated_delta_net {
namespace {
static_assert(sizeof(GdnReplayFoldKernelRow) == 32);
static_assert(alignof(GdnReplayFoldKernelRow) == 16);
static_assert(sizeof(GdnReplayFoldKernelRows) == 32 * kMaximumReplayRows);
static_assert(alignof(GdnReplayFoldKernelRows) == 16);
static_assert(std::is_trivially_copyable_v<GdnReplayFoldKernelRows>);

template <class Geometry, class Rows>
__global__ void convolution_fold_kernel(FoldAccess<Geometry, Rows> access) {
    RecurrentCoordinates coord{};
    coord.batch = blockIdx.y;
    coord.layer = blockIdx.z;
    coord.value_head = blockIdx.x / 8;
    coord.state_tile = blockIdx.x % 8;
    coord.lane = threadIdx.x;
    coord.warp = threadIdx.y;
    const int valid = access.active_columns(coord);
    if (valid > 0) access.publish_final_conv_history(coord, valid);
}

template <class Geometry, class Rows>
void launch_replay_fold_fixed(const GdnReplayRecords& records,
                              LinearAttentionStateAllLayersView states, const Rows& rows,
                              std::int32_t active_rows, hipStream_t stream,
                              bool convolution_only) {
    const FoldAccess<Geometry, Rows> access{
        static_cast<const __hip_bfloat16*>(records.key.data),
        static_cast<const __hip_bfloat16*>(records.value.data),
        reinterpret_cast<const uint2*>(records.gate.data),
        static_cast<const __hip_bfloat16*>(records.conv.data),
        common::operand::state_field_base<float>(states.recurrent),
        common::operand::state_field_base<__hip_bfloat16>(states.conv),
        static_cast<std::int64_t>(states.recurrent.field.layer_stride / sizeof(float)),
        static_cast<std::int64_t>(states.conv.field.layer_stride / sizeof(__hip_bfloat16)),
        records.spec.record_capacity,
        records.spec.width,
        rows,
    };
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    if (convolution_only) {
        const dim3 grid(Geometry::kConvChannels / 128, active_rows, records.spec.layers);
        convolution_fold_kernel<Geometry, Rows><<<grid, block, 0, stream>>>(access);
    } else {
        const dim3 grid(Geometry::kValueHeads, active_rows,
                        records.spec.layers * (kStateDim / kBlockDv));
        recurrent_fold_kernel<Geometry, Rows><<<grid, block, 0, stream>>>(access);
    }
    CUDA_CHECK(hipGetLastError());
}

template <class Rows>
void dispatch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                          const Rows& rows, std::int32_t active_rows, hipStream_t stream,
                          bool convolution_only) {
    switch (select_fold_geometry(records.spec)) {
    case FoldGeometryId::Layers48Heads48:
        return launch_replay_fold_fixed<FoldGeometry48x48>(records, states, rows, active_rows,
                                                           stream, convolution_only);
    case FoldGeometryId::Layers30Heads32:
        return launch_replay_fold_fixed<FoldGeometry30x32>(records, states, rows, active_rows,
                                                           stream, convolution_only);
    case FoldGeometryId::Layers36Heads48:
        return launch_replay_fold_fixed<FoldGeometry36x48>(records, states, rows, active_rows,
                                                           stream, convolution_only);
    case FoldGeometryId::Layers36Heads24:
        return launch_replay_fold_fixed<FoldGeometry36x24>(records, states, rows, active_rows,
                                                           stream, convolution_only);
    }
}

} // namespace

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        hipStream_t stream) {
    dispatch_replay_fold(records, states, rows, active_rows, stream, false);
}

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldDeviceRows& rows, std::int32_t active_rows,
                        hipStream_t stream, bool convolution_only) {
    dispatch_replay_fold(records, states, rows, active_rows, stream, convolution_only);
}

} // namespace shifter_native::ops::detail::gated_delta_net
