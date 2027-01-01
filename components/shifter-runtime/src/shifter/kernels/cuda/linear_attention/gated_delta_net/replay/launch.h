#pragma once

#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/types/cuda/native/core/window_tree_rows.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <optional>
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/operands.h"

namespace shifter_native::ops::detail::gated_delta_net {
inline constexpr std::int32_t kMaximumReplayRows = 32;
inline constexpr std::int32_t kMaximumReplayColumns = 32;

enum class FoldGeometryId { Layers48Heads48, Layers30Heads32, Layers36Heads48, Layers36Heads24 };

inline std::optional<FoldGeometryId> find_fold_geometry(const GdnReplayRecordSpec& spec) {
    if (spec.key_dim != kStateDim || spec.value_dim != kStateDim) return std::nullopt;
    if (spec.qk_heads == 16 && spec.value_heads == 48 && spec.conv_channels == 10240) {
        if (spec.layers == 48) return FoldGeometryId::Layers48Heads48;
        if (spec.layers == 36) return FoldGeometryId::Layers36Heads48;
    }
    // A layer stage folds only its own layers, with the kernel of the whole model: the count is the depth of the launch.
    if (spec.layers >= 1 && spec.layers <= 30 && spec.qk_heads == 16 && spec.value_heads == 32 &&
        spec.conv_channels == 8192)
        return FoldGeometryId::Layers30Heads32;
    if (spec.layers == 36 && spec.qk_heads == 8 && spec.value_heads == 24 &&
        spec.conv_channels == 5120)
        return FoldGeometryId::Layers36Heads24;
    return std::nullopt;
}

inline FoldGeometryId select_fold_geometry(const GdnReplayRecordSpec& spec) {
    if (const auto geometry = find_fold_geometry(spec)) return *geometry;
    throw std::invalid_argument("gdn_replay_fold: unsupported record geometry");
}

struct alignas(16) GdnReplayFoldKernelRow {
    std::int64_t source_offset;
    std::int64_t destination_offset;
    std::int32_t commit_columns;
    std::int32_t reserved = 0;
};

struct alignas(16) GdnReplayFoldKernelRows {
    GdnReplayFoldKernelRow row[kMaximumReplayRows];
};

struct GdnReplayFoldDeviceRows {
    const std::int64_t* sources;
    const std::int64_t* destinations;
    const std::int32_t* columns;
};

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, ConstStateFieldView initial_state,
                             const Tensor& valid_columns, Tensor& key_record, Tensor& value_record,
                             Tensor& gate_record, Tensor& out, cudaStream_t stream,
                             const WindowTreeRows* trees = nullptr);

void launch_recurrent_commit_and_record(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
    const Tensor& beta, float scale, StateFieldView state, const Tensor& valid_columns,
    const Tensor& previous_key, const Tensor& previous_value, const Tensor& previous_gate,
    const Tensor& previous_offsets, const Tensor& committed_columns,
    Tensor& key_record, Tensor& value_record,
    Tensor& gate_record, Tensor& out, cudaStream_t stream);

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        cudaStream_t stream);
void launch_replay_fold(const GdnReplayRecords&, LinearAttentionStateAllLayersView,
                        const GdnReplayFoldDeviceRows&, std::int32_t active_rows, cudaStream_t,
                        bool convolution_only = false);

} // namespace shifter_native::ops::detail::gated_delta_net
