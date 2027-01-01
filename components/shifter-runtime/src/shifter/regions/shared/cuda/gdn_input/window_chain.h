#pragma once
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/window_tree_rows.h"

// A linear-attention layer of a short verification window as ONE persistent kernel: input projection, controls,
// convolution, recurrence, gated norm, rotation and output projection. One block sits on each SM. Weights stream into
// shared memory ahead of the phase that needs them, and each phase starts on its own inputs instead of the end of the
// phase before it. The arithmetic and its order are those of the separate kernels, so both give the same bits.
// The strategy (one resident block per SM, hand-off flags in global memory, weights requested before the grid
// dependency) follows Basalt's mid_chain (MIT, Copyright its authors); the kernel is our own.
namespace shifter_native::ops::detail {
inline constexpr int kGdnChainColumns = 16;

struct GdnWindowChain {
    Tensor x;                        // BF16 [2048, T], not rotated
    const Weight* input;             // SQ8 or SQ9 channel rows, qkv | z
    const Weight* output;            // channel rows of the same format
    const void* controls;            // BF16 [2048, 64] in the rotated basis
    Tensor log_a, bias, conv, gain;
    LinearAttentionStateLayerView state;
    GdnReplayRecordLayer record;
    Tensor decay, beta, z, y, rotated, out;
    Tensor rotated_x;                // scratch like x, for more than eight columns or SQ9 rows
    float eps, scale;
    bool sigmoid;
    // The columns are the rows of a draft tree (at most eight): each continues its parent. A column's record is what a commit needs to put it
    // behind its parent's.
    const WindowTreeRows* tree = nullptr;
};
// Bytes of the hand-off flags. They belong to one stream of passes and stay allocated while its graphs exist.
[[nodiscard]] std::size_t gdn_window_chain_flag_bytes();
[[nodiscard]] bool gdn_window_chain_supported(const GdnWindowChain&, const DeviceCapabilities&);
// `ordinal` counts the chains of one pass from zero.
void launch_gdn_window_chain(const GdnWindowChain&, void* flags, int ordinal, CudaExecutionView);
}
