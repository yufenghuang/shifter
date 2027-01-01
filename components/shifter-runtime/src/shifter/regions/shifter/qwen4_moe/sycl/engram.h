#pragma once

#include "shifter/regions/shifter/qwen4_moe/sycl/streams.h"

namespace shifter_native::models::qwen4_moe::sycl_backend {

struct EngramWeights {
    const float* key_gain;
    const float* query_gain;
    const float* convolution_gain;
    const std::uint16_t* convolution;
};

struct EngramWorkspace {
    std::uint16_t* normalized_key;
    std::uint16_t* normalized_query;
    std::uint16_t* gate;
    std::uint16_t* normalized_gate;
};

// Whether apply_engram runs the ESIMD window kernels (prompt chunks of at least 128 tokens, width 2,048, four taps, no history
// prefixes). Then only `normalized_key` (reused as the per-row gate floats, tokens x streams x 4 bytes) and `normalized_gate`
// of the workspace are needed; `normalized_query` and `gate` may be null. SHIFTER_B70_NO_ENGRAM_ESIMD=1 restores the generic path.
bool engram_esimd_supported(const sycl::queue& queue, StreamShape shape, int taps, bool history_prefixes);

// Apply PLE after the embedding lookup and key/value projections. The key,
// residual and workspace are [token, stream, channel]. The value is shared over
// streams. Convolution weights are [stream, channel, tap], oldest to newest,
// and history has (taps - 1) * dilation full-width rows. The sequence owner
// orders and retains residual and history through asynchronous completion.
sycl::event apply_engram(
    sycl::queue& queue, StreamShape shape, const std::uint16_t* key, const std::uint16_t* value,
    EngramWeights weights, EngramWorkspace work, int taps, int dilation, float epsilon,
    std::uint16_t* history, std::uint16_t* residual, const sycl::event& dependency = {},
    std::uint16_t* history_prefixes = nullptr);

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
