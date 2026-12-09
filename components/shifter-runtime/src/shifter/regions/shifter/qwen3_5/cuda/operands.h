#pragma once

#include "shifter/native/include/shifter_native/ops/projection_weights.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <array>
#include <cstdint>
#include <span>

// Operands of the Qwen3.5 attention and GDN regions. The recipe's model profile and
// parameters compose these; the regions depend only on this header.
namespace shifter_native::models::qwen3_5::execution {

// Text RoPE: rotary width, base, and the MRoPE axis of each rotary pair.
struct RopeOperands {
    std::int32_t rotary_dim;
    float theta;
    std::span<const std::uint8_t> pair_axes;
};

struct AttentionProfile {
    ops::ProjectionProfile projection;
    std::array<std::int32_t, 4> projection_rows;
    ops::LinearProfile output;
};

struct GdnProfile {
    ops::ProjectionProfile projection, control;
    std::array<std::int32_t, 2> projection_rows;
    ops::LinearProfile output;
};

struct AttentionParameters {
    ops::ProjectionWeights projection;
    std::array<std::int32_t, 4> projection_rows;
    Tensor query_norm, key_norm;
    ops::SingleProjectionWeight output;
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    std::array<std::int32_t, 2> projection_rows;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    ops::SingleProjectionWeight output;
};

} // namespace shifter_native::models::qwen3_5::execution
