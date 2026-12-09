#pragma once

#include "shifter/recipes/shared/native/common/qwen/vision/parameters.h"

#include "shifter/recipes/shifter/qwen3_5/native/config.h"
#include "shifter/recipes/shared/native/load_options.h"
#include "shifter/native/include/shifter_native/ops/moe.h"
#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shifter/qwen3_5/cuda/operands.h"

#include <array>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace shifter_native::models::qwen3_5 {
class ModelDefinition;

namespace execution {

struct MoeLayerProfile {
    ops::MoeProfile math;
    ExpertBankId bank;
};

using FfnProfile = std::variant<DenseProfile, MoeLayerProfile>;

struct BlockProfile {
    std::variant<AttentionProfile, GdnProfile> mixer;
    FfnProfile ffn;
};

struct TextProfile {
    ops::LinearProfile output_head;
    std::vector<BlockProfile> layers;
};

struct MtpProjectionProfile {
    ops::LinearProfile packed;
    std::array<std::int32_t, 4> output_rows;
    std::optional<std::array<ops::LinearProfile, 4>> rows;
};

struct MtpProfile {
    ops::LinearProfile input_projection, output, output_head;
    MtpProjectionProfile projection;
    FfnProfile ffn;
};

struct ProposalProfile {
    ops::LinearProfile head;
    std::uint32_t rows;
};

// Immutable execution geometry. Contains no allocation or execution addresses.
struct ModelProfile {
    Config config;
    models::LoadOptions options;
    std::uint32_t public_tokens;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<MtpProfile> mtp;
    std::optional<qwen::VisionProfile> vision;
    std::optional<ProposalProfile> proposal;
};

[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition&);

} // namespace execution
} // namespace shifter_native::models::qwen3_5
