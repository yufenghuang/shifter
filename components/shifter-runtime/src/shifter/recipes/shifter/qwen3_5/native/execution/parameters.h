#pragma once

#include "shifter/recipes/shared/native/common/qwen/vision/parameters.h"

#include "shifter/recipes/shifter/qwen3_5/native/execution/profile.h"
#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shared/cuda/moe_execution.h"
#include "shifter/regions/shifter/qwen3_5/cuda/operands.h"
#include "shifter/recipes/shifter/qwen3_5/native/model.h"
#include "shifter/native/include/shifter_native/ops/weight_input.h"

#include <array>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace shifter_native::models::qwen3_5::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

using FfnParameters = std::variant<DenseParameters, moe::Parameters>;

[[nodiscard]] inline RopeOperands rope_operands(const RopeConfig& config) {
    return {dimension(config.rotary_dim), config.rope_theta, config.pair_axes};
}

struct BlockParameters {
    Tensor input_norm, post_attention_norm;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::MoeExecutionHints projection_prefetch;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head;
    Tensor final_norm;
    std::vector<BlockParameters> layers;
};

struct MtpProjectionParameters {
    LinearParameters packed;
    std::array<std::int32_t, 4> output_rows;
    // Dense MTP projects K/V and Q/gate independently in its incremental path.
    // MoE MTP uses a complete-parent LinearSplit.
    std::optional<std::array<LinearParameters, 4>> rows;
};

struct MtpParameters {
    LinearParameters input_projection;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    FfnParameters ffn;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source ModelShard.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const ModelShard& source, std::shared_ptr<const ModelProfile> profile,
                        int mtp_proposal_columns);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const ModelShard& model;
    const std::shared_ptr<const ModelProfile> profile;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<qwen::VisionParameters> vision;
    std::optional<ProposalParameters> proposal;
};

} // namespace shifter_native::models::qwen3_5::execution
