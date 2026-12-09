#pragma once

#include "shifter/recipes/shared/native/common/bindings.h"
#include "shifter/recipes/shifter/qwen3_5/native/config.h"
#include "shifter/recipes/shared/native/common/qwen/frontend/resources.h"
#include "shifter/recipes/shifter/qwen3_5/native/weights.h"

#include <string>

namespace shifter_native::models::qwen3_5::loading {

[[nodiscard]] qwen::FrontendResources bind_resources(artifact::Binder& binder,
                                                     const Config& config);

[[nodiscard]] AttentionWeights bind_attention(Bindings& bindings, const TextConfig& config,
                                              const std::string& prefix);
[[nodiscard]] DenseWeights bind_dense(Bindings& bindings, std::uint64_t hidden,
                                      std::uint64_t intermediate, const std::string& prefix,
                                      bool draft = false);
[[nodiscard]] BlockWeights bind_block(Bindings& bindings, const TextConfig& config,
                                      const std::string& prefix, MixerKind mixer);
[[nodiscard]] TextWeights bind_text(Bindings& bindings, const TextConfig& config,
                                    const LoadOptions& options);

[[nodiscard]] MtpWeights bind_mtp(Bindings& bindings, const TextConfig& config,
                                  const TextWeights& target);
[[nodiscard]] ProposalWeights bind_proposal(Bindings& bindings, const artifact::Proposal& proposal,
                                            const TextConfig& target, const LoadOptions& options,
                                            std::uint32_t public_tokens);

} // namespace shifter_native::models::qwen3_5::loading
