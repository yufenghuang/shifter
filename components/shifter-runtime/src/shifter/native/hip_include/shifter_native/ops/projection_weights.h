#pragma once

#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/native/hip_include/shifter_native/ops/linear.h"

#include <optional>
#include <variant>

namespace shifter_native::ops {

// Address-independent matrix description used by execution planning.
struct LinearProfile {
    QType qtype;
    std::int32_t n, k;
    LinearPolicy policy = LinearPolicy::A16Only;
    QuantLayout layout  = QuantLayout::Contiguous;
    bool signed_h512 = false;

    friend bool operator==(const LinearProfile&, const LinearProfile&) = default;
};

struct ProjectionProfile {
    LinearProfile first;
    std::optional<LinearProfile> second;

    friend bool operator==(const ProjectionProfile&, const ProjectionProfile&) = default;
};

// Prepared, non-owning operands. The consuming Op defines the logical row order.
struct SingleProjectionWeight {
    Weight weight;
    LinearPolicy policy = LinearPolicy::A16Only;
};

// Each parent retains its activation permission; consuming Ops admit supported pairs.
struct PairedProjectionWeights {
    Weight first, second;
    LinearPolicy first_policy = LinearPolicy::A16Only;
    LinearPolicy second_policy = LinearPolicy::A16Only;
};

using ProjectionWeights = std::variant<SingleProjectionWeight, PairedProjectionWeights>;

[[nodiscard]] inline LinearProfile linear_profile(const SingleProjectionWeight& p) {
    return {p.weight.qtype, p.weight.n, p.weight.k, p.policy, p.weight.layout,
            p.weight.rotation_signs && !p.weight.pre_rotation_scales};
}

[[nodiscard]] inline LinearProfile linear_profile(LinearProfile p) { return p; }

[[nodiscard]] inline ProjectionProfile projection_profile(const ProjectionWeights& weights) {
    if (const auto* single = std::get_if<SingleProjectionWeight>(&weights)) {
        return {linear_profile(*single), {}};
    }
    const auto& pair = std::get<PairedProjectionWeights>(weights);
    return {linear_profile({pair.first,pair.first_policy}), linear_profile({pair.second,pair.second_policy})};
}

} // namespace shifter_native::ops
