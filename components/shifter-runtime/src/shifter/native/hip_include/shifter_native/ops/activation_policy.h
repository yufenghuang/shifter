// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/native/hip_include/shifter_native/ops/linear.h"

#include <optional>
#include <string_view>

namespace shifter_native::ops {

// The configured policy is a permission limit. A backend supplies the first
// qualified width for each integer mode. Zero means the mode is unavailable.
enum class ProjectionActivation { BF16, A8, A4 };

[[nodiscard]] constexpr std::optional<LinearPolicy> parse_projection_limit(std::string_view name) noexcept {
    if (name == "a16") return LinearPolicy::A16Only;
    if (name == "a8") return LinearPolicy::AllowA8;
    if (name == "a4") return LinearPolicy::AllowA4;
    return std::nullopt;
}


[[nodiscard]] constexpr ProjectionActivation select_projection_activation(
        LinearPolicy limit, int columns, int a8_min_columns, int a4_min_columns = 0) noexcept {
    if (allows_a4(limit) && a4_min_columns > 0 && columns >= a4_min_columns)
        return ProjectionActivation::A4;
    if (allows_a8(limit) && a8_min_columns > 0 && columns >= a8_min_columns)
        return ProjectionActivation::A8;
    return ProjectionActivation::BF16;
}

} // namespace shifter_native::ops
