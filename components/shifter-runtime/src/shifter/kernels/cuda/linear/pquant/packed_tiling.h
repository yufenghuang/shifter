// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/device_capabilities.h"
#include "shifter/kernels/cuda/linear/pquant/a4.h"
#include "shifter/kernels/cuda/linear/pquant/balanced_three.h"
#include <string_view>

namespace shifter_native::ops::detail {

inline constexpr auto packed_tiling_role = "packed_weights";
inline constexpr auto packed_tiling_binding = "shifter/kernels/cuda/packed-tiled-v1";
inline constexpr auto packed_row_binding = "shifter/kernels/cuda/packed-row-major-v1";

inline constexpr auto shi4_gate_pin = "shi4_3p_gate_up";
inline constexpr auto shi4_down_pin = "shi4_3p_down";
inline constexpr auto shi4_general = "shifter/kernels/cuda/shi4-3p-general-v1";
inline constexpr auto shi4_three_stage_wide = "shifter/kernels/cuda/shi4-3p-wide-3stage-v1";
inline constexpr auto shi4_three_plane = "shifter/kernels/cuda/shi4-3p-rtx5090-v1";
inline constexpr auto shi4_three_plane_tiled = "shifter/kernels/cuda/shi4-3p-rtx5090-tiled-v1";

inline bool shi4_three_plane_binding(std::string_view implementation) {
    return implementation == shi4_three_plane || implementation == shi4_three_plane_tiled;
}

inline bool supports_shi4_three_plane(const cudaDeviceProp& device) {
    return device.major == 12 && device.minor == 0;
}

inline void select_shi4_three_product_layout(
        Weight& w, int operation, int max_tokens, bool static_clipping, bool permits_a4,
        std::string_view requested, const cudaDeviceProp& gpu) {
    w.shi_three_stage_wide = requested == shi4_three_stage_wide && static_clipping && permits_a4 &&
                             supports_balanced_three_stage_wide(w, operation, max_tokens, gpu);
    w.shi_three_plane = static_clipping && requested != shi4_general && !w.shi_three_stage_wide &&
                          supports_shi4_three_plane(gpu) &&
                          shi4_three_plane_operands(w, operation);
}

inline constexpr int kMaxDirectPackedVerifierColumns = 8;

inline constexpr bool direct_packed_verifier_width(int columns) {
    return columns >= 3 && columns <= kMaxDirectPackedVerifierColumns;
}

inline constexpr bool prefer_append_shift_tiles(int slots, int draft_depth) {
    // Each active request contributes draft tokens and one verifier input.
    return slots > 0 && draft_depth >= 2 && draft_depth < kMaxDirectPackedVerifierColumns &&
           slots <= kMaxDirectPackedVerifierColumns / (draft_depth + 1);
}

inline bool prefer_balanced_tiles(const DeviceCapabilities& device, bool tuned_3p, int slots, int draft_depth,
                                  std::string_view requested) {
    if (requested == shi4_general || (requested == shi4_three_plane && tuned_3p))
        return false;
    if (requested == shi4_three_plane_tiled && tuned_3p)
        return true;
    if (draft_depth <= 0 || slots <= 0) return false;
    // Balanced weights support direct consumers across the configured phases.
    // On SM120 the measured benefit is limited to narrower verifier batches.
    return (device.capability / 10 == 8 && slots <= 32 / (draft_depth + 1)) ||
           (tuned_3p && slots <= 16 / (draft_depth + 1));
}


enum class PackedTiling { AppendShift, Balanced };

inline bool supports_packed_tiling(const Weight& weight, PackedTiling kind) {
    if (weight.layout != QuantLayout::PquantChannelM128 || weight.n % 128 || weight.k % 512)
        return false;
    if (kind == PackedTiling::Balanced)
        return weight.qtype == QType::PQ_INT4_G8_INT4_BF16 && weight.pre_rotation_scales
            && weight.shi_three_aux;
    return weight.qtype == QType::PQ_INT4_G8_A1S1_BF16
        || weight.qtype == QType::PQ_INT5_G8_A1S1_BF16
        || weight.qtype == QType::PQ_INT6_G8_A1S1_BF16;
}

inline bool supports_paired_tiled_verification(const Weight& first, const Weight& second,
                                                const DeviceCapabilities& device, int width) {
    return device.capability >= 80 && direct_packed_verifier_width(width) && first.rotation_signs &&
        second.rotation_signs && first.qtype == QType::PQ_INT4_G8_A1S1_BF16 &&
        second.qtype == QType::PQ_INT5_G8_A1S1_BF16;
}

inline bool supports_tiled_projection_output(const Weight& weight) {
    return supports_packed_tiling(weight, PackedTiling::AppendShift) &&
        !weight.pre_rotation_scales && !weight.a4_offsets && !weight.shi_three_aux &&
        weight.shi_clipping[0] == 0;
}

} // namespace shifter_native::ops::detail
