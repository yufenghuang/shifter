#pragma once

#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/types/cuda/native/core/memory.h"

#include <cstdint>

namespace shifter_native {

enum class QType : std::uint16_t {
    PQ_INT4_G8_INT4_BF16 = 24,
    // IDs 20/21 were the discarded wraparound G16 representation; do not reuse.
    PQ_INT4_G16_A2S2_MSB_BF16 = 22,
    PQ_INT5_G16_A2S2_MSB_BF16 = 23,
    PQ_INT4_G8_A1S1_BF16 = 17,
    PQ_INT5_G8_A1S1_BF16 = 18,
    PQ_INT6_G8_A1S1_BF16 = 19,

    PQ_INT4_G8_INT2_BF16 = 14,
    PQ_INT5_G8_INT2_BF16 = 15,
    PQ_INT6_G8_INT2_BF16 = 16,
    PQ_INT4_G4_INT2_H512_BF16 = 12,
    PQ_INT8_CHANNEL_BF16 = 13,
    PQ_INT9_CHANNEL_BF16 = 25, // SQ9 rows (32 codes in 36 bytes) with the scales of PQ_INT8_CHANNEL_BF16.
    BF16_ROWS = 26,            // Plain BF16 rows for the same kernels: no scales and no rotation.
    // IDs 0-3 were the RowSplit groupwise FP16-scale formats; do not reuse.
    BF16                         = 4,
    FP32                         = 5,
    INT32                        = 6,
};

enum class QuantLayout : std::uint16_t {
    Shi4BalancedOneDomain = 13,
    Shi4BalancedTwoDomains = 14,
    ShifterLibrary = 11,
    ShifterLibraryH512 = 12,
    PquantChannelM128A4AffineH512 = 10,
    PquantChannelM128BalancedH512 = 15,
    PquantChannelM128PackedBalancedH512 = 18,
    PquantChannelM128PackedProductsH512 = 19,
    PquantChannelM128CompactProductsH512 = 20,
    PquantChannelM128H512 = 9,
    PquantChannelM128 = 8,
    // ID 0 was RowSplit; do not reuse.
    Contiguous                 = 1,
};
inline constexpr bool packed_product_layout(QuantLayout layout) {
    return layout == QuantLayout::PquantChannelM128PackedProductsH512 ||
           layout == QuantLayout::PquantChannelM128CompactProductsH512;
}
inline constexpr bool packed_balanced_layout(QuantLayout layout) {
    return layout == QuantLayout::PquantChannelM128PackedBalancedH512 || packed_product_layout(layout);
}
inline constexpr std::size_t extended_channel_panel_bytes(std::size_t columns, unsigned mode) {
    const unsigned block_bytes = mode >= 1 && mode <= 3 ? 14 :
                                 mode >= 4 && mode <= 5 ? 18 : mode == 6 ? 22 : 0;
    return block_bytes ? (4 + 4 * columns * block_bytes + 255) / 256 * 256 : 0;
}
inline constexpr std::size_t signed_product_group_stride(std::size_t columns) {
    return (columns / 8 + 255) / 256 * 256;
}
inline constexpr std::size_t signed_product_prepared_panel_bytes(std::size_t columns, int products) {
    return 128 * ((columns + (products - 1) * signed_product_group_stride(columns)) / 2 +
                  products * sizeof(float) + columns / 8 + columns / 64);
}
inline constexpr std::size_t signed_product_panel_bytes(std::size_t columns, int products) {
    const auto prepared = signed_product_prepared_panel_bytes(columns, products);
    if (prepared < 128 * columns) return prepared;
    return (4 + 128 * columns * 9 / 16 + 255) / 256 * 256;
}
inline constexpr int shi4_scale_domains(QuantLayout layout) {
    return layout == QuantLayout::Shi4BalancedOneDomain ? 1 : layout == QuantLayout::Shi4BalancedTwoDomains ? 2 : 0;
}


struct SignedProductSlice;

struct Weight {
    Device device;
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::BF16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    const void* pre_rotation_scales = nullptr; // Per-M128 BF16 input balancing before H512.
    const void* rotation_signs = nullptr; // Shared signed H512 domain, K BF16 words.
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::Contiguous;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    // Canonical double-S4: CI * (factor*main*q + correction*r + offset).
    const void* a4_correction_scales = nullptr;
    const void* a4_offsets = nullptr;
    // Prepared per-domain SHI4 static clipping; zero means this region is not selected.
    float shi_clipping[2] = {0,0};
    float shi_three_base_clip[2] = {}, shi_three_sum_clip[2] = {};
    void* library_plan = nullptr; // Owned by model preparation, never by a kernel.
    const void* shi_three_aux = nullptr; // Model-owned derived three-product planes.
    bool shi_three_plane = false; // Auxiliary planes for the tuned fused projection.
    bool shi_three_stage_wide = false; // Prepared balanced tiles for wide 3P batches.
    const SignedProductSlice* signed_products = nullptr;
    std::size_t signed_product_count = 0;
    bool head_int8_activations = false;
    int a4_outlier_count = 0;
    bool a4_affine = true;
    bool shared_pquant_input_scales = false; // The prepared raw INT8 domains have identical CI.
    bool unit_pquant_input_scales = false; // All input channels have scale 1.
    // One call's input after the signs and the first five H512 stages, k values a token; see takes_half_rotated_input.
    const float* half_rotated_input = nullptr;
    bool narrow_window_mma = false; // Windows of one to 32 columns take the tensor-core channel kernel (consistent execution).
};

} // namespace shifter_native
