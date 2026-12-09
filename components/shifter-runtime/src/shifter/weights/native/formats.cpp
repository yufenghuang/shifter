#include "shifter/weights/native/formats.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"

#include "shifter/weights/native/schema.h"

#include <array>

namespace shifter_native::artifact {
namespace {

constexpr std::array kFormats = {
    std::pair{QType::PQ_INT4_G8_INT4_BF16, std::string_view{"pq_int4_g8_int4_bf16"}},
    std::pair{QType::PQ_INT4_G16_A2S2_MSB_BF16, std::string_view{"pq_int4_g16_a2s2_msb_bf16"}},
    std::pair{QType::PQ_INT5_G16_A2S2_MSB_BF16, std::string_view{"pq_int5_g16_a2s2_msb_bf16"}},
    std::pair{QType::PQ_INT4_G8_A1S1_BF16, std::string_view{"pq_int4_g8_a1s1_bf16"}},
    std::pair{QType::PQ_INT5_G8_A1S1_BF16, std::string_view{"pq_int5_g8_a1s1_bf16"}},
    std::pair{QType::PQ_INT6_G8_A1S1_BF16, std::string_view{"pq_int6_g8_a1s1_bf16"}},

    std::pair{QType::PQ_INT4_G8_INT2_BF16, std::string_view{"pq_int4_g8_int2_bf16"}},
    std::pair{QType::PQ_INT5_G8_INT2_BF16, std::string_view{"pq_int5_g8_int2_bf16"}},
    std::pair{QType::PQ_INT6_G8_INT2_BF16, std::string_view{"pq_int6_g8_int2_bf16"}},
    std::pair{QType::PQ_INT4_G4_INT2_H512_BF16, std::string_view{"pq_int4_g4_int2_h512_bf16"}},
    std::pair{QType::PQ_INT8_CHANNEL_BF16, std::string_view{"pq_int8_channel_bf16"}},
    std::pair{QType::BF16, std::string_view{"bf16"}},
    std::pair{QType::FP32, std::string_view{"fp32"}},
    std::pair{QType::INT32, std::string_view{"int32"}},
};
constexpr std::array kLayouts = {
    std::pair{QuantLayout::Shi4BalancedOneDomain,std::string_view{"shi4_balanced_h512_d1_v1"}},
    std::pair{QuantLayout::Shi4BalancedTwoDomains,std::string_view{"shi4_balanced_h512_d2_v1"}},
    std::pair{QuantLayout::ShifterLibrary,std::string_view{"shifter_library_v1"}},
    std::pair{QuantLayout::ShifterLibraryH512,std::string_view{"shifter_library_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128A4AffineH512, std::string_view{"pq_channel_m128_a4_affine_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128PackedProductsH512, std::string_view{"pq_channel_m128_packed_products_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128CompactProductsH512, std::string_view{"pq_channel_m128_compact_products_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128PackedBalancedH512, std::string_view{"pq_channel_m128_packed_balanced_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128BalancedH512, std::string_view{"pq_channel_m128_balanced_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128H512, std::string_view{"pq_channel_m128_h512_v1"}},
    std::pair{QuantLayout::PquantChannelM128, std::string_view{"pq_channel_m128_v1"}},
    std::pair{QuantLayout::Contiguous, std::string_view{"contiguous_le_v1"}},
};

} // namespace

QType parse_format(std::string_view name) {
    if(name.starts_with("shq_"))return quant_library::parse(name);
    for (const auto& [format, spelling] : kFormats) {
        if (spelling == name) { return format; }
    }
    throw ArtifactError("unknown tensor format: " + std::string(name));
}

QuantLayout parse_layout(std::string_view name) {
    for (const auto& [layout, spelling] : kLayouts) {
        if (spelling == name) { return layout; }
    }
    throw ArtifactError("unknown tensor layout: " + std::string(name));
}

std::string_view format_name(QType format) noexcept {
    if(quant_library::is_type(format)){try{return quant_library::name(format);}catch(...){return {};}}
    for (const auto& [value, spelling] : kFormats) {
        if (value == format) { return spelling; }
    }
    return {};
}

std::string_view layout_name(QuantLayout layout) noexcept {
    for (const auto& [value, spelling] : kLayouts) {
        if (value == layout) { return spelling; }
    }
    return {};
}

} // namespace shifter_native::artifact
