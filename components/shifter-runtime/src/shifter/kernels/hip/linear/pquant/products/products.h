#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/recipes/types/hip/native/core/device_capabilities.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstddef>
#include <string_view>

namespace shifter_native {
struct Tensor;
class MemoryArena;

enum class SignedProductSchedule { General, CutlassSm8x, WideTiles, E0M3 };

struct SignedProductSlice {
    void* codes;
    int rows, products, radix;
    float clip;
    const void* logical_origin;
    bool compact_sq2 = false;
    SignedProductSchedule schedule = SignedProductSchedule::General;
    bool from_packed_core = false;
};

namespace ops::detail {
bool signed_products_use_a4(const Weight&, int columns);
bool supports_signed_products(int columns);
inline constexpr auto signed_product_role = "signed_products";
inline constexpr auto signed_product_general = "shifter/kernels/hip/signed-products-general-v1";
inline constexpr auto signed_product_wide_tiles = "shifter/kernels/hip/signed-products-rtx4090-v1";
inline constexpr auto signed_product_e0m3 = "shifter/kernels/hip/signed-products-e0m3-v1";
constexpr SignedProductSchedule signed_product_schedule_for(
        bool cutlass_available, int capability, std::string_view requested,
        bool e0m3_built = false) {
    // The patched binary has its own target contract, independent of SKU.
    if (e0m3_built && capability == 120 &&
        (requested.empty() || requested == signed_product_e0m3))
        return SignedProductSchedule::E0M3;
    if (requested == signed_product_e0m3)
        return SignedProductSchedule::General;
    if (!cutlass_available || capability / 10 != 8 || requested == signed_product_general)
        return SignedProductSchedule::General;
    if (capability == 89)
        return SignedProductSchedule::WideTiles;
    return SignedProductSchedule::CutlassSm8x;
}
SignedProductSchedule select_signed_product_schedule(const DeviceCapabilities&, std::string_view requested);

inline bool supports_compact_signed_products(const DeviceCapabilities& device) {
    return device.capability / 10 == 8;
}

inline bool supports_canonical_signed_product(const DeviceCapabilities& device) {
    return device.capability >= 80;
}
inline std::uintptr_t signed_product_anchor(const Weight& w) {
    return reinterpret_cast<std::uintptr_t>(w.qhigh);
}
inline std::uintptr_t signed_product_anchor(const SignedProductSlice& s) {
    return reinterpret_cast<std::uintptr_t>(s.logical_origin);
}
inline std::size_t signed_product_logical_bytes(int rows) {
    return std::size_t(rows / 128) * sizeof(std::uint32_t);
}
inline int signed_product_row(const Weight& w, const SignedProductSlice& s) {
    const auto delta = signed_product_anchor(s) - signed_product_anchor(w);
    return delta / sizeof(std::uint32_t) * 128;
}
constexpr std::size_t signed_product_flags_offset(int rows, int columns, int products) {
    return std::size_t(rows) *
        ((columns + (products - 1) * signed_product_group_stride(columns)) / 2 +
         products * sizeof(float));
}
inline bool signed_product_preserves_base(const SignedProductSlice& slice) {
    return slice.products == 1 || slice.compact_sq2 || slice.from_packed_core;
}
inline std::size_t signed_product_a8_scratch(const Weight& w) {
    if (!w.signed_product_count) return 0;
    const auto* end = w.signed_products + w.signed_product_count;
    return std::all_of(w.signed_products, end, signed_product_preserves_base)
        ? 0 : std::size_t(w.n) * w.k + 256;
}
constexpr std::size_t signed_product_stage_bytes(const SignedProductSlice& slice, int columns) {
    if (!slice.from_packed_core) return 0;
    return std::size_t(slice.rows) * columns * 9 / 16 +
           (slice.rows / 128) * signed_product_prepared_panel_bytes(columns, slice.products) + 512;
}
inline std::size_t signed_product_a4_weight_scratch(const Weight& w) {
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < w.signed_product_count; ++i)
        bytes = std::max(bytes, signed_product_stage_bytes(w.signed_products[i], w.k));
    return bytes;
}
void pack_signed_products(const void* raw, void* packed, const void* scales,
                          int rows, int columns, int products, int radix, hipStream_t,
                          bool save_exact_codes = true);
void expand_signed_product_int8(const SignedProductSlice&, int columns, void* output, hipStream_t);
bool run_paired_signed_products(const Tensor&, const Weight&, Tensor&, const SignedProductSlice&,
                                const SignedProductSlice&, MemoryArena&, hipStream_t);
void run_signed_product(const Tensor&, const Weight&, Tensor&, const SignedProductSlice&,
                        int begin, int mode, float* pair, MemoryArena&, hipStream_t, int dst_offset = 0);
}
}
