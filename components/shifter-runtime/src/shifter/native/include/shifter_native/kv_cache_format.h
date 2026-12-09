#pragma once

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string_view>

namespace shifter_native {

// A runtime cache vector's representation. Basis transforms and computation precision
// belong to the consuming Op. Page/plane geometry belongs to the cache layout.
enum class KvCacheVectorFormat : std::uint8_t {
    BFloat16,
    Float16,
    Int8Group64F16,
    Int8VectorF16 = 5,
};

enum class KvCacheScaleFormat : std::uint8_t { None, Float16 };

struct KvCacheFormatInfo {
    int value_bits;
    int group_size; // Zero for direct values; groups run along contiguous features.
    KvCacheScaleFormat scale;
    bool per_vector = false; // One scale for the complete vector, independent of its width.

    [[nodiscard]] constexpr int scale_bytes() const noexcept {
        return scale == KvCacheScaleFormat::None ? 0 : 2;
    }
};

// Quantized formats use multipliers: decoded = code_value * stored_scale.
// INT8: a=max(abs(x)); s=FP16_RNE(a/127); codes=clamp(RNE(x/s),-127,127),
// with zero codes when the represented s is zero.
// INT8 vector uses the same scalar codec over the complete vector. The
// int8-hadamard consuming attention Op rotates Q/K/V and restores output coordinates.
// Writers consume finite FP32 codec inputs.
[[nodiscard]] constexpr KvCacheFormatInfo kv_cache_format_info(KvCacheVectorFormat format) {
    switch (format) {
    case KvCacheVectorFormat::BFloat16:
        return {16, 0, KvCacheScaleFormat::None};
    case KvCacheVectorFormat::Float16:
        return {16, 0, KvCacheScaleFormat::None};
    case KvCacheVectorFormat::Int8VectorF16:
        return {8, 0, KvCacheScaleFormat::Float16, true};
    case KvCacheVectorFormat::Int8Group64F16:
        return {8, 64, KvCacheScaleFormat::Float16};
    }
    throw std::invalid_argument("unknown KV-cache vector format");
}

// K/V profiles are distinct from vector format IDs, including on the internal wire.
enum class KvCacheStorage : std::uint8_t {
    BFloat16               = 0,
    Int8Group64            = 1,
    Int8HadamardVector     = 5,
};

struct KvCacheProfileInfo {
    KvCacheVectorFormat key;
    KvCacheVectorFormat value;
    const char* name;
};

[[nodiscard]] constexpr KvCacheProfileInfo kv_cache_profile_info(KvCacheStorage storage) {
    using F = KvCacheVectorFormat;
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return {F::BFloat16, F::Float16, "bf16"};
    case KvCacheStorage::Int8HadamardVector:
        return {F::Int8VectorF16, F::Int8VectorF16, "int8-hadamard"};
    case KvCacheStorage::Int8Group64:
        return {F::Int8Group64F16, F::Int8Group64F16, "int8"};
    }
    throw std::invalid_argument("unknown KV-cache storage profile");
}

[[nodiscard]] constexpr KvCacheStorage kv_cache_storage_from_option(std::string_view option) {
    for (auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                         KvCacheStorage::Int8HadamardVector})
        if (option == kv_cache_profile_info(storage).name) return storage;
    throw std::invalid_argument("unknown KV-cache storage option");
}

} // namespace shifter_native
