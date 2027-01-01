#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace shifter_native::ops::sycl_backend {

inline float bf16_value(std::uint16_t bits) {
    return sycl::bit_cast<float>(std::uint32_t(bits) << 16);
}

inline std::uint16_t bf16_bits(float value) {
    const auto bits = sycl::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

}  // namespace shifter_native::ops::sycl_backend
