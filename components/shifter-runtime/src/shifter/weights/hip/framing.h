#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace shifter_native::artifact {

inline constexpr std::array<std::byte, 8> kEntryMagic = {
    std::byte{'S'}, std::byte{'H'}, std::byte{'I'}, std::byte{'F'},
    std::byte{'T'}, std::byte{'R'}, std::byte{0},   std::byte{1},
};
inline constexpr std::array<std::byte, 8> kPartMagic = {
    std::byte{'S'}, std::byte{'H'}, std::byte{'F'}, std::byte{'P'},
    std::byte{'R'}, std::byte{'T'}, std::byte{0},   std::byte{1},
};
inline constexpr std::size_t kHeaderBytes        = 32;
inline constexpr std::uint64_t kPayloadAlignment = 4096;
using ArtifactId                                 = std::array<std::byte, 16>;

inline std::uint64_t read_u64_le(const std::byte* bytes) noexcept {
    std::uint64_t out = 0;
    for (unsigned i = 0; i < 8; ++i) {
        out |= std::uint64_t(std::to_integer<unsigned>(bytes[i])) << (8 * i);
    }
    return out;
}

inline std::uint32_t read_u32_le(const std::byte* bytes) noexcept {
    std::uint32_t out = 0;
    for (unsigned i = 0; i < 4; ++i) {
        out |= std::uint32_t(std::to_integer<unsigned>(bytes[i])) << (8 * i);
    }
    return out;
}

} // namespace shifter_native::artifact
