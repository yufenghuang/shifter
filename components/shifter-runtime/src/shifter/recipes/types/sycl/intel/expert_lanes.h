#pragma once
// The lane layout of the routed expert banks, by format: [block of 16 rows][iteration of 128 columns][dword][row in block]. A row has the
// bytes of its checkpoint row, so a bank converts in place. Shared by the host (engine/weights.cpp, gpu/lanes.cpp) and the kernels.
// bits: 4, 5, 6 = SQ4, SQ5, SQ6 (32 codes, then 2 state bytes), 8 = SQ8, 12, 14, 17 = SIQ3.00, SIQ3.50, SIQ4.25.
#include <array>
#include <cstdint>
#include <string>

namespace shifter_lanes {

inline constexpr std::array<std::uint32_t, 7> formats{4, 5, 6, 8, 12, 14, 17};
inline constexpr std::array<std::uint32_t, 2> widths{512, 2048};       // columns of down and of gate / up rows

constexpr bool known(std::uint32_t bits) {
    for (const auto format : formats) if (format == bits) return true;
    return false;
}
constexpr std::uint32_t dwords(std::uint32_t bits) { return bits >= 12 ? bits : bits == 8 ? 32 : 4 * bits + 2; }   // of 128 columns of a row
constexpr std::uint32_t row_bytes(std::uint32_t bits, std::uint32_t columns) { return columns / 128 * dwords(bits) * 4; }
constexpr std::uint32_t block_bytes(std::uint32_t bits, std::uint32_t columns) { return 16 * row_bytes(bits, columns); }
constexpr bool signed_book(std::uint32_t bits) { return bits == 12 || bits == 14; }   // magnitudes and signs: the conversion reads the book
constexpr std::uint32_t book_words(std::uint32_t bits) { return bits == 12 ? 256 : bits == 14 ? 1024 : bits == 17 ? 384 : 0; }
// The kernels of a format are registered as <name>_lanes<bits>x<columns>.
inline std::string kernel(const std::string& name, std::uint32_t bits, std::uint32_t columns) {
    return name + "_lanes" + std::to_string(bits) + "x" + std::to_string(columns);
}

}  // namespace shifter_lanes
