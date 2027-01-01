#pragma once

#include <cstdint>

// The arithmetic of the SQ4, SQ5 and SQ6 row formats, for every kernel that unpacks them (SIMT and ESIMD, expert lanes and row-major
// rows). Four neighbouring columns share a two-bit state; their weights are (2 * code + low state bit) << high state bit and fit a
// signed byte. V is a dword of one work-item or a vector of dwords (one row each).
namespace shifter_native::ops::sycl_backend {

// Four biased codes (code + 2^(BITS - 1)), one a byte, and their state (bits 0 and 1) to four signed bytes. No byte borrows from the next.
template<int BITS, class V>
__attribute__((always_inline)) inline V sq_weights(V codes, V state) {
    const V high = (state >> 1) & 1u;
    const V bias = 128u - (((1u << BITS) - (state & 1u)) << high);
    return ((codes << (high + 1u)) + bias * 0x01010101u) ^ 0x80808080u;
}

// Four consecutive BITS-wide fields from bit 0 of `fields` on to one biased code a byte.
template<int BITS, class V>
__attribute__((always_inline)) inline V sq_spread(V fields) {
    constexpr std::uint32_t mask = (1u << BITS) - 1u;
    V codes = (fields & mask) | (((fields >> BITS) & mask) << 8) | (((fields >> (2 * BITS)) & mask) << 16) | (((fields >> (3 * BITS)) & mask) << 24);
    return codes ^ ((1u << (BITS - 1)) * 0x01010101u);
}

// Field `field` (0-7) of a 32-column step of the expert lanes: `nibbles` holds fields field & ~1 and field | 1 (biased codes, low four
// bits), `above` the bits over them (SQ5: one dword a step; SQ6: one for the fields 0-3, one for 4-7; SQ4: unused).
template<int BITS, class V>
__attribute__((always_inline)) inline V sq_lane_codes(V nibbles, V above, unsigned field) {
    V codes = (nibbles >> (4u * (field & 1u))) & 0x0f0f0f0fu;
    if constexpr (BITS == 5) codes |= ((above >> field) & 0x01010101u) << 4;
    if constexpr (BITS == 6) codes |= ((above >> (2u * (field & 3u))) & 0x03030303u) << 4;
    return codes;
}

}  // namespace shifter_native::ops::sycl_backend
