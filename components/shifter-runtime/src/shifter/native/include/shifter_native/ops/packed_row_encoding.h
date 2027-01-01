#pragma once

namespace shifter_native::ops {

// SQ values are bits per weight; SIQ (codebook) values are bits per 4 weights.
enum class PackedRowEncoding : int { SQ4 = 4, SQ5 = 5, SQ6 = 6, SQ8 = 8, SQ9 = 9, SIQ300 = 12, SIQ350 = 14, BF16 = 16, SIQ425 = 17 };

// Rows that kernels compute in floating point: SQ9 codes and plain BF16 values (no scales, no rotation).
inline constexpr bool float_encoding(PackedRowEncoding e) {
    return e == PackedRowEncoding::SQ9 || e == PackedRowEncoding::BF16;
}

// Encodings with two state bits for every four weights. SQ8 and SQ9 are plain signed integers. SQ9 packs 32 values in
// 36 bytes, least significant bit first; every value is exact in BF16 and FP16, and no 8-bit operand holds it.
inline constexpr bool grouped_encoding(PackedRowEncoding e) {
    return e == PackedRowEncoding::SQ4 || e == PackedRowEncoding::SQ5 || e == PackedRowEncoding::SQ6;
}

}  // namespace shifter_native::ops
