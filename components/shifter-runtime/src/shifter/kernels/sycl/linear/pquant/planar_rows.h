#pragma once

#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <cstdint>

namespace shifter_native::ops::sycl_backend {

// Decode-time layout for SQ4/SQ5/SQ6 rows of width 2,048. The native bit stream is split into planes so that a
// 16-lane sub-group streams every plane with aligned, fully coalesced 16-byte (or smaller) lane loads and decodes
// four columns ("a quad") into one dp4a operand with a handful of integer instructions:
//   nibbles: [rows][width / 2] bytes. Dword d holds columns 8d..8d+7: the low nibble of byte j is the low four bits of
//            the unsigned field (field ^ sign bit) of column 8d+j and the high nibble that of column 8d+4+j.
//   high:    SQ5: [rows][width / 8], one dword per 32 columns; bit q of byte j is bit 4 of column 32s+4q+j.
//            SQ6: [rows][width / 4], one dword per 16 columns; bits 2q..2q+1 of byte j are bits 4..5 of column 16s+4q+j.
//            SQ4 has no high plane.
//   groups:  the native [rows][width / 16] group-state bytes (two bits per quad).
struct PlanarRows {
    const std::uint8_t* nibbles;
    const std::uint8_t* high;
    const std::uint8_t* groups;
    const std::uint16_t* scales;
    int bits;
};

constexpr int planar_width = 2048;

inline std::size_t planar_nibble_bytes(int rows) { return std::size_t(rows) * (planar_width / 2); }
inline std::size_t planar_high_bytes(int rows, int bits) {
    return std::size_t(rows) * (bits == 5 ? planar_width / 8 : bits == 6 ? planar_width / 4 : 0);
}

// Builds the planar planes from native SQ4/5/6 rows (untiled, width 2,048). `high` may be null for SQ4.
sycl::event repack_planar_rows(sycl::queue& queue, PackedRowView native, PackedRowEncoding encoding, int rows,
                               std::uint8_t* nibbles, std::uint8_t* high, const sycl::event& dependency = {});

// Per-token symmetric int8 quantization of FP32 activations (one scale per token): codes[token][width], scales[token].
sycl::event quantize_a8_rows(sycl::queue& queue, const float* prepared, int tokens, int width, std::int8_t* codes,
                             float* scales, const sycl::event& dependency = {});

// Rotated activation preparation fused with the quantization above for width 2,048 and up to four tokens: applies the
// sign vector and the H512 rotation to BF16 rows, optionally keeps the rotated FP32 values in `prepared`, and writes
// the per-token int8 codes and scales.
sycl::event prepare_quantize_a8(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens,
                                int width, float* prepared, std::int8_t* codes, float* scales,
                                const sycl::event& dependency = {});

// Small extra projections evaluated on the rotated FP32 activations by the same launch as the paired projection (the
// linear-attention a / b controls): output[token * rows + row] = sum(BF16(prepared) * weight) in a fixed order.
struct PlanarControls {
    const std::uint16_t* first_weights = nullptr;
    const std::uint16_t* second_weights = nullptr;
    int rows = 0;
    const float* prepared = nullptr;
    float* first_output = nullptr;
    float* second_output = nullptr;
};

// output[token * stride + row] = BF16(dot(row, activations) * activation_scale * row scale), up to four tokens.
sycl::event project_planar_a8(sycl::queue& queue, PlanarRows bank, const std::int8_t* codes, const float* scales,
                              int tokens, int rows, std::uint16_t* output, int stride,
                              const sycl::event& dependency = {});

// Two banks of the same encoding that share activations (rows are even): first_output / second_output are
// [token][first_rows] and [token][second_rows].
sycl::event project_planar_pair_a8(sycl::queue& queue, PlanarRows first, PlanarRows second, const std::int8_t* codes,
                                   const float* scales, int tokens, int first_rows, int second_rows,
                                   std::uint16_t* first_output, std::uint16_t* second_output,
                                   const sycl::event& dependency = {}, PlanarControls controls = {});

}  // namespace shifter_native::ops::sycl_backend
