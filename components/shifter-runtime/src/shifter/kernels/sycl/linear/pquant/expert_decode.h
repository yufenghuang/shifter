#pragma once

#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <sycl/sycl.hpp>

#include <cstdint>

// Decode-time routed-expert projections. Activations are rotated and quantized to INT8 with one
// scale per 128 columns; the packed expert rows are decoded with codebook tables and reduced with
// four-way INT8 dot products. Outputs follow the A16 path's BF16 rounding of the projected values.
namespace shifter_native::ops::sycl_backend {

inline constexpr int a8_block = 128;

struct A8Block {
    const std::int8_t* codes;  // [row][columns]
    const float* scales;       // [row][columns / a8_block]
};

// Rotate each row with the signed H512 transform when signs are supplied, then quantize every
// 128-column block of the result to signed INT8 with a per-block scale. Width is a multiple of 512
// (rotated) or 128. `scales` receives rows * width / 128 values.
sycl::event quantize_a8_blocks(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs,
                               int rows, int width, std::int8_t* codes, float* scales,
                               const sycl::event& dependency = {}, float* rotated = nullptr);

// Paired SQ8 projections (both banks share the activation) at decode widths of 1-4 tokens, reduced with
// INT8 dot products against the quantized activation. Optionally also projects two FP32 control banks
// (`control_rows` rows each, 2,048 columns) from the rotated activation `rotated` (FP32, one row per token).
// Outputs are BF16 [token][rows]; controls are FP32 [token][control_rows].
sycl::event project_sq8_pair_a8(sycl::queue& queue, PackedRowView first, PackedRowView second, A8Block input,
                                int tokens, int first_rows, int second_rows, std::uint16_t* first_output,
                                std::uint16_t* second_output, const sycl::event& dependency = {},
                                const std::uint16_t* control_first = nullptr, const std::uint16_t* control_second = nullptr,
                                int control_rows = 0, const float* rotated = nullptr,
                                float* control_first_output = nullptr, float* control_second_output = nullptr);

// Sign-expanded decode table for an SIQ300 codebook: entry (signs << 8 | index) holds the four
// signed INT8 weights packed little-endian. The caller owns the 4096-entry device buffer.
sycl::event build_siq300_table(sycl::queue& queue, const std::int8_t* first_book, std::uint32_t* table,
                               const sycl::event& dependency = {});

// Fused gate/up projection and SwiGLU for SIQ300 expert banks of 2,048 columns. Every path selects
// one expert; `source_row(path)` is `broadcast ? 0 : path / input_repeat`. The output is
// [path, rows_per_expert / 2] BF16, matching the fused A16 projection.
bool expert_gate_up_siq300_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert,
                                     int paths, const sycl::queue& queue);
sycl::event expert_gate_up_siq300(sycl::queue& queue, PackedRowView bank, A8Block input,
                                  const int* experts, int paths, int rows_per_expert, int input_repeat,
                                  bool broadcast, std::uint16_t* output, const sycl::event& dependency = {},
                                  const int* route_info = nullptr);

// Tables for the SIQ350 / SIQ425 down kernels. SIQ350: 16,384 entries (signs << 10 | index), each four
// signed INT8 weights. SIQ425: 128 words holding the 256 first-book pairs, then 256 words holding the 512
// second-book pairs (two INT8 per 16-bit entry).
sycl::event build_siq350_table(sycl::queue& queue, const std::int8_t* first_book, std::uint32_t* table,
                               const sycl::event& dependency = {});
sycl::event build_siq425_table(sycl::queue& queue, const std::int8_t* first_book, const std::int8_t* second_book,
                               std::uint32_t* table, const sycl::event& dependency = {});

// Routed-expert down projection for 512-column SIQ350 / SIQ425 banks: one work-item per (path, row).
// Output [path][rows_per_expert] BF16 (INT8 dot x block scale x BF16 row scale, rounded once).
bool expert_down_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert, int paths,
                           const sycl::queue& queue);
sycl::event expert_down(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, A8Block input,
                        const int* experts, int paths, int rows_per_expert, std::uint16_t* output,
                        const sycl::event& dependency = {}, const int* route_info = nullptr);

// `route_info` (optional, one int per path; used by expert_down only, gate/up ignores it because serving duplicate
// experts from one work-group measured no faster there) lets the down kernel skip its duplicate-expert scan: -1 for a
// path whose expert is read by an earlier path's work-group, otherwise followers | (first << 2) | (second << 7) with
// the follower count in two bits and the follower path indices in five bits each (see select_routes_window).

}  // namespace shifter_native::ops::sycl_backend
