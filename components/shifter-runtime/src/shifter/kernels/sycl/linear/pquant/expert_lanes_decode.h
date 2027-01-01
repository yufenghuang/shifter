#pragma once

#include "shifter/kernels/sycl/linear/pquant/expert_decode.h"
#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <sycl/sycl.hpp>

#include <cstdint>

// Decode-window routed-expert projections that read the "lane layout" of the prefill GEMM (see moe_prefill.h), so one
// copy of every expert bank serves prefill and decode. ESIMD kernels: a hardware thread owns 16 gate + 16 up rows (or 32
// down rows) of one *unique* expert, decodes the weights once into the INT8 DPAS operand, and multiplies them with the
// quantized activations of every token of the window that picked that expert (up to four). Every expert is therefore
// read from memory exactly once, however many paths choose it, and no routing pre-pass is needed: each thread derives
// its owner/member masks from the (at most 32) expert ids itself.
//
// Activations are the decode path's A8Block (INT8 codes with one FP32 scale per 128 columns). Outputs match the
// row-major kernels (expert_gate_up_siq300 / expert_down): BF16 [path][512] after SwiGLU, BF16 [path][2048].
namespace shifter_native::ops::sycl_backend {

// Supported shapes: SIQ300 gate/up (width 2,048, 1,024 rows per expert) and SIQ350 / SIQ425 down (width 512, 2,048 rows
// per expert) with 1-32 paths (at most four tokens of eight paths).
bool expert_lanes_decode_supported(PackedRowEncoding encoding, int width, int rows_per_expert, int paths);

// `packed` / `table` come from moe_repack_lanes / moe_build_lane_table; `row_scales` is the bank's BF16 row scales.
// `tokens` is the number of activation rows (`paths / 8`); paths of token t are 8t..8t+7. `experts` must hold at least 32
// readable ints (entries beyond `paths` are ignored).
sycl::event expert_gate_up_lanes(sycl::queue& queue, const std::uint32_t* packed, const std::uint32_t* table,
                                 const std::uint16_t* row_scales, A8Block input, int tokens, const int* experts,
                                 int paths, std::uint16_t* output, const sycl::event& dependency = {});

// One activation row per path.
sycl::event expert_down_lanes(sycl::queue& queue, PackedRowEncoding encoding, const std::uint32_t* packed,
                              const std::uint32_t* table, const std::uint16_t* row_scales, A8Block input,
                              const int* experts, int paths, std::uint16_t* output, const sycl::event& dependency = {});

}  // namespace shifter_native::ops::sycl_backend
