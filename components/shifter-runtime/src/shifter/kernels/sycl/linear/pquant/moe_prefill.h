#pragma once

#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <sycl/sycl.hpp>

#include <cstdint>

// Prefill path for routed experts. The router's (token, slot) -> expert assignment is sorted on the device
// into tiles of `moe_tile_tokens` rows that belong to one expert; every following kernel consumes that
// order, so no host synchronisation is needed between the router and the expert reduction.
//
//   moe_route_plan      expert ids            -> sorted rows, tile -> expert table, inverse permutation
//   moe_gather_a8       token-level A8 input  -> sorted A8 rows
//   moe_gemm            sorted A8 rows x SIQ  -> BF16 projections (weights are decoded in registers/SLM
//                                                and fed to the matrix engine as signed INT8)
//   moe_swiglu_quantize gate/up projections   -> sorted A8 rows for the down projection
namespace shifter_native::ops::sycl_backend {

inline constexpr int moe_tile_tokens = 32;
// Tiles of one expert are padded to a multiple of this many so that a work-group can decode the weights once and
// run them against every token tile of its group (padding tiles hold no paths and are skipped by the GEMM).
#ifndef MOE_GROUP_TILES
#define MOE_GROUP_TILES 2
#endif
inline constexpr int moe_group_tiles = MOE_GROUP_TILES;

struct MoeRoutePlan {
    int* sorted_path;     // [tile_capacity * moe_tile_tokens]: path index per sorted row, -1 for padding
    int* tile_expert;     // [tile_capacity]: expert of each tile, -1 past the last used tile
    int* path_position;   // [paths]: sorted row of every path
    int tile_capacity;
    int paths;

    int sorted_rows() const { return tile_capacity * moe_tile_tokens; }
};

inline int moe_tile_capacity(int paths, int experts) {
    return (paths + moe_tile_tokens - 1) / moe_tile_tokens + experts * moe_group_tiles;
}

// One work-group sorts the paths of up to 1,024 experts. `expert_ids` holds one expert per path.
sycl::event moe_route_plan(sycl::queue& queue, const int* expert_ids, int paths, int experts,
                           MoeRoutePlan plan, const sycl::event& dependency = {});

// Copies the A8 rows of every sorted path from the token-level operands (`paths_per_token` consecutive paths
// share one token row). The destination must hold plan.sorted_rows() rows.
sycl::event moe_gather_a8(sycl::queue& queue, ProtectedA8Input source, int width, int paths_per_token,
                          MoeRoutePlan plan, ProtectedA8Workspace destination,
                          const sycl::event& dependency = {});

// SwiGLU over sorted [gate | up] projections of `mid` columns each, optional signed H512 rotation, and
// protected A8 quantisation, one sorted row at a time. `mid` is 512.
sycl::event moe_swiglu_quantize(sycl::queue& queue, const std::uint16_t* gate_up, int mid,
                                const std::int8_t* signs, MoeRoutePlan plan,
                                ProtectedA8Workspace destination, const sycl::event& dependency = {});
// The same rotation and quantisation of activations that were already combined (moe_gemm_lanes_swiglu): `activated` is
// [sorted row][mid] BF16.
sycl::event moe_swiglu_quantize_mid(sycl::queue& queue, const std::uint16_t* activated, int mid,
                                    const std::int8_t* signs, MoeRoutePlan plan,
                                    ProtectedA8Workspace destination, const sycl::event& dependency = {});

// Words of the decode table that `moe_gemm` expects for an encoding (0 when unsupported).
int moe_table_words(PackedRowEncoding encoding);
sycl::event moe_build_table(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                            std::uint32_t* table, const sycl::event& dependency = {});

bool moe_gemm_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert,
                        const sycl::queue& queue);

// C[sorted row][rows_per_expert] = publish(sum_k A8[row][k] * W[expert(row)][n][k]). Rows of padding are not
// written. The bank holds all experts' rows consecutively (`rows_per_expert` each).
sycl::event moe_gemm(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                     const std::uint32_t* table, int rows_per_expert, ProtectedA8Input input,
                     MoeRoutePlan plan, std::uint16_t* output, const sycl::event& dependency = {});

// ---- lane-layout ESIMD GEMM (moe_prefill_esimd.cpp) ---------------------------------------------------------------------
// Same contract as moe_gemm, but the weights are first repacked once into a layout in which lane = weight row, and the
// codebook lives in a replicated SLM table (see the source for the layouts). SIQ300 (width 2048) and SIQ350/SIQ425
// (width 512) banks are supported; rows_per_expert must be a multiple of 32. Rows with protected-activation corrections
// are corrected after their BF16 rows were stored (one extra rounding on those rows).
bool moe_gemm_lanes_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert);
int moe_lane_table_words(PackedRowEncoding encoding);                                        // replicated codebook, dwords
std::int64_t moe_lane_packed_words(PackedRowEncoding encoding, int width, std::int64_t rows);  // repacked bank, dwords
sycl::event moe_build_lane_table(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                                 std::uint32_t* table, const sycl::event& dependency = {});
sycl::event moe_repack_lanes(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::int64_t rows,
                             std::uint32_t* packed, const sycl::event& dependency = {});
// One expert part in checkpoint layout: `codes` rows of `row_stride` bytes (SQ4: 18-byte blocks of 16 code and 2 state
// bytes) and one BF16 scale per row. A bank of `parts` parts per expert stacks them, so gate/up is [gate rows | up rows].
struct LaneSource { std::uint64_t codes, scales; };
// Lane layout and per-expert scales of one bank from checkpoint-layout sources, `sources[expert * parts + part]` (device).
// `scales` receives [expert][rows_per_expert] BF16. The resident slots and the RAM-miss bank of a layer can both be sources.
sycl::event moe_repack_lanes_sources(sycl::queue& queue, PackedRowEncoding encoding, int width, int experts, int rows_per_expert,
                                     int parts, std::size_t row_stride, const LaneSource* sources, const std::int8_t* book,
                                     std::uint32_t* packed, std::uint16_t* scales, const sycl::event& dependency = {});
// D72: `sources` (device, `[expert * parts + part]`, LaneSource of the part's first lane block and its BF16 row scales) replaces
// `packed` and `bank.scales`: the experts may sit anywhere, resident slots and a layer's staged misses alike. Without it the
// experts are one contiguous bank.
sycl::event moe_gemm_lanes(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                           const std::uint32_t* packed, const std::uint32_t* table, int rows_per_expert,
                           ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* output,
                           const sycl::event& dependency = {}, const LaneSource* sources = nullptr, int parts = 1);

// Down projection of an SIQ350/SIQ425 bank with the expert reduction in the epilogue: instead of sorted bf16 rows, every row is
// scaled by its router coefficient (`coefficients[path]`, both BF16-rounded) and added with fp32 atomics to
// accumulator[token = path / 8][rows_per_expert], which must be zero on entry (the finalizing kernel clears it again).
bool moe_gemm_lanes_scatter_supported(PackedRowView bank, PackedRowEncoding encoding, int rows_per_expert);
sycl::event moe_gemm_lanes_scatter(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                                   const std::uint32_t* packed, const std::uint32_t* table, int rows_per_expert,
                                   ProtectedA8Input input, MoeRoutePlan plan, const float* coefficients, float* accumulator,
                                   const sycl::event& dependency = {}, const LaneSource* sources = nullptr, int parts = 1);

// Gate/up projection of an SIQ300 bank ([gate: mid rows][up: mid rows] per expert, mid = 512) with the SwiGLU finished in the
// epilogue: mid_output[sorted row][mid] = bf16(bf16(g * sigmoid(g)) * u) with g, u the BF16 gate and up projections. Feed it
// to moe_swiglu_quantize_mid. Protected-activation corrections are applied to the sums before the activation.
bool moe_gemm_lanes_swiglu_supported(PackedRowView bank, PackedRowEncoding encoding, int mid);
// D67: with `up_packed` the gate and up banks are separate stores of 32 blocks per expert each (`packed` = the gate bank,
// `bank.scales` its [expert][mid] scales, `up_scales` the up bank's), the layout the engine's expert tensors keep.
sycl::event moe_gemm_lanes_swiglu(sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
                                  const std::uint32_t* packed, const std::uint32_t* table, int mid,
                                  ProtectedA8Input input, MoeRoutePlan plan, std::uint16_t* mid_output,
                                  const sycl::event& dependency = {}, const std::uint32_t* up_packed = nullptr,
                                  const std::uint16_t* up_scales = nullptr, const LaneSource* sources = nullptr);

}  // namespace shifter_native::ops::sycl_backend
