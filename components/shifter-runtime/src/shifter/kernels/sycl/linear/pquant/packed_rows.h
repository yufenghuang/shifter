#pragma once

#include "shifter/native/include/shifter_native/ops/packed_row_encoding.h"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace shifter_native::ops::sycl_backend {

struct PackedRowView {
    const std::uint8_t* codes;
    const std::uint8_t* groups;
    const std::uint16_t* scales;
    const std::int8_t* signs;
    const std::int8_t* first_book;
    const std::int8_t* second_book;
    int width;
    bool tiled;
    // Optional decode accelerator owned by the caller; see expert_decode.h.
    const std::uint32_t* table = nullptr;
    // SQ4/5/6 rows stored as the GGUF block layout: per 32 columns the code bytes, then their two group-state bytes
    // (`codes` and `groups` both point at the row-major blocks). The single-pass A16 projection,
    // materialize_packed_rows and the dense operand repack read it.
    bool interleaved = false;
};

// All pointers refer to storage accessible in the queue's context. The caller
// owns the input and output allocations until the returned event completes.
// Tiled banks use complete 16x128 tiles. Rotated rows use 512-column blocks.
sycl::event materialize_packed_rows(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
    int first, int count, std::uint16_t* output, const sycl::event& dependency = {},
    std::int16_t* decoded_codes = nullptr);

// One row of an untiled, unrotated bank as BF16, like materialize_packed_rows with count 1, where the row is
// `map ? map[index[0]] : index[0]` with both read on the device (a negative index selects row 0). A chain of dependent
// decode steps then needs no host round trip. `code_row_bytes` and `group_row_bytes` are the row strides of the
// bank's codes and group states (the latter is ignored by encodings without groups).
sycl::event materialize_indexed_packed_row(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::size_t code_row_bytes,
    std::size_t group_row_bytes, const int* index, const std::int32_t* map, std::uint16_t* output,
    const sycl::event& dependency = {});

// Rows `ids[0..count)` (device values, negative selects row 0) of an untiled, unrotated bank as BF16 [count][width], decoded exactly
// like materialize_packed_rows. A prefill window then gathers its token embeddings from a resident table in one launch.
sycl::event materialize_gathered_packed_rows(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, std::size_t code_row_bytes,
    std::size_t group_row_bytes, const int* ids, int count, std::uint16_t* output,
    const sycl::event& dependency = {});

// Expand SQ4/SQ5/SQ6 rows to their exact signed INT8 effective weights, laid out like SQ8
// rows (row scales unchanged). Resident banks use this so the single-byte projection kernels apply.
sycl::event expand_packed_rows_to_int8(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int rows,
    std::int8_t* output, const sycl::event& dependency = {});

// Prepare BF16 source rows for the packed A16 product. H512 output stays in
// FP32 for this numerical path.
sycl::event prepare_packed_a16(
    sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs,
    int paths, int width, float* prepared, const sycl::event& dependency = {}, bool round_bf16 = false);
// The same transform rounded directly to BF16 for paths whose consumer requires it.
sycl::event prepare_packed_a16_bf16(
    sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs,
    int paths, int width, std::uint16_t* prepared, const sycl::event& dependency = {});

// Output is [path, row]. With expert IDs, each path selects one bank of
// rows_per_expert contiguous logical rows. Indices must be valid for the bank.
// Broadcast input uses one prepared activation row for every path.
// input_repeat lets consecutive paths share one prepared activation row.
// A nonzero output_stride gives the distance between output paths for a tiled read.
sycl::event project_packed_a16(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, const float* prepared,
    int first, int rows, int paths, std::uint16_t* output, const sycl::event& dependency = {},
    const int* experts = nullptr, int rows_per_expert = 0, bool broadcast_input = false,
    int output_stride = 0, int input_repeat = 1, bool fused_swiglu = false);

// Two independent matrices of the same SQ encoding share prepared token rows. This preserves the
// A16 projection's ordered 32-logical-lane reduction for windows up to four.
sycl::event project_packed_pair_a16(
    sycl::queue& queue, PackedRowView first, PackedRowView second, PackedRowEncoding encoding, const float* prepared,
    int paths, int first_rows, int second_rows, std::uint16_t* first_output,
    std::uint16_t* second_output, const sycl::event& dependency = {},
    const std::uint16_t* control_first = nullptr, const std::uint16_t* control_second = nullptr,
    int control_rows = 0, float* control_first_output = nullptr, float* control_second_output = nullptr);

struct ProtectedA8Input {
    const std::int8_t* codes;
    const float* scales;
    const int* correction_counts;
    const int* correction_columns;
    const float* correction_values;
    int tokens;
    int correction_stride;
};

inline constexpr int protected_a8_correction_slots = 32;

struct ProtectedA8Workspace {
    std::int8_t* codes;
    float* scales;
    int* correction_counts;
    int* correction_columns;
    float* correction_values;
    std::uint16_t* rotated;
    // The caller reads `rotated` (the BF16 rotated activations) after the preparation. Otherwise the buffer is only
    // scratch of the general kernels and the ESIMD preparation, which keeps the rotated row in registers, leaves it
    // unwritten.
    bool keep_rotated = false;

    ProtectedA8Input operands(int tokens) const {
        return {codes, scales, correction_counts, correction_columns, correction_values,
                tokens, protected_a8_correction_slots};
    }
};

// Prepare one input domain from token-major, finite BF16 values. Optional
// signs select the signed H512 transform, which rounds to BF16 before input
// scaling. The caller supplies tokens * width rotated elements only in that
// case. Each correction array has 32 slots per token.
sycl::event prepare_protected_a8(
    sycl::queue& queue, const std::uint16_t* input, const std::uint16_t* input_scales,
    const std::int8_t* signs, int tokens, int width, ProtectedA8Workspace workspace,
    const sycl::event& dependency = {});

// ESIMD form of prepare_protected_a8 for rotated input domains of width 512, 2048 or 4096 and at least 64 tokens: one
// hardware thread per token rotates, measures and quantizes the row in registers (no rotated copy in memory). The
// results are the same values as the general kernel's (energies are summed in a different order, which only matters
// to rows with a value within a rounding error of the outlier threshold).
bool prepare_protected_a8_esimd_supported(const sycl::queue& queue, int tokens, int width, const std::int8_t* signs,
                                          const std::uint16_t* input_scales);
sycl::event prepare_protected_a8_esimd(
    sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens, int width,
    ProtectedA8Workspace workspace, const sycl::event& dependency = {});

// The output normalization of the gated delta rule folded into the preparation: the rows to rotate and quantize are
//     bf16(readout * (1 / sqrt(mean(readout^2) + epsilon)) * gain * sigmoid(gate))
// with the mean taken over every group of 128 columns (one value head), `gate` laid out like `readout` and `gain`
// holding the 128 BF16 gains. This is what the separate normalization kernel computed, without writing the rows
// and reading them back.
struct GatedGroupNorm {
    const std::uint16_t* gate;
    const std::uint16_t* gain;
    float epsilon;
};
bool prepare_protected_a8_gated_supported(const sycl::queue& queue, int tokens, int width, const std::int8_t* signs);
sycl::event prepare_protected_a8_gated(
    sycl::queue& queue, const std::uint16_t* readout, GatedGroupNorm group_norm, const std::int8_t* signs, int tokens,
    int width, ProtectedA8Workspace workspace, const sycl::event& dependency = {});

// The same rows for banks that take BF16 activations (SQ9: rotated; plain BF16: `signs` null), without quantizing them.
sycl::event prepare_bf16_rows(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens, int width, std::uint16_t* output,
                              const GatedGroupNorm* gated = nullptr, const sycl::event& dependency = {});

// Project already prepared protected A8 tokens onto a packed bank. The bank
// and activations must already be in their common execution basis. Correction
// arrays are token-major, contain valid columns, and have at most stride entries
// per token. The output is token-major BF16. An optional buffer records the
// exact INT32 products for callers validating the numerical binding.
sycl::event project_protected_a8(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
    int first, int rows, ProtectedA8Input input, std::uint16_t* output,
    const sycl::event& dependency = {}, std::int32_t* products = nullptr);

// Explicit XMX binding. The caller selects this for a device qualified for
// signed 8x16x32 INT8 joint_matrix with a 16-lane subgroup.
sycl::event project_protected_a8_xmx(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding,
    int first, int rows, ProtectedA8Input input, std::uint16_t* output,
    const sycl::event& dependency = {}, std::int32_t* products = nullptr);

// The caller supplies bank_count * rows * bank.width bytes and retains the
// buffer until all projections complete. Banks are consecutive row slices.
// Optional tile_banks contains one valid bank index per eight input tokens.
// This path consumes complete 8x16x32 tiles.
sycl::event repack_protected_a8_xmx(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int rows, std::int8_t* packed, const sycl::event& dependency = {}, int bank_count = 1,
    const int* source_banks = nullptr);
sycl::event project_prepacked_protected_a8_xmx(
    sycl::queue& queue, PackedRowView bank, PackedRowEncoding encoding, int first,
    int rows, const std::int8_t* packed, ProtectedA8Input input, std::uint16_t* output,
    const sycl::event& dependency = {}, std::int32_t* products = nullptr,
    const int* tile_banks = nullptr, const int* source_banks = nullptr, bool packed_source_banks = false);

// ESIMD INT8 DPAS projection onto a VNNI-repacked bank (see dense_a8_esimd.cpp); `packed` holds the rows [first, first + rows).
// Needs rows % 32 == 0 and width % 64 == 0; the output is token-major BF16 [tokens][rows].
bool project_dense_a8_esimd_supported(PackedRowView bank, int rows, int tokens);
// Split-K INT8 product of row-major A8 codes [tokens_padded][width] with a bank in the VNNI layout [width / 4][rows][4]: int32 partial sums
// [split][tokens_padded][rows] (ESIMD DPAS, the same operand streaming as the dense projection).
bool project_int8_partials_esimd_supported(int tokens_padded, int width, int rows, int splits);
sycl::event project_int8_partials_esimd(sycl::queue& queue, const std::int8_t* codes, const std::int8_t* vnni, int tokens_padded, int width,
                                        int rows, int splits, std::int32_t* partials, const sycl::event& dependency = {});
sycl::event project_dense_a8_esimd(sycl::queue& queue, PackedRowView bank, int first, int rows, const std::int8_t* packed,
                                   ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency = {});

// Gate and up banks of one expert ([rows][width] each, both in the VNNI layout [width / 4][rows][4], rows % 16 == 0) against the same
// protected A8 activations, with the SwiGLU in the epilogue: output[tokens][rows] = bf16(bf16(g * sigmoid(g)) * u) for g = bf16(gate
// projection), u = bf16(up projection).
bool project_dense_a8_swiglu_esimd_supported(PackedRowView gate, PackedRowView up, int rows, int tokens);
// The same two projections over row-major SQ8, SQ6, SQ5 or SQ4 rows read in place (no VNNI copy of the bank). For the plain projection, bank rows
// [begin[i], begin[i + 1]) start at source[i] (one segment for a contiguous bank); every segment starts 64-byte aligned on a 32-row
// boundary. The SwiGLU pair needs both banks contiguous and 64-byte aligned.
struct DenseRowSegments {
    static constexpr int max_segments = 40;
    const std::uint8_t* source[max_segments]{};
    int begin[max_segments + 1]{};
    int count = 0;
};
// Packed rows of any row-major SQ format ([rows][width / 32 blocks]; SQ4, SQ5, SQ6: 32 codes, then two state bytes; SQ8: bytes; SQ9: 36
// bytes) to the operand tiles of the matrix units: signed bytes [width / 4][rows][4], or for SQ9 BF16 pairs [width / 2][rows][2] (its
// nine-bit values are exact there). The rows [first, first + rows) come from segments like those below. A transient of one projection:
// the packed rows stay the only resident copy.
struct DenseRowSegments;
int dense_row_bytes(PackedRowEncoding encoding, int width);       // 0: not a format of this kernel
bool repack_dense_rows_supported(PackedRowEncoding encoding, int width, int first, int rows, const DenseRowSegments& segments);
sycl::event repack_dense_rows(sycl::queue& queue, PackedRowEncoding encoding, int width, int first, int rows,
                              const DenseRowSegments& segments, void* packed, const sycl::event& dependency = {});
// Row-major BF16 rows (width a multiple of 256) to the operand tiles of project_bf16_esimd, as repack_dense_rows makes them from SQ9.
bool repack_bf16_rows_supported(int width, int rows, const DenseRowSegments& segments);
sycl::event repack_bf16_rows(sycl::queue& queue, int width, int rows, const DenseRowSegments& segments, void* packed, const sycl::event& dependency = {});
bool project_dense_a8_esimd_rows_supported(PackedRowEncoding encoding, PackedRowView bank, int first, int rows, int tokens, const DenseRowSegments& segments);
sycl::event project_dense_a8_esimd_rows(sycl::queue& queue, PackedRowEncoding encoding, PackedRowView bank, int first, int rows, const DenseRowSegments& segments,
                                        ProtectedA8Input input, std::uint16_t* output, const sycl::event& dependency = {});
bool project_dense_a8_swiglu_esimd_rows_supported(PackedRowEncoding encoding, PackedRowView gate, PackedRowView up, int rows, int tokens);
sycl::event project_dense_a8_swiglu_esimd_rows(sycl::queue& queue, PackedRowEncoding encoding, PackedRowView gate, PackedRowView up, int rows, ProtectedA8Input input,
                                               std::uint16_t* output, const sycl::event& dependency = {});
sycl::event project_dense_a8_swiglu_esimd(sycl::queue& queue, PackedRowView gate, PackedRowView up, int rows, const std::int8_t* gate_packed,
                                          const std::int8_t* up_packed, ProtectedA8Input input, std::uint16_t* output,
                                          const sycl::event& dependency = {});

// ESIMD BF16 DPAS projection (dense_a8_esimd.cpp): output[tokens][stride] = input[tokens][width] x W^T with FP32 accumulation in ascending
// 16-column steps, W in the VNNI layout [width / 2][rows][2] that repack_bf16_vnni builds from row-major weights [rows][width]. Needs
// rows % 32 == 0 (pad the weights with zero rows), width % 32 == 0 and stride % 8 == 0; the output is BF16 or FP32.
bool project_bf16_esimd_supported(int tokens, int width, int rows, int stride);
sycl::event repack_bf16_vnni(sycl::queue& queue, const std::uint16_t* weights, int rows, int width, std::uint32_t* packed,
                             const sycl::event& dependency = {});

// The same product with x / 4 * sigmoid(x / 4) of its BF16 results in the epilogue, output tile-major [token block of 32][row / 16][token][16].
sycl::event project_bf16_quarter_silu(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                                      int rows, std::uint16_t* output, const std::uint16_t* row_scales = nullptr, const sycl::event& dependency = {});

// Diagnostic (SHIFTER_B70_GDN_OOO_PROBE=2): an independent ESIMD copy kernel from the large-register translation unit.
sycl::event probe_copy_esimd(sycl::queue& queue, const std::uint32_t* source, std::uint32_t* target, std::size_t words,
                             const sycl::event& dependency);
sycl::event project_bf16_esimd(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                               int rows, int stride, std::uint16_t* output, const sycl::event& dependency = {},
                               const std::uint16_t* row_scales = nullptr);   // BF16, applied to the FP32 sums (SQ9 tiles)
sycl::event project_bf16_esimd(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                               int rows, int stride, float* output, const sycl::event& dependency = {});

// The two skinny control matrices of a gated delta layer ([rows_each = 32][width] each) in one VNNI bank [width / 2][64][2] (first matrix
// in rows 0..31): input[tokens][width] x W^T with FP32 accumulation, rows 0..31 into `first_output[tokens][32]` and rows 32..63 into
// `second_output[tokens][32]`. The reduction is split over eight threads per 16 tokens (width % 256 == 0); partial sums are added in a
// fixed order.
bool project_bf16_pair_esimd_supported(int tokens, int width, int rows_each);
sycl::event project_bf16_pair_esimd(sycl::queue& queue, const std::uint16_t* input, const std::uint32_t* weights, int tokens, int width,
                                    int rows_each, float* first_output, float* second_output, const sycl::event& dependency = {});

}  // namespace shifter_native::ops::sycl_backend
