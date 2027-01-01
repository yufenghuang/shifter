#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include "shifter/recipes/types/cuda/native/core/device_capabilities.h"

namespace shifter_native::ops {

// SQ values are bits per weight; SIQ (codebook) values are bits per 4 weights.
enum class PackedRowEncoding : int { SQ4 = 4, SQ5 = 5, SQ6 = 6, SQ8 = 8, SQ9 = 9, SIQ300 = 12, SIQ350 = 14, BF16 = 16, SIQ425 = 17 };

#if defined(__CUDACC__)
#define SHIFTER_ENCODING_FN __host__ __device__
#else
#define SHIFTER_ENCODING_FN
#endif
// SIQ banks index codebooks: SIQ4.25 two signed pair books (256 and 512 entries), SIQ3.00 and
// SIQ3.50 one book of 4 INT8 magnitudes (256 or 1,024 entries) with 4 sign bits above the index.
SHIFTER_ENCODING_FN constexpr bool codebook_encoding(PackedRowEncoding e) {
    return e == PackedRowEncoding::SIQ300 || e == PackedRowEncoding::SIQ350 || e == PackedRowEncoding::SIQ425;
}
// Rows that kernels compute in floating point: SQ9 codes and plain BF16 values (no scales, no rotation).
SHIFTER_ENCODING_FN constexpr bool float_encoding(PackedRowEncoding e) {
    return e == PackedRowEncoding::SQ9 || e == PackedRowEncoding::BF16;
}
// Encodings with two state bits for every four weights. SQ8 and SQ9 are plain signed integers. SQ9 packs 32 values in
// 36 bytes, least significant bit first; every value is exact in BF16 and FP16, and no 8-bit operand holds it.
SHIFTER_ENCODING_FN constexpr bool grouped_encoding(PackedRowEncoding e) {
    return e == PackedRowEncoding::SQ4 || e == PackedRowEncoding::SQ5 || e == PackedRowEncoding::SQ6;
}
SHIFTER_ENCODING_FN constexpr int quad_bits(PackedRowEncoding e) { return codebook_encoding(e) ? int(e) : 4 * int(e); }
// Packed code bytes of `columns` weights (a multiple of 32 for SIQ, 8 for SQ).
SHIFTER_ENCODING_FN constexpr long long code_bytes(PackedRowEncoding e, long long columns) { return columns / 4 * quad_bits(e) / 8; }
SHIFTER_ENCODING_FN constexpr int magnitude_index_bits(PackedRowEncoding e) { return e == PackedRowEncoding::SIQ300 ? 8 : 10; }

struct PackedExpertSlots {
    const int* slots;
    const std::uint8_t* codes;
    const std::uint8_t* groups;
    const std::uint8_t* scales;
    long long code_stride, group_stride, scale_stride;
    const int* transient_slots = nullptr;
    const std::uint8_t* transient_codes = nullptr;
    const std::uint8_t* transient_groups = nullptr;
    const std::uint8_t* transient_scales = nullptr;
};

struct PackedRows {
    const std::uint8_t* codes;
    const std::uint8_t* groups;
    const void* scales;
    const std::int8_t* signs;
    const std::int8_t* first_book;
    const std::int8_t* second_book;
    int tile_columns = 0;
    // Optional placement for routed banks. Logical IDs still index router and grouping state.
    const PackedExpertSlots* expert_slots = nullptr;
};

#ifdef __CUDACC__
// Resolve one expert at the weight consumer. A miss that could not claim a slot
// keeps its original address, whose operands were filled by the staging fallback.
__device__ inline int resolve_packed_expert(PackedRows& bank, int expert) {
    if (!bank.expert_slots) return expert;
    const auto& layout = *bank.expert_slots;
    const int slot = layout.slots[expert];
    if (slot < 0) {
        if (!layout.transient_slots) return expert;
        const int transient = layout.transient_slots[expert];
        if (transient < 0) return expert;
        bank.codes = layout.transient_codes + transient * layout.code_stride;
        if (bank.groups) bank.groups = layout.transient_groups + transient * layout.group_stride;
        bank.scales = layout.transient_scales + transient * layout.scale_stride;
        return 0;
    }
    bank.codes = layout.codes + slot * layout.code_stride;
    if (bank.groups) bank.groups = layout.groups + slot * layout.group_stride;
    bank.scales = layout.scales + slot * layout.scale_stride;
    return 0;
}
#endif

bool prepare_packed_expert_layout(PackedRows&, PackedRowEncoding, int rows, int columns,
                                  cudaStream_t stream);

// BF16 router projection for width 2048: output[column][row] = bf16(sum_k input[column][k] * weights[row][k])
// with FP32 accumulation on tensor cores. Windows of 17..384 columns are far faster than the generic GEMM.
// `uniform` keeps one tensor-core schedule for one to sixteen columns, so a column's logits do not depend on the window.
cudaError_t router_logits_mma(const void* weights, const void* input, void* output, int rows,
                              int width, int columns, cudaStream_t stream, bool uniform = false);

cudaError_t materialize_packed_rows(PackedRows rows, PackedRowEncoding encoding, int width,
                                    int first, int count, void* output, cudaStream_t stream);

inline bool supports_sq8_narrow(const DeviceCapabilities& device, int width, int rows, bool rotated) {
    return device.capability >= 80 && rows >= 128 && rows % 16 == 0 &&
           (width % 512 == 0 || (width == 256 && !rotated));
}

inline bool supports_g4_sliced(const DeviceCapabilities& device, int width, int rows) {
    return device.capability >= 80 && width % 512 == 0 && rows % 16 == 0;
}

inline bool supports_g4_head(const DeviceCapabilities& device, int width, int rows, int columns) {
    return supports_g4_sliced(device, width, rows) && columns <= 32;
}

inline bool supports_sq8_head(const DeviceCapabilities& device, int width, int rows, int columns) {
    return device.capability >= 80 && width % 512 == 0 && rows % 128 == 0 && columns <= 32;
}

// BF16 weight rounding matches materialization. Scratch holds width / 512
// FP32 partials per output element for widths divisible by 512.
cudaError_t project_packed_sq8_narrow(PackedRows bank, const void* input, int width, int rows,
                                      int columns, int first, float* partial, void* output,
                                      cudaStream_t stream);

// Each route reads one expert. Adjacent groups of paths share an input column.
cudaError_t project_packed_routed_bf16(PackedRows bank, PackedRowEncoding format, const void* input,
                                      int width, int rows, const int* experts, int count, int paths,
                                      void* output, cudaStream_t stream);

cudaError_t materialize_packed_experts(PackedRows rows, PackedRowEncoding encoding, int width,
                                      int rows_per_expert, const int* experts, int count,
                                      void* output, cudaStream_t stream);

// An independent preparation may run while the router produces expert IDs.
enum class PackedA16Preparation { Serial, Independent, Dependent };

// Packed A16 dot products. The native integer alphabet remains in device memory.
cudaError_t prepare_packed_a16(const void* input, const std::int8_t* signs, float* output,
                               int width, int columns, cudaStream_t stream,
                               PackedA16Preparation preparation = PackedA16Preparation::Serial);
// Packed SQ6-G4A1S1 head, up to 32 FP32 H512 columns. Scratch holds two BF16 parts per input.
// Past four columns one CTA covers every column, so each head row is read once.
cudaError_t project_sq6_g4_head(PackedRows bank, const float* input, void* scratch,
                                int width, int rows, int columns, void* output, cudaStream_t stream, bool fp32 = false);
// Packed SQ4-G4A1S1 head, two to 32 FP32 H512 columns, with the same scratch.
cudaError_t project_sq4_g4_head(PackedRows bank, const float* input, void* scratch,
                                int width, int rows, int columns, void* output, cudaStream_t stream);
// Packed G4A1S1 head (SQ4 or SQ6) for up to 32 columns of several sequences. The FP32 H512
// input is rounded to BF16 (one part per column), so every head row is read once per call.
cudaError_t project_g4_head_rounded(PackedRows bank, int bits, const float* input, void* scratch,
                                    int width, int rows, int columns, void* output, cudaStream_t stream);
// Packed SQ8 head (row-major INT8 codes), up to 32 FP32 H512 columns, with the SQ6 head's
// schedules: two BF16 parts per column (one CTA covers every column past four), or with `rounded`
// one rounded part per column, for several sequences. `channel_scales` holds the row scales in the
// M128 channel layout of prepare_sq8_channel_metadata; rows is a multiple of 128.
cudaError_t project_sq8_head(PackedRows bank, const void* channel_scales, const float* input, void* scratch,
                             int width, int rows, int columns, void* output, cudaStream_t stream, bool rounded);
// FP32 columns rounded to BF16 (width x columns, column-major), the input of project_g4_rounded.
cudaError_t round_columns_bf16(const float* input, void* output, int width, int columns, cudaStream_t stream);
// Packed G4A1S1 bank (SQ4, SQ5 or SQ6; untiled, rows a multiple of 16, width of 512) for up to 32
// BF16 columns on the sliced MMA kernel, so every row is read once per call. Several banks can
// share one rounded input.
cudaError_t project_g4_rounded(PackedRows bank, int bits, const void* rounded, int width, int rows, int columns,
                               void* output, cudaStream_t stream);
// The same for chosen rows of a packed SQ4, SQ5, SQ6 or SQ8 bank: output row r is bank row row_map[r], or bank row 0 where the
// map is negative. Up to 32 columns; `rows` is a multiple of 16 and the bank is untiled.
[[nodiscard]] constexpr bool projects_mapped_rows(PackedRowEncoding encoding) {
    using E = PackedRowEncoding;
    return encoding == E::SQ4 || encoding == E::SQ5 || encoding == E::SQ6 || encoding == E::SQ8;
}
// The rows list[0 .. *count), read on the device, with the arithmetic of project_g4_rounded, each into its own place of `output` [columns][rows].
cudaError_t project_listed_rows(PackedRows bank, int bits, const std::int32_t* list, const std::int32_t* count, const void* rounded, int width,
                                int rows, int columns, void* output, cudaStream_t stream);
cudaError_t project_mapped_rows(PackedRows bank, PackedRowEncoding encoding, const std::int32_t* row_map, const void* rounded,
                                int width, int rows, int columns, void* output, cudaStream_t stream);
// Groups of four contiguous columns share each packed row; columns is two, three, or a multiple of four.
cudaError_t project_packed_a16_four(PackedRows, PackedRowEncoding, const float*, int width, int rows,
                                    int first, void* output, cudaStream_t stream, int columns = 4);
cudaError_t project_packed_a16(PackedRows bank, PackedRowEncoding encoding, const float* input,
                               int width, int rows, int first, int paths, const int* experts,
                               bool broadcast_input, void* output, cudaStream_t stream,
                               bool dependent = false);

[[nodiscard]] constexpr std::size_t packed_a8_bytes(int width, int columns) {
    // INT8 codes, per-column scales, and the up-to-32 protected values and indices.
    return std::size_t(columns) * (width + 264);
}
// A16 scratch optionally retains the input for sibling projections using floating-point arithmetic.
cudaError_t prepare_routed_swiglu_a8(const void* both, const std::int8_t* signs, void* scratch,
                                     int count, cudaStream_t stream,bool swiglu=true,bool fragment=false);
cudaError_t prepare_packed_a8(const void* input, const std::int8_t* signs, void* scratch_a8,
                              float* scratch_a16, int width, int columns, cudaStream_t stream,
                              bool fragment=false);
cudaError_t project_packed_a8(PackedRows bank, PackedRowEncoding encoding, const void* input_a8,
                               int width, int rows, int first, int paths, const int* experts,
                               bool broadcast_input, void* output, cudaStream_t stream);

// SQ8 up projection followed by the rounded sigmoid-weighted mean of four streams.
cudaError_t project_packed_a8_four_stream_mix(PackedRows bank, const void* input_a8, int rank, int width,
                                              const void* normalized, void* output, cudaStream_t stream);

cudaError_t project_packed_bf16_vector(PackedRows bank, PackedRowEncoding encoding, const void* input,
                                      int width, int rows, int first, void* output, cudaStream_t stream);

struct PackedProjectionSet {
    PackedRows bank[4];
    void* outputs[4];
    int rows[4];
    int count;
};
// Project 2–4 untiled G4 siblings of the same bit width with one rounded input.
cudaError_t project_g4_rounded_set(const PackedProjectionSet&, int bits, const void* rounded,
                                   int width, int columns, cudaStream_t stream);

// A nonzero scale applies scaled SiLU only to the first output, after BF16 rounding.
cudaError_t project_packed_a16_set(const PackedProjectionSet&, PackedRowEncoding, const float* input,
                                   int width, cudaStream_t stream, float first_silu_scale = 0.f);

cudaError_t project_packed_a8_set(const PackedProjectionSet&, PackedRowEncoding, const void* input,
                                  const float* unquantized, int width, cudaStream_t stream);

cudaError_t unpack_channel_rows(PackedRows weights, PackedRowEncoding encoding, int rows, int columns,
                                void* codes, cudaStream_t stream);

// M128 channel scales of an SQ8 bank and its BF16 sign transform; rows == 0 builds only the transform.
cudaError_t prepare_sq8_channel_metadata(PackedRows source, int rows, int columns,
                                         void* scales, void* signs, cudaStream_t stream);

} // namespace shifter_native::ops
