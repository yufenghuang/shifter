#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/linear/pquant/materialize.h"

namespace shifter_native::ops {

struct ProjectionReadAhead {
    const std::uint8_t* codes[3]{};
    std::size_t bytes[3]{};
};

struct PackedHcRead {
    PackedRows down, inject, up;
    const float* norm;
    void* residual;
    const void* previous;
    const void* previous_gates;
    void* normalized;
    float* rotated;
    void* low_rank;
    void* injection;
    void* output;
    float epsilon;
    // Rotated stream vectors for the multi-column chain (columns x 4 streams x 2048 floats).
    float* rotation = nullptr;
    ProjectionReadAhead read_ahead{};
    // Encoding of the three banks. SQ9 and BF16 have only the multi-column chain; SQ9 needs `rotation`.
    PackedRowEncoding encoding = PackedRowEncoding::SQ8;
    // 0: the up-mix runs one CTA per eight features; 2 or 4: one CTA per 16 or 32 features (fewer CTAs, all resident beside the down kernel).
    int up_groups = 0;
};

// Single-token, four-stream SQ8/H512 read with width 2048 and rank 256.
// Windows of at most this many columns run the fused per-column decode kernels; wider windows need
// PackedHcRead::rotation (columns x 8192 floats of scratch) for the multi-column chain.
inline constexpr int kPackedHcFusedColumns = 8;

// The multi-column pipeline (any window width); packed_hc_norm_rotate and packed_hc_up_mix read one column.
bool supports_packed_hc_pipeline(const DeviceCapabilities&);
// packed_hc_norm_rotate, project_packed_a16_set and packed_hc_up_mix each process one column.
inline bool supports_packed_hc_stages(int columns) { return columns == 1; }
inline bool supports_sq8_hc_up_mix(const DeviceCapabilities& device, int streams, int width,
                                  int rank, int rows, bool rotated) {
    return device.capability >= 80 && streams == 4 && width == 2048 && rank == 256 &&
           rows == streams * width && !rotated;
}

hipError_t packed_hc_norm_rotate(PackedHcRead args, hipStream_t stream);

// `fused_wide` keeps windows of up to eight columns on the fused per-column kernels: the arithmetic of a
// single token, at a higher cost than the INT8 chain.
hipError_t packed_hc_pipelined(PackedHcRead args, hipStream_t stream, int columns = 1, bool fused_wide = false,
                                bool chain = false);

hipError_t packed_hc_up_mix(PackedRows weights, const void* low_rank, const void* normalized,
                             void* output, hipStream_t stream);

} // namespace shifter_native::ops
