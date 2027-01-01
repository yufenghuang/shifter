#pragma once

#include "shifter/kernels/cuda/linear/pquant/materialize.h"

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
    // kPackedHcFlagBytes of zeros that packed_hc_a16_chain may use for hand-overs inside one kernel; it leaves zeros.
    // Launches that share them must not overlap.
    unsigned* flags = nullptr;
    // The output once more, for a projection that finishes the H512 rotation itself (Weight::half_rotated_input): times these signs
    // (BF16) and through the first five stages, FP32. SQ8 rows in the multi-column chain only.
    const void* half_signs = nullptr;
    float* half_rotated = nullptr;
};
inline constexpr std::size_t kPackedHcFlagBytes = 4096;

// Single-token, four-stream SQ8/H512 read with width 2048 and rank 256.
// Windows of at most this many columns run the fused per-column decode kernels; wider windows need
// PackedHcRead::rotation (columns x 8192 floats of scratch) for the multi-column chain.
inline constexpr int kPackedHcFusedColumns = 4;

// The multi-column pipeline (any window width); packed_hc_norm_rotate and packed_hc_up_mix read one column.
bool supports_packed_hc_pipeline(const DeviceCapabilities&);
// packed_hc_norm_rotate, project_packed_a16_set and packed_hc_up_mix each process one column.
inline bool supports_packed_hc_stages(int columns) { return columns == 1; }
inline bool supports_sq8_hc_up_mix(const DeviceCapabilities& device, int streams, int width,
                                  int rank, int rows, bool rotated) {
    return device.capability >= 80 && streams == 4 && width == 2048 && rank == 256 &&
           rows == streams * width && !rotated;
}

cudaError_t packed_hc_norm_rotate(PackedHcRead args, cudaStream_t stream);

// `fused_wide` keeps windows of up to eight columns on the fused per-column kernels: the arithmetic of a
// single token, at a higher cost than the INT8 chain.
cudaError_t packed_hc_pipelined(PackedHcRead args, cudaStream_t stream, int columns = 1, bool fused_wide = false,
                                bool chain = false);

// SQ8 mixers on BF16 activations, up to 32 columns: the tensor-core chain of the SQ9 rows, which reads each weight row once
// per eight columns. A column's operations do not depend on how many columns share the launch, and the down projection
// takes about 16 bits of the rotated activations, where the INT8 chain of packed_hc_pipelined quantizes the activations of
// both projections to INT8. Needs PackedHcRead::rotation, like that chain.
cudaError_t packed_hc_a16_chain(PackedHcRead args, cudaStream_t stream, int columns);

cudaError_t packed_hc_up_mix(PackedRows weights, const void* low_rank, const void* normalized,
                             void* output, cudaStream_t stream);

} // namespace shifter_native::ops
