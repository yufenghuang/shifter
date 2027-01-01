#pragma once

#include "shifter/kernels/sycl/common/prefetch.h"
#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <cstdint>

namespace shifter_native::models::qwen4_moe::sycl_backend {

struct StreamShape {
    int tokens, streams, width;
};

// Full-width buffers are [token, stream, channel]. Values and outputs with
// one stream are [token, channel], and injection gates are [token, stream].
// The caller owns queue-accessible storage and passes its producer event.
sycl::event expand_streams(sycl::queue& queue, StreamShape shape, const std::uint16_t* embedding,
                           std::uint16_t* residual, const sycl::event& dependency = {});
// Start the trunk from a batch of packed token rows staged in token order.
sycl::event load_residual(sycl::queue& queue, StreamShape shape, ops::sycl_backend::PackedRowView rows,
                          ops::PackedRowEncoding encoding, std::uint16_t* embedding,
                          std::uint16_t* residual, const sycl::event& dependency = {});
sycl::event inject_streams(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
                           const std::uint16_t* value, const std::uint16_t* gates,
                           const sycl::event& dependency = {});
// Gain is [stream, channel] in centered form, as supplied by the Qwen4 loader.
sycl::event normalize_streams(sycl::queue& queue, StreamShape shape, const std::uint16_t* residual,
                              const float* gain, float epsilon, std::uint16_t* normalized,
                              const sycl::event& dependency = {});
sycl::event inject_and_normalize_streams(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
                              const std::uint16_t* value, const std::uint16_t* gates,
                              const float* gain, float epsilon, std::uint16_t* normalized,
                              const sycl::event& dependency = {});
// Normalizes the streams (optionally injecting a block update first) and also emits the signed H512 rotation of the
// normalized values as BF16, saving a separate rotation kernel. Streams must be 4 and the stream width 2,048.
sycl::event normalize_rotate_streams(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
                              const std::uint16_t* inject_value, const std::uint16_t* inject_gates,
                              const float* gain, float epsilon, const std::int8_t* signs,
                              std::uint16_t* normalized, std::uint16_t* rotated, const sycl::event& dependency = {},
                              const ops::sycl_backend::PrefetchJob& prefetch = {});
// One persistent kernel for a decode-time mixer: normalize (optionally injecting first) and rotate, project the
// inject/down controls, then the up projection and stream mix. `counters` is a 3-word zero-initialized device buffer.
// `rotated` and `normalized` are scratch/outputs as in normalize_rotate_streams; `inject` and `low_rank` receive the
// control projections ([token][streams] and [token][rank], BF16); `output` is the mixed [token][width] BF16.
sycl::event mix_decode_fused(sycl::queue& queue, StreamShape shape, std::uint16_t* residual,
    const std::uint16_t* inject_value, const std::uint16_t* inject_gates, const float* gain, float epsilon,
    ops::sycl_backend::PackedRowView inject_weights, ops::sycl_backend::PackedRowView down_weights,
    ops::sycl_backend::PackedRowView up_weights, int rank, std::uint16_t* normalized, float* rotated,
    std::uint16_t* inject, std::uint16_t* low_rank, std::uint16_t* output, std::uint32_t* counters,
    const sycl::event& dependency = {});
sycl::event activate_hc_down(sycl::queue& queue, std::uint16_t* projected, std::size_t count,
                            int streams, const sycl::event& dependency = {});
sycl::event project_sq8_mix_controls(sycl::queue& queue, ops::sycl_backend::PackedRowView first,
    ops::sycl_backend::PackedRowView second, const float* prepared, int tokens, int first_rows,
    int second_rows, int streams, std::uint16_t* first_output, std::uint16_t* second_output,
    const sycl::event& dependency = {});

// Joined SQ8 controls for the decode mixer over BF16 rotated activations (width 8,192, even row counts, up to four
// tokens): the first matrix is the stream-injection projection, the second the down projection with the HC activation.
sycl::event project_sq8_mix_controls_bf16(sycl::queue& queue, ops::sycl_backend::PackedRowView first,
    ops::sycl_backend::PackedRowView second, const std::uint16_t* rotated, int tokens, int first_rows,
    int second_rows, int streams, std::uint16_t* first_output, std::uint16_t* second_output,
    const sycl::event& dependency = {}, const ops::sycl_backend::PrefetchJob& prefetch = {});

sycl::event mix_streams(sycl::queue& queue, StreamShape shape, const std::uint16_t* normalized,
                        const std::uint16_t* logits, std::uint16_t* output,
                        const sycl::event& dependency = {});
// Fused 256-wide untiled SQ8 up projection and stream mix with the same A16 reduction order.
sycl::event mix_sq8_up(sycl::queue& queue, StreamShape shape, const std::uint16_t* normalized,
                       const std::uint16_t* low_rank, ops::sycl_backend::PackedRowView weights,
                       std::uint16_t* output, const sycl::event& dependency = {},
                       const ops::sycl_backend::PrefetchJob& prefetch = {});

// MTP combines a normalized token embedding with a normalized trunk tap.
sycl::event normalize_mtp_input(sycl::queue& queue, const std::uint16_t* input,
                                const std::uint16_t* gain, int rows, int width, float epsilon,
                                std::uint16_t* output, const sycl::event& dependency = {});
sycl::event add_mtp_embedding(sycl::queue& queue, StreamShape shape, const std::uint16_t* embedding,
                              std::uint16_t* streams, const sycl::event& dependency = {});

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
