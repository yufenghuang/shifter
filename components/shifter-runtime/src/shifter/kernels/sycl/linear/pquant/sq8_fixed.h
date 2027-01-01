#pragma once

#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <cstdint>

namespace shifter_native::ops::sycl_backend {

// Decode-time projection of SQ8 rows (int8 weights) for windows of up to four tokens.
//
// The activations are rotated (sign vector + H512, exactly like the A16 path) and then held as 16-bit fixed-point
// codes with one scale per token, split into a high and a low int8 plane so that every weight quad costs two dp4a
// instructions per token:  code = 256 * hi + lo,  hi in [-127, 127], lo in [-128, 127].  The int32 accumulation is exact
// and independent of the window size, and the 16-bit grid is much finer than the BF16 rounding of the A16 path.
//
// Plane layout, per token: [width / 16][32] bytes, the 16 high bytes and then the 16 low bytes of 16 consecutive
// columns. scales[token] is the value of one code step (zero activations get a scale of 1).
constexpr int fixed_activation_max_tokens = 4;

inline std::size_t fixed_activation_plane_bytes(int tokens, int width) { return std::size_t(tokens) * width * 2; }

// Rotates BF16 rows (`signs` may be null for rows that are not rotated) and quantizes them. width % 512 == 0, width <= 4096.
sycl::event prepare_fixed_activation(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens,
                                     int width, std::uint8_t* planes, float* scales, const sycl::event& dependency = {});

// One SQ8 matrix of an output group: rows are streamed from `codes` ([rows][width] int8, untiled) and scaled by the
// per-row BF16 `scales`. output[token * stride + row] = BF16(dot * activation scale * row scale).
struct FixedRows {
    const std::int8_t* codes = nullptr;
    const std::uint16_t* scales = nullptr;
    std::uint16_t* output = nullptr;
    int rows = 0;
    int stride = 0;
};

// One launch for up to three matrices of the same width that share the activations (query / key / value).
// width is 512, 2048 or 4096; every matrix has an even number of rows.
sycl::event project_sq8_fixed(sycl::queue& queue, const FixedRows& first, const FixedRows& second, const FixedRows& third,
                              const std::uint8_t* planes, const float* scales, int tokens, int width,
                              const sycl::event& dependency = {});

inline sycl::event project_sq8_fixed(sycl::queue& queue, const FixedRows& first, const std::uint8_t* planes,
                                     const float* scales, int tokens, int width, const sycl::event& dependency = {}) {
    return project_sq8_fixed(queue, first, FixedRows{}, FixedRows{}, planes, scales, tokens, width, dependency);
}

}  // namespace shifter_native::ops::sycl_backend
