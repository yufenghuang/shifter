#pragma once

#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>

namespace shifter_native::models::qwen4_moe::sycl_backend {

// Prefill-time hyperconnection mixer for four 2,048-channel streams (full width 8,192) and a 256-wide low rank:
//
//   prepare   inject the previous block's update, normalize each stream, rotate (signed H512) and project the four
//             stream-injection gates, then quantize the rotated row to protected INT8 (outliers become corrections)
//   down      INT8 matrix product of the quantized rows with the rank-256 down bank, split over the reduction
//   activate  sum the partial products, apply the corrections and scale, HC activation, quantize for the up bank
//   up_mix    INT8 matrix product with the up bank (rows interleaved so one tile holds four streams of eight
//             channels), corrections and scale, sigmoid gate, and the mean over the streams
//
// All four stages run one work-item per element group with every intermediate in registers or local memory, so the
// only traffic is the residual, the normalized streams and the quantized rows.

inline constexpr int mixer_prefill_splits = 4;   // most split-K partials of the down product (the partial buffer is sized for this many)

// Split-K factor of the down product for a window of `tokens_padded` rows. Every extra split writes and re-reads a [token][256] int32
// partial (4 KB per token for four of them), which at windows of several thousand tokens costs more than the parallelism it buys:
// four splits fill the machine at 2,048 tokens (1,024 threads); from ~3,500 tokens two do (measured at 4,096 and 7,691 tokens:
// down + activate 174 -> 144 us and 339 -> 266 us; one split leaves the matrix units idle).
inline int mixer_prefill_splits_for(int tokens_padded) {
    if (const char* forced = std::getenv("SHIFTER_B70_MIXER_SPLITS")) {
        const int value = std::atoi(forced);
        if (value == 1 || value == 2 || value == 4) return value;
    }
    return tokens_padded >= 3584 ? 2 : 4;
}

struct MixerPrefillPrepare {
    std::uint16_t* residual;               // [token][4][2048]; updated in place when inject_value is set
    const std::uint16_t* inject_value;     // [token][2048] or null
    const std::uint16_t* inject_gates;     // [token][4] or null
    const float* gain;                     // [4][2048], centered form
    float epsilon;
    const std::int8_t* signs;              // [8192]
    const std::int8_t* inject_codes;       // [4][8192] SQ8 codes of the stream-injection bank
    const std::uint16_t* inject_scales;    // [4] row scales (BF16)
    std::uint16_t* normalized;             // [token][8192], or null (the up projection rebuilds it from `inverse_out`)
    float* inverse_out;                    // [token][4] inverse RMS of every stream row, or null
    std::uint16_t* inject_out;             // [token][4]
    shifter_native::ops::sycl_backend::ProtectedA8Workspace quantized;  // [token_padded][8192] codes etc.
    // Banks that take BF16 activations (SQ9, rotated; plain BF16, `signs` null) set these two instead of inject_codes and quantized:
    const std::uint16_t* inject_values = nullptr;   // [4][8192] BF16 weights, or the integer codes (exact) with inject_scales
    std::uint16_t* activations = nullptr;           // [token][8192] BF16 rows in the bank's basis
};

// Runs the ESIMD implementation (one four-thread work-group per token); setting SHIFTER_B70_MIXER_PREPARE_SIMT selects the
// reference sub-group implementation instead.
sycl::event mixer_prefill_prepare(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens,
                                  const sycl::event& dependency = {});
sycl::event mixer_prefill_prepare_esimd(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens,
                                        const sycl::event& dependency = {});
sycl::event mixer_prefill_prepare_simt(sycl::queue& queue, const MixerPrefillPrepare& operands, int tokens,
                                       const sycl::event& dependency = {});

// `vnni` is the bank in the matrix units' packed layout [width / 4][rows][4]; rows is a multiple of 32.
// Partial sums are int32 [split][token_padded][rows]; token_padded is a multiple of 32.
sycl::event mixer_prefill_down(sycl::queue& queue, const std::int8_t* codes, const std::int8_t* vnni, int tokens_padded,
                               int width, int rows, std::int32_t* partials, const sycl::event& dependency = {},
                               int splits = mixer_prefill_splits);

struct MixerPrefillActivate {
    const std::int32_t* partials;
    shifter_native::ops::sycl_backend::ProtectedA8Input input;   // corrections of the rotated row (tokens, stride)
    const std::int8_t* down_codes;                               // SQ8 down bank [rank][8192]
    const std::uint16_t* down_scales;                            // [rank] BF16
    int rank, width, tokens_padded;
    int splits = mixer_prefill_splits;                           // partial sums per output (as passed to mixer_prefill_down)
    std::uint16_t* low_rank;                                     // BF16 [token block of 32][rank / 16][32][16], activated
};

// Runs the ESIMD implementation (one thread per 8 tokens and 64 ranks, 2-D tiles of the partial products); setting
// SHIFTER_B70_MIXER_ACTIVATE_SIMT selects the work-group-per-token reference implementation instead, and
// SHIFTER_B70_MIXER_ACTIVATE_CHECK runs both and reports the differences of the low-rank block on stderr.
sycl::event mixer_prefill_activate(sycl::queue& queue, const MixerPrefillActivate& operands, int tokens,
                                   const sycl::event& dependency = {});
sycl::event mixer_prefill_activate_esimd(sycl::queue& queue, const MixerPrefillActivate& operands, int tokens,
                                         const sycl::event& dependency = {});
sycl::event mixer_prefill_activate_simt(sycl::queue& queue, const MixerPrefillActivate& operands, int tokens,
                                        const sycl::event& dependency = {});

// Expands a row-major SQ8 bank [channels * 4][width = 256] (stream-major rows) to BF16 in the matrix units' B layout,
// tile-major: [channel block of 16][width / 16][stream][8 k pairs][16 channels][2], one 2 KB tile per channel block and
// reduction step of 16.
sycl::event mixer_prefill_pack_up(sycl::queue& queue, const std::int8_t* codes, int channels, int width,
                                  std::uint16_t* packed, const sycl::event& dependency = {});
// The same from SQ9 rows (bits 9: the integer codes, exact in BF16) or plain BF16 rows (bits 16).
sycl::event mixer_prefill_pack_up_rows(sycl::queue& queue, const void* rows, int bits, int channels, int width,
                                       std::uint16_t* packed, const sycl::event& dependency = {});

struct MixerPrefillUp {
    const std::uint16_t* low_rank;                               // from mixer_prefill_activate (tile-major)
    const std::uint16_t* packed;                                 // from mixer_prefill_pack_up
    const std::uint16_t* scales;                                 // [4 * channels] BF16 row scales (original order), null for plain BF16
    const std::uint16_t* residual;                               // [token][4 * channels], after the preparation's update
    const float* inverse;                                        // [token][4] from MixerPrefillPrepare::inverse_out
    const float* gain;                                           // [4][channels], centered form (as in the preparation)
    std::uint16_t* output;                                       // [token][channels]
    int width, channels;                                         // low rank and channels per stream
};

// BF16 matrix product (fp32 accumulation, so no quantization of the low-rank activations) with the stream gate
// and mean fused into the epilogue; the normalized streams are rebuilt from the residual. `tokens_padded` is a
// multiple of 32.
sycl::event mixer_prefill_up_mix(sycl::queue& queue, const MixerPrefillUp& operands, int tokens, int tokens_padded,
                                 const sycl::event& dependency = {});

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
