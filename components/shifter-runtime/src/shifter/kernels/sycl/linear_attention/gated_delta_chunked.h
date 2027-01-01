#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace shifter_native::ops::sycl_backend {

// Chunked (WY form) evaluation of the gated delta rule for 128 x 128 heads on the matrix units, replacing the token
// by token recurrence for prefill windows. For a chunk of C tokens with log decays g, cumulative decay G, decay
// factors Gamma_i = exp(G_i), D_ij = exp(G_i - G_j) and keys k:
//
//   T      = (I + L)^-1,  L_ij = beta_i D_ij (k_i . k_j) for j < i        (unit lower triangular solve)
//   Vt     = T diag(beta) V,   Kt = T diag(beta Gamma) K                  (state independent)
//   U      = Vt - Kt S^T                                                  (innovation of every chunk token)
//   O      = scale (A U + diag(Gamma) Q S^T),  A_ij = D_ij (q_i . k_j) for j <= i
//   S'     = Gamma_C S + U^T diag(Gamma_C / Gamma_j) K
//
// Three kernels run per window: the convolution output is normalized and converted to FP16 (keys also stored
// transposed per chunk), the state independent terms of every (chunk, value head) are formed in parallel (the
// triangular solve and the products K K^T, Q K^T, T K), and one thread per (value head, 16 value rows) walks the
// chunks sequentially with its slice of the state held in FP16 registers in the B-operand layout of the matrix unit.
// All matrix products use FP16 inputs and FP32 accumulation; the state is rounded to FP16 after every chunk.
inline constexpr int gated_delta_chunk = 32;

struct GatedDeltaChunkedInput {
    const std::uint16_t* query;   // BF16 [token][qk head][128], convolution output (not normalized)
    const std::uint16_t* key;     // BF16 [token][qk head][128]
    const std::uint16_t* value;   // BF16 [token][value head][128]
    const float* log_decay;       // [token][value head]
    const float* beta;            // [token][value head]
    int tokens, qk_heads, value_heads;
    float output_scale;
    // Optional fused convolution: when `qkv` is set the query, key and value pointers above are not read; the kernel
    // applies the causal four-tap convolution and SiLU to the projected rows itself (it must run before the caller
    // replaces `history`). Channels are query | key | value, so a row has (2 qk heads + value heads) * 128 of them.
    const std::uint16_t* qkv = nullptr;       // BF16 [token][channel], projection output
    const std::uint16_t* history = nullptr;   // BF16 [3][channel], projected rows before the window (oldest first)
    const std::uint16_t* conv = nullptr;      // BF16 [4 taps][channel], oldest tap first
};

bool gated_delta_chunked_supported(const sycl::queue& queue, int tokens, int qk_heads, int value_heads, int key_width,
                                   int value_width);

// Device scratch needed by gated_delta_chunked for a window of `tokens`.
std::size_t gated_delta_chunked_scratch_bytes(int tokens, int qk_heads, int value_heads);

// Events of the four stages of the most recent call (normalize, values, prepare, walk), for profiling.
extern sycl::event g_stage_events[4];

// `state` is FP32 [value head][value channel][key channel] (read at the start, written back at the end); `output` is
// BF16 [token][value head][128] and holds output_scale * (S q) as in gated_delta_recurrence.
sycl::event gated_delta_chunked(sycl::queue& queue, const GatedDeltaChunkedInput& input, float* state,
                                std::uint16_t* output, void* scratch, const sycl::event& dependency = {});

}  // namespace shifter_native::ops::sycl_backend
