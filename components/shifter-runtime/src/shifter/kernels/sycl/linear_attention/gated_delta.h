#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace shifter_native::ops::sycl_backend {

struct GatedDeltaInput {
    const std::uint16_t* query;
    const std::uint16_t* key;
    const std::uint16_t* value;
    const float* log_decay;
    const float* beta;
    int tokens, qk_heads, value_heads, key_width, value_width;
    float output_scale;
    bool normalize_qk;
};

// Optional FP32 scratch [token, Q/K head, key channel] for sharing
// normalization across value channels. Each plane has the extent of Q or K.
struct GatedDeltaWorkspace {
    float* normalized_query = nullptr;
    float* normalized_key = nullptr;
    // Optional post-token recurrence states: [token, value head, value channel, key channel].
    float* state_prefixes = nullptr;
};

// One contiguous sequence. Q/K are [token, qk head, key channel]. V and
// output are [token, value head, value channel]. Controls are per token and
// value head. The caller provides committed FP32 state in
// [value head, value channel, key channel] order and serializes its mutations.
sycl::event gated_delta_recurrence(sycl::queue& queue, GatedDeltaInput input, float* state,
                                   std::uint16_t* output, const sycl::event& dependency = {},
                                   GatedDeltaWorkspace work = {});

// Decode-window variant for 128 x 128 heads (up to 8 tokens): one work-group of 1,024 work-items owns a value head,
// keeps each row's state in registers across the window, and fuses the Q/K normalization, the recurrence, and the
// output RMS norm with its SiLU gate. The final state goes to `state_out` (which may alias `state_in`); with the
// optional prefix outputs the post-token states can be rebuilt exactly by gated_delta_replay instead of being stored.
struct GatedDeltaDecodeInput {
    const std::uint16_t* query;   // bf16 [token, qk head, 128]
    const std::uint16_t* key;
    const std::uint16_t* value;   // bf16 [token, value head, 128]
    const float* log_decay;       // [token, value head]
    const float* beta;            // [token, value head]
    const std::uint16_t* gate;    // bf16 [token, value head, 128]
    const std::uint16_t* norm;    // bf16 [128]
    int tokens, qk_heads, value_heads;
    float output_scale, epsilon;
};
struct GatedDeltaDecodeIo {
    const float* state_in;        // [value head, value channel, key channel]
    float* state_out;
    std::uint16_t* output;        // bf16 [token, value head, 128]
    float* prefix_delta = nullptr;  // [token, value head, value channel]
    float* prefix_alpha = nullptr;  // [token, value head]
    float* prefix_key = nullptr;    // [token, qk head, key channel], normalized
};
bool gated_delta_decode_supported(const sycl::queue& queue, int tokens, int qk_heads, int value_heads,
                                  int key_width, int value_width);
sycl::event gated_delta_decode(sycl::queue& queue, const GatedDeltaDecodeInput& input, const GatedDeltaDecodeIo& io,
                               const sycl::event& dependency = {});

// Rebuilds the state after the first `keep` window tokens of every listed layer from the pre-window state and the
// prefix terms (state = alpha * state + delta * key, applied in the window's order, so the result is bit-identical
// to the in-window state), and copies each layer's convolution history for the same prefix.
struct GatedDeltaReplayLayer {
    const float* base;
    float* out;
    const float* delta;
    const float* alpha;
    const float* key;
    std::uint16_t* conv_destination;
    const std::uint16_t* conv_source;
};
inline constexpr int gated_delta_replay_capacity = 32;
struct GatedDeltaReplay {
    GatedDeltaReplayLayer layers[gated_delta_replay_capacity];
    int count = 0;
};
sycl::event gated_delta_replay(sycl::queue& queue, const GatedDeltaReplay& table, int keep, int qk_heads,
                               int value_heads, std::size_t conv_count, const sycl::event& dependency = {});

}  // namespace shifter_native::ops::sycl_backend
