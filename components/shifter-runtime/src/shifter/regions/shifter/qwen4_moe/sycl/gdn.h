#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <functional>
#include <optional>

namespace shifter_native::models::qwen4_moe::sycl_backend {

struct GdnProjections {
    const std::uint16_t* qkv;
    const std::uint16_t* gate;
    const std::uint16_t* decay_input;
    const std::uint16_t* beta_input;
    int tokens, qk_heads, value_heads, key_width, value_width;
    const float* fp32_decay_input = nullptr;
    const float* fp32_beta_input = nullptr;
};

struct GdnWeights {
    const std::uint16_t* conv;
    const float* log_decay;
    const float* decay_bias;
    const std::uint16_t* norm;
};

struct GdnState {
    std::uint16_t* history;
    float* recurrence;
};

struct GdnWorkspace {
    std::uint16_t* query;
    std::uint16_t* key;
    std::uint16_t* value;
    float* decay;
    float* beta;
    std::uint16_t* readout;
    float* normalized_query = nullptr;
    float* normalized_key = nullptr;
    // Optional post-token convolution and recurrence states for verifier commit.
    std::uint16_t* convolution_prefixes = nullptr;
    float* recurrence_prefixes = nullptr;
    // Fused decode path (at most 8 tokens, 128 x 128 heads): the recurrence, its Q/K normalization, and the output norm
    // and gate run in one kernel. `next_recurrence` receives the final state (null updates it in place); the compact
    // prefix terms let a verifier rebuild any post-token state exactly (see gated_delta_replay).
    bool fused_decode = false;
    float* next_recurrence = nullptr;
    float* prefix_delta = nullptr;
    float* prefix_alpha = nullptr;
    float* prefix_key = nullptr;
    // Prefill windows on the matrix units (gated_delta_chunked): device scratch of gated_delta_chunked_scratch_bytes.
    void* chunk_scratch = nullptr;
    // Leave the output normalization and gate to the caller (prepare_protected_a8_gated reads `readout` and the gate
    // projection): the returned event then covers the recurrence only and `output` is not written.
    bool defer_output_norm = false;
};

// Eager GDN body between the input and output projections. The projected QKV
// is laid out [token, Q rows followed by K rows and grouped V rows]. Four
// convolution weights are tap-major, with the oldest input first. The state
// owns three raw QKV history rows and the FP32 grouped value recurrence. The
// workspace and gated output are caller-owned and remain live until completion.
// `after_core` (prefill windows on the chunked kernels) is called once those kernels are submitted and before anything else
// follows them: work that is independent of the recurrence can be submitted there (on an out-of-order queue it then runs
// beside the recurrence kernel).
sycl::event gdn_window(sycl::queue& queue, GdnProjections input, GdnWeights weights, GdnState state,
                       GdnWorkspace work, float epsilon, std::uint16_t* output,
                       const std::optional<sycl::event>& dependency = std::nullopt,
                       const std::function<void()>& after_core = {});

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
