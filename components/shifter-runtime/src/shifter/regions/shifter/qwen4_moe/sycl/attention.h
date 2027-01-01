#pragma once

#include "shifter/kernels/sycl/kv_cache/protected_vector.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <span>

namespace shifter_native::models::qwen4_moe::sycl_backend {

struct AttentionWindow {
    const std::uint16_t* query;
    const std::uint16_t* key;
    const std::uint16_t* value;
    const std::uint16_t* gate;
    const int* selected;
    int tokens, frontier, selected_stride, query_heads, kv_heads, head_width;
    // Elements between the gate rows of consecutive (token, head) pairs; 0 means dense ([token][head][head_width]). The prefill
    // fast paths read the gate in place from the interleaved query/gate projection (pitch 2 * head_width).
    int gate_pitch = 0;
    // The selected rows list block numbers (four consecutive positions each, -1 padded; see qsa_select_blocks_esimd) instead of
    // positions. Only the sparse XMX path reads this form (selected_stride is then a multiple of 16).
    bool selected_blocks = false;
};

struct Bf16KvCache {
    std::uint16_t* key;
    std::uint16_t* value;
    int capacity;
};

// The CPU binding operates on host-accessible BF16 Q or K rows.
void normalize_attention_rotary(std::uint16_t* values, const std::uint16_t* gain, int heads, int width,
                                int rotary, int position, float theta, float epsilon,
                                std::span<const float> factors = {});

// Normalize and rotate projected Q/K rows; query/gate projection is interleaved by head. A null `gate` skips the copy of the gate half
// (the consumer then reads it in place from `projected_query_gate`, see AttentionWindow::gate_pitch).
sycl::event prepare_attention_rows(sycl::queue& queue, const std::uint16_t* projected_query_gate,
    std::uint16_t* key, const std::uint16_t* query_gain, const std::uint16_t* key_gain,
    const float* rotary_factors, int tokens, int first, int query_heads, int kv_heads,
    int width, int rotary, float epsilon, std::uint16_t* query, std::uint16_t* gate,
    const sycl::event& dependency = {});

// Dense copy of the gate half of the interleaved projection, for consumers that cannot read it in place (see prepare_attention_rows
// with a null gate).
sycl::event copy_attention_gate(sycl::queue& queue, const std::uint16_t* projected_query_gate, std::uint16_t* gate,
                                int tokens, int query_heads, int width, const sycl::event& dependency = {});

// Q/K have already been normalized and rotated. All tensors use
// [token, head, channel] and the gate has the query extent. Append the window
// to a single sequence's contiguous BF16 cache before causal attention.
// Optional selected rows are zero-based cache positions with -1 padding.
// The sequence owner protects the cache and supplies predecessor events.
sycl::event attend_window(sycl::queue& queue, AttentionWindow input, Bf16KvCache cache,
                          std::uint16_t* output, const sycl::event& dependency = {});

// Caller-owned query scratch for the protected INT8 KV attention path.
struct ProtectedAttentionQuery {
    std::int8_t* codes;
    float* scales;
    int* peak_indices;
    float* residuals;
};

// `reference` selects the original one-sub-group-per-row kernel (a serial walk over the cached positions).
// The default kernel splits the positions across four sub-groups, scores 32 positions at once (one per lane,
// no cross-lane reduction per position), and weights the values with broadcast coefficients.
sycl::event attend_protected_window(sycl::queue& queue, AttentionWindow input,
    shifter_native::ops::sycl_backend::ProtectedVectorKv cache, ProtectedAttentionQuery query,
    std::uint16_t* output, const sycl::event& dependency = {}, bool reference = false);

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
