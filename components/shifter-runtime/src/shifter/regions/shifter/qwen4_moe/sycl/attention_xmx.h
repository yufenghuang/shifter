#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace shifter_native::models::qwen4_moe::sycl_backend {

// Causal flash-style attention of a fresh prefill window (the window is the whole sequence: first == 0, no sparse
// selection) on the matrix units. Query/key/value/gate/output use [token, head, channel] bf16 with 16 query heads, two
// key/value heads and 256 channels. Scores and probabilities pass through shared local memory; the output accumulators
// stay in registers.
//
// The key rows are repacked per kv head (zero padded to a multiple of 64 positions) and the value rows are pair-
// interleaved ([position / 2][channel][2]) so that both feed joint_matrix directly; the caller provides scratch of
// attend_fresh_scratch_elements(tokens) bf16 values.
bool attend_fresh_xmx_supported(const sycl::queue& queue, int tokens, int query_heads, int kv_heads, int head_width);
std::size_t attend_fresh_scratch_elements(int tokens);

// output = bf16(bf16(softmax(q k^T / 16) v) * bf16(sigmoid(gate))), rows in the same order as the input. `gate_pitch` is the number
// of elements between the gate rows of consecutive (token, head) pairs (256 for a dense gate, 512 when the gate is read in place
// from the interleaved query/gate projection).
sycl::event attend_fresh_xmx(sycl::queue& queue, const std::uint16_t* query, const std::uint16_t* key,
                             const std::uint16_t* value, const std::uint16_t* gate, int tokens, std::uint16_t* scratch,
                             std::uint16_t* output, const sycl::event& dependency = {}, int gate_pitch = 256);

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
