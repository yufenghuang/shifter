#pragma once

#include "shifter/regions/shifter/qwen4_moe/sycl/attention.h"

#include <sycl/sycl.hpp>

namespace shifter_native::models::qwen4_moe::sycl_backend {

// Prefill attention over the protected INT8 KV cache with a per-row shortlist (QSA), on the matrix units. Same inputs
// and semantics as attend_protected_window with a shortlist: the window is appended to the cache, the queries are
// quantized with the peak correction, and every row attends to its listed positions.
//
// One pair of ESIMD threads takes one (token, kv head); `tile` pairs (default 4) share a work-group so the neighbouring
// rows, which list mostly the same blocks, hit the same lines in L1. Both threads walk the row's shortlist in iterations of
// four tiles of 16 positions; per tile
//   scores  S[head][position] = Qcode x Kcode^T with INT8 DPAS (the key rows are gathered per lane, one position per
//           lane); the exact peak correction multiplies the query residual with the key value at the head's peak channel,
//           read out of the gathered key tile. The two threads split the tiles of an iteration (thread h computes tiles
//           2 i + h) and exchange the scores through SLM (one work-group barrier per iteration).
//   softmax online, in the log2 domain, per query head (both threads, on the exchanged scores)
//   values  O[head][channel] += P x V with FP16 DPAS; P carries the value scale. The INT8 value codes are loaded as 16-bit
//           VNNI blocks of four positions (the shortlist lists whole blocks of four) and turned into FP16 with one
//           bitwise instruction per register: the offset-binary bytes of the even and of the odd channels become the FP16
//           numbers 1152 + code (0x6400 | (code ^ 0x80)); the offset is removed at the end with the sum of the (rounded)
//           weights, which a DPAS against ones accumulates alongside.
// Each thread owns half of the output channels (even and odd channels interleaved inside each 32-channel block); the halves
// are combined by the inverse H256 rotation through SLM.
//
// The key rows are gathered from the paired copy of the key codes when the cache has one (ProtectedVectorKv::key_pair): the
// two positions of a pair share the 64-byte lines, so a gather message touches 8 lines instead of 16 half lines.
//
// Requirements: head width 256, 8 query heads per kv head, tokens >= 16, shortlist stride a multiple of 4, rows list
// their positions first (ascending 4-blocks of positions) with -1 padding. With AttentionWindow::selected_blocks the rows list
// block numbers (position = 4 * block + 0..3, -1 padded, stride a multiple of 16); positions at or beyond the row's visible
// extent (the unfinished last block) are ignored.
bool attend_sparse_xmx_supported(const sycl::queue& queue, const AttentionWindow& input);

// Whether a window of `tokens` rows with block-number shortlists of `block_stride` entries can use the kernel.
bool attend_sparse_xmx_blocks_supported(const sycl::queue& queue, int tokens, int query_heads, int kv_heads, int head_width,
                                        int block_stride);

sycl::event attend_sparse_xmx(sycl::queue& queue, AttentionWindow input,
    shifter_native::ops::sycl_backend::ProtectedVectorKv cache, ProtectedAttentionQuery query,
    std::uint16_t* output, const sycl::event& dependency = {});

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
