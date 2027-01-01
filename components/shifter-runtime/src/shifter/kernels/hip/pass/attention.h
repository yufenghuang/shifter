#pragma once

#include "shifter/kernels/hip/pass/experts-any.h"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

// The full-attention layer of a narrow window (1 to 8 rows), in the launch order of the Radiance-derived engine:
// index projection, key, value and query|gate projections, norm/rotary/KV store, split-KV attention, combine, index store, gate, output projection.
namespace shifter_native::ops::pass {

struct AttentionWeights {
    // SQ8 codes as rows with BF16 row scales: q | k | v (9,216 x 2,048) and output (2,048 x 4,096).
    const std::int8_t *input = nullptr, *output = nullptr, *input_signs = nullptr, *output_signs = nullptr;
    const void *input_scales = nullptr, *output_scales = nullptr;
    // All of them as SQ9 or BF16 rows instead (experts-any.h; row_scale only): q, k, v and the output. `input` and `output` are then addresses only.
    PackedRowEncoding code = PackedRowEncoding::SQ8;
    any::Rows rows[4];
    const void* index = nullptr;                                    // BF16 [640][2,048]: four query heads, then the key head
    const void *q_gain = nullptr, *k_gain = nullptr;                // BF16 [256]
    const void *index_k_gain = nullptr, *index_q_gain = nullptr;    // BF16 [128]
};
struct AttentionWindow {
    const void* input;                                              // BF16 [rows][2,048]
    const int* positions;                                           // [rows], consecutive
    // Shifter's paged cache ("int8-protected"): record offsets by page of 64 tokens, and the four planes' bases.
    const std::int64_t* pages;
    void *key_codes, *value_codes, *key_scales, *value_scales;
    void* index_ring;                                               // BF16 raw index keys by position % ring
    int ring;
    void *index_blocks, *index_scales;                              // pooled keys: int8 [block][128], FP16 [block]
    void* output;                                                   // BF16 [rows][2,048]
    float eps, theta;
    int most_keys;                                                  // as below, of this window alone
    // A pass that may be a draft tree (native/host/window_tree.h): `positions` are then the places of its rows, and these the rows' positions in
    // the text, which follow those of the window in front like `positions`, and the tree's word, on the card. Null: a line. Where a row chooses its keys, draft_tree::side_depth says which rows a tree may have.
    const int* depths = nullptr;
    const std::uint32_t* tree = nullptr;
};
// `most_keys`: more than any row's position can be, or 0. With it every partition is one tile of sixteen keys, so a row's sums do not depend on
// the rows beside it. Without it the partitions follow the window, as in the experiment, from 1,024 tokens on.
// Up to kEveryKey keys a row sees all of them (the dense form, whose launches are sized for up to kMostKeys). With more, every row of the launch
// scores the pooled index keys and attends to up to 512 blocks of four tokens and the tokens behind them; a row that has no more keys than that
// takes them all, and its bits are those of the dense form.
constexpr int kMostKeys = 2176, kEveryKey = 2051;
std::size_t attention_scratch_bytes(int sequences, int rows, int most_keys);
// Windows of `rows` rows each, one a sequence, at most 8 rows in all; inputs, positions and outputs follow each other in memory. What a row reads
// follows from its entry in `positions`, on the card. The projections take all rows at once, and the kernels that read a cache run once a
// window, beside each other, split as for a window alone: a row's bits do not depend on the others.
hipError_t attention(const AttentionWeights& weights, const AttentionWindow* windows, int sequences, int rows, int most_keys, void* scratch,
                     hipStream_t stream);
// The same launches with one activation scale a row and the whole sum in INT32.
namespace row_scale {
hipError_t attention(const AttentionWeights& weights, const AttentionWindow* windows, int sequences, int rows, int most_keys, void* scratch,
                     hipStream_t stream);
}

} // namespace shifter_native::ops::pass
