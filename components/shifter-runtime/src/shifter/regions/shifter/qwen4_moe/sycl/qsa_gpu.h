#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace shifter_native::models::qwen4_moe::sycl_backend {

// Device implementation of the QSA index (see QsaIndex for the reference semantics). One layer's state lives in two
// device buffers: `pending` holds the raw keys of the incomplete compression block (ring of `ratio` rows) and `pooled`
// the normalized, rotated key of every completed block. A prefill chunk is processed by five kernels:
//   rotary table -> commit completed blocks -> rotate the queries -> block scores (XMX) -> top-k block selection.
struct QsaGeometry {
    int width;      // index head width
    int heads;      // index query heads
    int ratio;      // tokens per compressed block
    int budget;     // selected positions per sparse row (multiple of ratio)
    int rotary;     // rotated leading columns (half pairs with half)
    float theta;
    float epsilon;
};

// True when the kernels support the geometry (sub-group layout of 16 lanes x 8 columns, XMX tile shapes).
bool qsa_gpu_supported(const QsaGeometry& geometry);

// Row stride of the shortlist rows handed to attention: budget plus the longest tail, rounded to a multiple of 4.
int qsa_selected_stride(const QsaGeometry& geometry);

// Positions at which the chunk needs rotary factors: [base, first + tokens) with base = first - ratio + 1 clamped at 0.
int qsa_rotary_base(const QsaGeometry& geometry, int first);

// table[(position - base) * rotary + 2 * col] = sin, [... + 1] = cos of position * frequency[col] (host-computed
// frequencies, theta^(-2 col / rotary)).
sycl::event qsa_rotary_table(sycl::queue& queue, const QsaGeometry& geometry, const float* frequency, int base,
                             int positions, float* table, const sycl::event& dependency = {});

// Appends the blocks completed by rows [first, first + tokens) to `pooled` and stores the keys of the new incomplete
// block in `pending`. `projected` rows are [heads query rows, one raw key] of `stride` bf16 each.
sycl::event qsa_commit_blocks(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* projected, int stride,
                              int tokens, int first, const std::uint16_t* key_gain, const float* table, int table_base,
                              std::uint16_t* pending, std::uint16_t* pooled, const sycl::event& dependency = {});

// Normalizes and rotates the query rows: rotated[(token * heads + head) * width + col].
sycl::event qsa_rotate_queries(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* projected, int stride,
                               int tokens, int first, const std::uint16_t* query_gain, const float* table, int table_base,
                               std::uint16_t* rotated, const sycl::event& dependency = {});

// scores[token * score_stride + block] = sum over heads of max(dot(query, pooled block), 0) for the blocks visible to the
// token. `rotated` must hold tokens rounded up to 16 rows; blocks are computed up to the last visible block of each
// 16-token tile, `score_stride` is a multiple of 32 that covers (first + tokens) / ratio blocks.
sycl::event qsa_block_scores(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* rotated,
                             const std::uint16_t* pooled, int tokens, int first, float* scores, int score_stride,
                             const sycl::event& dependency = {});

// The same scores computed with ESIMD (bit-identical results, written as FP32); `pooled_rows` is the number of rows
// allocated at `pooled` (at least `score_stride`: the last tile reads whole 32-block groups).
sycl::event qsa_block_scores_esimd(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* rotated,
                                   const std::uint16_t* pooled, int pooled_rows, int tokens, int first, float* scores,
                                   int score_stride, const sycl::event& dependency = {});

// The same scores computed with ESIMD and rounded to FP16 (bit patterns, non-negative); same layout with 2-byte entries.
sycl::event qsa_block_scores_esimd_half(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* rotated,
                                        const std::uint16_t* pooled, int pooled_rows, int tokens, int first,
                                        std::uint16_t* scores, int score_stride, const sycl::event& dependency = {});

// True when the FP16 selection supports the geometry and a context of `context` tokens (4-token blocks, at most 512
// kept blocks, block numbers below 65,536).
bool qsa_select_half_supported(const QsaGeometry& geometry, int context);

// qsa_select_blocks for FP16 scores; the same shortlists as the FP32 kernel gives for the same (FP16-representable) scores.
// Contexts of up to `qsa_select_esimd_max_blocks` blocks run the register-resident ESIMD selection below (one hardware thread
// per row); longer ones the work-group kernel (SHIFTER_B70_QSA_SIMT_SELECT=1 forces it).
//
// With `blocks` the rows list block numbers instead of positions (see qsa_select_blocks_esimd); only the ESIMD selection writes
// that form (qsa_select_blocks_form_supported says whether it applies; `stride` is then at least qsa_selected_stride_blocks).
sycl::event qsa_select_blocks_half(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* scores,
                                   int score_stride, int tokens, int first, int* selected, int stride,
                                   const sycl::event& dependency = {}, bool blocks = false);

// True when qsa_select_blocks_half can write the block-number form for a window of `tokens` rows starting at `first`.
bool qsa_select_blocks_form_supported(const QsaGeometry& geometry, int first, int tokens);

// The work-group implementation of qsa_select_blocks_half (any context the FP16 selection supports).
sycl::event qsa_select_blocks_half_simt(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* scores,
                                        int score_stride, int tokens, int first, int* selected, int stride,
                                        const sycl::event& dependency = {});

// Longest context (in blocks) of the ESIMD selection: a row of keys lives in 64 registers.
inline constexpr int qsa_select_esimd_max_blocks = 2048;

// True when the ESIMD selection supports the geometry and a context of `context` tokens (4-token blocks, a budget of at most
// 1,024 blocks, at most 2,048 blocks of context).
bool qsa_select_esimd_supported(const QsaGeometry& geometry, int context);

// The same shortlists as qsa_select_blocks_half (identical bytes), computed with one hardware thread per row: the row of FP16
// keys is held in registers, the threshold (key of the keep-th best block) is found by counting, the chosen blocks are
// compacted with a scatter in ascending block order.
//
// With `blocks` the rows list block numbers instead of positions (position = 4 * block + 0..3; four times fewer bytes to write
// and to read back): the chosen blocks in ascending order, then the number of the incomplete block (when it has tokens),
// then -1 up to `stride` entries (a multiple of 16, at least qsa_selected_stride_blocks); dense rows list blocks 0 ... completed.
sycl::event qsa_select_blocks_esimd(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* scores,
                                    int score_stride, int tokens, int first, int* selected, int stride,
                                    const sycl::event& dependency = {}, bool blocks = false);

// Selection for deep contexts in one go, without a table of scores: the block-number rows that qsa_block_scores_esimd_half and
// qsa_select_blocks_half choose, in the form of qsa_select_blocks_esimd. `scratch` is device memory of qsa_select_listed_bytes.
bool qsa_select_listed_supported(const QsaGeometry& geometry, int first, int tokens);
std::size_t qsa_select_listed_bytes(const sycl::queue& queue, int first, int tokens);
sycl::event qsa_select_listed(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* rotated, const std::uint16_t* pooled,
                              int pooled_rows, int tokens, int first, void* scratch, int* selected, int stride, const sycl::event& dependency = {});

// Row stride (entries) of the block-number shortlist: budget / ratio chosen blocks plus the incomplete one, rounded up to 16.
int qsa_selected_stride_blocks(const QsaGeometry& geometry);

// Writes the shortlist of every row ([tokens][stride] ints, -1 padded): rows whose visible blocks fit in the budget list
// every visible position; the others list the best budget / ratio blocks in ascending block order (ties to the lower
// block) followed by the positions of the incomplete block.
sycl::event qsa_select_blocks(sycl::queue& queue, const QsaGeometry& geometry, const float* scores, int score_stride,
                              int tokens, int first, int* selected, int stride, const sycl::event& dependency = {});

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
