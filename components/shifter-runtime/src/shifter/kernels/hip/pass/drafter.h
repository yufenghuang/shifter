#pragma once

#include "shifter/kernels/hip/block_drafter/block_drafter.h"
#include "round.h"
#include <cstddef>
#include <cstdint>

// The DFlash2 block drafter as a chain of direct launches in the order of Radiance's drafter (Apache-2.0, see NOTICE): context, then for
// every layer convolution + quantiser, product, head norms + rotary + key/value store, attention, product, convolution + residual + norm,
// gated product, product. The matrices are the published SQ4, SQ8 or BF16 rows; an activation has one scale a row and a product is
// summed in INT32.
namespace shifter_native::ops::pass {

inline constexpr int kDraftRows = 8, kDraftSteps = 7, kDraftLayers = 5, kDraftRing = 4096, kDraftTopK = 16;
inline constexpr int kDraftWide = 32, kDraftChunks = 128;          // candidates of the exact scores, chunks of 2048 vocabulary rows

// Matrices are stored in tiles of 16 rows by 512 columns, each of `units` times 32 lanes of 16 bytes, in the fragment order of the matrix
// cores: lane l holds row l % 16 and, of every 16 columns, the eight from l / 16 * 8. SQ4: 8 units of codes and one of group states.
inline constexpr int kDraftUnitsSq4 = 9, kDraftUnitsInt8 = 16, kDraftUnitsBf16 = 32;

// The key/value cache is a ring of 4096 positions in pages of 16: a token's row holds 128 INT8 keys, 128 INT8 values and their FP16 scales.
inline constexpr int kDraftCacheRow = 2 * 128 + 4, kDraftSplits = 64;
inline constexpr std::ptrdiff_t kDraftCacheLayer = std::ptrdiff_t(kDraftRing) * 2 * kDraftCacheRow;
inline constexpr std::size_t kDraftPartial = std::size_t(kDraftRows) * 16 * kDraftSplits * (128 + 4);

// Rows of the draft head as their 2-bit proxy (draft_head.cuh): 512 bytes, a gain and a token a row; a negative token: no row.
inline constexpr int kDraftContext = 1024, kDraftProxyRow = 512;
struct DraftRows { std::uint8_t* planes = nullptr; float* gains = nullptr; std::int32_t* ids = nullptr; };

struct DraftBuffers {
    const unsigned *head_codes, *head_scales;     // the 2-bit head of the experiment's container
    std::int32_t* cand_ids;                       // [7][32]
    std::uint16_t *taps, *context, *normed, *raw_kv, *dyn, *qkv, *q, *attended, *projected, *mid, *gate, *logits, *stream, *hidden;    // bf16
    std::uint8_t* pages;                          // INT8 keys and values: [layer][page][head][16][row]
    std::int32_t* block_table;                    // [2 * pages]: position / 16 -> page
    void* operand;                                // the input of the next product: INT8 or bf16 rows
    float *operand_scales, *operand_sums, *cand;  // sums: [16 groups of 128 columns][16 rows], for the 2-bit head
    std::uint16_t* partial;                       // FP16 partials of the attention, then its maxima and sums
    unsigned long long* parts;
    std::uint8_t* gated;                          // grouped: the gated product's INT8 rows, their scales and its zeroed arrival counters
    float* gated_scales;
    unsigned* counters;
    int* used;                                    // [2 * kDraftBatch]: the length of each sequence's context, then its first position there
    DraftRows base;                               // the base vocabulary, in the order of its tokens; no planes: the whole head is scored
    int base_rows;
    DraftRows context_rows;                       // the sequence's own kDraftContext rows
    std::uint64_t* stamps = nullptr;              // for measurements, or null: the clock in front of the head
};
// With `record` the drafter is queued behind the target's window: the end of the history and the anchor are the card's (round.h), `hist` and
// `anchor` are not read, and the proposals also go into the record.
// How many of the proposals stay in the next window is the runtime's rule (dflash2_policy.py): what a window is expected to commit, less `line[n]`,
// the tokens that a round with n guesses must earn (WindowPolicy.row_worth), is greatest. The first guess always stays.
inline constexpr int kGrownAt = 32, kResultWords = kGrownAt + 24;      // of the result: behind its own words the grown tree of the block
struct DraftWorth { float line[8], tree[8]; };
struct DraftStep { int hist, first, anchor; RoundRecord* record = nullptr; const DraftWorth* worth = nullptr; float trust = 1;     // worth: the host's, read at the launch; null: all stay
    // The window as a draft tree (native/host/draft_tree.h; with `worth`): most guesses, 0: a line by `DraftWorth::line` and `trust`. Nodes
    // off the likeliest path stay in front of draft_tree::side_depth, for a target whose rows see up to `every` keys; 0: the window has to be a line. `room`: the rows of the pass, which is queued
    // before the tree is known and takes the first of its nodes. `sharpness`: one over the temperature (Tuning.tree_temperature).
    int tree = 0, every = 0, room = kRoundRows;
    float sharpness = 1;
};
struct DraftTokens {                              // the target's embedding: packed rows without a rotation, in memory the card can read
    const std::uint8_t *codes = nullptr, *groups = nullptr;
    const std::uint16_t* scales = nullptr;
    PackedRowEncoding encoding = PackedRowEncoding::SQ6;
};
struct DraftHost {                                // pinned host memory, read by the kernels
    const std::uint16_t* features;                // [5][4096][2048]
    const std::uint8_t* row;                      // the pending token's embedding row, or null: `tokens` has all rows
    DraftTokens tokens;
    std::uint32_t* result;
};

// Several sequences share one chain: row r of sequence b is row 8 b + r of every buffer, and the products take sixteen rows a block, which
// one sequence fills by half. What belongs to a sequence is in its lane. The pages of all sequences are in one allocation: `pages` of the
// buffers is its start, and row b of the block table [kDraftBatch][2 * pages] holds the blocks of lane b from there.
inline constexpr int kDraftBatch = 4;
struct DraftLane {
    DraftStep step;                               // without a record
    const std::uint16_t* features;
    const std::uint8_t* row;
    std::uint8_t* pages;
    std::uint32_t* result;
    DraftRows context_rows;
};
struct DraftLanes { DraftLane of[kDraftBatch]; };

// Pack the proxy of the head rows ids[0..rows): `update` leaves rows that hold their token. The card reads `ids`.
hipError_t pack_rows(const BlockDrafterSetup& setup, const std::int32_t* ids, DraftRows to, int rows, bool update, hipStream_t stream);

// The head alone, for a method that takes the best token of a hidden row, such as MTP. Row i has the context rows of sequences.of[i].
inline constexpr int kHeadRows = 32;
struct RowSequences { int of[kHeadRows]; };
struct HeadBuffers {                              // row counts rounded up to 16
    DraftRows base, own;                          // the base vocabulary; [sequences][kDraftContext]
    int base_rows;
    std::uint16_t *hidden, *scores;               // bf16 [rows][2048], [rows][base_rows + kDraftContext]
    void* operand;                                // INT8 [rows][2048]
    float *operand_scales, *refined;              // refined: [2]
    unsigned long long* parts;                    // [rows][kDraftChunks][kDraftWide]
};
// `share`, or null: the softmax share of row 0's winner.
hipError_t best_tokens(const BlockDrafterSetup& setup, const HeadBuffers& buffers, const std::uint16_t* hidden, const RowSequences& sequences, int rows,
                       std::int32_t* winners, float* share, hipStream_t stream);

// For measurements: the card's 100 MHz clock into `out`, behind everything in front.
hipError_t draft_stamp(std::uint64_t* out, hipStream_t stream);

// Refresh the context keys and values of the eight positions before `hist`.
hipError_t draft_context(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, const DraftHost& host,
                         DraftStep step, hipStream_t stream);
// Draft the block after `hist`; the result goes to host.result.
hipError_t draft_block(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, const DraftHost& host,
                       DraftStep step, hipStream_t stream);

// The same for the first `count` lanes, which may also be places of one sequence for the context. Not for grouped weights.
hipError_t draft_contexts(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, const DraftLanes& lanes, int count,
                          hipStream_t stream);
// Context and block.
hipError_t draft_lanes(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, const DraftLanes& lanes, int count,
                       hipStream_t stream);

} // namespace shifter_native::ops::pass
