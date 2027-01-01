#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

// The card's own bookkeeping between the passes of a speculative round, so that the passes behind a window are queued before the host has
// read its tokens. After Radiance's StepSlot and its advance (core/sched/advance.h, Apache-2.0, see NOTICE), for one sequence and windows
// of at most eight rows. Order of a round, on the target's stream:
//   target pass, argmax, accept_window (ADV_ACCEPT), [copy of the tokens for the host], the drafter's context pass, place_block
//   (ADV_BLOCK), the drafter's block, take_block (ADV_BTAKE), [copy of the record for the host], the next target pass.
// The runtime still decides and commits. What was queued behind a window counts only if the runtime's decision equals the record.
namespace shifter_native::ops::pass {

inline constexpr int kRoundRows = 8;

// Device memory, one for a sequence. accept_window writes everything but `proposed`, `draft_*` and token[1..7]; take_block adds those.
struct alignas(16) RoundRecord {
    std::int32_t end;                       // position of token[0], the next window's first row: tokens committed so far (StepSlot::ctx)
    std::int32_t committed;                 // rows of the last window that stay: its accepted drafts + 1, so 1 to 8 (StepSlot::n_acc)
    std::int32_t accepted;                  // drafts accepted: committed - 1 (StepSlot::acc)
    std::int32_t valid;                     // 1: the next window may follow. 0: a stop token was committed, or the next window would pass
                                            // the limit; whatever reads the record then is dropped by the host
    std::int32_t token[kRoundRows];         // the next window: the pending token, then the proposals
    std::int32_t proposed;                  // proposals in token[1..]: 7, or 0 until the block has run
    std::int32_t round;                     // number of the window that was accepted, as the host counts them
    std::int32_t draft_used;                // the drafter's attention length: end + 8, less whole turns of its ring
    std::int32_t live;                      // rows of the next window that are verified, 2 to 8: select_path drops the unlikely end (DraftStep).
                                            // The pass computes the others only as far as it has to, and none of them is accepted
    // The next window as a draft tree (native/host/window_tree.h), 0: a line, and the walk of a recurrence over its eight rows. Its rows keep
    // the places end + row until `settle` moves the ones that stay; a row's position in the text is end + its depth.
    std::uint32_t tree;
    std::uint32_t path;                     // the rows of the last window that stay, by depth: `committed` of them count
    std::uint32_t order, save, restore;
    std::uint32_t unused[3];
};
static_assert(sizeof(RoundRecord) == 96);
inline constexpr std::uint32_t kLineOrder = 0xf6543210u;        // window_tree::Walk::order of a line of eight rows

// What the host knows of the window when it queues the passes behind it.
struct RoundWindow {
    static constexpr int kStops = 16;
    std::int32_t token[kRoundRows];         // the window's rows: its pending token, then its proposals. Not read if `from_record`
    std::int32_t rows;                      // 2 to 8
    std::int32_t start;                     // position of its first row. Not read if `from_record`
    std::int32_t from_record;               // the window was itself issued ahead: its tokens and start are the record's
    std::int32_t round;
    std::int32_t limit;                     // the sequence may not grow past this position
    std::int32_t stops;                     // stop tokens in `stop`: a round that commits one leaves valid = 0
    std::int32_t stop[kStops];
    std::uint32_t tree;                     // native/host/window_tree.h; 0: a line. Not read if `from_record`
};

// ADV_ACCEPT: `winners` are the target's best tokens for the window's rows. A window whose own record was not valid leaves it so.
hipError_t accept_window(const RoundWindow& window, const std::int32_t* winners, RoundRecord* record, hipStream_t stream);
// The best token of each row, ties to the lower id (sample_argmax). logits: BF16 [rows][stride], of which `vocabulary` are read.
hipError_t best_tokens(const void* logits, int rows, int stride, int vocabulary, std::int32_t* winners, hipStream_t stream);

// The inputs of the target pass behind a window: the places [8] of its rows, the two tokens in front of them, oldest first, and with `depths` the
// rows' positions in the text [8], which are others in a draft tree. `token`: the
// window's own rows, `before` the token in front of those.
struct RoundInputs {
    std::int32_t token[kRoundRows];
    std::int32_t before;
};
hipError_t follow_window(const RoundInputs& window, const RoundRecord* record, std::int32_t* positions, std::int32_t* history, std::int32_t* depths,
                         hipStream_t stream);
// state = prefixes[the last row that stays], `bytes` each, a multiple of 16.
hipError_t keep_prefix(const RoundRecord* record, const void* prefixes, std::size_t bytes, void* state, hipStream_t stream);

// Behind a window that was a draft tree: what its rows left in the caches goes from the places of the path that stays to that path's positions, and
// the index blocks that end there are pooled again. Nothing to do behind a line, or where the likeliest path was the right one.
struct SettledLayer {                       // an attention layer's caches (AttentionWindow)
    const std::int64_t* pages;
    void *key_codes, *value_codes, *key_scales, *value_scales, *index_ring, *index_blocks, *index_scales;
    const void* index_k_gain;
};
struct SettledCaches {
    static constexpr int kLayers = 10;
    SettledLayer layer[kLayers];
    void* taps;                             // BF16 [tapped][4096][2048]: the drafter's features of this sequence
    int layers, tapped, ring;               // `tapped`: how many of the drafter's layers this program runs, a stage of a split only some
    float eps, theta;
};
// `on_card`: the same in the card's memory. As an argument it would pass the packet queue's 768 bytes, and the launch would leave the queue.
hipError_t settle_window(const RoundRecord* record, const SettledCaches& caches, const SettledCaches* on_card, hipStream_t stream);

} // namespace shifter_native::ops::pass
