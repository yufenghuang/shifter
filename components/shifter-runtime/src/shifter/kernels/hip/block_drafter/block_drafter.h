#pragma once

#include "shifter/kernels/hip/linear/pquant/materialize.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <hip/hip_runtime.h>

namespace shifter_native { class CudaCompletionEvent; }
namespace shifter_native::ops {
namespace pass { struct RoundRecord; }

/// The DFlash2 block drafter of Qwen4 (five layers, an anchor and seven proposals) on a CUDA device.
/// It reads a target's feature rows and output head in place and owns its weights and, per sequence, key/value rings and scratch.
/// All offsets are bytes into `weights`. Matrices are laid out for the matrix cores (recipes/.../cuda_block_drafter.py).
struct DraftMatrix {
    std::int64_t codes = 0;
    std::int64_t scales = -1;       // fp32 row scales of the codes, or -1: the codes are bf16 weights
    std::int64_t states = -1;       // the group states of SQ4 codes, or -1: a code is one INT8 byte
    std::int64_t signs = -1;        // INT8 signs of the H512 basis the codes are in, or -1: the original basis
};
struct BlockDrafterLayer {
    std::int64_t input_norm, post_norm, q_norm, k_norm, attention_base, mlp_base;       // bf16
    DraftMatrix attention_dyn, mlp_dyn, qkv, out, gate_up, down;
};
struct BlockDrafterSetup {
    std::span<const std::byte> weights;
    DraftMatrix fc, context_kv, gate;
    std::int64_t hidden_norm, final_norm, mask_row;
    std::int64_t predecessor, successor;      // bf16 [vocab][256]
    // chained: the fp32 row scales of codebooks that are INT8 rows in the original basis, or -1: they are bf16
    std::int64_t predecessor_scales = -1, successor_scales = -1;
    BlockDrafterLayer layers[5];
    std::span<const std::int32_t> ids;        // proposal rows (tokens) scored every cycle; chained: the base vocabulary, or every token
    // Per sequence: a pinned host ring, bf16 [5][4096][2048], that the target writes and that outlives the drafter. Null: the
    // drafter allocates the ring and the caller copies committed rows into it.
    std::vector<const void*> features;
    // The target's output head: SQ4, SQ5, SQ6 or SQ8 rows; chained without `grouped`: SQ6 or SQ8 in bit planes, from which the proxy is made.
    PackedRows head;
    PackedRowEncoding head_encoding = PackedRowEncoding::SQ6;
    int head_rows = 0;                        // rows of the head: the vocabulary
    PackedRows tokens{};                      // chained: the target's embedding rows where the card reads them, or none
    PackedRowEncoding token_encoding = PackedRowEncoding::SQ6;
    int device = 0;
    bool causal = false;                      // a position of the block sees the block only up to itself
    bool direct = false;                      // launch every kernel instead of a recorded graph
    // chained: the experimental baseline's drafter, whose scales are for every 128 columns (kernels/hip/pass/drafter-i8.h). `qkv` serves
    // the context too, `scales` are bf16, the convolutions and the gate are plain bf16 rows, and the 2-bit head comes with the weights.
    bool grouped = false;
    std::shared_ptr<CudaCompletionEvent> moved;      // recorded by the target when a commit moved feature rows: a draft waits for it
    float temperature = 0;                    // every block also grows a draft tree at this temperature, for the host (grown); 0: none
    DraftMatrix draft_head{};
    bool chained = false;                     // the kernels of kernels/hip/pass/drafter.hip, whose matrices are in its tiles
};

class BlockDrafter {
public:
    static constexpr int kTail = 1024, kPackedRow = 4 + 64 * 36, kResult = 56;
    struct Draft {
        int sequence, hist, first, anchor;
        const void* packed_row;         // kPackedRow bytes: bf16 gain, bits of a base (u16), then the packed row (SQ4 to SQ9)
        const std::int32_t* tail;       // the token of every tail row (-1: unused), or null to keep the previous ones
    };
    explicit BlockDrafter(const BlockDrafterSetup& setup);
    ~BlockDrafter();
    /// Refresh the keys and values of the eight positions before each `hist`. Does not wait.
    void catch_up(int sequence, std::span<const int> hist, int first);
    /// One draft for each listed sequence, all in flight together. Result per draft: 8 ids, 8 shares (float), 8 leads (float).
    /// The feature rows below each `hist` must be complete: the caller has read the scores of the step that wrote them.
    void cycle(std::span<const Draft> drafts, std::uint32_t* results);
    /// Chained: a draft can be queued behind the target's window, with its tokens still on the card (pass/round.h).
    [[nodiscard]] bool follows() const;
    [[nodiscard]] pass::RoundRecord* record(int sequence) const;
    /// Queue the context pass and the block that follow the window `record` describes, on the target's stream. Every position below that
    /// window must have its context keys already.
    void draft_behind(int sequence, int first, hipStream_t stream);
    /// How the blocks of a sequence on its own cut the window they propose: worth[n] is what a round with n guesses must earn (pass::DraftWorth), empty keeps every row.
    void set_cut(int sequence, std::span<const float> worth, float trust);
    /// Those windows are draft trees (pass::DraftStep::tree) of at most `most` guesses; 0: lines.
    void set_tree(int sequence, int most, float temperature = 1, std::span<const float> worth = {});
    /// What the next window can take of a tree: its rows, and how many keys all of them see (DraftStep::every).
    [[nodiscard]] int tree(int sequence) const;
    void limit_tree(int sequence, int rows, int every);
    [[nodiscard]] bool cuts(int sequence) const;
    /// The tail of the sequence's next draft: `Draft::tail` for one that is queued behind a window.
    void set_tail(int sequence, const std::int32_t* tail);
    /// Wait for that block: kResult words as `cycle` gives them; word 7: the proposals that a cut window verifies, or 0; from
    /// word 23 on, where set_tree asked for a tree: the rows that would have paid, the window's tree and the tokens of its rows 1 to 7.
    void take(int sequence, std::uint32_t* result);
    /// The tree that the sequence's last block grew, as draft_tree::grow gives it: 24 words. Refused for another temperature than the card grew it
    /// with (set_tree, or BlockDrafterSetup::temperature), and for a queued block that made its window itself.
    [[nodiscard]] const std::uint32_t* grown(int sequence, float temperature) const;
    /// The ring the drafter allocated for a sequence, or null when it reads the target's.
    [[nodiscard]] void* own_features(int sequence) const;
    [[nodiscard]] std::size_t device_bytes() const;
    /// Device bytes a drafter of this setup allocates, without its recorded graphs.
    [[nodiscard]] static std::size_t required_bytes(const BlockDrafterSetup& setup);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace shifter_native::ops
