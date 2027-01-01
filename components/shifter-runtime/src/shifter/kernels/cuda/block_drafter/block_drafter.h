#pragma once

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/host/draft_tree.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shifter_native::ops {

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
    BlockDrafterLayer layers[5];
    std::span<const std::int32_t> ids;        // proposal rows (tokens) scored every cycle
    // Per sequence: a pinned host ring, bf16 [5][4096][2048], that the target writes and that outlives the drafter. Null: the
    // drafter allocates the ring and the caller copies committed rows into it.
    std::vector<const void*> features;
    PackedRows head;                          // the target's output head: SQ4, SQ5, SQ6 or SQ8 rows
    PackedRowEncoding head_encoding = PackedRowEncoding::SQ6;
    // The target's embedding rows (width 2048, SQ4 to SQ9) where the card reads them, or none: then no draft can be queued
    // behind the target's window.
    PackedRows tokens{};
    PackedRowEncoding token_encoding{};
    int device = 0;
    bool causal = false;                      // a position of the block sees the block only up to itself
    bool table = false;                       // a draft also leaves what a draft tree can take (`candidates`)
};

class BlockDrafter {
public:
    static constexpr int kTail = 1024, kPackedRow = 4 + 64 * 36, kResult = 40, kGuesses = shifter::draft_tree::kNodes, kTable = shifter::draft_tree::table_words(kGuesses);
    struct Draft {
        int sequence, hist, first, anchor;
        const void* packed_row;         // kPackedRow bytes: bf16 gain, bits of a base (u16), then the packed row (SQ4 to SQ9)
        const std::int32_t* tail;       // the token of every tail row (-1: unused), or null to keep the previous ones
    };
    explicit BlockDrafter(const BlockDrafterSetup& setup);
    ~BlockDrafter();
    /// Refresh the keys and values of the eight positions before each `hist`. Does not wait.
    void catch_up(int sequence, std::span<const int> hist, int first);
    /// One draft for each listed sequence. Up to eight sequences share one pass over the weights, with the tokens each has alone. Result per draft: 8 ids, 8 shares (float), 8 leads (float),
    /// then for every position the best token beside the id, given the same predecessor (8 ids), and its share (8 floats).
    /// The feature rows below each `hist` must be complete: the caller has read the scores of the step that wrote them.
    void cycle(std::span<const Draft> drafts, std::uint32_t* results);
    /// `cycle` in two halves: queue the drafts without waiting, then wait for one sequence's result. A draft queued and not
    /// taken is discarded by the sequence's next launch.
    void launch(std::span<const Draft> drafts);
    void take(int sequence, std::uint32_t* result);
    /// Whether a draft can be queued behind the target's window: the card reads the target's embedding rows.
    [[nodiscard]] bool follows() const;
    /// Queue the draft behind the window that `stream` verifies: the card accepts the window's tokens against `winners`
    /// (the best id of every row, I32 [window.size()]) as a greedy host will, places the block after the accepted rows and
    /// runs it on the sequence's stream. `hist`: positions before the window. `take` collects it; the proposal tail is the
    /// last one given. Returns the mark the draft sets once it leaves most of the card free, for work that would slow it.
    /// `tree`: the window is a draft tree (native/host/window_tree.h). The features of an accepted path move from the ring rows of its window rows
    /// to those of its positions.
    struct Mark {
        std::uint32_t* word = nullptr;      // pinned host memory
        std::uint32_t value = 0;
        explicit operator bool() const { return word != nullptr; }
        void wait(cudaStream_t stream) const;       // work queued on `stream` from here runs once the word has reached the value
    };
    Mark draft_behind(int sequence, int first, int hist, std::span<const int> window, const std::int32_t* winners,
                             cudaStream_t stream, std::uint32_t tree = 0);
    /// Proposal `k` of the queued draft as soon as the card has chosen it, before the draft is complete; -1 if it will not come early.
    std::int32_t early(int sequence, int k) const;
    /// The words of draft_tree::Table for the draft that `take` gave last, or none if the setup asked for no table.
    [[nodiscard]] std::span<const std::uint32_t> candidates(int sequence) const;
    /// The draft tree of those candidates (draft_tree::grow).
    [[nodiscard]] shifter::draft_tree::Grown grown(int sequence, float temperature) const;
    /// The tail of the next queued draft (the sequence's last draft was taken).
    void set_tail(int sequence, const std::int32_t* tail);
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
