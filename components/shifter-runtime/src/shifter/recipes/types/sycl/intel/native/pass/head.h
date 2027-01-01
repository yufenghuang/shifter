#pragma once
// The two ends of a verification pass and what hangs off its middle, as typed launches over the present kernels. Each function appends to `out`:
//
//   token_embedding   1  the packed embedding rows of the host, decoded into the four residual streams
//   engram_rows       1  the packed n-gram rows of the host, decoded. Independent of everything in front of the Engram layer: verify.cpp may issue it late
//   engram            6  the pending update into the residual (5 without one); key and value projection (BF16); norms and gate; history snapshots; convolution
//   tap               1  a tap layer's `hidden` into the drafter's ring
//   embedding_tap     1  the normalized embeddings, from stream 0 of the residual: behind token_embedding and in front of layer 0
//   head              8  last HyperConnection read (norm, rotate, down, activate, up, mix), rotation, SQ6 output head; with `chosen` 2 more: argmax
//
// No kernel here has a link. Nothing that a pass reads is changed by it (the Engram history has a place behind the window), so it can be run again;
// no position moves here, the owner advances its own once, when the pass has succeeded.
#include "attention.h"

namespace shifter_sycl::native::pass {

inline constexpr std::uint32_t kStreams = 4, kStreamWidth = 2048, kChannels = kStreams * kStreamWidth, kHeadRank = 256;
inline constexpr std::uint32_t kTapPositions = 4096, kTapLayers = 5, kArgmaxChunks = 64;

// Rows of a table as the host gathered them: SQ4, SQ5, SQ6 or INT8, `stride` bytes each, and a BF16 gain in the low half of a word a row.
struct PackedRows {
    const std::byte* rows = nullptr;                // host memory that the card reads, complete before the launch is issued
    const std::uint32_t* gains = nullptr;           // the same
    std::uint32_t stride = 0;
};
bool packed_rows_supported(const PackedRows& packed, std::uint32_t width);
// residual: [rows][4][2048]
void token_embedding(const PackedRows& packed, float* residual, int rows, std::vector<Launch>& out);
// ngrams: [rows][heads x width]; `packed` holds rows x heads rows of `width` columns
void engram_rows(const PackedRows& packed, std::uint32_t heads, std::uint32_t width, float* ngrams, int rows, int layer, std::vector<Launch>& out);

struct EngramWeights {
    std::uint32_t columns = 0;                      // of the n-gram rows: heads x width
    AttentionWeights::Slice key[kIndexSlices], value[kIndexSlices];         // BF16 [8192][columns], [2048][columns], in pieces in row order
    const float *key_gain = nullptr, *query_gain = nullptr, *conv_gain = nullptr;       // [8192] each
    const float* filter = nullptr;                  // [8192][taps]
    std::uint32_t taps = 0, dilation = 0;
    bool resident = false;
};
struct EngramStep {
    float* residual = nullptr;                      // [rows][4][2048], updated in place
    const float* pending = nullptr;                 // [rows][2048], the layer's update in front, applied first; null: none
    const float* pending_gates = nullptr;           // [rows][4], with it
    const float* ngrams = nullptr;                  // [rows][columns]
    const float* history = nullptr;                 // [(taps - 1) x dilation][8192]: of the accepted positions
    float* history_after = nullptr;                 // behind all rows; another place than `history`
    float* snapshots = nullptr;                     // [rows] histories: the one in front of each row; another place than the two
    float epsilon = 0;
    std::uint32_t tree = 0;                         // GdnWindow::tree
    int rows = 0;                                   // 2 to 8, one sequence
    int layer = -1;
};
std::uint64_t engram_history_floats(const EngramWeights& weights);
std::size_t engram_scratch_floats(int rows);
bool engram_supported(const EngramWeights& weights, const EngramStep& step);
void engram(const EngramWeights& weights, const EngramStep& step, float* scratch, std::vector<Launch>& out);

// ring: BF16 [5][4096][2048], a row at position & 4095. `index` is the tap's number, 0 to 4.
void tap(const float* hidden, std::byte* ring, std::uint32_t index, std::uint32_t frontier, int rows, int layer, std::vector<Launch>& out);
// gain: [2048], minus 1. embeddings: [rows][2048]
void embedding_tap(const float* residual, const float* gain, float epsilon, float* embeddings, int rows, std::vector<Launch>& out);

struct HeadWeights {
    GdnProjection down, up;                         // SQ8 [256] x 8192 with signs, [8192] x 256 without; no maps
    const std::byte* down_signs = nullptr;          // [8192]
    const float* gain = nullptr;                    // [8192], as the engine binds it
    float epsilon = 0;
    // The output head, SQ6 [vocab] x 2048 in rows of 1,664 bytes, scales BF16. `first` and `stored` count such rows; no map.
    GdnProjection output;
    const std::byte* output_signs = nullptr;        // [2048]
    std::uint32_t vocab = 0;
    std::uint32_t bits = 0, output_bits = 0;        // 8 and 6; other formats go down the present path
    bool resident = false;
};
struct HeadStep {
    float* residual = nullptr;                      // [rows][4][2048], updated in place
    const float* pending = nullptr;                 // [rows][2048], the last layer's update; null: it is in the residual already
    const float* pending_gates = nullptr;           // [rows][4], with it
    float* logits = nullptr;                        // [rows][vocab]
    std::uint32_t* chosen = nullptr;                // [rows], host memory: the first index of the largest logit. The host puts 0xffffffff there before the
                                                    // pass is issued and polls. null: no argmax, somebody else reads the logits
    int rows = 0;                                   // 2 to 8
};
std::size_t head_scratch_floats(int rows);
bool head_supported(const HeadWeights& weights, const HeadStep& step);
void head(const HeadWeights& weights, const HeadStep& step, float* scratch, std::vector<Launch>& out);

}  // namespace shifter_sycl::native::pass
