#pragma once
// The full-attention half layer of a verification window as typed launches: one call appends them, in the order of the present engine.
//
//   launch                          groups x threads (4 rows)    runs behind
//   1 index projection (BF16)       8 x 16; sparse 40 x 16       the input; one launch a piece of the bank
//   2 index rows                    20 x 4                       1
//   3 index keys                    1 to 2 blocks x 4            2; only when the window completes a block of `ratio` positions
//   sparse: pack queries            4 x 4                        2
//           score                   blocks x 1 x 4               3, pack
//           select                  4 x 8                        score
//   4 rotate the input              16 x 8                       the input
//   5 QG, K, V projections          576 x 16, 18.9 MB            4
//   6 norms, positions, gate        72 x 8                       5
//   7 append K, V to the cache      8 x 1                        6
//   8 attention by splits           splits x 2 x 4, 8 threads    7, select
//   9 join of the splits            64 x 8                       8
//  10 rotate the output             32 x 8                       9
//  11 output projection             128 x 16, 8.4 MB             10
//
// 1 to 3 share nothing with 4 to 7: the ranges say so, and a dense layer needs them only in a LATER pass. No kernel here has a link.
//
// The state (cache, ring, keys) is borrowed. The launches write only the positions frontier .. frontier + rows, the ring rows of these
// positions and the blocks that they complete, all of them before they are read, so the same pass can be run again; no counter moves here.
// The owner advances its frontier once, when the pass has succeeded.
#include "gdn.h"

namespace shifter_sycl::native::pass {

inline constexpr std::uint32_t kAttentionWidth = 2048, kAttentionHeads = 16, kAttentionKvHeads = 2, kAttentionHeadWidth = 256, kAttentionInner = 4096;
inline constexpr std::uint32_t kIndexRows = 640, kIndexKeyRow = 512;       // four query heads, then the key: 128 rows each
inline constexpr std::uint32_t kPagePositions = 64, kCacheWords = 129;     // words of one position and head: K codes, V codes, the two scales
inline constexpr int kIndexSlices = 4;

struct AttentionWeights {
    GdnProjection qg, k, v;                         // SQ8 [8192], [512], [512] x 2048; one input rotation serves the three
    GdnProjection output;                           // SQ8 [2048] x 4096
    const std::byte *input_signs = nullptr, *output_signs = nullptr;        // bytes, 255: minus. [2048], [4096]
    const float *q_gain = nullptr, *k_gain = nullptr;                       // [256] each
    // The index projection, BF16 [640][2048]: up to four pieces in row order, together all 640 rows; a dense window does with those from 512 on.
    struct Slice { const std::byte* rows = nullptr; std::uint32_t first = 0, count = 0; } index[kIndexSlices];
    const float* index_q_gain = nullptr;            // [128]
    const std::byte* index_k_gain = nullptr;        // BF16 [128], the gain minus 1
    std::uint32_t bits = 0;                         // of QG, K, V and the output: 8; other formats go down the present path
    bool resident = false;                          // all of it is in device memory
};

struct AttentionWindow {
    const float* input = nullptr;                   // [rows][2048]
    float* output = nullptr;                        // [rows][2048]
    // K and V, INT8 and protected: capacity rounded up to pages of 64 positions, x 2 heads x 129 words
    std::uint32_t* cache = nullptr;
    const std::uint32_t* pages = nullptr;           // [(capacity + 63) / 64]
    std::uint32_t capacity = 0;                     // positions
    std::byte* ring = nullptr;                      // BF16 [ring_rows][128]: the index keys of the last positions
    std::uint32_t ring_rows = 0;
    std::byte* keys = nullptr;                      // INT8 [capacity / ratio][128]
    std::uint32_t* key_scales = nullptr;            // FP16 [capacity / ratio], two a word
    const std::uint32_t* table = nullptr;           // [rows][4], filled by attention_table; host memory that the card reads, the same for all layers of a pass
    std::uint32_t frontier = 0;                     // positions in front of the window
    std::uint32_t rotary = 0, index_rotary = 0;     // columns that turn
    float theta = 0, epsilon = 0, index_theta = 0, index_epsilon = 0;
    std::uint32_t ratio = 0, budget = 0;            // positions a block, positions a sparse row selects
    std::uint32_t tree = 0;                         // the window's rows as a draft tree (window_tree.h); 0: a line
    std::uint32_t split_chunk = 0;                  // 0: the partition of consistent decoding; else a multiple of 32
    bool axes = false;                              // positions of a prompt with images: not here
    int rows = 0;                                   // 2 to 8, one sequence
    int layer = -1;                                 // for logs and stamps
};

struct AttentionPlan {
    bool sparse = false;
    std::uint32_t old_blocks = 0, blocks = 0;       // complete blocks in front of the window and behind it
    std::uint32_t list = 0, stride = 0;             // capacity and stride of a row's shortlist; 0: dense
    std::uint32_t chunk = 0, splits = 0;            // positions a split; splits: bits depend on `chunk`, never on `rows`, up to 8,192 positions
};
AttentionPlan attention_plan(const AttentionWindow& window);

// Fills window.table's memory from the host, before the pass is launched and never while one runs.
void attention_table(const AttentionWindow& window, std::uint32_t* table);

std::size_t attention_scratch_floats(const AttentionWindow& window);

// Whether this layer's weights and this window can run here; one "no" sends the whole pass down the present path.
bool attention_supported(const AttentionWeights& weights, const AttentionWindow& window);

// Appends the half layer to `out`. Call only after attention_supported. The scratch belongs to it until its last launch has ended.
void attention(const AttentionWeights& weights, const AttentionWindow& window, float* scratch, std::vector<Launch>& out);

}  // namespace shifter_sycl::native::pass
