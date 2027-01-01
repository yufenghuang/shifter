#pragma once
// What the GDN half layer of a window works on (gdn.h). Plain data, no SYCL: the engine fills it from its state (gdn_state.h).
#include <cstddef>
#include <cstdint>

namespace shifter_sycl::native::pass {

inline constexpr std::uint32_t kGdnWidth = 2048, kGdnInner = 4096, kGdnHeads = 32, kGdnKeyHeads = 16, kGdnHeadWidth = 128, kGdnChannels = 8192, kGdnRows = 8;
inline constexpr std::uint64_t kGdnState = std::uint64_t(kGdnInner) * 128, kGdnHistory = 3ull * kGdnChannels;      // floats

// SQ8 rows, borrowed from their owner.
struct GdnProjection {
    const std::byte* codes = nullptr;               // [stored][columns]
    const std::byte* scales = nullptr;              // BF16 [stored]
    const std::uint32_t* map = nullptr;             // [rows], the stored row of each row; null: they follow each other from `first`
    std::uint32_t first = 0, stored = 0;            // rows of the bank from `codes`; every map entry and first + rows lie below `stored`
};
struct GdnWeights {
    GdnProjection qkv, a, b, z;                     // [8192], [32], [32], [4096] x 2048; one input rotation serves the four
    GdnProjection output;                           // [2048] x 4096
    const std::byte *input_signs = nullptr, *output_signs = nullptr;                    // bytes, 255: minus. [2048], [4096]
    const float *taps = nullptr, *control_gain = nullptr, *gain = nullptr;              // [4][8192], [2][32], [128]
    bool resident = false;                          // all of it is in device memory
};

// What the recurrence of a window took in, by row: a later window folds the accepted rows into the state.
struct GdnRecords {
    float *query = nullptr, *key = nullptr;         // [rows][16][128]
    float* value = nullptr;                         // [rows][32][128]
    float *decay = nullptr, *beta = nullptr;        // [rows][32]
    float* norms = nullptr;                         // [rows][2][16]
};
struct GdnWindow {
    const float* input = nullptr;                   // [rows][2048]
    float* output = nullptr;                        // [rows][2048]
    const float* state = nullptr;                   // [4096][128], without the `pending` rows of `before`
    float* state_after = nullptr;                   // with them; another place than `state`. Untouched when pending is 0
    const float* history = nullptr;                 // [3][8192]
    float* history_after = nullptr;                 // behind all rows; another place than `history`
    float* snapshots = nullptr;                     // [rows][3][8192]: the history in front of each row
    GdnRecords records, before;                     // this window's, the previous one's: two places, the same distance apart field by field
    std::uint32_t path = 0;                         // the pending rows' places in `before`, four bits each (window_tree.h); 0: its first rows
    std::uint32_t tree = 0;                         // the window's rows as a draft tree (window_tree.h); 0: a line
    std::uint32_t pending = 0;                      // accepted rows of `before`, 0 to 8
    float query_scale = 0;
    float epsilon = 0;                              // of the query and key norms (the state's)
    float norm_epsilon = 0;                         // of the output norm (the layer's)
    bool sigmoid = false;
    int rows = 0;                                   // 1 to 8, one sequence
    int layer = -1;                                 // for logs and stamps
};

}  // namespace shifter_sycl::native::pass
