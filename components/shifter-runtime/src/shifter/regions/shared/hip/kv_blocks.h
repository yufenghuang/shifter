#include "hip/hip_runtime.h"
#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace shifter_native::cuda_kv {

// KV streaming: a per-sequence VRAM cache of 4-token KV blocks for one attention layer.
// Blocks live in slot pages laid out like KV pages; an extended page table per sequence holds its
// real pages and then its slot pages, so attention reads a cached block through a rewritten id.
//
// Fixed by the kernels: pages of 64 tokens, blocks of 4, four planes (keys, values and their scales), and at most
// kMaxFills new blocks per row and call. Head count, plane sizes and the width of a selection are parameters.
inline constexpr int kPageBlocks = 16, kMaxFills = 2048, kWorkWords = 1 + 2 * kMaxFills;

struct SlotPlane {
    char* base;                  // the layer's plane base: page records are added to it
    int head_bytes, row_bytes;
};
struct ResolveArgs {
    SlotPlane planes[4];
    const std::int64_t* tables;  // real page records, [sequence][logical_pages]
    std::int64_t* ext;           // this layer's extended tables, [sequence][stride_ext]
    const unsigned char* resident;  // per pool page: device-resident (read in place)
    std::int64_t page_bytes;
    int logical_pages, stride_ext, slots, heads;
    int* slot_of_block;          // [sequence][logical_pages * 16], -1 when not cached
    int* block_of_slot;          // [sequence][slots]
    unsigned* stamp;             // [sequence][slots]: epoch of last use
    unsigned char* referenced;   // [sequence][slots]: CLOCK second chance
    unsigned* clock;             // [sequence][2]: hand, epoch
    unsigned long long* stats = nullptr;  // optional: hits, misses, uncached, calls, ghost hits
    const int* quota = nullptr;
    unsigned* page_misses = nullptr;       // optional: off-device block reads per physical page
    const int* shared_owner = nullptr;     // optional: cache owner lane for a shared physical page
    const int* shared_logical = nullptr;   // the owner's logical page number
    int* work = nullptr;         // [sequence][kWorkWords]: blocks to fill and their slots
};
// After compact selection (stride 514 per column): cache the committed host blocks each row selects
// and point its selection at them. rows x width columns; row_slots maps rows to sequences (null: `sequence`).
// `stride` entries per column, the last holding the selected key count; entries are block ids
// (block_width 4, compact selection) or token positions (block_width 1).
hipError_t resolve_blocks(const ResolveArgs& args, int* selected, const int* positions, const int* row_slots,
                              int rows, int width, hipStream_t stream, int sequence = 0,
                              int stride = 514, int block_width = 4);

} // namespace shifter_native::cuda_kv
