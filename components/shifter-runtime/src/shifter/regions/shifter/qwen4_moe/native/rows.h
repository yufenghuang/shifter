#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include "shifter/regions/shared/cuda/expert_slots.h"

namespace shifter_native::models::qwen4_moe {

using cuda_slots::StageLayer;
using cuda_slots::StagePlane;
using cuda_slots::ExpertSlotPlane;
using cuda_slots::ExpertSlotLayer;
using cuda_slots::count_routes;
using cuda_slots::stage_experts;
using cuda_slots::resolve_expert_slots;
using cuda_slots::stage_slot_layer;
using cuda_slots::seed_slot_layers;
using cuda_slots::kMaxStagePlanes;
using cuda_slots::kExpertSlotPlanes;

inline constexpr int kMaxEngramHeads = 16;
inline constexpr int kMaxNgrams = 4;

// Packed row sources for device-side input gathers. Token rows live in device memory; Engram rows
// live in pinned host memory mapped into the device address space. Every pointer is a device address.
struct RowTables {
    const std::uint8_t* token_codes = nullptr;
    const std::uint8_t* token_groups = nullptr;
    const std::uint16_t* token_scales = nullptr;
    int token_code_bytes = 0, token_group_bytes = 0;
    const std::uint8_t* const* shard_codes = nullptr;   // [shards]
    const std::uint8_t* const* shard_groups = nullptr;  // [shards]
    const std::uint16_t* const* shard_scales = nullptr; // [shards]
    const std::int64_t* shard_offsets = nullptr;        // [shards + 1]: first row of each shard, then the total
    int shards = 0, lex_code_bytes = 0, lex_group_bytes = 0;
    int heads = 0, ngrams = 0, ngram_heads = 0, eos = -1;
    std::int64_t vocab_offsets[kMaxEngramHeads]{}, vocab_sizes[kMaxEngramHeads]{};
    std::int64_t mult[kMaxNgrams]{};
    const std::int32_t* proposal_ids = nullptr;         // proposal-head index -> token, or null for identity
};

// Column b * width + t of row b holds step first_step + t. Step 0 is the row's pending token;
// step s > 0 is the proposal-head winner of draft step s - 1, at drafts[(s - 1) * draft_stride + b].
// Output planes follow the host staging layout (GatheredRows): codes, then groups, then BF16 scales
// of every row, for rows * width token rows and, when lex is set, rows * width * heads Engram rows.
struct RowBatch {
    const std::int32_t* pending = nullptr;      // [rows]
    const std::int32_t* drafts = nullptr;       // [steps][draft_stride]
    const std::int32_t* history = nullptr;      // [rows][2]: the two newest history tokens, oldest first
    const std::int32_t* history_size = nullptr; // [rows]
    int draft_stride = 0, rows = 0, width = 0, first_step = 0;
    unsigned char* tokens = nullptr;
    unsigned char* lex = nullptr;
};

cudaError_t gather_packed_columns(const RowTables& tables, const RowBatch& batch, cudaStream_t stream);

// KV streaming: a per-sequence VRAM cache of 4-token KV blocks for one QSA layer.
// Blocks live in slot pages laid out like KV pages; an extended page table per sequence holds its
// real pages and then its slot pages, so attention reads a cached block through a rewritten id.
struct KvSlotPlane {
    char* base;                  // the layer's plane base: page records are added to it
    int head_bytes, row_bytes;
};
struct KvResolveArgs {
    KvSlotPlane planes[4];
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
    int* work = nullptr;         // [sequence][1 + 2 * 2048]: blocks to fill and their slots
};
// After compact selection (stride 514 per column): cache the committed host blocks each row selects
// and point its selection at them. rows x width columns; row_slots maps rows to sequences (null: `sequence`).
// `stride` entries per column, the last holding the selected key count; entries are block ids
// (block_width 4, compact selection) or token positions (block_width 1).
cudaError_t resolve_kv_blocks(const KvResolveArgs& args, int* selected, const int* positions, const int* row_slots,
                              int rows, int width, cudaStream_t stream, int sequence = 0,
                              int stride = 514, int block_width = 4);



} // namespace shifter_native::models::qwen4_moe
