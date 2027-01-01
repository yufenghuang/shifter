#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>
#include "shifter/regions/shared/hip/expert_slots.h"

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
    const std::uint32_t* tree = nullptr;        // rows 1: the window's draft tree (native/host/window_tree.h) on the card; null or 0: a line
};

hipError_t gather_packed_columns(const RowTables& tables, const RowBatch& batch, hipStream_t stream);

} // namespace shifter_native::models::qwen4_moe
