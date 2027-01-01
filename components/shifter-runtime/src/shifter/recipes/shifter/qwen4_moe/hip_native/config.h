#include "hip/hip_runtime.h"
// Qwen4 geometry read from the artifact, and the sizes that follow from it.
#pragma once

#include "shifter/recipes/types/hip/native/core/linear_attention_state.h"
#include "shifter/recipes/types/hip/native/core/tiered.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace shifter_native::models::qwen4_moe {

struct Geometry {
    int width, streams, rank, vocab, qk_heads, v_heads, gdn_dim, gdn_value_dim, attn_heads, kv_heads,
        attn_dim, rotary, intermediate, shared, experts, paths, engram_dim, ngrams,
        ngram_heads, ple_taps, ple_layer, ple_shards, eos, selection_budget, compression,
        index_dim, index_heads, max_context;
    float eps, theta;
    bool sigmoid_gdn;
    std::vector<std::string> layers;

    int full_width() const { return width * streams; }
    int gdn_channels() const { return 2 * qk_heads * gdn_dim + v_heads * gdn_value_dim; }

    explicit Geometry(const nlohmann::json& artifact);
};

int validate_capacity(int capacity, int chunk, int model_limit);
// Layers that keep KV and an index: the full-attention ones a stage owns (all if `owned` is empty) and a drafter of its
// own. At least one, because a stage of recurrent layers only still has page tables.
int kv_layer_count(const Geometry& geometry, const std::vector<int>& owned, bool native_draft);
// The recurrent state of one sequence: the linear-attention layers a stage owns (all if `owned` is empty). At least one,
// because a stage of full-attention layers only still has a state image. Allocation and declared size both use it.
LinearAttentionStateSpec linear_state_spec(const Geometry& geometry, const std::vector<int>& owned);
inline constexpr int kProjectionDecodeTileRows = 4096;
// The most columns one verification pass takes: every sequence's drafted window, or one window of supplied tokens.
inline int verifier_columns(int sequences, int mtp_depth, int supplied_rows) {
    return std::max(sequences * (mtp_depth + 1), supplied_rows);
}
// Prefill with narrow_pass 2 and INT8 activations, cache and index: attention and GDN take a chunk in windows of this many rows, the mixers
// and the experts take it whole. The stages of a layer split pass whole chunks on, so they stay out.
inline constexpr int kPrefillWindow = 4096;
constexpr bool prefills_in_windows(int narrow_pass, bool a8_prefill, bool int8_kv, bool int8_index, bool layer_split) {
    return narrow_pass > 1 && a8_prefill && int8_kv && int8_index && !layer_split;
}
// Calls of at least this many rows compute the Engram step in place.
inline constexpr int kEngramFusedRows = 512;
// `windows`: prefills_in_windows holds, and only what those paths keep is planned.
std::size_t workspace_bytes(const Geometry& geometry, int context, int columns,
                            int sequences = 1, int mtp_depth = 0, int output_rows = 128, int supplied_rows = 0, bool windows = false);

// Device memory left free at load for request-time growth: KV and index pages, score buffers,
// graphs captured while serving. The engine keeps it in the instance's budget.
inline constexpr std::size_t kRequestReserve = std::size_t(2) << 30;
// Captured graphs may take this much before the first measurement.
inline constexpr std::size_t kInitialGraphBudget = std::size_t(128) << 20;

// Rows of the index key ring. Pooling consumes the current compressed block: keep a full forward window and the partial
// block before it, so that save_index can publish the entire window before pooling.
inline int index_ring_rows(int context, int batch, int compression) {
    return std::min(context, (batch + 3 * compression - 1) / compression * compression);
}

// Score buffers and slack a runtime keeps free; captured graphs come on top.
inline std::size_t score_headroom(int columns, int vocab) {
    return std::size_t(columns) * vocab * 6 + 2 * TieredBuffer::kChunk;
}

} // namespace shifter_native::models::qwen4_moe
