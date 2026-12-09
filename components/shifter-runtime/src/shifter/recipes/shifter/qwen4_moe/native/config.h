// Qwen4 geometry read from the artifact, and the sizes that follow from it.
#pragma once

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
inline constexpr int kProjectionDecodeTileRows = 4096;
std::size_t workspace_bytes(const Geometry& geometry, int context, int columns,
                            int sequences = 1, int mtp_depth = 0, int output_rows = 128);

// Device memory left free at load for request-time growth: KV and index pages, score buffers,
// graphs captured while serving. The engine keeps it in the instance's budget.
inline constexpr std::size_t kRequestReserve = std::size_t(2) << 30;

} // namespace shifter_native::models::qwen4_moe
