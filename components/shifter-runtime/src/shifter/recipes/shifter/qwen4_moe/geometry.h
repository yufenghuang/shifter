#pragma once

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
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

inline Geometry::Geometry(const nlohmann::json& config) {
    const auto& t = config.at("text_config");
    auto dim = [&](const char* key) {
        const int n = t.at(key).get<int>();
        if (n <= 0) throw std::invalid_argument(std::string("invalid Qwen4 dimension: ") + key);
        return n;
    };
    max_context = dim("max_position_embeddings");
    width = dim("hidden_size"); streams = dim("hc_count"); rank = dim("hc_lowrank");
    vocab = dim("vocab_size"); qk_heads = dim("linear_num_key_heads");
    v_heads = dim("linear_num_value_heads"); gdn_dim = dim("linear_key_head_dim");
    gdn_value_dim = dim("linear_value_head_dim");
    attn_heads = dim("num_attention_heads"); kv_heads = dim("num_key_value_heads");
    attn_dim = dim("head_dim"); intermediate = dim("moe_intermediate_size");
    shared = dim("shared_expert_intermediate_size"); experts = dim("num_experts");
    paths = dim("num_experts_per_tok"); engram_dim = dim("ple_embed_dim");
    ngrams = dim("ngram_size"); ngram_heads = dim("heads_per_ngram");
    ple_taps = dim("ple_conv_kernel_size"); ple_shards = dim("split_ngram_parts");
    selection_budget = dim("indexer_budget"); compression = dim("indexer_compress_ratio");
    index_dim = dim("indexer_head_dim"); index_heads = dim("indexer_n_heads");
    const auto gate = t.value("output_gate_type", std::string("silu"));
    if (gate != "silu" && gate != "sigmoid")
        throw std::invalid_argument("unsupported Qwen4 GDN output gate");
    sigmoid_gdn = gate == "sigmoid";
    eps = t.at("rms_norm_eps").get<float>();
    theta = t.at("rope_parameters").at("rope_theta").get<float>();
    rotary = int(attn_dim * t.at("rope_parameters").at("partial_rotary_factor").get<float>());
    eos = t.at("eos_token_id").get<int>();
    const auto ple = t.at("ple_layer_ids").get<std::vector<int>>();
    layers = t.at("layer_types").get<std::vector<std::string>>();
    if (layers.size() != std::size_t(dim("num_hidden_layers")) || ple.size() != 1 ||
        ple[0] <= 0 || ple[0] > int(layers.size()) || streams != 4 ||
        width % 512 || intermediate % 512 || experts > 256 || paths > std::min(32, experts) ||
        v_heads % qk_heads ||
        attn_heads % kv_heads || rotary <= 0 || rotary % 2 || rotary > std::min(attn_dim, index_dim) ||
        ngrams != 3 ||
        engram_dim % ((ngrams - 1) * ngram_heads) || selection_budget % compression)
        throw std::invalid_argument("incompatible Qwen4 model topology or dimensions");
    if (index_heads != 4 || dim("indexer_kv_heads") != 1 || index_dim != 128)
        throw std::invalid_argument("no Qwen4 QSA index binding for this head layout");
    if (dim("linear_conv_kernel_dim") != 4)
        throw std::invalid_argument("no Qwen4 GDN convolution binding for this tap count");
    if (std::any_of(layers.begin(), layers.end(), [](const auto& layer) {
            return layer != "linear_attention" && layer != "full_attention";
        })) throw std::invalid_argument("unsupported Qwen4 mixer");
    ple_layer = ple[0] - 1;
}

} // namespace shifter_native::models::qwen4_moe
