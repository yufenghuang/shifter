#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/config.h"

#include "shifter/recipes/shifter/qwen4_moe/hip_native/load/weights.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program.h"
#include "shifter/recipes/shared/hip/common/context/paged_kv.h"
#include "shifter/recipes/types/hip/native/core/tiered.h"

#include "shifter/regions/shifter/qwen4_moe/hip/qsa.h"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/packed_products.h"
#include "shifter/recipes/types/hip/native/core/layout.h"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/pass/drafter.h"
#include "shifter/native/hip_include/shifter_native/ops/gated_delta_net.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/plan.h"

#include <algorithm>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe {

Geometry::Geometry(const nlohmann::json& config) {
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
    if (!supports_qsa_index_layout(index_heads, dim("indexer_kv_heads"), index_dim))
        throw std::invalid_argument("no Qwen4 QSA index binding for this head layout");
    if (dim("linear_conv_kernel_dim") != 4)
        throw std::invalid_argument("no Qwen4 GDN convolution binding for this tap count");
    if (std::any_of(layers.begin(), layers.end(), [](const auto& layer) {
            return layer != "linear_attention" && layer != "full_attention";
        })) throw std::invalid_argument("unsupported Qwen4 mixer");
    ple_layer = ple[0] - 1;
}

int validate_capacity(int capacity, int chunk, int model_limit) {
    if (capacity <= 0 || capacity > model_limit)
        throw std::invalid_argument("invalid Qwen4 context capacity for this checkpoint");
    if (chunk <= 0 || chunk > 8192)
        throw std::invalid_argument("invalid Qwen4 CUDA batch size");
    return capacity;
}

std::size_t workspace_bytes(const Geometry& g, int context, int columns, int sequences,
                            int mtp_depth, int output_rows, int supplied_rows, bool windows) {
    const int full = g.full_width();
    const int query = g.attn_dim * g.attn_heads, kv = g.attn_dim * g.kv_heads;
    const int key = g.gdn_dim * g.qk_heads, value = g.gdn_value_dim * g.v_heads;
    const int controls = g.v_heads, index = g.index_dim * (g.index_heads + 1);
    const int selected = g.selection_budget + g.compression - 1;
    const int blocks = (context + g.compression - 1) / g.compression;
    const int lanes = std::min(sequences, columns);
    const int verifier = std::min(columns, verifier_columns(lanes, mtp_depth, supplied_rows));
    const int catch_up = mtp_depth && lanes > 1 ? std::min(verifier, std::max(lanes * mtp_depth, supplied_rows)) : 0;
    const int scored = std::min(columns, std::max(output_rows, verifier));
    const int window = windows ? std::min(columns, kPrefillWindow) : columns;

    // Every projection can use a decoded BF16 tile. Channel A8 may keep
    // the decoded codes and a transposed correction operand live together.
    const auto projection = [&](WorkspaceLayoutBuilder& layout, int rows, int width, int count, bool channel) {
        {
            const auto scope = layout.scope();
            (void)layout.alloc(DType::BF16, {width, std::min(rows, kProjectionDecodeTileRows)});
        }
        const auto products = [&](int columns, bool narrow) {
            const auto scope = layout.scope();
            (void)layout.alloc(DType::FP32, {width, columns, narrow ? 2 : 1});
            if (narrow) (void)layout.alloc(DType::BF16, {width, columns, 2});
            if (channel && columns >= 32) {
                (void)layout.alloc_bytes(std::size_t(rows) * width);
                (void)ops::detail::allocate_pquant_a8(layout, rows, width, columns, true, windows ? -1 : 1);     // -1: joined rows keep codes for each part
            }
        };
        // Only the kernels of narrow calls keep activations in several forms; a wide one rotates them once and quantizes them.
        products(windows ? std::min(count, kNarrowHcColumns) : count, true);
        if (windows) products(count, false);
    };
    const auto mixer = [&](WorkspaceLayoutBuilder& l, int n) {
        (void)l.alloc(DType::BF16, {full, n, 2});
        (void)l.alloc(DType::FP32, {full, windows ? std::min(n, kNarrowHcColumns) : n, 2});
        (void)l.alloc(DType::BF16, {g.rank, n});
        (void)l.alloc(DType::FP32, {g.streams, n});
        (void)l.alloc(DType::BF16, {full, g.rank});
        (void)l.alloc(DType::BF16, {full, g.streams});
        projection(l, g.rank, full, n, true);
        projection(l, full, g.rank, n, true);
    };
    const auto recurrence = [&](WorkspaceLayoutBuilder& l, int n) {
        (void)l.alloc(DType::BF16, {2 * (key + value) + 2 * value + g.width + 2 * controls, n});
        (void)l.alloc(DType::BF16, {g.width, 2 * controls});
        (void)l.alloc(DType::FP32, {2 * controls, n});
        {
            const auto scope = l.scope();
            projection(l, g.gdn_channels() + value, g.width, n, true);
        }
        {
            const auto scope = l.scope();
            if (ops::detail::gated_delta_net::supports_tuned_recurrence(g.gdn_dim, g.gdn_value_dim))
                (void)l.alloc_bytes(ops::gated_delta_net_workspace_capacity_bytes(g.qk_heads, g.v_heads, 1, n));
        }
        projection(l, g.width, value, n, true);
    };
    const auto attention = [&](WorkspaceLayoutBuilder& l, int n, int chains) {
        // Joined QKV and selected rows may be prepared outside the per-row
        // attention calls. In the concurrent verifier their scratch lives
        // until the completion events on all row streams have joined.
        (void)l.alloc(DType::BF16, {2 * query + 2 * kv + index + query, n});
        const auto row_chain = [&](WorkspaceLayoutBuilder& l, int rows) {
            const auto partials = [&](int splits) {
                // The readers of an INT8 cache split the keys, 16 times at most, only for fewer rows than a tile takes.
                if (windows) (void)allocate_qsa_partials(l, g.attn_dim, g.attn_heads, 1, std::max(rows, 17 * std::min(rows, kQsaTiledMinRows)));
                else (void)allocate_qsa_partials(l, g.attn_dim, g.attn_heads, splits, rows);
            };
            (void)l.alloc(DType::BF16, {6 * query + 3 * kv + 2 * index, rows});
            projection(l, 2 * query + 2 * kv, g.width, rows, true);
            projection(l, g.width, query, rows, true);
            if (supports_tuned_qsa(g.attn_dim, g.attn_heads, g.kv_heads)) {
                const auto scope = l.scope();
                partials(16);
            }
            if (context <= selected) return;
            (void)l.alloc(DType::I32, {std::max(selected + 1, kCompactDecodeStride), rows});
            (void)l.alloc(DType::BF16, {g.index_dim, g.index_heads, rows});
            (void)l.alloc(DType::I8, {g.index_dim, g.index_heads, rows});
            (void)l.alloc(DType::FP32, {3, g.index_heads, rows});
            const int portable_tile = std::clamp(int(kQsaIndexScoreBytes / (sizeof(float) *
                std::size_t(blocks) * g.index_heads)), 1, rows);
            const int fused_tile = std::clamp(int(kQsaFusedIndexScoreBytes / (sizeof(float) *
                std::size_t(blocks))), 1, rows);
            const auto tile = [&](int tile_rows, int floats) {
                const auto scope = l.scope();
                (void)l.alloc(DType::FP32, {qsa_score_row_stride(blocks), floats, tile_rows});
                (void)l.alloc(DType::BF16, {g.index_dim, g.index_heads, tile_rows});
                (void)l.alloc_bytes(qsa_index_selection_workspace(blocks, tile_rows));
            };
            if (windows) {      // one tile of scores: fused ones, or for fewer rows the BLAS products of every head and their sum
                tile(fused_tile, 1);
                tile(std::min(portable_tile, kQsaTiledMinRows), g.index_heads + 1);
            } else {
                const auto scope = l.scope();
                (void)l.alloc(DType::FP32, {blocks, std::max(portable_tile * g.index_heads, fused_tile)});
                (void)l.alloc(DType::I32, {(blocks + 3) / 4 * 4, g.index_heads, portable_tile});
                (void)l.alloc(DType::BF16, {g.index_dim, g.index_heads, portable_tile});
                (void)l.alloc_bytes(qsa_index_selection_workspace(blocks, std::max(portable_tile, fused_tile)));
            }
            if (supports_tuned_qsa(g.attn_dim, g.attn_heads, g.kv_heads)) {
                partials(std::max(16, qsa_max_partitions(selected, rows)));
                (void)l.alloc_bytes(qsa_tiled_selection_workspace(context, rows));
            }
        };
        if (chains == 1) {
            row_chain(l, n);
        } else {
            WorkspaceLayoutBuilder chain;
            row_chain(chain, (n + chains - 1) / chains);
            // A row stream can still be reading any part of its high-water
            // range while the next row stream is launched.
            for (int row = 0; row < chains; ++row) (void)l.alloc_bytes(chain.peak_bytes());
        }
    };
    const auto experts = [&](WorkspaceLayoutBuilder& l, int n) {
        (void)l.alloc(DType::I32, {g.paths, n});
        (void)l.alloc(DType::FP32, {g.paths + 1, n});
        (void)l.alloc(DType::BF16, {g.experts + 8, n});   // router logits, wide windows pad the column stride
        {
            const auto scope = l.scope();
            (void)l.alloc(DType::BF16, {3 * g.intermediate + g.width, n * g.paths});
        }
        if (ops::supports_packed_routed_swiglu_a8(g.width, g.intermediate, g.experts, g.paths)) {
            // Packed routed experts run on the side stream while the shared
            // expert launches on the main stream.
            for (const bool a8 : {false, true}) {
                const auto scope = l.scope();
                (void)ops::allocate_fused_moe_gate(l, g.width, n, a8);
                (void)ops::allocate_fused_moe_down(l, g.intermediate, n, g.paths, a8);
                if (a8) (void)l.alloc_bytes(std::size_t(std::min(n, 32)) * (g.paths + 1) * g.width * sizeof(float));   // route outputs
            }
            (void)l.alloc_bytes(ops::packed_routed_swiglu_workspace(n));
        }
        (void)l.alloc(DType::BF16, {3 * g.shared + g.width, n});
        projection(l, 2 * g.shared, g.width, n, true);
        projection(l, g.width, g.shared, n, true);
    };

    WorkspaceLayoutBuilder l;
    // Ingress, residual streams, carried update, and phase control vectors.
    (void)l.alloc(DType::BF16, {g.engram_dim + full + 3 * g.width + g.streams, columns});
    (void)l.alloc(DType::I64, {columns, 4});
    (void)l.alloc(DType::BF16, {2 * full, std::min(columns, 4)});
    {
        const auto scope = l.scope();
        if (windows) {
            // Keys and values, then their gates and norms in place. Only calls of fewer rows than kEngramFusedRows hold every step.
            (void)l.alloc(DType::BF16, {full + g.width, columns});
            projection(l, full, g.engram_dim, columns, true);
            (void)l.alloc(DType::BF16, {full, std::max(2 * columns, 8 * std::min(columns, kEngramFusedRows)) + (g.ple_taps - 1) * g.ngrams});
        } else {
            (void)l.alloc(DType::BF16, {full, 8 * columns + (g.ple_taps - 1) * g.ngrams});
            projection(l, full, g.engram_dim, columns, true);
        }
    }
    {
        const auto scope = l.scope();
        mixer(l, columns);
    }
    {
        const auto scope = l.scope();
        recurrence(l, window);
    }
    {
        const auto scope = l.scope();
        attention(l, window, 1);
    }
    {
        const auto scope = l.scope();
        experts(l, columns);
    }
    // Batched verifier attention can overlap lanes, and the catch-up block
    // can overlap the main score head. Keep both ranges in that layout.
    if (lanes > 1) {
        const auto scope = l.scope();
        attention(l, verifier, lanes);
    }
    (void)l.alloc(DType::BF16, {g.width, scored});
    if (catch_up) {
        (void)l.alloc(DType::BF16, {2 * full + 4 * g.width, catch_up});
        WorkspaceLayoutBuilder side;
        {
            const auto scope = side.scope();
            attention(side, catch_up, lanes);
        }
        {
            const auto scope = side.scope();
            experts(side, catch_up);
        }
        (void)l.alloc_bytes(side.peak_bytes());
    }
    (void)l.alloc(DType::BF16, {g.vocab, scored});
    projection(l, g.vocab, g.width, scored, false);
    return l.peak_bytes();
}

int kv_layer_count(const Geometry& geometry, const std::vector<int>& owned, bool native_draft) {
    const auto attends = [&](std::size_t layer) { return geometry.layers.at(layer) == "full_attention"; };
    int count = native_draft;
    if (owned.empty())
        for (std::size_t layer = 0; layer < geometry.layers.size(); ++layer) count += attends(layer);
    else
        for (const int layer : owned) count += attends(std::size_t(layer));
    return std::max(count, 1);
}

LinearAttentionStateSpec linear_state_spec(const Geometry& geometry, const std::vector<int>& owned) {
    const auto recurs = [&](std::size_t layer) { return geometry.layers.at(layer) == "linear_attention"; };
    int count = 0;
    if (owned.empty())
        for (std::size_t layer = 0; layer < geometry.layers.size(); ++layer) count += recurs(layer);
    else
        for (const int layer : owned) count += recurs(std::size_t(layer));
    return {std::uint32_t(std::max(count, 1)), geometry.gdn_channels(), 3, geometry.v_heads, geometry.gdn_value_dim,
            geometry.gdn_dim, DType::BF16};
}

ResourceSizes resource_sizes(const nlohmann::json& root, int context, int chunk, int sequences,
                             int mtp_depth, const std::string& proposal_head, std::string_view kv_format,
                             bool elastic_workspace, bool direct_expert_io, int output_rows, bool external_drafter,
                             const std::vector<int>& owned_layers, int supplied_rows, int narrow_pass, bool a8_prefill,
                             std::string_view index_format) {
    const Geometry geometry(root);
    const bool native_draft = mtp_depth > 0 && !external_drafter;
    const auto kv_storage = resolve_qsa_storage(kv_format, geometry.attn_dim, geometry.attn_heads, geometry.kv_heads);
    const bool windows = prefills_in_windows(narrow_pass, a8_prefill, kv_storage == KvCacheStorage::Int8HadamardVector,
        resolve_protected_qsa_index(index_format, geometry.index_heads, geometry.index_dim), !owned_layers.empty());
    validate_capacity(context, chunk, geometry.max_context);
    ResourceSizes sizes;
    const auto base = WeightBanks::host_weight_requirement(root, false, true);
    const auto host = WeightBanks::host_weight_requirement(root, false, false);
    sizes.fixed_host = base;
    sizes.engram = host > base ? host - base : 0;
    sizes.experts = WeightBanks::host_weight_requirement(root, true, false) - host;
    sizes.resident = WeightBanks::resident_weight_bytes(root, native_draft, loads_short_head(proposal_head));
    const int verifier = verifier_columns(sequences, mtp_depth, supplied_rows);
    sizes.workspace = workspace_bytes(geometry, context,
        elastic_workspace ? verifier : std::max(chunk, verifier), sequences, mtp_depth, output_rows, supplied_rows, windows);
    sizes.file_staging = WeightBanks::file_staging_requirement(root, direct_expert_io);
    sizes.expert_staging = WeightBanks::expert_staging_floor(root);
    sizes.ingress = std::size_t(geometry.width) * sizeof(std::uint16_t);
    sizes.staging_chunk = TieredBuffer::kChunk;
    LayoutBuilder kv_tables;
    const auto kv_layout = models::context::plan_paged_kv_cache(kv_tables,
        kv_layer_count(geometry, owned_layers, native_draft), context, geometry.kv_heads, geometry.attn_dim, kv_storage, sequences);
    sizes.kv_page = kv_layout.pages.page_bytes;
    sizes.kv_context = kv_layout.execution_tables.spec.logical_page_capacity * sizes.kv_page;
    sizes.kv_tables = kv_tables.finish(256);
    StateImageBuilder linear_state;
    (void)plan_linear_attention_state(linear_state, linear_state_spec(geometry, owned_layers));
    sizes.linear_state = std::size_t(sequences) * linear_state.finish().image_bytes;
    sizes.request_reserve = kRequestReserve;
    const auto slots = std::size_t(sequences);
    sizes.draft_state = slots * kv_layer_count(geometry, owned_layers, native_draft) *
        index_ring_rows(context, chunk, geometry.compression) * geometry.index_dim * sizeof(std::uint16_t);
    if (mtp_depth) sizes.draft_state += (sequences > 1 ? slots + 1 : 1) * (sizes.linear_state / slots);
    if (native_draft) {
        const std::size_t row = std::size_t(geometry.full_width()) * sizeof(std::uint16_t), wide = std::size_t(chunk) + 1;
        sizes.draft_state += sequences == 1 ? wide * row : (wide + slots * (mtp_depth + 2)) * row;
    }
    sizes.headroom = score_headroom(verifier, geometry.vocab);
    sizes.graph_budget = kInitialGraphBudget;
    return sizes;
}

} // namespace shifter_native::models::qwen4_moe
