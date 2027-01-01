#pragma once

#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/paged_kv_cache.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/types/cuda/native/core/window_tree_rows.h"

#include <algorithm>

namespace shifter_native::models::qwen4_moe {

// Index state of up to eight sequences in one batched step: column i belongs to row i / width.
inline constexpr int kQsaMaxRows = 8;
struct QsaRows {
    int count = 0, width = 1;
    void* ring[kQsaMaxRows]{};    // raw index keys, BF16 [index_dim, ring]
    void* pooled[kQsaMaxRows]{};  // pooled INT8 index blocks [128, blocks]
    void* scales[kQsaMaxRows]{};  // FP16 block scales
};
struct QsaRowInts { int values[16]{}; };
void upload_row_ints(Tensor& out, const QsaRowInts& values, int count, CudaExecutionView exec);
void save_index_rows(const Tensor& packed, const QsaRows& rows, Tensor& queries, const Tensor& positions,
                     int key_dim, int ring, CudaExecutionView execution);
void commit_index_blocks(const QsaRows& rows, const Tensor& positions, const Tensor& gain, int width, int ring,
                         int ratio, int rotary, float theta, float epsilon, CudaExecutionView execution);
void bf16_decode_index_scores(const Tensor& queries, const QsaRows& rows, int blocks, Tensor& rotated,
                              Tensor& scores, CudaExecutionView exec);
void qsa_select_compact(const Tensor& scores, Tensor& selected, const int* positions, CudaExecutionView exec);
void attend_selected_int8_rows(const Tensor& q, const Tensor& selected, const Tensor& gate, Tensor& out,
                               const Tensor& positions, int capacity, PagedKVBatchLayerView cache,
                               const Tensor& table_rows, MemoryArena& work, CudaExecutionView exec);

// The joined Q/gate, K, V projection of up to a few tokens, split, normalized and rotated in one launch: the same bits as
// split_attention_query, two rmsnorms and rope. `v` empty: the caller reads the values in place.
bool supports_joined_attention(const Tensor& joined, const Tensor& positions, int dim, int heads, int kv_heads,
                               int rotary, float theta);
void prepare_joined_attention(const Tensor& joined, const Tensor& q_gain, const Tensor& k_gain, const Tensor& positions,
                              float epsilon, Tensor& q, Tensor& gate, Tensor& k, Tensor& v, CudaExecutionView exec);
void save_index_rows(const Tensor& packed, Tensor& raw_keys, Tensor& queries, const Tensor& positions,
                     int key_dim, CudaExecutionView execution);
// `block_axes` I32 [T,3]: for prompts with images, the (t, h, w) position of the first cell of the block that row t ends.
void commit_index_blocks(const Tensor& raw_keys, const Tensor& positions, const Tensor& gain,
                         Tensor& pooled, void* scales, int ratio, int rotary, float theta, float epsilon,
                         CudaExecutionView execution, const Tensor& block_axes = {});
void pack_index_queries(const Tensor& queries, Tensor& packed, Tensor& meta, CudaExecutionView exec);
void bf16_decode_index_scores(const Tensor& queries, const Tensor& keys, const void* scales,
                              Tensor& rotated, Tensor& scores, CudaExecutionView exec);
void protected_index_scores(const Tensor& queries, const Tensor& keys, const void* scales,
                            const Tensor& meta, Tensor& scores, CudaExecutionView exec);
void restore_index_scores(const Tensor& dots, const Tensor& keys, const void* scales,
                          const Tensor& meta, Tensor& scores, CudaExecutionView exec);
// `axes` I32 [R,3]: (t, h, w) positions, those of the first row of `x` at `axes_offset`.
void index_rope(Tensor& x, int first, int step, int rotary, float theta, CudaExecutionView execution,
                const int* positions = nullptr,
                const Tensor& axes = {}, int axes_offset = 0);
void qsa_select(Tensor& scores, Tensor& selected, int first, int heads, int ratio,
                int budget, MemoryArena& work, CudaExecutionView execution, const int* positions = nullptr,
                bool score_ordered = true);
// The same blocks once more, deep in a context, straight from the queries and keys: only the scores that reach a limit taken from a sample are
// stored. For the readers that unite the lists of neighbouring queries: the blocks have no order. `packed` and `meta` are those of
// pack_index_queries. False where it does not apply or `work` is too small; nothing is launched then.
bool qsa_select_listed(const Tensor& packed, const Tensor& meta, const Tensor& keys, const void* scales, Tensor& selected, int first,
                       MemoryArena& work, CudaExecutionView execution);
// Split the verifier projection into odd row extents to preserve the
// scalar reduction's rounding of compressed keys.
constexpr int qsa_verifier_index_split(int rows, int width, int columns, bool packed) {
    return !packed && rows == 640 && width == 2048 && columns <= 4 ? 319 : 0;
}

constexpr bool supports_qsa_index_layout(int heads, int kv_heads, int width) {
    return heads == 4 && kv_heads == 1 && width == 128;
}

// The QSA tiled/compact bindings share this GQA layout.
constexpr bool supports_tuned_qsa(int head_dim, int query_heads, int kv_heads) {
    return head_dim == 256 && query_heads == 16 && kv_heads == 2;
}

constexpr bool use_tuned_qsa(int dim, int heads, int kv_heads, bool flexible) {
    return !flexible && supports_tuned_qsa(dim, heads, kv_heads);
}

inline KvCacheStorage resolve_qsa_storage(std::string_view requested, int dim, int heads, int kv_heads) {
    const bool tuned = supports_tuned_qsa(dim, heads, kv_heads);
    const auto storage = requested == "auto"
        ? (tuned ? KvCacheStorage::Int8HadamardVector : KvCacheStorage::BFloat16)
        : kv_cache_storage_from_option(requested == "int8-protected" ? "int8-hadamard" : requested);
    if (storage != KvCacheStorage::BFloat16 && !(tuned && storage == KvCacheStorage::Int8HadamardVector))
        throw std::invalid_argument("no QSA binding for the requested KV format and attention geometry");
    return storage;
}

inline bool resolve_protected_qsa_index(std::string_view requested, int heads, int dim) {
    const bool supported = supports_qsa_index_layout(heads, 1, dim);
    if (requested == "int8-protected" && !supported)
        throw std::invalid_argument("no protected QSA indexer binding for the requested geometry");
    return supported && requested != "bf16";
}

inline constexpr std::size_t kQsaIndexScoreBytes = 64u << 20;
inline constexpr std::size_t kQsaFusedIndexScoreBytes = 256u << 20;
std::size_t qsa_index_selection_workspace(int blocks, int rows);
std::size_t qsa_tiled_selection_workspace(int context, int rows);

inline constexpr int kQsaPartitionWidth = 128;

template<class Arena>
auto allocate_qsa_partials(Arena& arena, int dim, int heads, int splits, int columns) {
    return arena.alloc(DType::FP32, {dim + 2, splits, heads, columns});
}

constexpr int qsa_scalar_partitions(int selected) {
    return (selected + kQsaPartitionWidth - 1) / kQsaPartitionWidth;
}

// The actual split count also depends on the device occupancy. Size the arena
// against the maximum allowed by the selector for this width.
constexpr int qsa_max_partitions(int selected, int columns) {
    return std::max(qsa_scalar_partitions(selected),
        std::min(columns < 16 ? 64 : 8, (selected + 31) / 32));
}

inline constexpr int kCompactDecodeStride = 514;
inline constexpr int kCompactDecodeRows = 32;     // every row selects and reads on its own, so any number gives the same rows
bool can_use_compact_decode(int rows, int blocks, int compression, int shortlist_tokens);
bool supports_compact_decode_batch(const DeviceCapabilities&, int count, int width, int columns,
                                   int blocks, int compression, int shortlist_tokens,
                                   int attention_dim, int index_heads, int index_dim);
bool supports_protected_index_scores(const DeviceCapabilities&, int heads, int dim, int blocks, int rows);
bool supports_bf16_decode_index_scores(const DeviceCapabilities&);
bool supports_tiled_selected_attention(const DeviceCapabilities&, int compression);
bool can_share_qsa_blocks(int width, int capacity, int compression, int shortlist_stride,
                          CudaExecutionView exec);
struct QsaWorkload {
    int frontier;
    int visible;
    int context_capacity;
    int dense_limit;
    int compression;
    int selection_budget;
    bool stationary;
    bool prepared_qkv;
    bool fresh_prefill;
    bool flexible;
};

enum class QsaBinding {
    Paged, Fresh, CachedVerify, ProtectedTiled, Causal, SelectedInt8, SelectedTiled, Selected
};

inline constexpr int kQsaFreshMinRows = 5;
inline constexpr int kQsaTiledMinRows = 128;
inline constexpr int kQsaSparseTiledMaxVisible = 4096;

constexpr QsaBinding qsa_binding(bool sparse, bool tuned, bool protected_kv, int rows,
                                 const QsaWorkload& workload, bool selected_tiling) {
    if (!tuned) return QsaBinding::Paged;
    if (!sparse) {
        if (protected_kv && workload.fresh_prefill && rows >= kQsaFreshMinRows) return QsaBinding::Fresh;
        if (protected_kv && workload.prepared_qkv && rows > 1) return QsaBinding::CachedVerify;
        if (protected_kv && rows >= kQsaTiledMinRows) return QsaBinding::ProtectedTiled;
        return QsaBinding::Causal;
    }
    const bool tiled = workload.visible <= kQsaSparseTiledMaxVisible && rows >= kQsaTiledMinRows;
    if (protected_kv) return tiled ? QsaBinding::ProtectedTiled : QsaBinding::SelectedInt8;
    return tiled && selected_tiling ? QsaBinding::SelectedTiled : QsaBinding::Selected;
}

constexpr const char* qsa_binding_name(QsaBinding binding) {
    switch (binding) {
    case QsaBinding::Paged: return "shape-flexible-paged";
    case QsaBinding::Fresh: return "fresh-bf16";
    case QsaBinding::CachedVerify: return "protected-int8-cached-verify";
    case QsaBinding::ProtectedTiled: return "protected-int8-tiled";
    case QsaBinding::Causal: return "causal-softmax";
    case QsaBinding::SelectedInt8: return "selected-int8";
    case QsaBinding::SelectedTiled: return "selected-tiled";
    case QsaBinding::Selected: return "selected-partitioned";
    }
    return "unknown";
}

bool qsa_resolves_sparse_pages(const Tensor& query, const Tensor& shortlist,
                               const QsaWorkload&, ConstPagedKVLayerView);
// `tree`: the rows are those of a draft tree, whose keys do not lie at their positions (`positions`: in the text).
QsaBinding qsa_dense(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
               const Tensor& positions, const Tensor& row, PagedKVLayerView cache,
               PagedKVBatchLayerView batch_cache, const QsaWorkload&,
               MemoryArena&, Tensor& out, CudaExecutionView, const WindowTreeRows* tree = nullptr, const Tensor& slots = {});
QsaBinding qsa_sparse(const Tensor& q, const Tensor& gate, const Tensor& positions, const Tensor& shortlist,
                PagedKVLayerView cache, PagedKVLayerView staged, const QsaWorkload&,
                MemoryArena&, Tensor& out, CudaExecutionView, const WindowTreeRows* tree = nullptr);

// The keys and values (INT8, a scale a vector) and raw index keys of an accepted path, `count` rows of a draft tree at `start`: from their rows in
// the window (window_tree::on_path) to their positions.
void move_cache_path(PagedKVLayerView cache, const Tensor& index_keys, int start, std::uint32_t path, int count, CudaExecutionView exec);

void attend_selected_int8(const Tensor& q, const Tensor& selected, const Tensor& gate, Tensor& out,
                          const Tensor& positions, int capacity, PagedKVLayerView cache, MemoryArena& work, CudaExecutionView exec, int compression, const WindowTreeRows* tree = nullptr);
void attend_fresh_bf16(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                       Tensor& out, CudaExecutionView exec);
void attend_protected_tiled(const Tensor& q, const Tensor* selected, Tensor& out,
                            const Tensor& positions, int visible, PagedKVLayerView cache,
                            MemoryArena& work, CudaExecutionView exec);
void attend_selected_tiled(const Tensor& query, const Tensor& selected, const Tensor& gate, Tensor& output,
                           const Tensor& positions, int visible, PagedKVLayerView cache,
                           MemoryArena& work, CudaExecutionView execution);
void attend_selected(const Tensor& query, const Tensor& selected, const Tensor& gate, Tensor& output,
                     PagedKVLayerView cache, MemoryArena& work, CudaExecutionView execution);

} // namespace shifter_native::models::qwen4_moe
