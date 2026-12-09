#pragma once

#include "shifter/recipes/types/cuda/native/core/layout.h"
#include "shifter/recipes/types/cuda/native/core/paged_kv_cache.h"
#include "shifter/recipes/shared/native/common/context/storage.h"

#include <cstddef>
#include <cstdint>

namespace shifter_native::models::context {

struct PagedKVCacheLayout {
    KVPageLayout pages;
    KVExecutionTableLayout execution_tables;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    std::int32_t kv_heads     = 0;
    PagedKVStorageLayout layer_storage;
};

[[nodiscard]] PagedKVCacheLayout plan_paged_kv_cache(LayoutBuilder& builder, std::uint32_t layers,
                                                     std::uint32_t capacity, std::int32_t kv_heads,
                                                     std::int32_t head_dim, KvCacheStorage storage,
                                                     std::int32_t table_rows);

class PagedKVCache;

class PagedKVCacheView {
public:
    PagedKVCacheView() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] std::uint32_t max_context() const noexcept;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer) const;

private:
    friend class PagedKVCache;
    PagedKVCacheView(const PagedKVCache& cache, Tensor page_offsets) noexcept;

    const PagedKVCache* cache_ = nullptr;
    Tensor page_offsets_;
};

class PagedKVCache {
public:
    PagedKVCache(MemorySpan arena, MemorySpan backing, const PagedKVCacheLayout& layout);

    PagedKVCache(const PagedKVCache&)            = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;
    PagedKVCache(PagedKVCache&&)                 = delete;
    PagedKVCache& operator=(PagedKVCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] MemorySpan arena() const noexcept { return arena_; }

    [[nodiscard]] const KVPageLayout& page_layout() const noexcept { return pages_; }

    [[nodiscard]] ExecutionTableStorage& tables() noexcept { return execution_tables_; }

    [[nodiscard]] const ExecutionTableStorage& tables() const noexcept {
        return execution_tables_;
    }

    [[nodiscard]] PagedKVCacheView execution_view(std::int32_t row) const;

    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer) const;

private:
    friend class PagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer, Tensor page_offsets) const;

    MemorySpan arena_;
    KVPageLayout pages_;
    ExecutionTableStorage execution_tables_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    PagedKVStorageLayout layer_storage_;
};

} // namespace shifter_native::models::context
