#pragma once

#include "shifter/recipes/shared/native/common/context/paged_kv.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace shifter_native::models::qwen3_5 {

struct DecoderStateSpec {
    std::uint32_t full_attention_layers = 0;
    std::uint32_t mtp_layers            = 0;
    std::uint32_t capacity              = 0;
    std::int32_t kv_heads               = 0;
    std::int32_t attention_head_dim     = 0;
    KvCacheStorage kv_storage           = KvCacheStorage::BFloat16;
    bool enable_mtp                     = false;
    std::int32_t kv_table_rows          = 1;
};

using context::PagedKVCache;
using context::PagedKVCacheLayout;
using context::PagedKVCacheView;

struct DecoderStateLayout {
    context::PagedKVCacheLayout text_kv;
    std::optional<context::PagedKVCacheLayout> mtp_kv;
};

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);

struct DecoderState {
    PagedKVCache text_kv;
    std::optional<PagedKVCache> mtp_kv;

    DecoderState(MemorySpan arena, MemorySpan backing, const DecoderStateLayout& layout);

    [[nodiscard]] PagedKVCache* mtp_cache() noexcept;
    [[nodiscard]] const PagedKVCache* mtp_cache() const noexcept;
};

} // namespace shifter_native::models::qwen3_5
