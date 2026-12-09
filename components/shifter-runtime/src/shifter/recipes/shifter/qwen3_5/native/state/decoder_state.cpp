#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"

namespace shifter_native::models::qwen3_5 {
DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv =
        context::plan_paged_kv_cache(builder, spec.full_attention_layers, spec.capacity, spec.kv_heads,
                            spec.attention_head_dim, spec.kv_storage, spec.kv_table_rows);
    if (spec.enable_mtp) {
        layout.mtp_kv =
            context::plan_paged_kv_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_heads,
                                spec.attention_head_dim, spec.kv_storage, spec.kv_table_rows);
    }
    return layout;
}

DecoderState::DecoderState(MemorySpan arena, MemorySpan backing, const DecoderStateLayout& layout)
    : text_kv(arena, backing, layout.text_kv) {
    if (layout.mtp_kv) { mtp_kv.emplace(arena, backing, *layout.mtp_kv); }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

} // namespace shifter_native::models::qwen3_5
