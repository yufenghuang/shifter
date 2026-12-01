#pragma once

#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/regions/shifter/qwen3_5/cuda/bindings.h"
#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/parameters.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"
#include "shifter/native/include/shifter_native/ops/softmax_attention.h"

#include <cstdint>
#include <optional>
#include <span>
#include <variant>

namespace shifter_native::ops::detail {
class PquantBlasContext;
}

namespace shifter_native::models::qwen3_5::execution {

struct TextExecutionView {
    const Parameters& parameters;
    MemoryArena& workspace;
    CudaExecutionView execution;
    const PagedKVCache& cache;
    LinearAttentionStateView& states;
    const RegionBindings* regions = nullptr;
};

// Contiguous ids/cache_positions I32 [W,B], RoPE positions I32 [W*B] or [W*B,3],
// valid_columns/kv_table_rows I32 [B], and State byte offsets I64 [B]. SequenceUpdate
// uses Host byte offsets; ReplayRecords only reads source records. Embeddings, when supplied,
// are immutable BF16 [H,W,B] with visual replacements already applied.
struct TextInputs {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_offsets;
    Tensor state_destination_offsets;
    std::optional<Tensor> input_embeddings;
};

// SequenceUpdate publishes a complete B=1 sequence with the chunked recurrence; its sole
// valid extent is W. StepUpdate publishes one transition per row, all with valid extent one.
// ReplayRecords records every valid transition for a later accepted-prefix fold.
// When a prior prefix is supplied, it is published before recording the new window.
struct SequenceUpdate {
    std::int64_t source_offset;
    std::int64_t destination_offset;
};

struct StepUpdate {};

struct ReplayRecords {
    const GdnReplayRecords& records;
    const GdnReplayRecords* previous = nullptr;
    Tensor previous_offsets{};
    Tensor committed_columns{};
};

using TextStateUpdate = std::variant<SequenceUpdate, StepUpdate, ReplayRecords>;

// Selected post-layer residuals concatenate along the feature axis. With residency_slots,
// features is BF16 [H*layers,W,Slots], and valid row prefixes scatter to absolute residency
// slots. Otherwise features is BF16 [H*layers,W*B] and optional positions is I32 [W*B].
// The caller owns storage, the stable layer selection and any later draft context append or
// normalization. Layer IDs are distinct and refer to the model's selected draft configuration.
struct DFlashFeatureSink {
    Tensor features;
    Tensor positions;
    Tensor residency_slots;
    std::span<const std::uint32_t> layers;
};

struct TextTail {
    std::uint32_t first_layer;
    TextExecutionView view;
    TextInputs inputs;
    ops::detail::PquantBlasContext* blas = nullptr;
    void* staging                        = nullptr;
    std::optional<TextStateUpdate> update;
    std::uint32_t attention_offset = 0;
    std::uint32_t gdn_offset       = 0;
    bool tables                    = false;
};

class TextRun {
public:
    TextRun(TextExecutionView execution, TextInputs inputs, TextStateUpdate update,
            ops::CausalAttentionExecutionEnvelope envelope, Tensor hidden,
            const DFlashFeatureSink* features = nullptr, const TextTail* tail = nullptr);
    TextRun(const TextRun&)            = delete;
    TextRun& operator=(const TextRun&) = delete;

    void execute();

private:
    void prefix();
    void layer(std::uint32_t layer);
    void run_tail(std::uint32_t first, std::uint32_t count);
    [[nodiscard]] const TextExecutionView& view() const noexcept {
        return tail_active_ ? tail_->view : view_;
    }
    [[nodiscard]] const TextInputs& inputs() const noexcept {
        return tail_active_ ? tail_->inputs : inputs_;
    }
    [[nodiscard]] const TextStateUpdate& update() const noexcept {
        return tail_active_ && tail_->update ? *tail_->update : update_;
    }
    void mixer(std::uint32_t layer);
    void post_mixer(std::uint32_t layer);
    void capture_features(std::uint32_t layer);
    void finish();
    void attention(const BlockParameters&, std::uint32_t compact_layer);
    void gdn(const BlockParameters&, std::uint32_t compact_layer);
    [[nodiscard]] ops::MoeExecutionHints next_projection_hints(std::uint32_t layer) const;

    TextExecutionView view_;
    TextInputs inputs_;
    TextStateUpdate update_;
    ops::CausalAttentionExecutionEnvelope envelope_;
    Tensor hidden_;
    std::optional<DFlashFeatureSink> features_;
    MemoryArena::Scope traversal_scope_;
    Tensor residual_;
    const TextTail* tail_ = nullptr;
    bool tail_active_     = false;
};

} // namespace shifter_native::models::qwen3_5::execution
