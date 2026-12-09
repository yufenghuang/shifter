#pragma once

#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/context_pool.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/recipes/shared/native/common/vision/resources.h"
#include "shifter/recipes/shifter/qwen3_5/native/program/frames.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/state_image.h"
#include "shifter/native/include/shifter_native/ops/gdn_replay.h"

#include <cstddef>
#include <memory>
#include <optional>

namespace shifter_native::models::qwen3_5 {

struct ResourceSpec {
    DecoderStateSpec decoder;
    StateImageSpec state_images;
    std::optional<GdnReplayRecordSpec> replay_records;
    FrameSpec frame;
    std::size_t context_bytes      = 0;
    std::size_t host_context_bytes = 0;
};

struct ResourceLayout {
    DecoderStateLayout decoder;
    StateImageDeviceLayout state_images;
    std::optional<GdnReplayRecordLayout> replay_records;
    FrameLayout frame;
    std::optional<TensorRegion> token_counts;
    std::size_t context_bytes      = 0;
    std::size_t host_context_bytes = 0;
    std::size_t bytes              = 0;

    [[nodiscard]] std::size_t pinned_bytes() const;
    [[nodiscard]] std::vector<RecordSpec> context_records() const;
};

struct WorkspaceSpec {
    std::size_t text_prefill     = 0;
    std::size_t ordinary_round   = 0;
    std::size_t mtp_prefill      = 0;
    std::size_t mtp_round        = 0;
    std::size_t causal_score     = 0;
    std::size_t general_capacity = 0;
    std::optional<vision::Capacity> vision;
    std::size_t capacity = 0;
};

[[nodiscard]] ResourceLayout plan_resources(const ResourceSpec& spec);

// Rank-owned arenas and execution storage; the Directory assigns each Context record.
class Resources {
public:
    Resources(DeviceContext& device, const ResourceLayout& layout, const WorkspaceSpec& workspace,
              const StartupObserver& observer = {});
    Resources(const Resources&)            = delete;
    Resources& operator=(const Resources&) = delete;

    [[nodiscard]] PagedKVCache* backend_kv() noexcept;
    [[nodiscard]] const PagedKVCache* backend_kv() const noexcept;

    const std::vector<RecordSpec> context_records;
    DeviceBuffer context;
    DeviceBuffer persistent;
    DeviceBuffer workspace_storage;
    PinnedHostBuffer host_context;
    MemoryArena work;
    DecoderState decoder;
    StateImageViews state_images;
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdnReplayFoldPlan> replay_fold;
    Tensor token_counts;
    std::optional<vision::Storage> vision;
    ExecutionFrame frame;
};

} // namespace shifter_native::models::qwen3_5
