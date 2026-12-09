#pragma once

#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/types/cuda/native/core/state_image.h"


namespace shifter_native::models::qwen3_5 {

struct StateImageSpec {
    LinearAttentionStateSpec linear;
    std::int32_t hidden = 0;
};

struct StateImageDeviceLayout {
    StateImageLayout images;
    LinearAttentionStateLayout linear;
    StateField continuation_hidden;
};

[[nodiscard]] StateImageDeviceLayout plan_state_image_layout(const StateImageSpec& spec);

class StateImageViews {
public:
    StateImageViews(MemorySpan arena, const StateImageDeviceLayout& layout);

    [[nodiscard]] StateImageStorage& storage() noexcept { return storage_; }

    [[nodiscard]] const StateImageStorage& storage() const noexcept { return storage_; }

    [[nodiscard]] Tensor continuation_hidden(std::int64_t offset) const;
    [[nodiscard]] StateFieldView continuation_hidden(const Tensor& offsets) const;

    [[nodiscard]] LinearAttentionStateView& linear() noexcept { return linear_; }

    [[nodiscard]] const LinearAttentionStateView& linear() const noexcept { return linear_; }



private:
    StateImageStorage storage_;
    LinearAttentionStateView linear_;
    StateField hidden_;
};

} // namespace shifter_native::models::qwen3_5
