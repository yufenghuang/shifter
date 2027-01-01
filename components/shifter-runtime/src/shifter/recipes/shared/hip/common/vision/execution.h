#pragma once

#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <optional>
#include <vector>

namespace shifter_native::models::vision {
class Storage;
struct WindowPlan;

struct EmbeddingSliceView {
    Tensor features, columns;
};

// Features and indices borrow rank-owned storage through the consuming execution's retirement.
struct EmbeddingView {
    std::vector<EmbeddingSliceView> slices;
};

[[nodiscard]] std::optional<EmbeddingView>
prepare_embedding_view(Storage&, const WindowPlan&, std::uint32_t begin, std::uint32_t tokens,
                       Tensor indices, MemorySpan pinned_indices, CudaExecutionView);

} // namespace shifter_native::models::vision
