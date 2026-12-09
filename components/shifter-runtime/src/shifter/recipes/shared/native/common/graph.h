#pragma once

#include "shifter/recipes/types/cuda/native/core/decode_graph.h"
#include "shifter/recipes/shared/native/common/parallel_execution.h"
#include "shifter/recipes/shared/native/common/graph_preparation.h"

namespace shifter_native::models {

// Device memory taken by every graph instantiated so far (monotonic; a recipe that drops its
// graphs subtracts nothing, it records the total at the drop and counts from there).
std::size_t graph_captured_bytes();

// Gives device memory back when instantiating or uploading a captured graph runs out of it.
// Returns whether it released any; the failed step is then tried once more.
using GraphMemoryRelief = std::function<bool()>;

struct GraphSegment {
    CommunicationWork communication;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    // The recipe's version of the copy sizes this executable holds (see update_copies).
    std::uint64_t copies_version = 0;

    void prepare(CudaExecutionView, const std::function<void()>&, ParallelExecution* = nullptr,
                 const GraphMemoryRelief& = {});
    void launch(CudaExecutionView, ParallelExecution* = nullptr);
};

} // namespace shifter_native::models
