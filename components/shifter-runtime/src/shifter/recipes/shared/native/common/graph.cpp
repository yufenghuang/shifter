#include "shifter/recipes/shared/native/common/graph.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace shifter_native::models {
namespace {
std::atomic<std::size_t> captured{0};
}

std::size_t graph_captured_bytes() { return captured.load(); }

void GraphSegment::prepare(CudaExecutionView cuda, const std::function<void()>& body,
                           ParallelExecution* parallel, const GraphMemoryRelief& relief) {
    // The executable measures and charges the memory instantiation takes; the running total
    // lets recipes budget their graphs.
    const auto capture = [&] { definition.capture(cuda.stream(), body); };
    if (parallel)
        parallel->record_graph(communication, capture);
    else
        capture();
    const auto relieved = [&](const auto& step) {
        try {
            step();
        } catch (const DeviceAllocationError&) {
            if (!relief || !relief()) throw;
            step();
        }
    };
    relieved([&] { executable.instantiate(definition); });
    relieved([&] { executable.upload(cuda.stream()); });
    CUDA_CHECK(cudaStreamSynchronize(cuda.stream()));
    captured.fetch_add(executable.device_bytes());
}

void GraphSegment::launch(CudaExecutionView cuda, ParallelExecution* parallel) {
    executable.launch(cuda.stream());
    if (parallel) parallel->replayed(communication);
}

} // namespace shifter_native::models
