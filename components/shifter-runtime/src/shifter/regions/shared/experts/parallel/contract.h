#pragma once
// The contract between a primary's expert region and the CPU expert worker. The primary routes, assigns routes to
// owners and joins every contribution once: it applies the router coefficients, the shared expert and the reduction.
#include <cstdint>
#include <span>

namespace shifter_native::experts {

// One worker assignment for one layer. `routes` index rows of `activations` ([tokens][columns]) through
// route / paths; the result of route r goes to results + r * width.
struct ExpertRequest {
    std::uint64_t generation = 0;
    int layer = -1;
    std::span<const std::uint32_t> experts;    // the routed expert of every route of the window
    std::span<const std::uint32_t> assigned;   // the routes this worker computes
    unsigned paths = 0;                        // routes per token
    const float* activations = nullptr;        // [tokens][columns]
    float* results = nullptr;
    unsigned width = 0;                        // output columns of one route
};

}  // namespace shifter_native::experts
