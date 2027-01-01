#pragma once
// Assignment of missed expert routes from calibrated costs (docs/2-front-direction/offloading.md, Phase 6 step 6).
// A route whose expert is not resident either runs on the CPU worker (no copy) or waits for its expert to be staged
// to the device (H2D copy plus queue wait). The CPU lanes and the copy queue run concurrently, so the finish time of
// a set of misses is max(cpu_total, stage_total); `overlap_us` of it hides behind GPU work and only the rest stalls.
// Reference: recipes/types/memory/assignment.py (identical integer arithmetic). Costs come from
// recipes/types/host/calibration.py. Ties are broken toward fewer CPU routes.
#include <cstdint>

// Usable from CUDA device code (the CUDA expert planner assigns inside its kernel) and from plain host code.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ASSIGN_FN __host__ __device__ inline
#else
#define ASSIGN_FN inline
#endif

namespace shifter_native::assignment {

struct Calibration {
    std::int64_t stage_us_per_expert = 0;   // H2D copy + queue wait of one expert
    std::int64_t cpu_us_per_route = 0;      // one expert-route on one CPU lane
    std::int64_t cpu_lanes = 1;
    std::int64_t overlap_us = 0;            // GPU time the CPU and copy work can hide behind
};

struct Split {
    std::int64_t cpu = 0, stage = 0;        // routes to the CPU worker, experts to stage (cpu + stage == misses)
    std::int64_t finish_us = 0;             // max(cpu_total, stage_total)
    std::int64_t exposed_us = 0;            // max(0, finish_us - overlap_us): what the GPU waits
};

ASSIGN_FN std::int64_t cpu_total_us(const Calibration& c, std::int64_t routes) {
    const std::int64_t lanes = c.cpu_lanes > 0 ? c.cpu_lanes : 1;
    return (routes + lanes - 1) / lanes * c.cpu_us_per_route;
}

ASSIGN_FN Split split_for(const Calibration& c, std::int64_t misses, std::int64_t cpu_routes) {
    Split s;
    s.cpu = cpu_routes;
    s.stage = misses - cpu_routes;
    const std::int64_t a = cpu_total_us(c, s.cpu), b = s.stage * c.stage_us_per_expert;
    s.finish_us = a > b ? a : b;
    s.exposed_us = s.finish_us > c.overlap_us ? s.finish_us - c.overlap_us : 0;
    return s;
}

// The split of `misses` routes with the smallest exposed time; the fewest CPU routes among equals.
ASSIGN_FN Split assign(const Calibration& c, std::int64_t misses, std::int64_t max_cpu_routes = -1) {
    if (misses <= 0) return {};
    Split best = split_for(c, misses, 0);
    if (c.cpu_us_per_route <= 0 || c.stage_us_per_expert <= 0) return best;
    for (std::int64_t k = 1; k <= misses && (max_cpu_routes < 0 || k <= max_cpu_routes); ++k) {
        const Split s = split_for(c, misses, k);
        if (s.exposed_us < best.exposed_us || (s.exposed_us == best.exposed_us && s.finish_us < best.finish_us)) best = s;
    }
    return best;
}

// The smallest miss count at which the CPU takes at least one route and the exposed time is strictly lower than
// staging everything; 0 when it does not pay up to `limit` misses.
ASSIGN_FN std::int64_t cpu_min_misses(const Calibration& c, std::int64_t limit = 4096) {
    for (std::int64_t n = 1; n <= limit; ++n) {
        const Split s = assign(c, n);
        if (s.cpu > 0 && s.exposed_us < split_for(c, n, 0).exposed_us) return n;
    }
    return 0;
}

// Project the route policy into the transport's bounded CPU capacity.
// The default for an uncalibrated hybrid visit is one CPU route.
ASSIGN_FN std::int64_t cpu_count(const Calibration& cost, std::int64_t misses, std::int64_t capacity) {
    if (misses <= 0 || capacity == 0) return 0;
    if (cost.cpu_us_per_route <= 0) return 1;
    return assign(cost, misses, capacity).cpu;
}

// A GPU router can use this prepared table without a round trip to the host: bit n says whether a one-token visit with
// n misses gives the CPU a route. `paths` is the model's active experts per token, at most 31.
ASSIGN_FN unsigned decode_cpu_visits(const Calibration& cost, std::int64_t capacity, int paths) {
    unsigned visits = 0;
    for (int misses = 1; misses <= paths && misses < 32; ++misses)
        if (cpu_count(cost, misses, capacity)) visits |= 1u << misses;
    return visits;
}

}  // namespace shifter_native::assignment
