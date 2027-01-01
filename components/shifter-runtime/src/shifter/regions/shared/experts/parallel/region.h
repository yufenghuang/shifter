#pragma once
// The parent expert region of one layer visit. The primary routes once; the region gives every route exactly one
// owner (the primary's resident slots, a staged copy, or a worker), hands each worker its request and accepts each
// worker's contribution once, so the primary joins every route once. A visit with no worker route issues no
// request: the primary keeps its direct fused path, with no added buffer, launch or synchronization.
#include "shifter/recipes/shared/native/common/expert_policy.h"
#include "shifter/regions/shared/experts/parallel/contract.h"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace shifter_native::experts {

class ExpertRegion {
public:
    using Window = expert_policy::Window;
    using Mask = Window::Mask;
    static constexpr unsigned kMaxWorkers = expert_policy::kMaxWorkers;

    // `routes` routes (tokens * paths), `misses` the routes not resident, `assigned[w]` the misses worker w
    // computes (disjoint); the other misses are staged by the primary.
    void begin(Mask generation, unsigned routes, Mask misses, std::span<const Mask> assigned) {
        if (assigned.size() > kMaxWorkers) throw std::invalid_argument("too many expert workers");
        window_ = Window::partition(generation, routes, misses, assigned.data(), unsigned(assigned.size()));
        if (!window_.valid()) throw std::logic_error("invalid expert assignment");
        workers_ = unsigned(assigned.size());
    }

    // No worker owns a route of this visit.
    [[nodiscard]] bool local() const { return !window_.any_worker(); }
    [[nodiscard]] Mask staged() const { return window_.staged; }
    [[nodiscard]] Mask worker_routes(unsigned worker) const { return worker < workers_ ? window_.workers[worker] : 0; }
    [[nodiscard]] const Window& window() const { return window_; }

    // The request of worker `worker`: its routes in increasing order. Empty `assigned` when it owns none.
    [[nodiscard]] ExpertRequest request(unsigned worker, std::span<const std::uint32_t> experts, unsigned paths,
                                        const float* activations, float* results, unsigned width) {
        auto& routes = assigned_[worker < kMaxWorkers ? worker : 0];
        unsigned count = 0;
        for (Mask mask = worker_routes(worker); mask; mask &= mask - 1)
            routes[count++] = std::uint32_t(__builtin_ctzll(mask));
        ExpertRequest request;
        request.generation = window_.generation;
        request.experts = experts;
        request.assigned = {routes.data(), count};
        request.paths = paths;
        request.activations = activations;
        request.results = results;
        request.width = width;
        return request;
    }

    // Accept worker `worker`'s results for `routes`: each route once, only routes it owns.
    void complete(unsigned worker, Mask routes) {
        if (!routes) return;
        if (!window_.complete(window_.generation, expert_policy::worker(worker), routes))
            throw std::logic_error("unexpected expert worker contribution");
    }

    // Every worker route has been contributed.
    [[nodiscard]] bool workers_done() const { return (window_.done & window_.any_worker()) == window_.any_worker(); }

private:
    Window window_{};
    unsigned workers_ = 0;
    std::array<std::array<std::uint32_t, 64>, kMaxWorkers> assigned_{};
};

}  // namespace shifter_native::experts
