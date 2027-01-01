#pragma once

#include "shifter/regions/shared/experts/parallel/region.h"

namespace shifter_native::experts {

// A backend records these operations in its own queue or command graph.
// Each operation retains the buffers it submits until its last consumer.
// dispatch_worker may be combined with stage_misses by a device transport;
// an empty assignment must issue no worker request. join consumes only
// the dependencies of this visit and publishes its unweighted results once.
template<class Dispatch, class Stage, class Local, class Join>
void schedule_decode(Dispatch dispatch_worker, Stage stage_misses, Local compute_local, Join join) {
    dispatch_worker();
    stage_misses();
    compute_local();
    join();
}

// Host endpoint of a device-issued CPU assignment. The transport supplies
// a ready input view and signals the result only after this call completes.
template<class Compute>
unsigned run_decode_worker(std::uint64_t generation, ExpertRegion::Mask misses,
                           ExpertRegion::Mask assigned, std::span<const std::uint32_t> experts,
                           unsigned paths, const float* input, float* output, unsigned width, Compute compute) {
    if (!assigned) return 0;
    ExpertRegion region;
    region.begin(generation, unsigned(experts.size()), misses, {&assigned, 1});
    const auto request = region.request(0, experts, paths, input, output, width);
    compute(request);
    region.complete(0, assigned);
    return unsigned(request.assigned.size());
}

// The adapter establishes the native copy-to-reader dependency before it
// publishes a directory update. A queued copy alone never publishes a slot.
template<class Driver, class Order, class Publish>
bool publish_decode_slots(Driver& driver, Order order, Publish publish) {
    const auto due = driver.begin_step();
    if (due.empty()) return false;
    order();
    for (const auto& swap : due) publish(swap);
    return true;
}

// Decides what the finished step's misses become. `admit` renames slots (or is never called, when no route names a staging slot
// of the cache); `copy` starts the copy of a swap.
template<class Driver, class Routes, class Admit, class Copy>
auto stage_decode_promotions(Driver& driver, const Routes& routes, Admit admit, Copy copy) {
    auto result = driver.end_step(routes);
    for (const auto& admission : result.admitted) admit(admission);
    for (const auto& swap : result.issued) copy(swap);
    return result;
}

} // namespace shifter_native::experts
