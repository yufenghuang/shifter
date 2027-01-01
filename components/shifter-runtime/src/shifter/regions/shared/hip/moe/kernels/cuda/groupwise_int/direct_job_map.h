#pragma once

#include "launch.h"

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {

// Immutable job metadata is shared by gate/up and every down range. Each
// persistent launch gets its own cursor, cleared when grouping is published.
struct DirectJobMap {
    int* jobs = nullptr;
    int* counters = nullptr;
    int counter_count = 0;
};

void launch_group_narrow(const ExpertRoutes& routes, int columns, const GroupedStorage& storage,
                         CudaExecutionView execution, DirectJobMap direct);
void launch_group_scan(const ExpertRoutes& routes, const GroupedPlan& plan, const GroupedStorage& storage,
                       CudaExecutionView execution, DirectJobMap direct);

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int
