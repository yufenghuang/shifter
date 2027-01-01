#include "hip/hip_runtime.h"
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>
#include <stdexcept>
#include <string>

// Placement candidates come from the recipe's declaration (shifter/recipes/types/memory/planner.py).
// Native preparation applies one candidate within the instance's budget and reports a refusal as
// CapacityError so the recipe can try its next candidate. The helpers below size a recipe's
// caches inside its budget.
namespace shifter_native::runtime {

// Preparation found less room than a placement candidate needs.
class CapacityError : public std::runtime_error {
public:
    CapacityError(const std::string& message, std::size_t missing)
        : std::runtime_error(message), missing_(missing) {}
    [[nodiscard]] std::size_t missing() const noexcept { return missing_; }
private:
    std::size_t missing_;
};

// A device cache useful between `minimum` and `maximum` bytes. `value_per_byte` is the
// transfer time a byte saves per round, as the recipe measures or estimates it.
struct CacheDemand {
    std::size_t minimum;
    std::size_t maximum;
    double value_per_byte;
};

struct CachePlan {
    std::vector<std::size_t> bytes;  // per demand, in declaration order
    std::size_t shortfall = 0;       // bytes the minimums lack
};

// Grant every minimum first, then the remaining room by value per byte (declaration order on
// ties). split_caches in shifter/recipes/types/memory/planner.py follows the same rule.
inline CachePlan plan_caches(std::size_t available, std::span<const CacheDemand> demands) {
    CachePlan plan{std::vector<std::size_t>(demands.size(), 0), 0};
    std::size_t need = 0;
    for (const auto& demand : demands) {
        if (demand.minimum > demand.maximum) throw std::invalid_argument("a cache minimum exceeds its maximum");
        need += demand.minimum;
    }
    if (need > available) {
        plan.shortfall = need - available;
        return plan;
    }
    std::vector<std::size_t> order(demands.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
        plan.bytes[i] = demands[i].minimum;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return demands[a].value_per_byte > demands[b].value_per_byte; });
    auto slack = available - need;
    for (const auto i : order) {
        const auto extra = std::min(slack, demands[i].maximum - demands[i].minimum);
        plan.bytes[i] += extra;
        slack -= extra;
    }
    return plan;
}

struct CacheAllowance {
    std::size_t bytes;
    std::size_t shortfall;
};

// Cache space already in use can be reclaimed to satisfy runtime headroom.
inline CacheAllowance cache_allowance(std::size_t resident, std::size_t available, std::size_t required,
                                     std::size_t minimum, std::size_t maximum) {
    const auto room = resident + available;
    const auto desired = room > required ? room - required : 0;
    return {desired < minimum ? minimum : (desired < maximum ? desired : maximum),
            desired < minimum ? minimum - desired : 0};
}

} // namespace shifter_native::runtime
