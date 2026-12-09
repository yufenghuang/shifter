#include "shifter/recipes/types/cuda/native/core/memory_plan.h"

#include <stdexcept>

using namespace shifter_native::runtime;

void expect(bool value) {
    if (!value) throw std::runtime_error("unexpected cache plan");
}

int main() {
    // Minimums first, then value order: the higher-value cache fills before the other grows.
    const CacheDemand kv{25, 60, 0.05}, experts{0, 70, 1.0};
    const CacheDemand two[] = {kv, experts};
    const auto by_value = plan_caches(80, two);
    expect(by_value.bytes[0] == 25 && by_value.bytes[1] == 55 && by_value.shortfall == 0);
    const CacheDemand kv_valued[] = {{25, 60, 2.0}, {0, 70, 1.0}};
    const auto kv_first = plan_caches(80, kv_valued);
    expect(kv_first.bytes[0] == 60 && kv_first.bytes[1] == 20);
    expect(plan_caches(15, two).shortfall == 10);
    // A third cache joins through its declaration alone.
    const CacheDemand three[] = {kv, experts, {5, 30, 0.5}};
    const auto joined = plan_caches(80, three);
    expect(joined.bytes[0] == 25 && joined.bytes[1] == 50 && joined.bytes[2] == 5);
    expect(cache_allowance(10, 16, 9, 2, 90).bytes == 17);
    expect(cache_allowance(10, 4, 15, 2, 90).shortfall == 2);
}
