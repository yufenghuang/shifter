#include "shifter/recipes/shared/native/common/miss_assignment.h"
#include "shifter/regions/shared/experts/parallel/decode_offload.h"

#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace shifter_native;

static void require(bool condition) {
    if (!condition) throw std::logic_error("decode offloading contract failed");
}

struct FakeSlots {
    std::vector<int> ready;
    bool copied{};
    bool ordered{};
    auto begin_step() { return std::exchange(ready, {}); }
    struct Step { std::vector<int> admitted, issued; };
    Step end_step(std::span<const unsigned> routes) {
        require(routes.size() == 8);
        return {{3}, {2}};
    }
};

int main() {
    const std::array<unsigned, 8> selected{3, 21, 1, 18, 2, 5, 33, 8};
    const std::span<const unsigned> routes{selected};
    assignment::MissRule policy;
    policy.configure({30, 37, 1, 0}, 8);
    for (int capacity : {0, 1, 4, -1}) {
        for (unsigned misses = 0; misses < 256; ++misses) {
            const auto plan = policy.decode_routes(routes, misses, capacity);
            const auto count = std::popcount(misses);
            const auto expected = assignment::assign(policy.cost, count, capacity).cpu;
            require(std::popcount(plan.cpu) == expected);
            require((plan.cpu | plan.stage) == misses && !(plan.cpu & plan.stage));
            unsigned device = 0;
            for (unsigned rank = 0; rank < routes.size(); ++rank) {
                if (!(misses >> rank & 1u)) continue;
                int priority = 0;
                for (unsigned other = 0; other < routes.size(); ++other)
                    priority += (misses >> other & 1u) && routes[other] < routes[rank];
                if (priority < expected) device |= 1u << rank;
            }
            require(device == plan.cpu);
            if (capacity == 1)
                require(bool(assignment::decode_cpu_visits(policy.cost, 1, 8) & (1u << count)) == bool(plan.cpu));
        }
    }

    const auto plan = policy.decode_routes(routes, 0x47, 1);
    require(plan.cpu == 0x04 && plan.stage == 0x43);
    FakeSlots slots;
    std::array<float, 8> output{};
    float activation = 4;
    bool requested = false, staged = false, local = false, joined = false;
    experts::schedule_decode([&] {
        requested = true;
    }, [&] {
        require(requested);
        staged = true;
    }, [&] {
        require(staged);
        local = true;
    }, [&] {
        require(local);
        auto count = experts::run_decode_worker(1, plan.cpu | plan.stage, plan.cpu, routes, 8, &activation,
            output.data(), 1, [&](const experts::ExpertRequest& request) {
                require(request.assigned.size() == 1 && request.assigned.front() == 2);
                request.results[2] = request.activations[0] * request.experts[2];
            });
        joined = count == 1 && output[2] == 4;
    });
    require(joined);
    require(experts::run_decode_worker(2, 0, 0, routes, 8, nullptr, nullptr, 1,
        [](const auto&) { require(false); }) == 0);

    // A later worker may finish first. Never publish a partial join,
    // accept a duplicate, or reuse a completion from a previous generation.
    experts::ExpertRegion region;
    using Mask = experts::ExpertRegion::Mask;
    const std::array<Mask, 2> assignments{0x05, 0x20};
    region.begin(3, 8, 0x27, assignments);
    require(region.staged() == 2);
    region.complete(1, 0x20);
    require(!region.workers_done());
    auto pending = region.window();
    require(!pending.complete(2, expert_policy::worker(0), 0x05));
    require(!pending.complete(3, expert_policy::worker(1), 0x20));
    require(!pending.complete(3, expert_policy::worker(0), 0x02));
    region.complete(0, 0x05);
    require(region.workers_done());
    bool failed = false;
    try {
        experts::run_decode_worker(4, 5, 5, routes, 8, nullptr, nullptr, 1,
            [](const auto&) { throw std::runtime_error("worker failed"); });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed);
    region.begin(5, 8, 0, {});
    require(region.local() && region.workers_done());

    bool admitted = false;
    experts::stage_decode_promotions(slots, routes, [&](int slot) { require(!slots.copied && slot == 3); admitted = true; }, [&](int slot) {
        require(admitted);
        require(joined && slot == 2);
        slots.copied = true;
    });
    require(!experts::publish_decode_slots(slots, [] { require(false); }, [](int) { require(false); }));
    slots.ready.push_back(2);
    require(experts::publish_decode_slots(slots, [&] {
        require(slots.copied);
        slots.ordered = true;
    }, [&](int slot) {
        require(slots.ordered && slot == 2);
    }));
}
