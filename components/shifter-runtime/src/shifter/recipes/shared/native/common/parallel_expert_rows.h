#pragma once

#include "shifter/recipes/types/cuda/native/core/cpu/task_pool.h"

#include <algorithm>
#include <array>
#include <exception>
#include <latch>

namespace shifter_native {

// Reuse the engine's workers across layers. One caller lane participates.
template<class Work>
void parallel_expert_rows(TaskPool& pool, unsigned jobs, const Work& work) {
    constexpr unsigned limit = 8;
    const auto lanes = std::min(jobs, limit);
    if (lanes <= 1) {
        if (jobs) work(0);
        return;
    }
    std::array<std::exception_ptr, limit> failures{};
    std::latch done(lanes - 1);
    const auto run = [&](unsigned lane) {
        try {
            for (unsigned job = lane; job < jobs; job += lanes) work(job);
        } catch (...) {
            failures[lane] = std::current_exception();
        }
    };
    unsigned lane = 1;
    try {
        for (; lane < lanes; ++lane) pool.enqueue([&, lane] {
            run(lane);
            done.count_down();
        });
    } catch (...) {
        done.count_down(lanes - lane);
        done.wait();
        throw;
    }
    run(0);
    done.wait();
    for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
}

} // namespace shifter_native
