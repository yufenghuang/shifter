#pragma once
// Which path serves the current misses of a layer visit, from the calibrated cost model (assignment_cost.h).
#include "shifter/recipes/shared/native/common/assignment_cost.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace shifter_native::assignment {

struct DecodeRoutes {
    std::uint64_t cpu = 0;
    std::uint64_t stage = 0;
};

// A visit names its routes in one 64-bit mask, so it holds at most 64 of them (tokens x active experts).
inline constexpr std::size_t kMaxVisitRoutes = 64;

struct MissRule {
    Calibration cost;
    unsigned decode_visits = ~1u;   // uncalibrated: every visit with a miss gives the CPU a route

    // `paths`: the experts one token of the model uses.
    void configure(const Calibration& c, int paths) { cost = c; decode_visits = decode_cpu_visits(c, -1, paths); }

    // One token has distinct routes. Stable ordering by expert ID gives host
    // replay and device routers the same ownership even if route order differs.
    template<class Id>
    DecodeRoutes decode_routes(std::span<const Id> selected, std::uint64_t missing_mask, std::int64_t capacity,
                               std::int64_t forced_routes = -1) const {
        check(selected.size(), missing_mask);
        std::array<unsigned, kMaxVisitRoutes> ranks;
        unsigned count = 0;
        for (auto mask = missing_mask; mask; mask &= mask - 1) ranks[count++] = std::countr_zero(mask);
        std::sort(ranks.begin(), ranks.begin() + count, [&](auto a, auto b) { return selected[a] < selected[b]; });
        DecodeRoutes out{0, missing_mask};
        const auto n = forced_routes < 0 ? cpu_count(cost, count, capacity)
                                         : std::min<std::int64_t>(count, forced_routes);
        for (std::int64_t i = 0; i < n; ++i) out.cpu |= 1ull << ranks[i];
        out.stage &= ~out.cpu;
        return out;
    }

    // Wider fallback visits keep their existing expert-level assignment. `out` has one flag per expert of the layer.
    template<class Id>
    std::int64_t choose_cpu_experts(std::span<const Id> selected, std::uint64_t missing_mask, std::span<bool> out,
                                    std::int64_t capacity = -1) const {
        check(selected.size(), missing_mask);
        std::vector<unsigned> missed;
        for (unsigned i = 0; i < selected.size(); ++i)
            if (missing_mask >> i & 1) {
                if (std::size_t(selected[i]) >= out.size()) throw std::invalid_argument("invalid expert route");
                missed.push_back(unsigned(selected[i]));
            }
        std::sort(missed.begin(), missed.end());
        const auto want = cpu_count(cost, std::int64_t(missed.size()), capacity);
        std::int64_t given = 0;
        for (const auto id : missed) {
            if (given >= want) break;
            out[id] = true;
            ++given;
        }
        return given;
    }

private:
    static void check(std::size_t routes, std::uint64_t missing_mask) {
        if (routes > kMaxVisitRoutes || (routes < kMaxVisitRoutes && missing_mask >> routes))
            throw std::invalid_argument("invalid expert routes of a visit");
    }
};

}  // namespace shifter_native::assignment
