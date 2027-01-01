#pragma once
// Runs the launches of a whole pass, recorded before: in order on the engine's queue, on two lanes with edges alone, or by a plan with waits and
// readers. The three do the same work on the same memory, so their results must be the same bits.
#include "chain.h"
#include "plan.h"

#include <functional>

namespace shifter_sycl::native {

// unread: the plan, its readers left out (what they do is seen in one run). moved: plan, of launches that are already in the plan's order (reordered)
enum class Form : std::uint8_t { order, edges, plan, unread, moved };

struct Reader { std::uint32_t behind; Launch launch; };              // goes to the reader lane right after launch `behind`

struct Plan {
    bool progress = false;                                           // planner.h, PassPlan::progress
    std::vector<std::uint32_t> order;                                // the launch at every place, by its place in the recorded pass; empty: as recorded
    std::vector<Step> steps;                                         // by place in that order, as are the readers' launches
    std::vector<Reader> readers;
    // The same readers, each leaving its times: 4 words a thread from here on, one reader behind the other. Empty: these readers cannot.
    std::function<std::vector<Reader>(std::uint64_t* log)> logged;
};

class Clocks;                                                        // clocks.h: when each work-group and reader really ran

struct Replayed {
    Outcome outcome = Outcome::good;
    double host_us = 0, total_us = 0;                                // the host's part; until every main launch had ended
    std::uint32_t waits = 0, edges = 0, joins = 0, lane = 0;         // how the launches were held; lane: by the order of their lane alone
    std::vector<Placed> placed;
};

// The launches in the plan's order. Refuses (std::invalid_argument) an order that check_order does.
std::vector<Launch> reordered(const std::vector<Launch>& recorded, const std::vector<std::uint32_t>& order);

// Refuses (std::invalid_argument, nothing submitted) a launch without a kernel, and a plan that the launches' ranges do not allow.
// clocks: measurement only, made for these lanes, launches and plan. Holds the times of this pass afterwards, unless it is lost. Not for the form `edges`.
Replayed replay(Lanes& lanes, Chain& chain, const std::vector<Launch>& pass, Form form, const Plan& plan = {}, Clocks* clocks = nullptr);

}  // namespace shifter_sycl::native
