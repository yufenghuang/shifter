#pragma once
// The plan of a whole pass (core/replay.h: Plan) from the descriptions of its launches: what runs beside what, which kernels wait by themselves, which
// readers run ahead. All of it follows from work.h; only a launch's length and size on the card come from a table keyed by its pipeline label, where the
// kernel does not say them itself. No SYCL in this header; the part that makes launches is registered with set_planner (core/captured.h).
//   SHIFTER_NATIVE_PLAN_ON=waits,readers    off by default. waits: kernels that wait by themselves, where that covers its price (planner.cpp: worth), else an edge.
//   SHIFTER_NATIVE_PLAN_ON=waits,bare       every wait the ledger allows, worth it or not (comparison)
//   SHIFTER_NATIVE_PLAN_ON=wait:LABEL       launches whose name has LABEL wait wherever the ledger allows it, worth it or not (a new chained form); the others only with `waits`
//   SHIFTER_NATIVE_PLAN_OFF=siblings,waits,readers,site:N,site:N-M    leaves these out; it wins over PLAN_ON. Site numbers: SHIFTER_NATIVE_REPLAY_LOG=1
//   PLAN_OFF=ahead:LABEL    launches whose name has LABEL wait as before, but ask for their weights behind the wait (kernels that know Link::kBehind)
//   PLAN_OFF=carrier:LABEL    no reader starts beside launches whose name has LABEL; one that started earlier may still run beside them
//   tests, both in PLAN_OFF and only with the waits on: wait:LABEL  no wait in launches whose name has LABEL;  early  the same kernels wait, but start only when their input is there: what the link
//   itself costs, without two launches on the card
#include "../core/plan.h"
#include "read_ahead_plan.h"

#include <map>
#include <string>
#include <vector>

namespace shifter_sycl::native {

struct PlanSwitches {
    bool siblings = true, waits = false, readers = false;
    bool early = true;
    bool progress = false;       // with waits: also behind a launch larger than the card (ledger.h: progress)
    bool bare = false;           // with waits: also those that do not cover their price
    std::vector<std::string> force_wait;                             // parts of names: PLAN_ON=wait:LABEL
    std::vector<std::string> no_reader;                              // parts of names: no reader starts beside these launches
    std::vector<std::string> no_wait;                                // parts of names
    std::vector<std::string> behind;                                 // parts of names: weights behind the wait
    std::vector<std::string> warm;                                   // parts of names: a launch with no measured warm time takes half its cold one
    std::string sites;                                               // left out, as leave_out_sites takes them
    static PlanSwitches parse(const char* off, const char* on = nullptr);     // null or "": the defaults. Throws std::invalid_argument on an unknown word
};

// How the pass dispatches a launch, where that is known: its parts (more than one: fused), each with its work-groups and the weights it binds.
struct Dispatched {
    struct Part { std::uint32_t x = 0, y = 0, z = 0; std::vector<const std::byte*> bound; };
    std::vector<Part> parts;
};

struct PassPlan {
    bool progress = false;                                           // the steps were booked under this rule; the chain must be too
    std::vector<Step> steps;
    std::vector<AheadRead> reads;
    std::vector<AheadSite> sites;                                    // before the switches took any out
    std::vector<std::string> unknown;                                // labels without an entry: behind everything, no reader beside them
    std::uint32_t siblings = 0, waits = 0;
    std::uint32_t declined = 0;                                      // waits not worth their price: edges
    std::uint32_t dropped = 0;                                       // readers left out by the pacing
    // Why the others do not wait in their kernels: the reason, then "launch in front > launch", how often.
    std::map<std::string, std::map<std::string, std::uint32_t>> held;
    float backlog_us = 0;                                            // the longest a reader can still be there after its carrier's start, and ...
    std::uint32_t backlog_launches = 0;                              // ... how many launches behind the carrier have started by then
};

// Another order of the pass, by what the launches touch and how long they are, with no word of what they are for: on every step the launch that the longest
// path to the end starts with, and beside it a launch that is not longer. So a launch leaves that path wherever its results are read late, and it has ended
// before the first launch that reads or overwrites them. order[k]: the launch at place k. Empty: nothing would move. saved_us: the estimate.
struct Ordered { std::vector<std::uint32_t> order; std::uint32_t moved = 0; float saved_us = 0; };
Ordered order_pass(const std::vector<Work*>& pass, const std::vector<Dispatched>& how, int rows);

// Fills in shape and times of the launches, and takes the link from those that gain nothing by it (a signal that no wait counts costs a fence).
PassPlan plan_pass(const std::vector<Work*>& pass, const std::vector<Dispatched>& how, int rows, const Card& card, const PlanSwitches& on = {});

}  // namespace shifter_sycl::native
