#pragma once
// A pass captured from the present engine (captured_pass.h) as launches of the native core, and its replay.
//   SHIFTER_NATIVE_REPLAY=order|edges|plan    run a captured pass by replay.h (unset: the engine runs it as ever)
//   SHIFTER_NATIVE_REPLAY=moved               as plan, and launches may pass each other where their ranges allow it (planner.h: order_pass)
//   SHIFTER_NATIVE_REPLAY=order,plan          these in turn, with SHIFTER_NATIVE_REPLAY_ROUNDS=n rounds and their medians
//   SHIFTER_NATIVE_REPLAY=order,plan=waits+bare/wait:hcf_project,plan=/    several plans in one run: ON/OFF in place of the variables, + for their commas
//   SHIFTER_NATIVE_REPLAY_TIMELINE=file      every pass also with clocks in the kernels: when each work-group of a linked launch and each reader ran, added to the file
//                                             (JSON lines, for tools/intel/b70_check/timeline.py)
//   SHIFTER_NATIVE_REPLAY_LOG=1               a line a pass to stderr; =2 also how every launch was held
#include "replay.h"

#include <string>

namespace shifter_sycl { struct CapturedPass; }

namespace shifter_sycl::native {

// One launch for every op but the barriers. Throws std::invalid_argument for a pass with something that is not a launch, a copy or a fill.
std::vector<Launch> launches(const sycl::queue& engine, const CapturedPass& pass);

// Fills in what neither the capture nor the kernels say (times, groups) and makes the plan. Without one: everything behind everything, held as the
// ledger chooses, no readers.
// Memory a plan needs belongs to the lanes, so to one device and context.
// words: what SHIFTER_NATIVE_PLAN_OFF and _ON would say; null: what they do say.
// may_move: the launches may change places (Plan::order; steps and readers then count by the new places). Else the plan keeps their order.
struct PlanWords { std::string on, off; };
using Planner = Plan (*)(Lanes& lanes, std::vector<Launch>& pass, int rows, const PlanWords* words, bool may_move);
void set_planner(Planner planner);
Planner registered_planner();                    // null: none

}  // namespace shifter_sycl::native
