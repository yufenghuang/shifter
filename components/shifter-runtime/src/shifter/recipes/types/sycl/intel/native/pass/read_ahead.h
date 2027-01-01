#pragma once
// The plan of read_ahead_plan.h as launches for the reader's lane: launch `behind` of the sequence is issued, then this one, without an event.
// Nothing waits for it and it waits for nothing. The weights must stay resident until that lane is drained.
#include "../core/launch.h"
#include "read_ahead_plan.h"

namespace shifter_sycl::native {
struct AheadLaunch { std::uint32_t behind; Launch launch; std::size_t log = 0; };        // log: its first word in `log`, 4 a thread, shape.groups * threads
// sink: 4 bytes of device memory that are never written. log: null, or device memory for ahead_log_words(plan) words, where every reader leaves its
// clocks (StreamAhead::log): the smallest first word and the largest second word of its threads are its start and its end.
std::size_t ahead_log_words(const std::vector<AheadRead>& plan);
std::vector<AheadLaunch> read_ahead_launches(const std::vector<AheadRead>& plan, std::uint32_t* sink, std::uint64_t* log = nullptr);
}  // namespace shifter_sycl::native
