#pragma once
// Measurement of a replay by the card's own clock, taken inside the kernels (link.h: stamps; the reader's log). One pass at a time, on the lanes of any run.
//
// Seen: every launch that signals or waits or is marked `clocked`, and every reader: when each work-group started, when its wait was over, when its last thread had ended, on
// which hardware thread. Not seen: any other launch. No marker kernels stand in for it: two submissions in a row on one lane bring the stall that
// waits for every running kernel (lanes.h), which would take away the very overlap that is looked for. Two markers only, before and behind the pass.
//
// In the form `order` the same kernels run with a link whose count is there from the start: their lengths alone, and the proof that the clock is one
// for the whole card, since nothing may overlap there.
#include "chain.h"
#include "replay.h"

namespace shifter_sycl::native {

// A work-group, or a thread of a reader; ticks from the marker in front of the pass.
struct Stamped {
    std::int64_t start = 0, ready = 0, end = 0;      // ready 0: it does not wait, or gave up
    std::uint32_t place = 0;                         // state register of the thread that wrote it: its engine and core; a reader: not known
    std::uint32_t loads = 0;                         // a reader: sent
};

class Clocks {
public:
    // Memory of the lanes: 32 bytes for every work-group of the launches with a link and every thread of the readers.
    Clocks(Lanes& lanes, const std::vector<Launch>& pass, const Plan& plan);

    const std::vector<Reader>& readers() const { return readers_; }                 // the plan's, each with its log
    Chain::Stamps of(std::size_t launch) const { return {card_ + main_[launch].first * chain::kStampWords, main_[launch].lines}; }
    Link met(std::size_t launch) const;                                              // form `order`: nothing to wait for, counts into a word of its own
    std::uint64_t* marker(bool behind) const { return card_ + (lines_ + (behind ? 1 : 0)) * chain::kStampWords; }

    void clear(sycl::queue& idle);                                                   // both: nothing is outstanding on any lane
    void read(sycl::queue& idle);
    // Of the pass read last. Empty: not seen. Fewer than lines(): some groups left no stamp.
    std::vector<Stamped> main(std::size_t launch) const { return stamped(main_[launch], true); }
    std::vector<Stamped> reader(std::size_t n) const { return stamped(logs_[n], false); }
    std::uint32_t lines(std::size_t launch) const { return main_[launch].lines; }
    std::int64_t length() const { return since(host_[(lines_ + 1) * chain::kStampWords]); }

private:
    struct Part { std::size_t first; std::uint32_t lines; };
    std::int64_t since(std::uint64_t t) const { return std::int64_t(t - host_[lines_ * chain::kStampWords]); }
    std::vector<Stamped> stamped(Part p, bool group) const;

    std::uint64_t* card_ = nullptr;
    std::uint32_t* words_ = nullptr;                                                 // the count and the sticky word of met()
    std::size_t lines_ = 0;                                                          // of kStampWords words; two more for the markers
    std::vector<Part> main_, logs_;
    std::vector<Reader> readers_;
    std::vector<std::uint64_t> host_;
};

}  // namespace shifter_sycl::native
