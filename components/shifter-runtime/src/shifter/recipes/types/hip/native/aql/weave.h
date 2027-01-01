// weave.h: the order in which a second stream shares a queue. No HSA in here, so that tests/native/weave.cpp can run it on the host.
#pragma once

#include <cstdint>
#include <deque>
#include <utility>

namespace shifter_native::aql {

// The launches of a stream that has no queue of its own, waiting for a place in another one's (aql::weave). A packet with the barrier bit starts
// once everything before it has ended, a packet without it beside the one in front. A waiting launch needs the one that came before it and all
// that the main stream had launched by then. So only a main launch that keeps its bit takes one along, the oldest: what that one needs lies in
// front of the main launch. A launch that leaves because the main stream waits for it keeps its own bit and takes none along: the next one
// needs it.
template<class Launch>
class Waiting {
public:
    Launch& add() { return waiting_.emplace_back(); }
    // How many have ever come.
    std::uint64_t taken() const { return left_ + waiting_.size(); }
    // Both hand launches to issue(launch, beside), `beside` meaning without the bit, and pass on its result if that is negative.
    // Directly behind a main launch; `bit`: whether it kept its bit.
    template<class Issue>
    int behind_main(bool bit, Issue&& issue) { return !bit || waiting_.empty() ? 0 : next(issue, true); }
    // Before the main stream goes on behind the first `upto` that ever came:
    template<class Issue>
    int let_out(std::uint64_t upto, Issue&& issue) {
        while (!waiting_.empty() && left_ < upto)
            if (const int rc = next(issue, false); rc < 0) return rc;
        return 0;
    }

private:
    template<class Issue>
    int next(Issue&& issue, bool beside) {
        const Launch launch = std::move(waiting_.front());
        waiting_.pop_front();
        ++left_;
        return issue(launch, beside);
    }

    std::deque<Launch> waiting_;
    std::uint64_t left_ = 0;
};

} // namespace shifter_native::aql
