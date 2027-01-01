#include "clocks.h"

namespace shifter_sycl::native {

Clocks::Clocks(Lanes& lanes, const std::vector<Launch>& pass, const Plan& plan) {
    const auto take = [&](std::uint32_t lines) { const Part p{lines_, lines}; lines_ += lines; return p; };
    for (const Launch& l : pass) main_.push_back(take(l.signals || l.waits || l.clocked ? l.shape.groups : 0));
    const std::size_t logs = lines_;
    for (const Reader& r : plan.readers) logs_.push_back(take(r.launch.shape.groups * r.launch.shape.threads));
    card_ = lanes.device<std::uint64_t>((lines_ + 2) * chain::kStampWords);
    words_ = lanes.device<std::uint32_t>(32);
    if (plan.readers.empty()) return;
    if (!plan.logged) throw std::invalid_argument("clocks: a plan whose readers keep no times");
    readers_ = plan.logged(card_ + logs * chain::kStampWords);
    bool same = readers_.size() == logs_.size();
    for (std::size_t n = 0; same && n < readers_.size(); ++n)
        same = readers_[n].behind == plan.readers[n].behind && readers_[n].launch.shape.groups * readers_[n].launch.shape.threads == logs_[n].lines;
    if (!same) throw std::logic_error("clocks: the readers with a log are not the plan's");
}

Link Clocks::met(std::size_t launch) const {
    Link link;
    link.arrived = words_;
    link.failed = words_ + 1;                                                          // link.h: one qword with the count
    link.polls = 128;
    link.ticks = 60000;
    if (const Chain::Stamps s = of(launch); s.groups) link.stamps = s.at, link.stamp_groups = s.groups;
    return link;
}

void Clocks::clear(sycl::queue& idle) {
    idle.memset(words_, 0, 32 * 4);
    idle.memset(card_, 0, (lines_ + 2) * chain::kStampWords * 8).wait_and_throw();
}
void Clocks::read(sycl::queue& idle) {
    host_.resize((lines_ + 2) * chain::kStampWords);
    idle.memcpy(host_.data(), card_, host_.size() * 8).wait_and_throw();
}

std::vector<Stamped> Clocks::stamped(Part p, bool group) const {
    std::vector<Stamped> out;
    for (std::size_t n = p.first; n < p.first + p.lines; ++n) {
        const std::uint64_t* line = host_.data() + n * chain::kStampWords;         // link.h: kStampWords; a reader's: start, end, loads, 0
        if (!line[0]) continue;
        if (group) out.push_back({since(line[0]), line[1] ? since(line[1]) : 0, since(line[2]), std::uint32_t(line[3]), 0});
        else out.push_back({since(line[0]), 0, since(line[1]), 0, std::uint32_t(line[2])});
    }
    return out;
}

}  // namespace shifter_sycl::native
