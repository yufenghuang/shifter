#include "clocks.h"

#include <sycl/ext/intel/esimd.hpp>

#include <chrono>

namespace shifter_sycl::native {
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

void stamp(sycl::queue& q, std::uint64_t* at) {
    q.single_task([=]() SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::simd<std::uint64_t, 1> now = es::rdtsc();
        es::block_store(at, now);
    });
}
}  // namespace

std::vector<Launch> reordered(const std::vector<Launch>& recorded, const std::vector<std::uint32_t>& order) {
    if (order.empty()) return recorded;
    std::vector<const Work*> works;
    for (const auto& l : recorded) works.push_back(&l);
    if (const auto wrong = check_order(works, order); !wrong.empty()) throw std::invalid_argument("replay: " + wrong);
    std::vector<Launch> out;
    out.reserve(recorded.size());
    for (const auto n : order) out.push_back(recorded[n]);
    return out;
}

Replayed replay(Lanes& lanes, Chain& chain, const std::vector<Launch>& recorded, Form form, const Plan& plan, Clocks* clocks) {
    std::vector<Launch> plain;                                       // edges alone: no launch gets a link, so none pays for signals
    if (form == Form::edges) {
        plain = recorded;
        for (Launch& l : plain) l.signals = 0, l.waits = false;
    }
    const std::vector<Launch>& pass = form == Form::edges ? plain : recorded;
    static const std::vector<Reader> none;
    const std::vector<Reader>& ahead = form == Form::unread ? none : clocks ? clocks->readers() : plan.readers;
    if (clocks && form == Form::edges) throw std::invalid_argument("replay: no clocks in the form edges");
    for (const auto& l : pass)
        if (!l.entry) throw std::invalid_argument(std::string("replay: a launch without a kernel: ") + l.name);
    if (form == Form::plan || form == Form::moved || form == Form::unread) {
        std::vector<const Work*> works;
        std::vector<std::pair<std::uint32_t, const Work*>> readers;
        for (const auto& l : pass) works.push_back(&l);
        for (const auto& r : ahead) readers.push_back({r.behind, &r.launch});
        if (const auto wrong = check(works, plan.steps, readers); !wrong.empty()) throw std::invalid_argument("replay: " + wrong);
    }
    chain.progress(form != Form::order && form != Form::edges && plan.progress);
    const auto between = [&](const auto& work) { chain.end(); work(lanes.main(0)); chain.begin(); };      // on the engine's queue, outside the run
    if (clocks) between([&](sycl::queue& q) { clocks->clear(q); });
    Replayed r;
    r.placed.reserve(pass.size());
    const auto t0 = Clock::now();
    if (clocks) between([&](sycl::queue& q) { stamp(q, clocks->marker(false)); });
    if (form == Form::order) {
        chain.end();
        try {
            for (std::size_t n = 0; n < pass.size(); ++n) {
                const bool linked = clocks && clocks->lines(n);
                const Link met = linked ? clocks->met(n) : Link{};
                pass[n](lanes.main(0), linked ? &met : nullptr);
            }
        } catch (...) {
            lanes.drain();
            throw;
        }
    } else {
        std::size_t reader = 0;
        for (std::size_t n = 0; n < pass.size(); ++n) {
            const Step s = form == Form::edges ? Step{After::issued, Hold::edge} : n < plan.steps.size() ? plan.steps[n] : Step{};
            chain.stamps = clocks ? clocks->of(n) : Chain::Stamps{};
            const Placed p = chain.launch(pass[n], s.after, s.hold);
            if (form == Form::plan || form == Form::moved)
                for (; reader < ahead.size() && ahead[reader].behind == n; ++reader) chain.read_ahead(ahead[reader].launch);
            ++(p.hold == Hold::wait ? r.waits : p.hold == Hold::join ? r.joins : p.edge >= 0 ? r.edges : r.lane);
            r.placed.push_back(p);
        }
        chain.end();
    }
    if (clocks) stamp(lanes.main(0), clocks->marker(true));
    r.host_us = since(t0);
    try { lanes.main(0).wait_and_throw(); } catch (...) { lanes.drain(); throw; }      // a reader may still run; it is no part of the pass
    r.total_us = since(t0);
    r.outcome = chain.finish();                                      // every lane is drained: the readers have left their times too
    if (clocks && r.outcome != Outcome::lost) between([&](sycl::queue& q) { clocks->read(q); });
    return r;
}

}  // namespace shifter_sycl::native
