#pragma once
// A continuous chain of launches on two lanes (ledger.h: which lane, behind what, held how; lanes.h: the queues).
//
//   Lanes lanes(engine_queue);  Chain chain(lanes);
//   chain.launch(l);                                   // behind everything issued
//   chain.launch(m, After::frontier);                  // beside l: behind what l is behind. The caller knows that they are independent
//   chain.read_ahead(r);                               // on the reader lane, behind l and m in submission order, without an event; nothing waits for it
//   chain.end();                                       // lane 0, the engine's queue, is behind everything; the card's words are on their way to the host
//   if (chain.finish() != Outcome::good) ...           // drained; the results since the last good finish are void: compute them again, unchained
//
// The engine's queue may be used by others only between end() and begin(). A launch whose kernel gave up its wait has written nothing and set the
// sticky word; later waits see that word and give up at once, so a miss costs the pass and never more than the bounded waits.
#include "lanes.h"
#include "launch.h"

#include <cstring>

namespace shifter_sycl::native {

// Ticks between two looks of a waiting launch by how many groups look at the one counter: few may look often. After Radiance's r4d_chain.h.
inline std::uint32_t pause_of(std::uint32_t groups) { return groups && groups <= 16 ? 128 : groups && groups <= 64 ? 256 : 1024; }

// chain.cpp: the two words of a chain to host memory, on the compute engine
void post(sycl::queue& q, std::uint32_t* host, const std::uint32_t* words);
// SHIFTER_NATIVE_CHAIN_LIGHT=1: launches change lanes only where they must (ledger.h: stay), a run in which no kernel had a link ends without post(), and a
// launch's event is asked for only when one on the other lane is held by it (keep, event_of).
bool light();

class Chain {
public:
    explicit Chain(Lanes& lanes) : lanes_(lanes), light_(light()), ledger_(card_of(lanes.main(0).get_device()), light_) {
        words_ = lanes.device<std::uint32_t>(kWords);
        host_ = lanes.host<std::uint32_t>(kWords);
        std::memset(host_, 0, kWords * 4);
        lanes.main(0).memset(words_, 0, kWords * 4).wait_and_throw();
        begin();
    }
    Chain(const Chain&) = delete;
    Chain& operator=(const Chain&) = delete;
    ~Chain() { lanes_.drain(); }                       // its words are the lanes' memory

    void progress(bool on) { ledger_.progress(on); }      // ledger.h: which waits a plan may be given

    // Takes up what others have submitted to the engine's queue since end(): everything later is behind it.
    void begin() {
        if (open_) return;
        if (ledger_.next() > kRenew && !void_) renew();
        const Placed p = ledger_.join();
        if (!lazy()) remember(p, lanes_.main(0).ext_oneapi_get_last_event());
        open_ = true;
    }

    Placed launch(const Launch& l, After after = After::issued, std::optional<Hold> wish = {}) {
        return launch(l, after, wish, [&](sycl::queue& q, const Link* link) { l(q, link); });
    }
    // The same for work that is not recorded as a Launch: submit(queue, link) makes exactly one launch, which `l` describes.
    template <class Submit> Placed launch(const Work& l, After after, std::optional<Hold> wish, const Submit& submit) {
        if (!open_) throw std::logic_error("chain: launch outside begin() and end()");
        if (lazy() && next_beside && after == After::issued) keep();
        next_beside = true;
        const Placed p = ledger_.place(l, after, wish);
        Link link;
        link.arrived = words_;
        link.failed = words_ + kFailed;
        link.target = p.target;                        // held otherwise, it finds its count there at its first look
        const long bound = std::clamp(bound_us, 0l, 50l);
        link.polls = bound ? 128 : 0;                  // 0: every wait gives up (test)
        link.ticks = std::uint32_t(bound) * 1200u;     // ends within the bound at the 1,200 MHz floor or above
        link.chunk = l.early_chunk;
        link.pause = p.hold == Hold::wait || !bound ? pause_of(l.shape.groups) : Link::kThere;      // an edge has waited already (bound 0, a test: look and give up)
        link.miss_every = miss_every;
        if (stamps.groups) link.stamps = stamps.at, link.stamp_groups = stamps.groups;
        if (!l.signals && !l.waits) link.polls = 0, link.pause = Link::kThere;           // for the clocks alone: Link::counted() is false
        sycl::queue& q = lanes_.main(p.lane);
        try {
            hold(p);
            linked_ |= l.signals || l.waits || stamps.groups;
            submit(q, l.signals || l.waits || stamps.groups ? &link : nullptr);
            if (!lazy()) {
                auto e = q.ext_oneapi_get_last_event();
                remember(p, e ? e : q.ext_oneapi_submit_barrier());
            }
        } catch (...) {
            void_ = true;                              // a launch may be missing: whatever finish() reads, the run is not good
            lost_ |= !lanes_.drain();
            remember(p, std::nullopt);                 // drained: nothing to be behind
            throw;
        }
        return p;
    }

    // Has the card ended the launch that was made `back` launches before the next one (1: the newest)? Asks the driver; measurement only.
    bool ended(std::uint32_t back) const {
        const std::uint32_t next = ledger_.next();
        if (back > next || back > events_.size()) return true;
        const auto& [number, event] = events_[(next - back) % events_.size()];
        return number != std::int64_t(next - back) || !event ||
               event->get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    }

    // What a reader reads must not be freed or rewritten before quiet() or finish(): end() does not wait for readers.
    void read_ahead(const Launch& l) {
        ledger_.reader(l.shape);
        reading_ = true;
        try { l(lanes_.reader(), nullptr); } catch (...) { void_ = true; lost_ |= !lanes_.drain(); throw; }
    }
    // The same outside a run: behind `front`, while the card has nothing else to do. The next launch of a chain does not wait for it; anything else does (quiet).
    void read_behind(const sycl::event& front, const Launch& l) {
        if (open_) throw std::logic_error("chain: read_behind inside a run");
        lanes_.reader().ext_oneapi_submit_barrier({front});
        read_ahead(l);
    }
    // Waits for the readers only.
    void quiet() {
        if (!reading_) return;
        lanes_.reader().wait_and_throw();
        ledger_.drained();
        reading_ = false;
    }

    void end() {
        if (!open_) return;
        const Placed p = ledger_.join();
        sycl::queue& q = lanes_.main(0);
        if (linked_ || !light_) {
            hold(p);
            post(q, host_, words_);
        } else if (const auto last = p.edge < 0 ? std::nullopt : event_of(p.edge, 1)) q.ext_oneapi_submit_barrier({*last});
        linked_ = false;                               // without a link nothing has changed the words: the host has them from the last post()
        ended_ = q.ext_oneapi_get_last_event();
        remember(p, ended_);
        open_ = false;
    }
    bool open() const { return open_; }
    void doubt() { void_ = true; }                     // the run's results do not stand, whatever the card counted

    // The newest command of each lane: when both have ended, everything launched so far has (readers aside).
    std::array<std::optional<sycl::event>, 2> newest() { return {lanes_.main(0).ext_oneapi_get_last_event(), lanes_.main(1).ext_oneapi_get_last_event()}; }

    // After end(): waits for the end of the run alone, not for readers, and says whether its results stand. All but good: call finish() before anything
    // else is launched; it says the same again and makes the chain ready.
    Outcome look() {
        if (open_) throw std::logic_error("chain: look() inside a run");
        if (ended_) ended_->wait_and_throw();
        return judge(!lost_ && !lanes_.failed());
    }

    // Ends the run, waits for every queue and says whether its results stand. Afterwards the chain is ready for the next run, whatever the outcome.
    Outcome finish() {
        end();
        lost_ |= !lanes_.drain();                      // the reader's queue too
        ledger_.drained();
        reading_ = false;
        const Outcome outcome = judge(!lost_);
        if (outcome == Outcome::lost) return outcome;  // nothing more on this card
        if (outcome != Outcome::good) clear();
        begin();
        return outcome;
    }

    std::uint32_t arrived() const { return arrived_; }           // of the last finish(): what the card counted ...
    std::uint32_t missed() const { return missed_; }             // 0, or the target of a wait that gave up, its lowest bit set
    std::uint32_t issued() const { return issued_; }             // ... and what it should have

    // Of the next launch: may the one behind it run beside it? That one is held by what is in front of both, so the events of these are kept now. If it says
    // no and one does come (true is the careful answer), that one is held by this launch as well: in order, never too early.
    bool next_beside = true;
    bool every_event = false;                          // measurement: ended() asks about every launch

    long bound_us = 50;                                // the next launches' longest wait at the clock floor
    std::uint32_t miss_every = 0;                      // test only: Link::miss_every
    struct Stamps { std::uint64_t* at = nullptr; std::uint32_t groups = 0; };
    Stamps stamps;                                     // measurement only: the next launch's Link::stamps; groups 0: none

private:
    static constexpr std::uint32_t kFailed = 1, kWords = 32;     // one qword with the count (link.h); post() knows them
    static constexpr std::uint32_t kRenew = 1u << 30;            // launch numbers start again long before they wrap

    Outcome judge(bool drained) {
        const auto word = [&](std::uint32_t i) { return *static_cast<volatile std::uint32_t*>(host_ + i); };
        arrived_ = word(0);
        issued_ = ledger_.signals();
        missed_ = word(kFailed);
        const Outcome outcome = ledger_.judge(drained, arrived_, word(kFailed));
        return void_ && outcome == Outcome::good ? Outcome::miscounted : outcome;
    }
    void clear() {                                     // every lane is empty
        std::memset(host_, 0, kWords * 4);
        lanes_.main(0).memset(words_, 0, kWords * 4).wait_and_throw();
        ledger_.reset();
        events_ = {};
        ended_.reset();
        void_ = false;
    }
    void renew() {
        lost_ |= !lanes_.drain();
        reading_ = false;
        if (judge(!lost_) == Outcome::good) clear();   // else look() or finish() has to say so first
    }

    void hold(const Placed& p) {
        if (p.edge < 0) return;
        if (const auto event = event_of(p.edge, 1 - p.lane)) lanes_.main(p.lane).ext_oneapi_set_external_event(*event);
    }
    bool lazy() const { return light_ && !every_event; }
    // What says that `launch` of `lane` has ended. Not kept: the lane's newest command, which is that launch or one behind it, in order.
    std::optional<sycl::event> event_of(std::int64_t launch, std::uint32_t lane) {
        const auto& [number, event] = events_[std::size_t(launch) % events_.size()];
        if (number == launch) return event;
        if (!lazy()) throw std::logic_error("chain: no event of launch " + std::to_string(launch));      // the ledger never asks this far back
        return newest_of(lane);
    }
    // A launch has been made there. A queue that has no event to show gets a barrier: without one the hold would be left out, and its launch come too early.
    sycl::event newest_of(std::uint32_t lane) {
        auto e = lanes_.main(lane).ext_oneapi_get_last_event();
        return e ? *e : lanes_.main(lane).ext_oneapi_submit_barrier();
    }
    // The events of the newest launch of each lane, before another goes behind it.
    void keep() {
        for (std::uint32_t lane = 0; lane < 2; ++lane)
            if (const std::int64_t n = ledger_.newest(lane); n >= 0 && events_[std::size_t(n) % events_.size()].first != n)
                events_[std::size_t(n) % events_.size()] = {n, newest_of(lane)};
    }
    void remember(const Placed& p, std::optional<sycl::event> e) { events_[p.number % events_.size()] = {std::int64_t(p.number), std::move(e)}; }

    Lanes& lanes_;
    const bool light_;
    Ledger ledger_;
    std::uint32_t *words_ = nullptr, *host_ = nullptr;
    std::array<std::pair<std::int64_t, std::optional<sycl::event>>, Ledger::kKept> events_{};      // by launch number; none: nothing was outstanding
    std::uint32_t arrived_ = 0, issued_ = 0, missed_ = 0;
    std::optional<sycl::event> ended_;                 // of the last end()
    bool open_ = false, void_ = false, lost_ = false, reading_ = false;
    bool linked_ = false;                              // a kernel of this run may have changed the words
};

}  // namespace shifter_sycl::native
