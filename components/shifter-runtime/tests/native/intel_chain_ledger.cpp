// The chain's bookkeeping (native/core/ledger.h) against a hostile scheduler, without a device:
//   g++ -std=c++20 -O2 -Wall -I<types/sycl/intel> intel_chain_ledger.cpp && ./a.out
#include "native/core/plan.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace shifter_sycl::native;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static const Card kCard{32, 64, 131072, 32};
static Work work(std::uint32_t groups, bool waits, std::uint32_t signals, std::uint32_t registers = 128) {
    Work w;
    w.shape = {groups, 8, 0, registers};
    w.waits = waits;
    w.early_bytes = waits ? 4096 : 0;
    w.signals = signals;
    return w;
}

// Runs the launches on a card that hands them out in the order of submission and places every group on any core with room. A launch works only when
// 0 .. behind have ended, something can always go on, and what may still run while a launch waits is on the card as a whole.
static void hostile(const std::vector<Placed>& placed, const std::vector<Work>& works, std::mt19937& rng) {
    const std::size_t n = placed.size();
    struct Core { std::uint32_t threads = 0, slm = 0, slots = 0; };
    std::vector<Core> cores(kCard.cores);
    struct State { std::uint32_t left = 0; std::vector<std::uint32_t> on; bool begun = false, ended = false; };       // left: groups not handed out; on: the cores of the others
    std::vector<State> state(n);
    std::vector<int> before(n, -1);
    const auto groups = [&](std::size_t i) { return std::max(1u, works[i].shape.groups); };
    const auto threads = [&](std::size_t i) { return std::max(1u, works[i].shape.threads) * (works[i].shape.registers == 256 ? 2 : 1); };
    for (std::size_t i = 0, last[2] = {n, n}; i < n; ++i) {
        state[i].left = groups(i);
        if (last[placed[i].lane] != n) before[i] = int(last[placed[i].lane]);
        last[placed[i].lane] = i;
    }
    std::uint32_t arrived = 0;
    std::size_t front = 0;                                                                         // the launch being handed out: none behind it is
    for (std::size_t left = n; left;) {
        std::vector<std::size_t> done;                                                             // launches that a group can leave
        for (std::size_t i = 0; i < n; ++i) {
            if (state[i].on.empty()) continue;
            const bool waiting = placed[i].hold == Hold::wait && std::int32_t(arrived - placed[i].target) < 0;
            if (!waiting) done.push_back(i);
            else
                for (std::size_t m = 0; m < i; ++m) CHECK(state[m].ended || (!state[m].left && fits(kCard, works[m].shape)));
        }
        bool room = false;
        if (front < n) {
            const auto& p = placed[front];
            if ((before[front] < 0 || state[std::size_t(before[front])].ended) && (p.edge < 0 || state[std::size_t(p.edge)].ended)) {
                const auto fit = [&](const Core& c) { return c.threads + threads(front) <= kCard.threads && c.slm + slm_taken(works[front].shape.slm) <= kCard.slm && c.slots < kCard.group_slots; };
                std::vector<std::uint32_t> free;
                for (std::uint32_t c = 0; c < kCard.cores; ++c) if (fit(cores[c])) free.push_back(c);
                room = !free.empty();
                if (room && (done.empty() || rng() % 8)) {                                         // several groups at once: a run is long enough as it is
                    for (std::uint32_t k = 1 + rng() % 32; k && state[front].left; --k) {
                        const std::uint32_t c = free[rng() % free.size()];
                        if (!fit(cores[c])) break;
                        cores[c].threads += threads(front), cores[c].slm += slm_taken(works[front].shape.slm), ++cores[c].slots;
                        state[front].on.push_back(c);
                        --state[front].left;
                    }
                    if (!state[front].left) ++front;
                    continue;
                }
            }
        }
        CHECK(!done.empty());                                                                      // no deadlock
        const std::size_t i = done[rng() % done.size()];
        State& s = state[i];
        if (!s.begun)
            for (std::int64_t m = 0; m <= placed[i].behind; ++m) CHECK(state[std::size_t(m)].ended);
        s.begun = true;
        for (std::uint32_t k = 1 + rng() % 32; k && !s.on.empty(); --k) {
            Core& c = cores[s.on.back()];
            c.threads -= threads(i), c.slm -= slm_taken(works[i].shape.slm), --c.slots;
            s.on.pop_back();
        }
        if (s.on.empty() && !s.left) { s.ended = true; arrived += works[i].signals; --left; }
    }
}

// The same with no order of hand-out between the lanes: what the progress rule is for (ledger.h). Nothing may stop for ever.
static void any_order(const std::vector<Placed>& placed, const std::vector<Work>& works, std::mt19937& rng) {
    const std::size_t n = placed.size();
    struct Core { std::uint32_t threads = 0, slm = 0, slots = 0; };
    std::vector<Core> cores(kCard.cores);
    struct State { std::uint32_t left = 0; std::vector<std::uint32_t> on; bool begun = false, ended = false; };       // left: groups not handed out; on: the cores of the others
    std::vector<State> state(n);
    std::vector<int> before(n, -1);
    const auto groups = [&](std::size_t i) { return std::max(1u, works[i].shape.groups); };
    const auto threads = [&](std::size_t i) { return std::max(1u, works[i].shape.threads) * (works[i].shape.registers == 256 ? 2 : 1); };
    for (std::size_t i = 0, last[2] = {n, n}; i < n; ++i) {
        state[i].left = groups(i);
        if (last[placed[i].lane] != n) before[i] = int(last[placed[i].lane]);
        last[placed[i].lane] = i;
    }
    std::uint32_t arrived = 0;
    for (std::size_t left = n; left;) {
        std::vector<std::size_t> done;                                                             // launches that a group can leave
        for (std::size_t i = 0; i < n; ++i)
            if (!state[i].on.empty() && !(placed[i].hold == Hold::wait && std::int32_t(arrived - placed[i].target) < 0)) done.push_back(i);
        // either lane's next launch may get the free places: no order between the lanes
        std::vector<std::pair<std::size_t, std::vector<std::uint32_t>>> can;
        for (std::uint32_t lane = 0; lane < 2; ++lane) {
            std::size_t i = 0;
            while (i < n && !(placed[i].lane == lane && state[i].left)) ++i;
            if (i == n) continue;
            if ((before[i] >= 0 && !state[std::size_t(before[i])].ended) || (placed[i].edge >= 0 && !state[std::size_t(placed[i].edge)].ended)) continue;
            std::vector<std::uint32_t> free;
            for (std::uint32_t c = 0; c < kCard.cores; ++c)
                if (cores[c].threads + threads(i) <= kCard.threads && cores[c].slm + slm_taken(works[i].shape.slm) <= kCard.slm && cores[c].slots < kCard.group_slots) free.push_back(c);
            if (!free.empty()) can.emplace_back(i, std::move(free));
        }
        if (!can.empty() && (done.empty() || rng() % 8)) {
            const auto& [i, free] = can[rng() % can.size()];
            for (std::uint32_t k = 1 + rng() % 32; k && state[i].left; --k) {
                const std::uint32_t c = free[rng() % free.size()];
                if (cores[c].threads + threads(i) > kCard.threads || cores[c].slm + slm_taken(works[i].shape.slm) > kCard.slm || cores[c].slots >= kCard.group_slots) break;
                cores[c].threads += threads(i), cores[c].slm += slm_taken(works[i].shape.slm), ++cores[c].slots;
                state[i].on.push_back(c);
                --state[i].left;
            }
            continue;
        }
        CHECK(!done.empty());                                                                      // no deadlock
        const std::size_t i = done[rng() % done.size()];
        State& s = state[i];
        if (!s.begun)
            for (std::int64_t m = 0; m <= placed[i].behind; ++m) CHECK(state[std::size_t(m)].ended);
        s.begun = true;
        for (std::uint32_t k = 1 + rng() % 32; k && !s.on.empty(); --k) {
            Core& c = cores[s.on.back()];
            c.threads -= threads(i), c.slm -= slm_taken(works[i].shape.slm), --c.slots;
            s.on.pop_back();
        }
        if (s.on.empty() && !s.left) { s.ended = true; arrived += works[i].signals; --left; }
    }
}

int main() {
    std::mt19937 rng(7);
    {                                                                                              // a plain run of links
        Ledger l(kCard);
        const Work w = work(16, true, 16);
        for (std::uint32_t n = 0; n < 5; ++n) {
            const Placed p = l.place(w);
            CHECK(p.number == n && p.lane == n % 2 && p.behind == std::int64_t(n) - 1 && p.target == 16 * n && p.edge == -1);
            CHECK(p.hold == (n ? Hold::wait : Hold::edge));
        }
        CHECK(l.signals() == 80);
    }
    {                                                                                              // nothing asked early: an edge, unless a wait is wished
        Work w = work(16, true, 16);
        w.early_bytes = 0;
        Ledger a(kCard), b(kCard);
        a.place(w), b.place(w);
        CHECK(a.place(w).hold == Hold::edge);
        const Placed p = b.place(w, After::issued, Hold::wait);
        CHECK(p.hold == Hold::wait && p.target == 16 && p.edge == -1);
    }
    {                                                                                              // siblings: issued against frontier
        Ledger l(kCard);
        l.place(work(16, true, 16));
        const Placed a = l.place(work(16, true, 8)), b = l.place(work(16, true, 4), After::frontier), c = l.place(work(16, true, 2), After::frontier), d = l.place(work(16, true, 1));
        CHECK(a.behind == 0 && a.target == 16 && a.hold == Hold::wait);
        CHECK(b.behind == 0 && b.target == 16 && b.hold == Hold::edge && b.edge == -1);             // on launch 0's lane: nothing to wait for
        CHECK(c.behind == 0 && c.edge == -1);                                                      // its lane's last launch was behind 0 already
        CHECK(d.behind == 3 && d.target == 30 && d.hold == Hold::wait);
    }
    {                                                                                              // a sibling that does not signal: the count does not cover it
        Ledger l(kCard);
        l.place(work(16, true, 16)); l.place(work(16, true, 0)); l.place(work(16, true, 4), After::frontier);
        const Placed c = l.place(work(16, true, 2)), d = l.place(work(16, true, 2));
        CHECK(c.hold == Hold::edge && c.edge == 2);
        CHECK(d.hold == Hold::wait && d.target == 22);                                             // launch 3 was behind it and signals
    }
    {                                                                                              // too large to be resident beside a waiting launch
        Ledger l(kCard);
        l.place(work(300, false, 300));
        const Placed c = l.place(work(8, true, 8));
        CHECK(c.hold == Hold::edge && c.edge == 0);
        CHECK(l.place(work(8, true, 8)).hold == Hold::wait);
        Work unknown = work(8, true, 8);
        unknown.shape.groups = 0;
        l.place(unknown);
        CHECK(l.place(work(8, true, 8)).hold == Hold::edge);
    }
    {                                                                                              // a launch larger than the card may wait, but nobody waits for it
        Ledger l(kCard);
        l.place(work(200, true, 200));
        CHECK(l.place(work(772, true, 772)).hold == Hold::wait);
        const Placed next = l.place(work(8, true, 8));
        CHECK(next.hold == Hold::edge && next.edge == 1);
        CHECK(l.place(work(256, true, 8)).hold == Hold::wait);
        CHECK(l.place(work(8, true, 8)).hold == Hold::wait);                                       // 256 groups of 8 threads: exactly the card
    }
    {                                                                                              // two that may still run count together
        const auto held = [&](std::uint32_t groups) {
            Ledger l(kCard);
            for (int i = 0; i < 2; ++i) l.place(work(8, true, 8));
            const Placed a = l.place(work(groups, true, 8), After::issued, Hold::edge), b = l.place(work(8, true, 8), After::frontier), c = l.place(work(groups, true, 8), After::frontier);
            CHECK(a.lane == 0 && b.lane == 1 && c.lane == 0);
            return l.place(work(8, true, 8)).hold;                                                 // on b's lane: a and c are not given
        };
        CHECK(held(100) == Hold::wait && held(150) == Hold::edge);
    }
    {                                                                                              // joins: registers, the end of a run on lane 0, work of others behind it
        Ledger l(kCard);
        l.place(work(16, true, 16)); l.place(work(16, true, 16));
        const Placed big = l.place(work(16, true, 16, 256), After::frontier), back = l.place(work(16, true, 16), After::frontier);
        CHECK(big.hold == Hold::join && big.behind == 1 && big.edge == 1);
        CHECK(back.hold == Hold::join && back.behind == 2 && back.edge == 2);
        CHECK(l.place(work(16, true, 16), After::frontier).behind == 3);                           // on lane 0
        const Placed end = l.join();
        CHECK(end.lane == 0 && end.behind == 4 && end.edge == -1);                                 // launch 4 is on lane 0 and was behind 3
        const Placed others = l.join();
        CHECK(others.lane == 0 && others.behind == 5 && others.edge == -1);
        const Placed next = l.place(work(16, true, 16), After::frontier);
        CHECK(next.lane == 1 && next.behind == 6 && next.edge == 6 && next.hold == Hold::edge);
        CHECK(l.join().edge == 7);
    }
    {                                                                                              // the plan's gate
        static std::byte memory[4096];
        const auto on = [&](std::size_t at, Access access, Kind kind = Kind::state) { return Range{memory + at, 256, access, kind}; };
        Work a = work(8, false, 8), b = work(8, false, 8), c = work(8, true, 8), r = work(8, false, 0);
        a.ranges = {on(0, Access::write)};
        b.ranges = {on(1024, Access::write), on(2048, Access::read, Kind::weight)};
        c.ranges = {on(0, Access::read), on(1024, Access::read)};
        r.ranges = {on(2048, Access::read, Kind::weight), on(3072, Access::write)};
        const std::vector<const Work*> pass{&a, &b, &c};
        const Step beside{After::frontier, {}}, joined{After::frontier, Hold::join};
        CHECK(check(pass, {}, {}).empty() && check(pass, {{}, beside, {}}, {{0, &r}}).empty());
        CHECK(!check(pass, {{}, beside, beside}, {}).empty() && !check(pass, {{}, {}, beside}, {}).empty());       // c reads what a, b write
        CHECK(check(pass, {{}, beside, joined}, {}).empty());                                      // a join is behind everything
        CHECK(!check(pass, {{}, {After::issued, Hold::wait}}, {}).empty());                        // b cannot wait
        CHECK(!check(pass, {}, {{3, &r}}).empty() && !check(pass, {}, {{1, &r}, {0, &r}}).empty());
        const auto refused = [&](Range x) { Work w = r; w.ranges.push_back(x); return !check(pass, {}, {{0, &w}}).empty(); };
        CHECK(refused(on(0, Access::read, Kind::weight)) && refused(on(3500, Access::read)) && refused(on(2100, Access::write)) && refused({memory + 2048, 8, Access::read, Kind::weight, false}));
        b.complete = false;
        CHECK(!check(pass, {{}, beside, {}}, {}).empty());
        b.complete = true; b.shape.registers = 256;
        CHECK(check(pass, {{}, beside, {}}, {}).empty());                                          // the change of registers joins
    }
    {                                                                                              // recovery
        Ledger l(kCard);
        l.place(work(16, true, 16)); l.place(work(16, true, 16));
        CHECK(l.judge(true, 32, 0) == Outcome::good && l.judge(true, 32, 1) == Outcome::missed && l.judge(true, 31, 0) == Outcome::miscounted && l.judge(false, 32, 0) == Outcome::lost);
        l.reset();
        CHECK(l.judge(true, 0, 0) == Outcome::good);
        const Placed p = l.place(work(16, true, 16));
        CHECK(p.number == 0 && p.behind == -1 && p.edge == -1 && p.target == 0 && p.hold == Hold::edge);
    }
    {                                                                                              // the counter wraps
        Ledger l(kCard);
        l.place(work(16, true, 0xfffffff0u));
        l.place(work(16, true, 32));
        CHECK(l.place(work(16, true, 1)).target == 16u);
    }
    {                                                                                              // a reader takes the room that the producer needs
        const Work producer = work(200, true, 200), consumer = work(64, true, 64);                   // 8 threads a group
        Shape reader{832, 1, 0, 128, false};
        const auto held = [&](bool with, bool ended, const Shape& r) {
            Ledger l(kCard);
            l.place(producer);
            if (with) l.reader(r);
            if (ended) l.drained();
            return l.place(consumer).hold;
        };
        CHECK(held(false, false, reader) == Hold::wait);
        CHECK(held(true, false, reader) == Hold::edge);
        CHECK(held(true, true, reader) == Hold::wait);
        CHECK(held(true, false, Shape{64, 1, 0, 128, false}) == Hold::wait);                        // a small one leaves the room
        CHECK(held(true, false, Shape{}) == Hold::edge);                                           // size not known
        for (std::uint32_t before = 0; before < 8; ++before) {                                     // it counts for the next four launches, and a new one again
            Ledger l(kCard);
            l.place(producer);
            l.reader(Shape{64, 1, 0, 128, false});                                                 // another shape at the same time
            l.reader(reader);
            for (std::uint32_t i = 0; i < before; ++i) l.place(work(8, false, 8), After::issued, Hold::edge);
            l.place(producer, After::issued, Hold::edge);
            CHECK(l.place(consumer).hold == (before + 1 < Ledger::kReaderSpan ? Hold::edge : Hold::wait));
            l.reader(reader);
            l.place(producer, After::issued, Hold::edge);
            CHECK(l.place(consumer).hold == Hold::edge);
        }
    }
    {                                                                                              // "fits with a reader" against the exact worst placement, small cards
        std::size_t yes = 0, exact = 0;
        for (int run = 0; run < 4000; ++run) {
            const Card c{1 + std::uint32_t(rng() % 4), 16, 65536, 8};
            const auto shape = [&] { return Shape{1 + std::uint32_t(rng() % 10), 1 + std::uint32_t(rng() % 4), std::uint32_t(rng() % 3) * 9000, 128, rng() % 2 == 0}; };
            const Shape p = shape(), w = shape(), r = shape();
            std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> least{{{0, 0}, 0}};    // groups placed: least room
            for (std::uint32_t core = 0; core < c.cores; ++core) {
                auto next = least;
                next.clear();
                for (const auto& [placed, had] : least)
                    for (std::uint32_t a = 0; placed.first + a <= w.groups; ++a)
                        for (std::uint32_t b = 0; placed.second + b <= r.groups; ++b) {
                            const bool can = a * w.threads + b * r.threads <= c.threads && (w.barrier ? a : 0) + (r.barrier ? b : 0) <= c.group_slots &&
                                             a * slm_taken(w.slm) + b * slm_taken(r.slm) <= c.slm;
                            if (!can) continue;
                            const auto at = std::make_pair(placed.first + a, placed.second + b);
                            const std::uint32_t now = had + room(c, p, w, a, r, b);
                            const auto found = next.find(at);
                            if (found == next.end() || found->second > now) next[at] = now;
                        }
                least = std::move(next);
            }
            std::uint32_t worst = ~0u;                                                             // also when some of them are not on the card yet
            for (const auto& [placed, had] : least) worst = std::min(worst, had);
            const bool truth = worst >= p.groups, said = fits(c, p, w, r);
            CHECK(!said || truth);
            yes += said; exact += truth;
        }
        std::printf("fits with a reader: said yes %zu times, exact answer yes %zu times, never yes wrongly\n", yes, exact);
        CHECK(yes * 2 > exact);
    }
    {                                                                                              // a chain that stays: lanes change only beside another launch
        Ledger l(kCard, true);
        const auto next = [&](After after, std::uint32_t registers = 128) { return l.place(work(16, false, 0, registers), after); };
        for (int i = 0; i < 20; ++i) { const Placed p = next(After::issued, i % 5 ? 128 : 256); CHECK(p.lane == 0 && p.edge < 0 && p.behind == i - 1); }
        const Placed beside = next(After::frontier), behind = next(After::issued), more = next(After::issued);
        CHECK(beside.lane == 1 && beside.edge == 18 && behind.lane == 1 && behind.edge == 19 && more.lane == 1 && more.edge < 0);
        const Placed end = l.join();
        CHECK(end.lane == 0 && end.edge == 22 && next(After::issued).edge < 0);
        l.reader(Shape{16, 1});
        CHECK(next(After::issued).lane == 1 && next(After::issued).lane == 0);                     // a reader runs: they take turns
    }
    std::size_t waits = 0, edges = 0, none = 0;
    for (int run = 0; run < 20000; ++run) {
        Ledger l(kCard, run % 2);
        std::vector<Placed> placed;
        std::vector<Work> works;
        for (int i = 0, n = 2 + int(rng() % 30); i < n; ++i) {
            if (rng() % 24 == 0) {
                works.push_back(Work{});
                placed.push_back(l.join());
                continue;
            }
            works.push_back(work(rng() % 6 ? 8 + rng() % 40 : rng() % 2 ? 250 : 400, rng() % 4 != 0, rng() % 4 ? 1 + rng() % 9 : 0, rng() % 12 ? 128 : 256));
            const auto wish = rng() % 10;
            placed.push_back(l.place(works.back(), rng() % 3 ? After::issued : After::frontier, wish == 0 ? std::optional(Hold::edge) : wish == 1 ? std::optional(Hold::join) : std::nullopt));
        }
        for (const auto& p : placed) CHECK(p.edge < 0 || p.number - p.edge <= 3);                  // chain.h keeps the events of the last few only
        for (const auto& p : placed) { waits += p.hold == Hold::wait; edges += p.edge >= 0; none += p.hold == Hold::edge && p.edge < 0; }
        for (int order = 0; order < 5; ++order) hostile(placed, works, rng);
    }
    std::size_t crowded = 0;
    for (int run = 0; run < 20000; ++run) {
        Ledger l(kCard);
        l.progress(true, true);
        std::vector<Placed> placed;
        std::vector<Work> works;
        for (int i = 0, n = 2 + int(rng() % 30); i < n; ++i) {
            Work w = work(rng() % 3 ? 8 + rng() % 40 : rng() % 2 ? 250 : 400, rng() % 3 != 0, 1 + rng() % 9);
            w.shape.threads = 1u << (2 + rng() % 4);                                               // 4, 8, 16, 32
            w.shape.slm = std::array<std::uint32_t, 4>{0, 8192, 65536, 90000}[rng() % 4];
            works.push_back(w);
            placed.push_back(l.place(w));
            const Placed& p = placed.back();
            crowded += p.hold == Hold::wait && i && std::uint64_t(works[std::size_t(i) - 1].shape.groups) * works[std::size_t(i) - 1].shape.threads > 2048;
        }
        for (int order = 0; order < 5; ++order) any_order(placed, works, rng);
    }
    CHECK(crowded > 1000);                                                                         // the rule was used
    {
        Ledger l(kCard);
        Work large = work(288, false, 288), down = work(32, true, 32);                             // as gate/up and a down/join without local memory
        large.shape.threads = 32, large.shape.slm = 90000, down.shape.threads = 32;
        l.place(large);
        CHECK(l.place(down).hold == Hold::edge);
        l.reset();
        l.progress(true);
        l.place(large);
        CHECK(l.place(down).hold == Hold::wait);
        Work small = work(64, false, 64), many = work(200, true, 200);                              // the producer fits the card, the waiting launch does not
        l.reset();
        l.place(small);
        CHECK(l.place(many).hold == Hold::wait);                                                   // still the first rule's
        l.reset();
        l.reset();
        down.shape.slm = 65536;                                                                    // no group of the large one fits beside 32 such groups
        l.place(large);
        CHECK(l.place(down).hold == Hold::edge);
        l.reset();
        down.shape.slm = 0, down.shape.groups = 80;                                                // itself larger than the card
        l.place(large);
        CHECK(l.place(down).hold == Hold::edge);
    }
    std::printf("ok: 100,000 random orders of 20,000 runs; %zu waits, %zu edges, %zu held by lane order alone\n", waits, edges, none);
}
