// Host test of the live chain's form `moved` (native/core/live.cpp as it is, over host_sycl): which launch is made when, one kept back until its place comes,
// and everything that has to end that. The kernels are fake: each writes its number down. No card.
//   g++ -std=c++20 -Wall -fsanitize=address,undefined -Itests/native/host_sycl -I<sycl/intel> tests/native/intel_live_moved.cpp <sycl/intel>/native/core/live.cpp
#include "native/core/live.h"
#include "native/core/adapt.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using namespace shifter_sycl;
using namespace shifter_sycl::native;
using LiveForm = Live::Form;

#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

namespace {
std::vector<int> made;                              // what the card did, in its order: launch numbers, 100 for a copy, 900 for work outside the chain
int fails_at = -1;
struct Push { int number; int filler[3]; };

std::vector<int> linked, waited;                    // those that were given a link, and those of them that wait by it
template <int KIND> void kernel(sycl::queue& q, const Dispatch& d) {         // KIND 1 reads binding 3 too and does not say so; KIND 2 can signal and wait
    const int n = d.constants<Push>().number;
    if (d.link) {
        CHECK(KIND == 2 && *d.link->arrived >= d.link->target);             // the card of this test has always ended what is in front
        *d.link->arrived += d.groups.x;                                     // every group once
        linked.push_back(n);
        if (d.link->pause != chain::Link::kThere) waited.push_back(n);
    }
    if (n == fails_at) throw std::runtime_error("the driver refuses");
    d.binding<int>(0), d.binding<int>(1);
    if (KIND == 1) d.binding<int>(3);
    made.push_back(n);
    q.single_task([] {});
}
void many(sycl::queue& q, const Dispatch* d, std::size_t count) { for (std::size_t i = 0; i < count; ++i) kernel<0>(q, d[i]); }

alignas(64) std::byte memory[64][64];
struct Op { int number; Kernel kernel; int in, out; bool copy = false; int parts = 1; std::uint32_t groups = 1; };

// The views and constants are the engine's: written over for the next launch.
struct Engine {
    View views[12];
    Push push;
    Dispatch parts[8];
    Call call(const Op& o, const Kernel* kernels) {
        for (auto& v : views) v = {};
        views[0].base = memory[o.in], views[0].range = 64;
        views[1].base = memory[o.out], views[1].range = 64;
        views[3].base = memory[63], views[3].range = 64;
        push = {o.number, {}};
        Call c;
        if (o.copy) {
            c.kind = CapturedOp::Kind::copy;
            c.source = memory[o.in], c.destination = memory[o.out], c.bytes = 64;
            return c;
        }
        for (auto& p : parts) p = {}, p.bindings = views, p.push = &push, p.push_bytes = sizeof push, p.groups = {o.groups, 1, 1};
        c.kernels = kernels;
        c.dispatches = parts;
        c.count = std::size_t(o.parts);
        if (o.parts > 1) c.multi = &many;
        return c;
    }
};

std::vector<std::uint32_t> wanted_order;
bool wanted_waits = false;
Plan planned(Lanes&, std::vector<Launch>& pass, int, const PlanWords* words, bool may_move) {
    CHECK(may_move ? !words : words && words->off == "waits");      // moved: by the switches of the environment, as the form plan; readers behind a void pass
    Plan p;
    if (may_move && wanted_order.size() == pass.size()) p.order = wanted_order;
    p.steps.assign(pass.size(), Step{After::issued, wanted_waits ? Hold::wait : Hold::edge});
    return p;
}

CapturedPass capture(const std::vector<Op>& ops) {
    CapturedPass pass;
    for (const Op& o : ops) {
        auto& views = pass.views.emplace_back();
        Engine e;
        const std::vector<Kernel> kernels(std::size_t(o.parts), o.kernel);
        const Call c = e.call(o, kernels.data());
        std::copy(e.views, e.views + 12, views.begin());
        CapturedOp op;
        op.kind = c.kind;
        op.source = c.source, op.destination = c.destination, op.bytes = c.bytes;
        op.complete = true;
        if (!o.copy) {
            const auto* push = pass.keep(&e.push, sizeof e.push);
            op.kernels = kernels;
            op.multi = c.multi;
            for (int i = 0; i < o.parts; ++i) {
                Dispatch d = e.parts[i];
                d.bindings = views.data(), d.push = push;
                op.dispatches.push_back(d);
                op.bound.push_back({3u, 2u});                       // reads 0 and 1, writes 1
            }
        }
        pass.ops.push_back(std::move(op));
    }
    return pass;
}

// One pass as the engine makes it. between(n): in front of launch n.
template <class Between> Outcome pass(Live& live, const std::vector<Op>& ops, const Between& between) {
    Engine e;
    made.clear(), linked.clear(), waited.clear();
    live.begin(4, LiveForm::moved);
    for (std::size_t n = 0; n < ops.size(); ++n) {
        between(n);
        const std::vector<Kernel> kernels(std::size_t(ops[n].parts), ops[n].kernel);
        const Call c = e.call(ops[n], kernels.data());
        touched_bindings() = 0;
        live.launch(c, [&](sycl::queue& q, const Link* link) {
            for (std::size_t i = 0; i < c.count; ++i) e.parts[i].link = link;
            if (c.kind == CapturedOp::Kind::copy) made.push_back(100 + ops[n].number), q.memcpy(c.destination, c.source, c.bytes);
            else if (c.multi) c.multi(q, c.dispatches, c.count);
            else c.kernels[0](q, c.dispatches[0]);
        });
    }
    live.end();
    const Outcome out = live.look();
    if (live.recording()) live.learn(capture(ops));
    return out;
}
Outcome pass(Live& live, const std::vector<Op>& ops) { return pass(live, ops, [](std::size_t) {}); }
using Numbers = std::vector<int>;

// 0 goes behind 2; 3 reads what 0 wrote
const std::vector<Op> plain{{0, &kernel<0>, 10, 20}, {1, &kernel<0>, 11, 21}, {2, &kernel<0>, 12, 22}, {3, &kernel<0>, 20, 23}, {4, &kernel<0>, 23, 24}};
const Numbers as_made{0, 1, 2, 3, 4}, as_planned{1, 2, 0, 3, 4};

struct Fresh {                                       // a chain that has recorded `ops` and planned them
    sycl::queue engine;
    Live live{engine};
    explicit Fresh(const std::vector<Op>& ops = plain, std::vector<std::uint32_t> order = {1, 2, 0, 3, 4}) {
        wanted_order = std::move(order);
        CHECK(pass(live, ops) == Outcome::good);
        Numbers all;
        for (const Op& o : ops) for (int i = 0; i < o.parts; ++i) all.push_back(o.number + (o.copy ? 100 : 0));
        CHECK(made == all);                         // the recorded pass is the engine's own
    }
};
}  // namespace

namespace shifter_sycl::native {                     // what captured.cpp and chain.cpp give the real one
std::vector<Launch> launches(const sycl::queue&, const CapturedPass& pass) {
    std::vector<Launch> out;
    for (const CapturedOp& op : pass.ops) {
        if (op.kind == CapturedOp::Kind::copy) { out.push_back(copy(op.destination, op.source, op.bytes)); continue; }
        Launch l = op.dispatches.size() <= Adapted::kParts ? adapt(op.multi ? nullptr : op.kernels[0], nullptr, op.multi, op.dispatches.data(), op.dispatches.size()) : make<run_fill>(Fill{});
        l.name = "fake";
        l.shape = {1, 1, 0, 128};
        if (op.dispatches.size() == 1) {
            const LinkUse use = link_use(op.kernels[0], op.dispatches[0]);
            l.signals = use.signals, l.waits = use.waits, l.early_bytes = use.early_bytes;
        }
        for (const Dispatch& d : op.dispatches) l.ranges.push_back(reads(d.bindings[0].base, 64)), l.ranges.push_back(updates(d.bindings[1].base, 64));
        out.push_back(std::move(l));
    }
    return out;
}
Planner registered_planner() { return &planned; }
void post(sycl::queue& q, std::uint32_t* host, const std::uint32_t* words) { q.single_task([=] { host[0] = words[0], host[1] = words[1]; }); }
bool light() { return false; }
}  // namespace shifter_sycl::native

int main() {
    {   // the plan's order; the engine's constants are gone by the time launch 0 is made, the kept copy counts
        Fresh f;
        for (int again = 0; again < 3; ++again) CHECK(pass(f.live, plain) == Outcome::good && made == as_planned && f.live.ran() == std::string("moved"));
    }
    {   // the ranges of this pass collide: launch 1 writes what 0 reads. 0 goes first; the next pass is planned again as before
        Fresh f;
        auto ops = plain;
        ops[1].out = 10;
        CHECK(pass(f.live, ops) == Outcome::good && made == as_made);
        ops = plain, ops[2].in = 20;                 // the second one reads what 0 writes: 1 may pass, 2 may not
        CHECK(pass(f.live, ops) == Outcome::good && (made == Numbers{1, 0, 2, 3, 4}));
        CHECK(pass(f.live, ops = plain) == Outcome::good);
    }
    {   // a copy whose place is later cannot be kept: from there on the engine's order
        auto ops = plain;
        ops[0].copy = true;
        Fresh f(ops);
        CHECK(pass(f.live, ops) == Outcome::good && (made == Numbers{100, 1, 2, 3, 4}));
    }
    {   // a copy comes while 0 is kept back: it may pass if it touches nothing of it, else 0 goes first
        auto ops = plain;
        ops[1].copy = true;
        Fresh f(ops);
        CHECK(pass(f.live, ops) == Outcome::good && (made == Numbers{101, 2, 0, 3, 4}));
        ops[1].out = 10;
        CHECK(pass(f.live, ops) == Outcome::good && (made == Numbers{0, 101, 2, 3, 4}));
    }
    {   // the pass ends with 0 kept back
        Fresh f;
        CHECK(pass(f.live, {plain[0], plain[1]}) == Outcome::good && (made == Numbers{1, 0}));
        CHECK(pass(f.live, {plain[0]}) == Outcome::good && (made == Numbers{0}));
        CHECK(pass(f.live, plain) == Outcome::good && made == as_planned);
    }
    {   // work outside the chain, and memory that is freed: 0 goes in front of it
        Fresh f;
        const auto aside = [&](std::size_t n) { if (n == 2) f.live.aside([] { made.push_back(900); }); };
        CHECK(pass(f.live, plain, aside) == Outcome::good && (made == Numbers{1, 0, 900, 2, 3, 4}));
        const auto freed = [&](std::size_t n) { if (n == 2) f.live.freeing(memory[10], 64), made.push_back(900); };
        CHECK(pass(f.live, plain, freed) == Outcome::good && (made == Numbers{1, 0, 900, 2, 3, 4}));
    }
    {   // another sequence from launch 2 on
        Fresh f;
        auto ops = plain;
        ops[2].kernel = &kernel<1>;
        CHECK(pass(f.live, ops) == Outcome::good && (made == Numbers{1, 0, 2, 3, 4}));
    }
    for (const bool flushed : {false, true}) {       // a kept launch reads a binding that nobody counted: the pass is void, at its place and out of it
        auto ops = plain;
        ops[0].kernel = &kernel<1>;
        Fresh f(ops);
        if (flushed) ops[2].in = 20;
        CHECK(pass(f.live, ops) != Outcome::good);
        CHECK((made == (flushed ? Numbers{1, 0, 2, 3, 4} : as_planned)));
        f.live.recover();
        CHECK(pass(f.live, ops) == Outcome::good && made == as_made);       // the engine's order from now on
        CHECK(pass(f.live, ops) == Outcome::good && made == as_made && f.live.ran() == std::string("readers"));
    }
    {   // the driver throws at launch 1 while 0 is kept back: 0 is never made, not in recover() and not in the next pass
        Fresh f;
        fails_at = 1;
        bool thrown = false;
        try { pass(f.live, plain); } catch (const std::runtime_error&) { thrown = true; }
        fails_at = -1;
        CHECK(thrown && made.empty());
        f.live.recover();
        CHECK(made.empty());
        f.live.aside([] { made.push_back(900); });   // before any begin()
        CHECK((made == Numbers{900}));
        CHECK(pass(f.live, plain) == Outcome::good && made == as_planned);
    }
    {   // more parts than adapt() has room for: not kept, no exception
        auto ops = plain;
        ops[0].parts = 6;
        Fresh f(ops);
        CHECK(pass(f.live, ops) == Outcome::good && (made == Numbers{0, 0, 0, 0, 0, 0, 1, 2, 3, 4}));
    }
    {   // an order that the recorded ranges do not allow is no plan
        Fresh f(plain, {1, 2, 3, 0, 4});
        CHECK(pass(f.live, plain) == Outcome::good && made == as_made);
    }
    {   // kernels that signal and wait: a launch made at its later place counts and waits there; one that is made without its place has no link, and
        // whatever waits behind it is held by an edge. look() compares the count
        link_uses()[&kernel<2>] = [](const Dispatch& d) { return LinkUse{d.groups.x, true, 0, 1, 0, 128, d.groups.x}; };
        wanted_waits = true;
        auto ops = plain;
        for (Op& o : ops) o.kernel = &kernel<2>;
        Fresh f(ops);
        CHECK(linked.empty());
        for (int again = 0; again < 3; ++again) {
            CHECK(pass(f.live, ops) == Outcome::good && made == as_planned && linked == as_planned);
            CHECK((waited == Numbers{2, 0, 3, 4}));                         // the first of a pass has nothing to wait for
        }
        auto grown = ops;
        grown[0].groups = 5, grown[2].groups = 3;    // the same plan; the ledger has to count the groups of this pass, also of the launch that is kept back
        CHECK(pass(f.live, grown) == Outcome::good && made == as_planned && linked == as_planned && (waited == Numbers{2, 0, 3, 4}));
        CHECK(pass(f.live, {ops[0], ops[1]}) == Outcome::good && (made == Numbers{1, 0}) && (linked == Numbers{1}));
        auto other = ops;
        other[2].in = 20;                            // collides with 0, which is kept back: the engine's order from there on
        CHECK(pass(f.live, other) == Outcome::good && (made == Numbers{1, 0, 2, 3, 4}) && (linked == Numbers{1}));
        other = ops, other[2].kernel = &kernel<0>;   // another sequence
        CHECK(pass(f.live, other) == Outcome::good && (made == Numbers{1, 0, 2, 3, 4}) && (linked == Numbers{1}));
        Fresh g(ops);
        const auto aside = [&](std::size_t n) { if (n == 2) g.live.aside([] { made.push_back(900); }); };
        CHECK(pass(g.live, ops, aside) == Outcome::good && (made == Numbers{1, 0, 900, 2, 3, 4}) && (linked == Numbers{1, 2, 3, 4}));
        wanted_waits = false;
    }
    std::printf("ok\n");
}
