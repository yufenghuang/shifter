// Host test of the live chain (native/core/live.cpp as it is, over host_sycl): two sequences of one width, as they come when a window sometimes ends a
// tile and sometimes not. Both must end on a plan, whatever turns they take. And kernels that signal and wait: their groups may change from pass to pass, the
// count must be right all the same; a wait that gives up takes the waits from its width, not the readers. The kernels are fake. No card.
//   g++ -std=c++20 -Wall -fsanitize=address,undefined -Itests/native/host_sycl -I<sycl/intel> tests/native/intel_live_sequences.cpp <sycl/intel>/native/core/live.cpp
#include "native/core/live.h"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

using namespace shifter_sycl;
using namespace shifter_sycl::native;
using LiveForm = Live::Form;

#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

namespace {
template <int KIND> void kernel(sycl::queue& q, const Dispatch& d) {
    d.binding<int>(0), d.binding<int>(1);
    q.single_task([] {});
}
// They signal once a group. Everything they wait for has ended: a command runs when it is submitted.
bool gives_up = false;                              // the next one that waits
void answer(const chain::Link* link, std::uint32_t groups, bool waits) {
    if (!link) return;
    if (waits && link->pause != chain::Link::kThere) {
        CHECK(std::int32_t(*link->arrived - link->target) >= 0);
        if (std::exchange(gives_up, false)) *link->failed = link->target | 1u;
    }
    *link->arrived += groups;
}
template <int KIND> void linked(sycl::queue& q, const Dispatch& d) {             // KIND 0 signals only
    kernel<100 + KIND>(q, d);
    answer(d.link, d.groups.x, KIND != 0);
}
void many(sycl::queue& q, const Dispatch* d, std::size_t n) {
    std::uint32_t groups = 0;
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(d[i].link == d[0].link);
        kernel<200>(q, d[i]);
        groups += d[i].groups.x;
    }
    answer(d[0].link, groups, true);
}
const bool uses = [] {
    link_uses()[&linked<0>] = [](const Dispatch& d) { return LinkUse{d.groups.x, false, 0, 1, 0, 128, d.groups.x}; };
    link_uses()[&linked<1>] = link_uses()[&linked<2>] = [](const Dispatch& d) { return LinkUse{d.groups.x, true, 512, 1, 0, 128, d.groups.x}; };
    return true;
}();

alignas(64) std::byte memory[64][64];
struct Op { Kernel kernel; int in, out; std::uint32_t groups = 1; std::uint32_t second = 0; };       // second: a launch by `many`, of two parts, and the groups of the other
struct Push { int filler[4]; };

int plans = 0;                                      // that the planner was asked for
bool refuse = false;
Plan planned(Lanes&, std::vector<Launch>& pass, int, const PlanWords* words, bool may_move) {
    CHECK(!may_move && (!words || words->off == "waits"));       // null: form plan, the environment decides, here all that can waits
    ++plans;
    if (refuse) throw std::invalid_argument("no plan in this test");
    Plan p;
    p.steps.assign(pass.size(), Step{After::issued, Hold::edge});
    for (std::size_t n = 0; n < pass.size(); ++n)
        if (words) pass[n].signals = 0, pass[n].waits = false, pass[n].early_bytes = 0;
        else if (pass[n].waits) p.steps[n].hold = Hold::wait;
    return p;
}

struct Views {
    View views[12];
    Push push{};
    Dispatch d[2];
    Kernel kernels[2];
    Call call(const Op& o) {
        for (auto& v : views) v = {};
        views[0].base = memory[o.in], views[0].range = 64;
        views[1].base = memory[o.out], views[1].range = 64;
        for (int i = 0; i < 2; ++i) kernels[i] = o.kernel, d[i] = {}, d[i].bindings = views, d[i].push = &push, d[i].push_bytes = sizeof push, d[i].groups = {i ? o.second : o.groups, 1, 1};
        Call c;
        c.kernels = kernels, c.dispatches = d, c.count = o.second ? 2 : 1;
        if (o.second) c.multi = &many;
        return c;
    }
};
CapturedPass capture(const std::vector<Op>& ops) {
    CapturedPass pass;
    for (const Op& o : ops) {
        auto& views = pass.views.emplace_back();
        Views e;
        e.call(o);
        std::copy(e.views, e.views + 12, views.begin());
        CapturedOp op;
        op.kind = CapturedOp::Kind::launch;
        op.complete = true;
        for (int i = 0; i < (o.second ? 2 : 1); ++i) {
            Dispatch d = e.d[i];
            d.bindings = views.data(), d.push = pass.keep(&e.push, sizeof e.push);
            op.kernels.push_back(o.kernel);
            op.dispatches.push_back(d);
            op.bound.push_back({3u, 2u});           // reads 0 and 1, writes 1
        }
        if (o.second) op.multi = &many;
        pass.ops.push_back(std::move(op));
    }
    return pass;
}
std::uint32_t links = 0, held = 0;                  // of the last pass: launches with a link; those that found their input there because an edge held them
std::string pass(Live& live, const std::vector<Op>& ops, int rows = 3, LiveForm form = LiveForm::readers, Outcome wanted = Outcome::good) {
    live.begin(rows, form);
    links = held = 0;
    for (const Op& o : ops) {
        Views e;
        const Call c = e.call(o);
        touched_bindings() = 0;
        live.launch(c, [&](sycl::queue& q, const Link* link) {
            links += link != nullptr, held += link && link->pause == chain::Link::kThere;
            for (std::size_t i = 0; i < c.count; ++i) e.d[i].link = link;
            if (c.multi) c.multi(q, c.dispatches, c.count);
            else c.kernels[0](q, c.dispatches[0]);
        });
    }
    live.end();
    CHECK(live.look() == wanted);
    if (wanted != Outcome::good) {
        live.recover();
        return "void";
    }
    if (live.recording()) live.learn(capture(ops));
    return live.ran();
}

const std::vector<Op> with{{&kernel<0>, 1, 11}, {&kernel<1>, 2, 12}, {&kernel<2>, 3, 13}, {&kernel<3>, 4, 14}};      // kernel 2: the commit of a tile
const std::vector<Op> without{{&kernel<0>, 1, 11}, {&kernel<1>, 2, 12}, {&kernel<3>, 4, 14}};
struct Fresh { sycl::queue engine; Live live{engine}; Fresh() { plans = 0, refuse = false; } };

std::vector<Op> other(std::uint32_t kind) {          // more sequences: the first two launches, then one of its own
    auto ops = without;
    ops[2].kernel = kind == 0 ? &kernel<4> : kind == 1 ? &kernel<5> : kind == 2 ? &kernel<6> : &kernel<7>;
    return ops;
}
}  // namespace

namespace shifter_sycl::native {                     // what captured.cpp and chain.cpp give the real one
std::vector<Launch> launches(const sycl::queue&, const CapturedPass& pass) {
    std::vector<Launch> out;
    for (const CapturedOp& op : pass.ops) {
        const Dispatch& d = op.dispatches[0];
        Launch l = make<run_fill>(Fill{});
        l.name = "fake";
        l.shape = {d.groups.x, 1, 0, 128};
        if (op.multi) {
            const auto all = combined_use(op.kernels.size(), [&](std::size_t i) { return link_use(op.kernels[i], op.dispatches[i]); });
            if (all.signals) l.signals = all.signals, l.waits = true, l.early_bytes = all.early, l.shape = {all.signals, all.threads, all.slm, 128};
        } else if (const auto use = link_use(op.kernels[0], d); use.signals)
            l.signals = use.signals, l.waits = use.waits, l.early_bytes = use.early_bytes, l.shape = {use.groups, use.threads, use.slm, use.registers};
        l.ranges = {reads(d.bindings[0].base, 64), updates(d.bindings[1].base, 64)};
        out.push_back(std::move(l));
    }
    return out;
}
Planner registered_planner() { return &planned; }
void post(sycl::queue& q, std::uint32_t* host, const std::uint32_t* words) { q.single_task([=] { host[0] = words[0], host[1] = words[1]; }); }
bool light() { return false; }
}  // namespace shifter_sycl::native

int main() {
    {   // strictly in turns: every pass that is recorded for the second sequence could be the first one again
        Fresh f;
        for (int n = 0; n < 40; ++n) pass(f.live, n % 2 ? without : with);
        CHECK(pass(f.live, with) == "readers" && pass(f.live, without) == "readers" && plans == 2);
    }
    for (int every = 2; every < 12; ++every) {       // the second one comes once in so many passes
        Fresh f;
        for (int n = 0; n < 34 * every; ++n) pass(f.live, n % every == every - 1 ? without : with);
        const bool both = pass(f.live, with) == "readers" && pass(f.live, without) == "readers";
        std::printf("one in %d: %s, %d plans\n", every, both ? "both planned" : "one stays with edges", plans);
        CHECK(both && plans == 2);
    }
    {   // a group count alone makes no other sequence in form readers
        Fresh f;
        auto more = with;
        more[2].groups = 7;
        pass(f.live, with);
        for (int n = 0; n < 4; ++n) CHECK(pass(f.live, n % 2 ? with : more) == "readers");
        CHECK(plans == 1);
    }
    {   // at most four plans a width; the fifth sequence stays with edges and the known ones keep theirs
        Fresh f;
        for (int n = 0; n < 60; ++n) pass(f.live, n % 6 < 2 ? n % 6 ? without : with : other(std::uint32_t(n % 6 - 2)));
        CHECK(plans == 4);
        int on = 0;
        for (const auto& ops : {with, without, other(0), other(1), other(2), other(3)}) on += pass(f.live, ops) == "readers";
        CHECK(on == 4);
    }
    {   // a sequence that cannot be planned uses its tries up and no more
        Fresh f;
        refuse = true;
        for (int n = 0; n < 40; ++n) CHECK(pass(f.live, n % 2 ? without : with) != "readers");
        CHECK(plans == 4);
    }
    {   // widths and forms do not share plans
        Fresh f;
        for (int n = 0; n < 3; ++n) pass(f.live, with, 2), pass(f.live, with, 3);
        CHECK(plans == 2 && pass(f.live, with, 2) == "readers" && pass(f.live, with, 3) == "readers");
        CHECK(pass(f.live, with, 2, LiveForm::edges) == "edges" && plans == 2);
    }
    {   // kernels with links: groups that change from pass to pass, of one dispatch and of several, make no new sequence, and the count is right (pass() looks)
        Fresh f;
        const auto grown = [](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
            return std::vector<Op>{{&linked<0>, 1, 11, a}, {&linked<1>, 2, 12, b}, {&linked<1>, 3, 13, c, d}, {&linked<2>, 4, 14, 5}, {&kernel<3>, 5, 15}, {&linked<2>, 6, 16, 3}};
        };
        CHECK(pass(f.live, grown(16, 4, 8, 2), 4, LiveForm::plan) == "recorded" && links == 0);
        CHECK(pass(f.live, grown(16, 4, 8, 2), 4, LiveForm::plan) == "plan" && links == 5 && held == 2);      // the first waits for nothing, the last is behind one that does not signal
        for (std::uint32_t n = 1; n < 40; ++n) {
            CHECK(pass(f.live, grown(16, 4 * n, 8, 2), 4, LiveForm::plan) == "plan" && links == 5 && held == 2);
            CHECK(pass(f.live, grown(n, 4, 8 * n, 2 * n), 4, LiveForm::plan) == "plan" && links == 5 && held == 2);
        }
        // one that has grown larger than the card (2,048 threads): the one behind it no longer waits, an event holds it
        CHECK(pass(f.live, grown(16, 3000, 8, 2), 4, LiveForm::plan) == "plan" && links == 5 && held == 3);
        CHECK(pass(f.live, grown(16, 4, 8, 2), 4, LiveForm::plan) == "plan" && held == 2 && plans == 1);
        // a kernel that can no longer take a link is another sequence
        auto less = grown(16, 4, 8, 2);
        less[1].kernel = &kernel<1>;
        CHECK(pass(f.live, less, 4, LiveForm::plan) == "left" && plans == 1);
    }
    {   // a wait that gives up: the pass is void, its width goes on with readers, without links; other widths keep their waits
        Fresh f;
        const std::vector<Op> ops{{&linked<0>, 1, 11, 16}, {&linked<1>, 2, 12, 4}, {&linked<2>, 3, 13, 5}};
        for (const int rows : {2, 4}) CHECK(pass(f.live, ops, rows, LiveForm::plan) == "recorded" && pass(f.live, ops, rows, LiveForm::plan) == "plan" && links == 3);
        gives_up = true;
        CHECK(pass(f.live, ops, 4, LiveForm::plan, Outcome::missed) == "void" && !gives_up);
        CHECK(pass(f.live, ops, 4, LiveForm::plan) == "recorded" && links == 0);
        for (int n = 0; n < 5; ++n) CHECK(pass(f.live, ops, 4, LiveForm::plan) == "readers" && links == 0);
        CHECK(pass(f.live, ops, 4, LiveForm::readers) == "readers" && pass(f.live, ops, 2, LiveForm::plan) == "plan" && links == 3 && plans == 3);
    }
    std::printf("ok\n");
}
