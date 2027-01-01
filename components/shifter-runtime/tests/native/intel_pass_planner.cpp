// The planner (native/pass/planner.h) on recorded passes, without a device:
//   g++ -std=c++20 -O2 -Wall -I<types/sycl/intel> intel_pass_planner.cpp <types/sycl/intel>/native/pass/{planner,read_ahead_plan}.cpp && ./a.out ROWS DUMP...
// A dump is what SHIFTER_SYCL_CAPTURE_DUMP writes. With -v: how every launch is held.
#include "native/pass/planner.h"
#include "intel_reader_progress.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>

using namespace shifter_sycl::native;
static int bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)
static const Card kCard{32, 64, 131072, 32};

struct Recorded { std::vector<std::string> names; std::vector<Work> works; std::vector<Dispatched> how; int rows = 0; };

// What the kernels say of themselves (RegisterLinkUse), for a build that this test does not link. `forms` 0: only the first four kernels, as the dumps of
// builds before the chained branch ran; 1: the chained branch.
static int forms = 1;
struct Use { std::uint32_t signals = 0; bool waits = false; std::uint32_t early_bytes = 0, threads = 0, slm = 0; };
static Use use_of(const std::string& first, std::uint32_t x, std::uint32_t groups, int rows) {
    if (first == "hcf_prologue_wide") return {groups, true, 0, 16, 2048 * 4};            // its kernel waits, with nothing early
    if (first == "hcf_up_mix_xmx_v") return {groups / 4, true, groups / 4 * 16 * 4096, 16, 4096};
    if (first == "hcf_project_xmx_pf") return {groups, true, groups * 64 * 4 * 512, 64, 32768};
    if (first == "moe_router_matrix") {                              // one launch with a link; the grid is that of the plain two, 17 + 3 a row
        const std::uint32_t tokens = (groups - 17) / 3;
        return {17 + (12 * tokens + 15) / 16, true, 17 * 16 * 4 * 512, 16, tokens <= 4 ? 4096u : 8192u};
    }
    if (!forms) return {};
    if (first == "dense_xmx_b8") return {x, true, x > 1 ? x * 15 * 512 : 0, 16, 32768};
    if (first == "dense_xmx_b16" && x <= 64) return {x, true, x * 16 * 8 * 512, 16, 8192};
    if (first == "prepare_h512") return {groups, true, 0, 8, 2052};
    if (first == "gdn_ingress_snap_norms") return {groups, true, 0, 4, groups > 1 ? 576u : 64u};
    if (first == "gdn_recurrent_lazy_lds") return {(groups + 15) / 16, true, 0, 16, 64};
    if (first == "gdn_output_rotate") return {groups, true, 0, 4, 2112};
    if (first == "prepareQsaRows") return {groups, true, 0, 4, 576};
    if (first == "commitQsaKeys") return {groups, true, groups * 256, 4, 596};
    if (first == "moefuse_gate_up_b14_split" && rows >= 2) return {32, true, 0, 32, 88128};
    if (first == "moefuse_gate_up_b17_split" && rows >= 2) return {32, true, 0, 32, 71744};
    if (first == "moefuse_down_join_per_token_bf16" && rows >= 2) return {32, true, 32 * (15 * 2048 + 16 * 1152 + 31 * 2 * 1152), 32, 55616};
    return {};
}
static void link_use(Work& w, const Dispatched& how, int rows) {
    const std::string label = w.name, first = label.substr(0, label.find_first_of("/+"));
    if (how.parts.empty()) return;
    const auto of = [&](std::size_t i) { const auto& p = how.parts[i]; return use_of(first, p.x, p.x * p.y * p.z, rows); };
    if (how.parts.size() == 1) {
        const Use u = of(0);
        if (!u.signals) return;
        w.signals = u.signals, w.waits = u.waits, w.early_bytes = u.early_bytes, w.shape = {u.signals, u.threads, u.slm, 128};
    } else if (first == "dense_xmx_b8" || first == "gdn_ingress_snap_norms") {      // several dispatches in one launch (core/captured.cpp: describe_multi)
        const Combined c = combined_use(how.parts.size(), of);
        if (c.signals) w.signals = c.signals, w.waits = true, w.early_bytes = c.early, w.shape = {c.signals, c.threads, c.slm, 128};
    }
}

// What kernels declare (RegisterAccess) that the dump, written before that, holds as unknown: the weights of the HyperConnection projection and up-mix.
// `sizes`: bytes of each binding, in the order of Dispatched::Part::bound.
static void declare(Work& w, const Dispatched& how, const std::vector<std::uint64_t>& sizes) {
    const std::string label = w.name, first = label.substr(0, label.find_first_of("/+"));
    const auto set = [&](std::initializer_list<int> reads, std::initializer_list<int> writes) {
        w.ranges.clear(), w.complete = true;
        for (const int b : reads) w.ranges.push_back({how.parts[0].bound.at(std::size_t(b)), sizes.at(std::size_t(b)), Access::read});
        for (const int b : writes) w.ranges.push_back({how.parts[0].bound.at(std::size_t(b)), sizes.at(std::size_t(b)), Access::update});
    };
    if (first == "hcf_project_xmx_pf") set({0, 1, 2, 3, 4, 5, 7, 9, 10}, {6});
    else if (first == "hcf_up_mix_xmx_v") set({0, 1, 2, 3}, {4});
}

static Recorded load(const char* path, int rows) {
    Recorded r;
    r.rows = rows;
    std::ifstream in(path);
    if (!in) { std::printf("cannot read %s\n", path); std::exit(2); }
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> part;
        for (std::size_t at = 0; at <= line.size();) {
            const std::size_t end = std::min(line.find(" | ", at), line.size());
            part.push_back(line.substr(at, end - at));
            at = end + 3;
        }
        std::istringstream head(part[0]);
        std::string index, kind, launch, label;
        Work w;
        head >> index >> kind >> launch >> w.layer >> label;
        if (kind == "barrier") continue;
        Dispatched how;
        std::vector<std::uint64_t> sizes;
        for (std::size_t k = 1; k < part.size(); ++k) {
            std::istringstream words(part[k]);
            std::string word;
            words >> word;
            if (word.rfind("complete=", 0) == 0) w.complete = word[9] == '1';
            else if (word == "ranges")
                while (words >> word) {
                    unsigned long long at = 0, bytes = 0;
                    if (std::sscanf(word.c_str() + 2, "%llx+%llu", &at, &bytes) != 2) { std::printf("bad range %s\n", word.c_str()); std::exit(2); }
                    w.ranges.push_back({reinterpret_cast<const std::byte*>(at), bytes, word[0] == 'r' ? Access::read : Access::update});
                }
            else if (word[0] == 'd' && part[k].find("groups=") != std::string::npos) {
                auto& d = how.parts.emplace_back();
                for (bool bind = false; words >> word;) {
                    if (word == "bind") bind = true;
                    else if (word.rfind("groups=", 0) == 0) std::sscanf(word.c_str(), "groups=%u,%u,%u", &d.x, &d.y, &d.z);
                    else if (bind) {
                        unsigned b = 0; unsigned long long base = 0, offset = 0, bytes = 0;
                        if (std::sscanf(word.c_str(), "%u=%llx+%llu:%llu", &b, &base, &offset, &bytes) == 4) d.bound.push_back(reinterpret_cast<const std::byte*>(base + offset)), sizes.push_back(bytes);
                    }
                }
            }
        }
        w.name = label.c_str();
        declare(w, how, sizes);
        r.names.push_back(label), r.works.push_back(std::move(w)), r.how.push_back(std::move(how));
    }
    std::vector<Range> written;
    for (std::size_t n = 0; n < r.works.size(); ++n) {
        r.works[n].name = r.names[n].c_str();
        for (const auto& x : r.works[n].ranges) if (x.access != Access::read) written.push_back(x);
        link_use(r.works[n], r.how[n], rows);
    }
    for (auto& w : r.works)                                          // as core/captured.cpp: what no launch writes is a weight
        for (auto& x : w.ranges)
            if (x.access == Access::read && std::none_of(written.begin(), written.end(), [&](const Range& y) { return overlap(x, y); })) x.kind = Kind::weight;
    return r;
}

struct Made { PassPlan plan; std::vector<Work> works; std::vector<Placed> placed; std::uint32_t holds[3] = {}, lane = 0; };
static Made make(const Recorded& r, const char* off, bool verbose = false, const char* on = "waits,readers,bare") {      // everything on, less `off`
    Made m;
    m.works = r.works;
    std::vector<Work*> pass;
    std::vector<const Work*> works;
    for (auto& w : m.works) pass.push_back(&w), works.push_back(&w);
    m.plan = plan_pass(pass, r.how, r.rows, kCard, PlanSwitches::parse(off, on));
    std::vector<std::unique_ptr<Work>> own;
    std::vector<std::pair<std::uint32_t, const Work*>> readers;
    const AheadRead* before = nullptr;
    for (const auto& p : m.plan.reads) {
        CHECK(p.limit > 0 && p.limit <= 70000 && p.threads && p.threads % p.group == 0 && p.spans.size() <= 6 && p.bytes() <= (16u << 20));
        CHECK(!before || before->until <= p.behind);
        before = &p;
        auto w = std::make_unique<Work>();
        w->name = "read_ahead";
        w->shape = {p.threads / p.group, p.group, 0, 128, false};
        for (const auto& s : p.spans) {
            CHECK(s.consumer > p.behind && reinterpret_cast<std::uintptr_t>(s.at) % 64 == 0 && s.bytes % 512 == 0);
            const std::uint64_t reach = s.blocks ? std::uint64_t(s.blocks - 1) * s.block_bytes + s.bytes / s.blocks : s.bytes;
            CHECK(std::any_of(m.works[s.consumer].ranges.begin(), m.works[s.consumer].ranges.end(), [&](const Range& x) { return x.kind == Kind::weight && s.at >= x.at && s.at + reach <= x.at + x.bytes; }));
            w->ranges.push_back({s.at, reach, Access::read, Kind::weight, true, s.blocks, s.block_bytes});
        }
        readers.push_back({p.behind, w.get()});
        own.push_back(std::move(w));
    }
    if (const auto wrong = check(works, m.plan.steps, readers); !wrong.empty()) ++bad, std::printf("check(): %s\n", wrong.c_str());
    // booked by the real ledger: the waits are the ones planned, and every signal that is issued is counted once
    Ledger ledger(kCard);
    ledger.join();
    std::size_t reader = 0;
    for (std::size_t n = 0; n < works.size(); ++n) {
        const Placed p = ledger.place(*works[n], m.plan.steps[n].after, m.plan.steps[n].hold);
        m.placed.push_back(p), m.placed.back().behind -= 1, m.placed.back().number -= 1, m.placed.back().edge -= p.edge >= 0;     // without the join in front of the pass
        ++m.holds[int(p.hold)], m.lane += p.hold == Hold::edge && p.edge < 0;
        if (verbose) std::printf("%4zu %-62.62s layer %2d lane %u behind %4lld %s%s\n", n, works[n]->name, works[n]->layer, p.lane, (long long)p.behind - 1, p.hold == Hold::wait ? "wait" : p.hold == Hold::join ? "join" : "edge", m.plan.steps[n].after == After::frontier ? " BESIDE" : "");
        for (; reader < readers.size() && readers[reader].first == n; ++reader) {
            ledger.reader(readers[reader].second->shape);
            if (verbose) { const auto& q = m.plan.reads[reader]; std::printf("     + reader %u x %u, %.2f MB, %.1f us, for", q.threads / q.group, q.group, double(q.bytes()) * 1e-6, q.limit / 2800.); for (const auto& s : q.spans) std::printf(" %u:%.2f", s.consumer, double(s.bytes) * 1e-6); std::printf("\n"); }
        }
    }
    CHECK(m.holds[0] == m.plan.waits);
    return m;
}

// intel_reader_progress.h, asked of a real plan: is every producer whole on the card beside every reader that may be there when the launch that waits for it is
// handed out? For waits within the span by counting, for later ones by the planned times.
static void progress_of(const Made& m, const char* name) {
    const auto needs = progress::producers(m.placed);
    const std::size_t count = m.works.size();
    std::vector<double> begin(count + 1, 0.);
    for (std::size_t n = 0; n < count; ++n) { const auto& t = m.works[n].times; begin[n + 1] = begin[n] + (t.cold_us > 0 ? 0.85 * (t.warm_us > 0 ? t.warm_us : t.cold_us) : 0.5); }
    std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>, bool> asked;
    const auto fit = [&](const Shape& p, const Shape& r) {
        const auto [at, fresh] = asked.try_emplace({p.groups, p.threads, p.slm, r.groups, r.threads}, false);
        if (fresh) at->second = fits(kCard, p, r);
        return at->second;
    };
    std::uint32_t waits = 0, alone = 0, counted = 0, later = 0, late = 0;
    double tight = 0, longest = 0;                        // tight: the fraction of the planned time in front of the wait that the reader's limit takes
    std::vector<progress::Reads> readers;
    for (const auto& r : m.plan.reads) readers.push_back({r.behind, Shape{r.threads / r.group, r.group, 0, 128, false}});
    for (std::size_t n = 0; n < count; ++n) {
        if (m.placed[n].hold != Hold::wait) continue;
        ++waits;
        bool both = true;
        double mb = 0;
        for (const auto p : needs[n]) both = both && fit(m.works[p].shape, m.works[n].shape);
        alone += both;
        const double handed = begin[n ? n - 1 : 0];       // the launch in front of a waiting launch still runs
        for (std::size_t k = 0; k < readers.size(); ++k) {
            const auto& r = m.plan.reads[k];
            if (r.behind >= n || n > r.behind + 24) continue;
            if (n <= r.until + 1u) mb += double(r.bytes()) * 1e-6;
            const bool whole = std::all_of(needs[n].begin(), needs[n].end(), [&](std::uint32_t p) { return fit(m.works[p].shape, readers[k].shape); });
            if (n <= r.behind + Ledger::kReaderSpan) { ++counted; CHECK(whole); continue; }
            if (whole) continue;
            ++later;
            const double end = begin[r.behind] + 0.5 + r.limit / 2800.;
            if (end > handed) { if (!late++) std::printf("    late: reader behind %u (%s) ends %.1f us after launch %zu (%s) is handed out\n", r.behind, m.works[r.behind].name, end - handed, n, m.works[n].name); }
            tight = std::max(tight, (end - begin[r.behind]) / std::max(0.01, handed - begin[r.behind]));
        }
        double us = 0;
        for (const auto p : needs[n]) us = std::max(us, double(m.works[p].times.cold_us));
        longest = std::max(longest, us + 1.1 * mb);
    }
    CHECK(!late);
    std::mt19937 rng(5);
    std::size_t stuck = 0, plain = 0;
    for (int k = 0; k < 40; ++k) {
        const auto a = progress::run(kCard, m.placed, m.works, readers, true, 0, rng);
        CHECK(!a.stuck && !a.squeezed);
        CHECK(!progress::run(kCard, m.placed, m.works, readers, false, Ledger::kReaderSpan + 1, rng).stuck);
        plain += progress::run(kCard, m.placed, m.works, {}, false, 0, rng).stuck;
        stuck += progress::run(kCard, m.placed, m.works, readers, false, 0, rng).stuck;
    }
    CHECK(!plain);
    std::printf("  progress, %s: %u waits, %u of them fit beside what they wait for; reader and wait within the span %u, all whole; later and not whole %u, late %u, tightest %.0f %% of the "
                "planned time; longest wait %.1f us; readers that never leave in time: %zu of 40 runs stuck until the bound\n", name, waits, alone, counted, later, late, 100 * tight, longest, stuck);
}

// A launch of several dispatches signals only if every one of its dispatches signals and waits (work.h: combined_use).
static void combined_launch() {
    struct Use { std::uint32_t signals; bool waits; std::uint32_t early_bytes, threads, slm; };
    const Use good{512, true, 4096, 16, 49152}, small{2, true, 32, 16, 8192}, none{0, false, 0, 0, 0}, only_signals{16, false, 0, 16, 2048};
    const auto of = [](std::initializer_list<Use> uses) {
        const std::vector<Use> v(uses);
        return combined_use(v.size(), [&](std::size_t i) { return v[i]; });
    };
    const Combined all = of({good, small, good});
    CHECK(all.signals == 1026 && all.early == 8224 && all.threads == 16 && all.slm == 49152);
    for (const Combined& c : {of({none, good, good}), of({good, none, good}), of({good, good, none}), of({good, only_signals})})
        CHECK(c.signals == 0 && c.early == 0 && c.threads == 0 && c.slm == 0);
}

int main(int argc, char** argv) {
    combined_launch();
    const bool verbose = argc > 1 && !std::strcmp(argv[1], "-v");
    for (int a = verbose ? 2 : 1; a + 1 < argc; a += 2) {
        const Recorded r = load(argv[a + 1], std::atoi(argv[a]));
        const Made all = make(r, "", verbose);
        double high = 0, low = 0, bytes = 0;
        std::map<std::string, int> shapes, beside;
        for (const auto& p : all.plan.reads) high += p.high_us, low += p.low_us, bytes += double(p.bytes()), ++shapes[std::to_string(p.threads / p.group) + "x" + std::to_string(p.group)];
        for (std::size_t n = 1; n < r.works.size(); ++n) if (all.plan.steps[n].after == After::frontier) ++beside[r.names[n - 1] + " || " + r.names[n]];
        CHECK(all.plan.backlog_launches <= Ledger::kReaderSpan);
        std::printf("%d rows: pacing dropped %u, longest backlog %.1f us, %u launches\n", r.rows, all.plan.dropped, all.plan.backlog_us, all.plan.backlog_launches);
        std::printf("%d rows: %zu launches; beside the one in front %u; held by wait %u, edge %u, lane %u, join %u; readers %zu, %.0f MB, estimate high %.2f low %.2f ms\n", r.rows, r.works.size(), all.plan.siblings,
                    all.holds[0], all.holds[1] - all.lane, all.lane, all.holds[2], all.plan.reads.size(), bytes * 1e-6, high * 1e-3, low * 1e-3);
        for (const auto& [k, n] : beside) std::printf("  beside %3d  %s\n", n, k.c_str());
        for (const auto& [k, n] : shapes) std::printf("  readers %3d  %s\n", n, k.c_str());
        for (std::size_t n = 0; n < all.plan.sites.size(); ++n) std::printf("  site %zu: %s, %u spans, %.1f MB\n", n, all.plan.sites[n].name.c_str(), all.plan.sites[n].spans, double(all.plan.sites[n].bytes) * 1e-6);
        for (const auto& l : all.plan.unknown) std::printf("  no entry: %s\n", l.c_str());
        // another order: a permutation that the ranges allow, the same launches, and its own plan stands; every wrong order is refused
        {
            std::vector<Work> own = r.works;
            std::vector<Work*> pass;
            std::vector<const Work*> works;
            for (auto& w : own) pass.push_back(&w), works.push_back(&w);
            const Ordered o = order_pass(pass, r.how, r.rows);
            if (o.order.empty()) std::printf("  order: nothing moves\n");
            else {
                const auto wrong = check_order(works, o.order);
                CHECK(wrong.empty());
                if (!wrong.empty()) std::printf("  %s\n", wrong.c_str());
                Recorded moved;
                moved.rows = r.rows;
                for (const auto n : o.order) moved.names.push_back(r.names[n]), moved.works.push_back(r.works[n]), moved.how.push_back(r.how[n]);
                for (std::size_t k = 0; k < moved.works.size(); ++k) moved.works[k].name = moved.names[k].c_str();
                const Made m = make(moved, "", verbose, "");
                std::map<std::string, int> pairs;
                for (std::size_t n = 1; n < moved.works.size(); ++n) if (m.plan.steps[n].after == After::frontier) ++pairs[moved.names[n - 1].substr(0, 60) + " || " + moved.names[n].substr(0, 60)];
                std::printf("  order: %u launches at another place, %.0f us by the table; beside the one in front %u\n", o.moved, o.saved_us, m.plan.siblings);
                for (const auto& [k, n] : pairs) std::printf("    %3d  %s\n", n, k.c_str());
                std::uint32_t refused = 0, dependent = 0;
                for (std::size_t n = 0; n + 1 < works.size(); ++n) {                        // two neighbours change places
                    std::vector<std::uint32_t> swapped(works.size());
                    for (std::uint32_t k = 0; k < swapped.size(); ++k) swapped[k] = k;
                    std::swap(swapped[n], swapped[n + 1]);
                    refused += !check_order(works, swapped).empty(), dependent += !independent(*works[n], *works[n + 1]);
                }
                CHECK(refused == dependent && dependent > works.size() / 2);
                {   // the end of the pass: two last writers of the same bytes change places
                    std::vector<std::uint32_t> swapped(works.size()), same(works.size());
                    for (std::uint32_t k = 0; k < same.size(); ++k) same[k] = k;
                    swapped = same;
                    std::byte mine[64];
                    std::vector<Work> two = own;
                    std::size_t a = 0, b = works.size() - 1;
                    two[a].ranges.push_back({mine, 64, Access::write});
                    two[b].ranges.push_back({mine, 64, Access::write});
                    std::vector<const Work*> changed;
                    for (const auto& w : two) changed.push_back(&w);
                    CHECK(check_last_writers(changed, same).empty() && check_last_writers(works, o.order).empty());
                    std::swap(swapped[a], swapped[b]);
                    CHECK(!check_last_writers(changed, swapped).empty());
                }
                std::vector<std::uint32_t> twice = o.order;
                twice[0] = twice[1];
                CHECK(!check_order(works, twice).empty());
            }
        }
        // each switch takes out its part and nothing breaks
        const Made a1 = make(r, "siblings"), a2 = make(r, "waits"), a3 = make(r, "readers"), a4 = make(r, "siblings,waits,readers"), a5 = make(r, "", false, "waits,readers");
        CHECK(a5.plan.waits < all.plan.waits);
        // by name: only these wait, also where the policy would not
        const Made named = make(r, "", false, "readers,wait:hcf_project");
        CHECK(named.plan.waits > 0 && named.plan.waits < all.plan.waits && named.plan.reads.size() >= all.plan.reads.size());     // a waiting launch loads its own weights early: fewer sites are left to read ahead
        for (const auto& w : named.works) CHECK(!w.waits || std::strstr(w.name, "hcf_project"));
        CHECK(make(r, "waits", false, "wait:hcf_project").plan.waits == 0);
        CHECK(a1.plan.siblings == 0 && a2.plan.waits == 0 && a3.plan.reads.empty() && a4.plan.siblings + a4.plan.waits + a4.plan.reads.size() == 0);
        CHECK(a3.plan.waits == all.plan.waits && a3.plan.siblings == all.plan.siblings);      // readers do not cost a wait
        for (const auto& w : a2.works) CHECK(!w.signals && !w.waits);
        // a reader starts only beside launches that carry one, and reads only for the projections
        for (const Made* m : {&all, &a2})
            for (const auto& p : m->plan.reads) {
                for (std::uint32_t n = p.behind; n < p.until; ++n) CHECK(r.names[n].rfind("hcf_", 0) && r.names[n].rfind("dense_", 0) && r.names[n].rfind("moe", 0));
                for (const auto& s : p.spans) {
                    const std::string& c = r.names[s.consumer];
                    CHECK(!c.rfind("hcf_project", 0) || !c.rfind("dense_xmx_b8", 0) || !c.rfind("dense_xmx_b16", 0));
                    CHECK(s.consumer >= p.until);
                }
            }
        for (std::size_t n = 0; n < a2.plan.sites.size(); ++n) std::printf("  without waits, site %zu: %s, %u spans, %.1f MB\n", n, a2.plan.sites[n].name.c_str(), a2.plan.sites[n].spans, double(a2.plan.sites[n].bytes) * 1e-6);
        // waits worth their price: never where the waiting launch finds no room beside the one it waits for
        int wide = 0, routers = 0;
        for (std::size_t n = 0; n < a5.works.size(); ++n) {
            if (!a5.works[n].waits) continue;
            if (r.names[n].rfind("moe_router_matrix", 0) == 0) ++routers;
            if (r.rows == 8 && r.names[n].rfind("hcf_project", 0) == 0) ++wide;
        }
        CHECK(routers >= 39);                                // 4 KB of local memory in the up-mix: the router starts beside it (never with 12)
        CHECK(wide <= 1);                                    // the first of the pass: held by the ledger, it keeps its link for its signals
        CHECK(a5.plan.waits + a5.plan.declined >= all.plan.waits && a5.plan.waits >= 70);
        std::printf("  without waits: %zu readers; without siblings: %u waits; worth their price: %u waits, %u not\n", a2.plan.reads.size(), a1.plan.waits, a5.plan.waits, a5.plan.declined);
        std::map<std::string, std::pair<int, int>> who;                                        // {waits, could}
        for (std::size_t n = 0; n < a5.works.size(); ++n)
            if (all.works[n].waits || a5.works[n].waits) who[std::string(all.works[n].name).substr(0, 40)].first += a5.works[n].waits, ++who[std::string(all.works[n].name).substr(0, 40)].second;
        for (const auto& [name, w] : who) std::printf("  waits: %s %d of %d\n", name.c_str(), w.first, w.second);
        progress_of(all, "waits,bare,readers");
        progress_of(a5, "waits,readers");
        // carriers left out by name
        const Made gdn = make(r, "waits,carrier:prepare,carrier:Qsa,carrier:protected_append,carrier:attn_");
        CHECK(!gdn.plan.reads.empty());
        for (const auto& p : gdn.plan.reads) CHECK(!r.names[p.behind].rfind("gdn_", 0));
        const Made append = make(r, "waits,carrier:gdn_,carrier:prepare_,carrier:commitQsa,carrier:attn_");
        CHECK(!append.plan.reads.empty());
        for (const auto& p : append.plan.reads) CHECK(!r.names[p.behind].rfind("prepareQsaRows", 0) || !r.names[p.behind].rfind("protected_append", 0));
        for (const Made* m : {&gdn, &append})
            for (const auto& t : m->plan.sites) std::printf("  %s: %s, %u spans, %.1f MB\n", m == &gdn ? "GDN alone" : "Qsa rows and append", t.name.c_str(), t.spans, double(t.bytes) * 1e-6);
        if (!all.plan.sites.empty()) {
            std::size_t before = 0, after = 0;
            const Made one = make(r, "site:0");
            for (const auto& p : all.plan.reads) before += p.spans.size();
            for (const auto& p : one.plan.reads) after += p.spans.size();
            CHECK(after + all.plan.sites[0].spans == before && one.plan.waits == all.plan.waits);
        }
    }
    // seen on the card: 17 x 64 threads start beside 16 groups of the prologue and not beside 32; 17 x 16 not beside 32 x 16 with local memory on both sides
    CHECK(beside(kCard, {16, 16, 25600, 128}, {17, 64, 32768, 128}) == 16 && beside(kCard, {32, 16, 25600, 128}, {17, 64, 32768, 128}) == 0);
    CHECK(beside(kCard, {17, 64, 32768, 128}, {32, 16, 4096, 128}) == 32);               // the rule, not seen yet: the up-mix with 4 KB
    CHECK(beside(kCard, {17, 64, 32768, 128}, {32, 16, 12288, 128}) == 15 && beside(kCard, {32, 16, 12288, 128}, {17, 16, 8192, 128}) == 0);
    for (const char* wrong : {"sibling", "waits,", "site:x", ",", "site:99999"}) {
        bool threw = false;
        try { auto s = PlanSwitches::parse(wrong); std::vector<AheadRead> none; leave_out_sites(none, 3, s.sites); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    std::printf("%s\n", bad ? "WRONG" : "checks ok");
    return bad != 0;
}
