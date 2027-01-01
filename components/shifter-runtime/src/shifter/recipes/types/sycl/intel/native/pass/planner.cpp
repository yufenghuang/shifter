#include "shifter/native/host/sycl_overrides.h"
#include "planner.h"
#include "../core/link.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <stdexcept>
#include <string_view>

namespace shifter_sycl::native {
namespace {

// Lengths in us at 2, 4 and 8 rows, with the weights in memory and in the L2 (warm 0: not measured, no reader reads for it), b70accept-work/out49 and
// notes-chain-map.md. A launch of `groups + groups_row * rows` work-groups. state_mb: what it moves of activations and records; named_mb: of weights
// that an earlier launch names, 0 if it has none.
// Where readers pay, one site at a time in a replayed pass of 4 rows at context 49,152: us a pass against the plan without readers (-119 against `order`; an
// earlier run of that plan, with the CPU loaded, gave -35), one run each. Beside launches that compute: GDN output -149 and next HyperConnection projection
// -62 beside ingress and recurrence, attention input -77 beside prepareQsaRows, attention output and HyperConnection -46 beside prepare_qkv, -19 beside
// attn_combine. Beside the HyperConnection projection, which reads itself: router +50, gate/up +92, attention input +6, GDN input -30. down/join beside the
// rotation +24. So only the first kind carries readers (`carries`), and the router, gate/up and down/join have no warm time here although a warm one is shorter.
struct Fact {
    const char* label;                       // the pipeline's variant: the label up to its '/'
    std::uint32_t parts, x;                  // 0: any
    std::uint32_t groups, groups_row, threads, slm, registers;
    float cold[3], warm[3];
    float state_mb, named_mb;
    bool blocks;                             // work-group g of a part reads block g of the part's weights
    bool carries = false;                    // a reader may run beside it
    bool seam = false;                       // wait even where no group starts beside the producer: the launch is then on the card when it ends
};
constexpr Fact kFacts[] = {
    {"hcf_prologue_wide", 1, 0, 0, 4, 16, 8192, 128, {2.3f, 2.9f, 2.1f}, {}, 0, 0, false, false, true},    // the cross-layer edges
    {"hcf_project_xmx_pf", 1, 0, 17, 0, 64, 32768, 128, {10.8f, 11.3f, 10.4f}, {8.1f, 8.6f, 7.7f}, 0, 0, false},
    {"hcf_up_mix_xmx", 1, 0, 128, 0, 4, 8192, 128, {5.8f, 6.3f, 5.8f}, {}, 0, 0, false},
    {"hcf_up_mix_xmx_v", 1, 0, 128, 0, 4, 8192, 128, {5.8f, 6.3f, 5.8f}, {}, 0, 0, false},
    {"prepare_h512", 1, 0, 0, 4, 8, 2048, 128, {1.3f, 1.6f, 1.0f}, {}, 0, 0, false, true},
    {"dense_xmx_b8", 4, 512, 770, 0, 16, 8192, 128, {55.3f, 55.8f, 56.3f}, {27.3f, 27.8f, 28.3f}, 0, 0, true},
    {"dense_xmx_b8", 3, 512, 576, 0, 16, 8192, 128, {36.2f, 36.8f, 36.7f}, {14.2f, 14.8f, 14.7f}, 0, 0, true},
    {"dense_xmx_b8", 1, 128, 128, 0, 16, 8192, 128, {16.4f, 16.8f, 16.5f}, {6.2f, 6.6f, 6.3f}, 0, 0, true},
    {"dense_xmx_b16", 1, 8, 8, 0, 16, 8192, 128, {4.5f, 5.1f, 4.1f}, {3.0f, 3.6f, 2.6f}, 0, 0, false},
    {"gdn_ingress_snap_norms", 2, 0, 66, 0, 4, 512, 128, {3.9f, 5.7f, 7.2f}, {}, 0.7f, 0, false, true},
    {"gdn_recurrent_lazy_lds", 1, 0, 1024, 0, 1, 0, 128, {7.4f, 10.1f, 13.8f}, {}, 4, 0, false, true},
    {"gdn_output_rotate", 1, 0, 32, 0, 8, 2048, 128, {2.1f, 2.9f, 1.5f}, {}, 0, 0, false, true},
    {"gdn_output_fast", 1, 0, 32, 0, 8, 2048, 128, {1.6f, 1.6f, 1.6f}, {}, 0, 0, false, true},
    {"moe_router_matrix", 1, 0, 17, 3, 16, 24576, 128, {7.7f, 8.6f, 10.0f}, {}, 0, 0, false},
    {"moefuse_gate_up_b14_split", 1, 0, 32, 64, 6, 26624, 128, {35.1f, 51.8f, 82.8f}, {}, 0, 16, false},
    {"moefuse_gate_up_b17_split", 1, 0, 32, 64, 6, 26624, 128, {40.8f, 63.7f, 109.5f}, {}, 0, 16, false},
    {"moe_rotate_gate_output_bf16", 1, 0, 0, 3, 4, 16384, 128, {1.7f, 2.1f, 1.2f}, {}, 0, 0, false},
    {"moefuse_down_join_per_token_bf16", 1, 0, 0, 128, 6, 5120, 256, {26.5f, 36.5f, 49.4f}, {}, 0, 8, false},
    {"prepareQsaRows", 1, 0, 80, 0, 1, 0, 128, {2.9f, 4.1f, 3.9f}, {}, 0, 0, false, true},
    {"commitQsaKeys", 1, 0, 4, 0, 1, 0, 128, {4.0f, 5.0f, 3.7f}, {}, 0, 0, false, true},
    {"prepare_qkv", 1, 0, 144, 0, 4, 0, 128, {2.2f, 2.7f, 1.8f}, {}, 0, 0, false, true},
    {"protected_append_rdna4", 1, 0, 8, 0, 1, 0, 128, {6.1f, 6.5f, 5.6f}, {}, 0, 0, false, true},
    {"attn_split", 1, 0, 96, 0, 4, 0, 128, {19.0f, 19.7f, 24.4f}, {}, 3, 0, false, true},
    {"attn_combine", 1, 0, 96, 0, 4, 0, 128, {4.0f, 4.9f, 4.8f}, {}, 0, 0, false, true},
};
// Nothing measured, but 128 registers: these may run beside another launch; no reader runs beside them.
constexpr const char* kPlain[] = {"copy", "fill", "update", "sq4_rows_decode", "dense_xmx_b8", "dense_xmx_b16", "dense_xmx_b6", "packQsaQueries", "scoreQsa", "selectQsaBlocks",
                                  "ple_prepare", "ple_convolve", "mtp_history_snapshots", "tap_record", "hc_norm", "hc_apply", "hc_activate", "hc_mix", "argmax_partial", "argmax_final"};

// A wait is kept if the launch it is for runs at least so long (us; starting the waiting launch takes 1 to 1.3 of them) and at least one in kLeastPart of the
// waiting groups finds room beside it: of those that an empty card takes at once, as a large launch (the dense projections) never has more there.
constexpr float kLeastBeside = 1.5f;
constexpr std::uint32_t kLeastPart = 4;
// A wait ends after 60,000 ticks (linked.h; about 21 us at 2.8 GHz): groups that would come beside a producer that runs near that long would give up.
constexpr float kLongestWait = 16.0f;

float at_rows(const float (&v)[3], int rows) {
    return rows <= 4 ? v[0] + (v[1] - v[0]) * float(rows - 2) / 2 : v[1] + (v[2] - v[1]) * float(rows - 4) / 4;
}

std::string_view variant(std::string_view label) { return label.substr(0, label.find_first_of("/+")); }

const Fact* fact_of(const Work& w, const Dispatched& how) {
    const std::string_view first = variant(w.name);
    for (const Fact& f : kFacts)
        if (first == f.label && (!f.parts || f.parts == how.parts.size()) && (!f.x || (!how.parts.empty() && f.x == how.parts[0].x))) return &f;
    return nullptr;
}

// For the log: the variant, and how many dispatches it fuses.
std::string short_name(const Work& w, const Dispatched& how) {
    std::string s(variant(w.name));
    return how.parts.size() > 1 ? s + " x" + std::to_string(how.parts.size()) : s;
}

const char* text(Why why) {
    switch (why) {
    case Why::waits: return "waits";
    case Why::lane: return "beside the one in front, or behind it on one lane";
    case Why::registers: return "a change of registers";
    case Why::asked: return "the plan holds it by an edge";
    case Why::form: return "its kernel does not wait";
    case Why::silent: return "one it is behind does not signal";
    case Why::room: return "those it is behind are not sure to be on the card as a whole";
    }
    return "";
}

// The launch as the read-ahead plan should see it: weights with the way they are read, the rest as bytes moved.
// front: the launch before it, or null; weights that this one read too are still in the L2 and move nothing.
Work on_paper(const Work& w, const Dispatched& how, const Fact* f, const Work* front) {
    Work p = w;
    if (!f) { p.times = {}; return p; }                              // no reader beside it, none for it
    if (!f->carries) p.shape = {};                                   // no room for a reader
    p.ranges.clear();
    for (Range r : w.ranges) {
        if (r.kind != Kind::weight) continue;
        if (f->named_mb > 0 && r.bytes > 8'000'000) continue;        // a bank
        if (front && std::any_of(front->ranges.begin(), front->ranges.end(), [&](const Range& x) { return x.kind == Kind::weight && x.at <= r.at && r.at + r.bytes <= x.at + x.bytes; })) continue;
        if (f->blocks)
            for (const auto& part : how.parts)
                if (std::find(part.bound.begin(), part.bound.end(), r.at) != part.bound.end()) {
                    const std::uint32_t n = part.x * part.y * part.z;
                    if (n > 1 && n <= 1024 && !(n & (n - 1)) && r.bytes % n == 0 && r.bytes / n % 512 == 0 && r.bytes / n <= ~0u) r.blocks = n, r.block_bytes = std::uint32_t(r.bytes / n);
                    break;
                }
        if (reinterpret_cast<std::uintptr_t>(r.at) % 64) r.resident = false;     // the reader takes whole lines only
        p.ranges.push_back(r);
    }
    if (f->state_mb > 0) p.ranges.push_back({nullptr, std::uint64_t(f->state_mb * 1e6f), Access::read, Kind::state});
    if (f->named_mb > 0) p.ranges.push_back({nullptr, std::uint64_t(f->named_mb * 1e6f), Access::read, Kind::named});
    return p;
}

struct Trial {
    std::vector<Placed> placed;
    std::vector<std::vector<std::uint32_t>> beside;                  // of a waiting launch: the launches that may still run then
};

// The run as the chain will book it.
Trial book(const std::vector<Work*>& pass, const std::vector<Step>& steps, const std::vector<AheadRead>& reads, const Card& card, bool progress) {
    Trial t;
    Ledger ledger(card);
    ledger.progress(progress);
    const std::uint32_t before = ledger.join().number + 1;           // Chain::begin
    std::int64_t given[2] = {-1, -1};
    std::size_t reader = 0;
    for (std::size_t n = 0; n < pass.size(); ++n) {
        const Placed p = ledger.place(*pass[n], steps[n].after, steps[n].hold);
        t.beside.emplace_back();
        if (p.hold == Hold::wait)
            for (std::size_t m = n; m-- > 0 && std::int64_t(m + before) > given[p.lane];)
                if (t.placed[m].lane != p.lane) t.beside.back().push_back(std::uint32_t(m));
        given[p.lane] = p.behind;
        t.placed.push_back(p);
        for (; reader < reads.size() && reads[reader].behind == n; ++reader) ledger.reader({reads[reader].threads / reads[reader].group, reads[reader].group, 0, 128, false});
    }
    return t;
}

// A launch that will not wait: no early loads, and the local memory its kernel takes then.
void unwait(Work& w) {
    w.waits = false, w.early_bytes = 0;
    if (w.slm_unwaited) w.shape.slm = w.slm_unwaited;
}

// Leaves the link to the launches that wait and to those whose signals a wait counts by themselves.
std::uint32_t keep_links(const std::vector<Work*>& pass, const Trial& t) {
    std::vector<bool> needed(pass.size(), false);
    std::uint32_t waits = 0;
    const std::int64_t before = pass.empty() ? 0 : std::int64_t(t.placed[0].number);
    for (std::size_t n = 0; n < pass.size(); ++n) {
        if (t.placed[n].hold != Hold::wait) continue;
        ++waits, needed[n] = true;
        // the last launches of the prefix, those not behind each other
        const std::int64_t last = t.placed[n].behind - before;
        if (last < 0) continue;
        for (std::int64_t m = last; m > t.placed[std::size_t(last)].behind - before && m >= 0; --m) needed[std::size_t(m)] = true;
    }
    for (std::size_t n = 0; n < pass.size(); ++n)
        if (!needed[n]) pass[n]->signals = 0, unwait(*pass[n]);
    return waits;
}

// The reader lane is in order: a reader that is not over delays the next, and after Ledger::kReaderSpan launches the ledger no longer counts one as
// running. So the plan is held against the worst case: launches as short as they can be, every reader there until its limit and a tail. A reader that
// would start late is dropped, one that could outlast the span gets a shorter limit. Fills in the backlog.
void pace(PassPlan& plan, const std::vector<Work*>& pass) {
    constexpr double kShort = 0.85, kStart = 0.5, kLate = 1.0, kTail = 2.0, kLeast = 1.5, kTicks = 2800;       // us; the last: clocks a us
    std::vector<double> begin(pass.size() + 1, 0.);
    for (std::size_t n = 0; n < pass.size(); ++n) {
        const Times& t = pass[n]->times;
        begin[n + 1] = begin[n] + (t.cold_us > 0 ? kShort * (t.warm_us > 0 ? t.warm_us : t.cold_us) : kStart);
    }
    double free = 0;
    std::vector<AheadRead> kept;
    for (AheadRead& r : plan.reads) {
        const double carrier = begin[r.behind], start = std::max(free, carrier + kStart);
        const std::size_t uncounted = std::min<std::size_t>(r.behind + 1 + Ledger::kReaderSpan, pass.size());
        // A launch that waits is handed out while the one in front of it still runs (tests/native/intel_reader_progress.h, 3).
        const double gone = begin[uncounted < pass.size() && pass[uncounted]->waits ? uncounted - 1 : uncounted];
        const double limit = std::min(r.limit / kTicks, gone - start - kTail);
        if (start > carrier + kLate || limit < kLeast) { ++plan.dropped; continue; }
        r.limit = std::uint32_t(limit * kTicks);
        free = start + limit + kTail;
        std::uint32_t passed = 0;
        while (r.behind + passed + 1 < pass.size() && begin[r.behind + passed + 1] < free) ++passed;
        plan.backlog_us = std::max(plan.backlog_us, float(free - carrier));
        plan.backlog_launches = std::max(plan.backlog_launches, passed);
        kept.push_back(std::move(r));
    }
    plan.reads = std::move(kept);
}
}  // namespace

PlanSwitches PlanSwitches::parse(const char* off, const char* on) {
    PlanSwitches s;
    const std::string more = on ? on : "";
    for (std::size_t at = 0; !more.empty() && at <= more.size();) {
        const std::size_t end = std::min(more.find(',', at), more.size());
        const std::string word = more.substr(at, end - at);
        if (word == "waits") s.waits = true;
        else if (word == "readers") s.readers = true;
        else if (word == "bare") s.bare = true;
        else if (word == "progress") s.progress = true;
        else if (word.rfind("wait:", 0) == 0 && word.size() > 5) s.force_wait.push_back(word.substr(5));
        else if (word.rfind("warm:", 0) == 0 && word.size() > 5) s.warm.push_back(word.substr(5));
        else throw std::invalid_argument("SHIFTER_NATIVE_PLAN_ON: waits, readers, bare, progress, wait:LABEL, warm:LABEL; not \"" + word + "\"");
        at = end + 1;
    }
    const std::string all = off ? off : "";
    for (std::size_t at = 0; !all.empty() && at <= all.size();) {
        const std::size_t end = std::min(all.find(',', at), all.size());
        const std::string word = all.substr(at, end - at);
        if (word == "siblings") s.siblings = false;
        else if (word == "waits") s.waits = false, s.force_wait.clear();
        else if (word == "readers") s.readers = false;
        else if (word == "early") s.early = false;
        else if (word.rfind("wait:", 0) == 0 && word.size() > 5) s.no_wait.push_back(word.substr(5));
        else if (word.rfind("ahead:", 0) == 0 && word.size() > 6) s.behind.push_back(word.substr(6));
        else if (word.rfind("carrier:", 0) == 0 && word.size() > 8) s.no_reader.push_back(word.substr(8));
        else if (word.rfind("site:", 0) == 0) s.sites += (s.sites.empty() ? "" : ",") + word.substr(5);
        else throw std::invalid_argument("SHIFTER_NATIVE_PLAN_OFF: siblings, waits, early, wait:LABEL, ahead:LABEL, readers, carrier:LABEL, site:N; not \"" + word + "\"");
        at = end + 1;
    }
    return s;
}

Ordered order_pass(const std::vector<Work*>& pass, const std::vector<Dispatched>& how, int rows) {
    if (how.size() != pass.size()) throw std::invalid_argument("order_pass: a launch without its dispatch");
    constexpr float kGap = 0.9f, kShort = 1.0f;                      // us: between two launches in order; a launch without an entry
    const std::size_t count = pass.size();
    std::vector<float> length(count, kShort);
    std::vector<bool> known(count, false);
    for (std::size_t n = 0; n < count; ++n) {
        const Fact* f = rows >= 2 && rows <= 8 ? fact_of(*pass[n], how[n]) : nullptr;
        if (f) length[n] = at_rows(f->cold, rows);
        known[n] = f || pass[n]->shape.threads || std::any_of(std::begin(kPlain), std::end(kPlain), [&](const char* l) { return variant(pass[n]->name) == l; });
    }
    // Every dependence, not the nearest alone: a launch that is passed must not hide one farther off.
    std::vector<std::vector<std::uint32_t>> later(count);
    std::vector<std::uint32_t> open(count, 0);
    std::vector<float> path(count, 0);                               // from the start of a launch to the end of the pass
    for (std::size_t n = count; n-- > 0;) {
        for (std::size_t m = n + 1; m < count; ++m)
            if (!known[n] || !known[m] || pass[n]->shape.registers != pass[m]->shape.registers || !independent(*pass[n], *pass[m])) {
                later[n].push_back(std::uint32_t(m));
                ++open[m];
                path[n] = std::max(path[n], path[m]);
            }
        path[n] += length[n] + kGap;
    }
    Ordered made;
    std::vector<std::uint32_t> ready;
    for (std::uint32_t n = 0; n < count; ++n) if (!open[n]) ready.push_back(n);
    float before = 0, after = 0;
    while (!ready.empty()) {
        std::sort(ready.begin(), ready.end(), [&](std::uint32_t a, std::uint32_t b) { return path[a] != path[b] ? path[a] > path[b] : a < b; });
        std::vector<std::uint32_t> step{ready.front()};              // launches that are ready together are independent
        for (std::size_t i = 1; i < ready.size() && step.size() < 2; ++i)
            if (length[ready[i]] <= length[step[0]]) step.push_back(ready[i]);
        after += length[step[0]] + kGap;
        for (const auto n : step) {
            std::erase(ready, n);
            made.order.push_back(n);
            before += length[n] + kGap;
        }
        for (const auto n : step)
            for (const auto m : later[n]) if (!--open[m]) ready.push_back(m);
    }
    for (std::size_t k = 0; k < count; ++k) made.moved += made.order[k] != k;
    made.saved_us = before - after;
    if (!made.moved) made.order.clear();
    return made;
}

PassPlan plan_pass(const std::vector<Work*>& pass, const std::vector<Dispatched>& how, int rows, const Card& card, const PlanSwitches& on) {
    if (how.size() != pass.size()) throw std::invalid_argument("plan_pass: a launch without its dispatch");
    PassPlan plan;
    plan.progress = on.progress;
    const std::size_t count = pass.size();
    std::vector<const Fact*> facts(count, nullptr);
    std::vector<bool> known(count, false), forced(count, false);
    for (std::size_t n = 0; n < count; ++n) {
        Work& w = *pass[n];
        const bool plain = std::any_of(std::begin(kPlain), std::end(kPlain), [&](const char* l) { return variant(w.name) == l; });
        if (rows >= 2 && rows <= 8) facts[n] = fact_of(w, how[n]);
        known[n] = facts[n] || plain || w.shape.threads;
        if (const Fact* f = facts[n]) {
            if (!w.shape.threads || !w.shape.groups) w.shape = {f->groups + f->groups_row * std::uint32_t(rows), f->threads, f->slm, f->registers};
            w.times = {at_rows(f->cold, rows), at_rows(f->warm, rows)};
            // PLAN_ON=warm:LABEL, to try read-ahead for a launch whose time with its weights in the L2 nobody measured.
            for (const auto& part : on.warm)
                if (w.times.warm_us <= 0 && std::string_view(w.name).find(part) != std::string_view::npos) w.times.warm_us = 0.5f * w.times.cold_us;
        }
        if (!known[n] && std::find(plan.unknown.begin(), plan.unknown.end(), w.name) == plan.unknown.end()) plan.unknown.push_back(w.name);
        for (const auto& part : on.force_wait) forced[n] = forced[n] || std::string_view(w.name).find(part) != std::string_view::npos;
        if (!on.waits && on.force_wait.empty()) w.signals = 0;
        if (!on.waits && !forced[n]) unwait(w);
        for (const auto& part : on.no_wait)
            if (std::string_view(w.name).find(part) != std::string_view::npos) unwait(w);
    }

    // Beside the launch in front, where nothing that would then still run forbids it (the rule of check()).
    plan.steps.assign(count, {});
    std::int64_t behind = -1;
    for (std::size_t n = 0; n < count; ++n) {
        const bool turn = n && pass[n]->shape.registers != pass[n - 1]->shape.registers;
        bool beside = on.siblings && n && !turn && known[n] && known[n - 1] && behind + 1 < std::int64_t(n);
        for (std::int64_t m = behind + 1; beside && m < std::int64_t(n); ++m) beside = known[std::size_t(m)] && independent(*pass[n], *pass[std::size_t(m)]);
        if (beside) plan.steps[n].after = After::frontier, ++plan.siblings;
        else behind = turn ? std::int64_t(n) : std::int64_t(n) - 1;
    }

    // Asked of the ledger from the first trial on: it gives a wait to a launch without early loads only when asked.
    for (std::size_t n = 0; n < count; ++n)
        if (pass[n]->waits && !pass[n]->early_bytes) plan.steps[n].hold = Hold::wait;

    Trial trial = book(pass, plan.steps, {}, card, on.progress);
    std::vector<const char*> why(count);
    for (std::size_t n = 0; n < count; ++n) why[n] = text(trial.placed[n].why);
    // Which waits are worth their price (the look, the signal, reads past L1: about 1 us a pair, um-link4 against um-sib4). A wait wins only what the launch does or
    // has loaded before its input is there: so a fair part of its groups must find room beside those that still run, and these must run for a while yet.
    // The others are held by an edge, without a link. One that goes changes what the next may run beside: until none goes.
    // bare keeps every wait but those that would be too long.
    for (bool again = true; again;) {
        again = false;
        for (std::size_t n = 0; n < count; ++n) {
            if (trial.placed[n].hold != Hold::wait || forced[n]) continue;
            const auto& still = trial.beside[n];
            // A group that needs all threads of a core keeps that core from everything else while it waits (4 rows, suite pass: such waits cost 43 us).
            const bool whole = pass[n]->shape.threads * (pass[n]->shape.registers == 256 ? 2 : 1) >= card.threads;
            const bool late = std::any_of(still.begin(), still.end(), [&](std::uint32_t m) {
                return pass[m]->times.cold_us > kLongestWait && beside(card, pass[m]->shape, pass[n]->shape) > 0;
            });
            const auto at_once = std::min<std::uint64_t>(pass[n]->shape.groups, std::uint64_t(card.cores) * most(card, pass[n]->shape));      // the card holds no more
            const bool worth = !whole && !still.empty() && std::all_of(still.begin(), still.end(), [&](std::uint32_t m) {
                return pass[m]->times.cold_us >= kLeastBeside && std::uint64_t(beside(card, pass[m]->shape, pass[n]->shape)) * kLeastPart >= at_once;
            });
            if (!late && (on.bare || worth || (facts[n] && facts[n]->seam && !still.empty()))) continue;
            why[n] = late ? "not worth it: the one it waits for runs too long for the bound" : whole ? "not worth it: its groups fill a core" :
                     still.empty() ? "not worth it: nothing it could run beside" : "not worth it: the one it waits for is too short, or no room beside it";
            unwait(*pass[n]), plan.steps[n].hold.reset();
            again = true, ++plan.declined;
        }
        if (again) trial = book(pass, plan.steps, {}, card, on.progress);
    }
    plan.waits = keep_links(pass, trial);

    if (on.readers) {
        // The ledger counts a reader as running for the kReaderSpan launches behind it. If one of them waits, and the reader does not fit beside what that
        // one waits for, the wait would become an edge. The waiting launch itself may exceed the rest: it is placed after them.
        AheadLimits limits;
        limits.cores = card.cores, limits.core_threads = card.threads, limits.core_slm = card.slm;
        std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, bool, std::uint32_t, std::uint32_t>, bool> asked;      // fits() is slow, and a few sizes come again and again
        limits.allowed = [&](std::uint32_t behind, std::uint32_t threads, std::uint32_t group) {
            for (const auto& part : on.no_reader)
                if (std::string_view(pass[behind]->name).find(part) != std::string_view::npos) return false;
            for (std::size_t n = std::size_t(behind) + 1; n < count && n <= std::size_t(behind) + Ledger::kReaderSpan; ++n)
                for (const auto m : trial.beside[n]) {
                    const Shape& p = pass[m]->shape;
                    if (!p.threads) continue;
                    const auto [at, fresh] = asked.try_emplace({p.groups, p.threads, p.slm, p.barrier, threads, group}, false);
                    if (fresh) at->second = fits(card, p, Shape{threads / group, group, 0, 128, false});
                    if (!at->second) return false;
                }
            return true;
        };
        std::vector<Work> paper;
        for (std::size_t n = 0; n < count; ++n) paper.push_back(on_paper(*pass[n], how[n], facts[n], n ? pass[n - 1] : nullptr));
        plan.reads = plan_read_ahead(paper, limits);
        pace(plan, pass);
        plan.sites = name_ahead_sites(plan.reads, paper);
        leave_out_sites(plan.reads, plan.sites.size(), on.sites);
        trial = book(pass, plan.steps, plan.reads, card, on.progress);
        for (std::size_t n = 0; n < count; ++n)
            if (pass[n]->waits && trial.placed[n].hold != Hold::wait) why[n] = trial.placed[n].why == Why::room ? "a reader may be beside those it is behind" : text(trial.placed[n].why);
        plan.waits = keep_links(pass, trial);
    }
    for (std::size_t n = 0; n < count; ++n)
        if (trial.placed[n].hold != Hold::wait) ++plan.held[why[n]][(n ? short_name(*pass[n - 1], how[n - 1]) : std::string("start")) + " > " + short_name(*pass[n], how[n])];
    for (std::size_t n = 0; n < count; ++n)
        if (pass[n]->waits) plan.steps[n].hold = on.early ? Hold::wait : Hold::edge;
        else plan.steps[n].hold.reset();             // a link that keep_links took away leaves no wish behind
    // Which launch asks for its weights behind its wait, and which has a successor that asks for them in front of its own (Link::chunk).
    const auto behind_wait = [&](std::size_t n) {
        return std::any_of(on.behind.begin(), on.behind.end(), [&](const std::string& part) { return std::string_view(pass[n]->name).find(part) != std::string_view::npos; });
    };
    for (std::size_t n = 0; n < count; ++n) {
        const bool next = on.early && n + 1 < count && pass[n + 1]->waits && pass[n + 1]->early_bytes && !behind_wait(n + 1);
        pass[n]->early_chunk = (behind_wait(n) ? chain::Link::kBehind : 0u) | (next ? chain::Link::kNextAsks : 0u);
    }
    return plan;
}

}  // namespace shifter_sycl::native

#ifdef SYCL_LANGUAGE_VERSION
#include "../core/adapt.h"
#include "../core/captured.h"
#include "read_ahead.h"

#include <cstdio>

namespace shifter_sycl::native {
namespace {

// A line a reason, the most frequent pairs first.
void print_held(const PassPlan& made) {
    for (const auto& [why, pairs] : made.held) {
        std::vector<std::pair<std::uint32_t, const std::string*>> order;
        std::uint32_t all = 0;
        for (const auto& [name, times] : pairs) order.push_back({times, &name}), all += times;
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string line;
        for (const auto& [times, name] : order) line += (line.empty() ? "" : ", ") + *name + " " + std::to_string(times);
        std::fprintf(stderr, "  no wait, %s: %u: %s\n", why.c_str(), all, line.c_str());
    }
}

Plan plan_launches(Lanes& lanes, std::vector<Launch>& pass, int rows, const PlanWords* words, bool may_move) {
    std::vector<Work*> works;
    std::vector<Dispatched> how(pass.size());
    const PlanSwitches on = words ? PlanSwitches::parse(words->off.c_str(), words->on.c_str())
                                  : PlanSwitches::parse(shifter::host::sycl_diagnostics.plan_off.get(), shifter::host::sycl_diagnostics.plan_on.get());
    for (std::size_t n = 0; n < pass.size(); ++n) {
        works.push_back(&pass[n]);
        if (pass[n].entry != make<&run_adapted>(Adapted{}).entry) continue;
        const Adapted& a = pass[n].arguments<Adapted>();
        for (std::uint32_t i = 0; i < a.parts; ++i) {
            auto& part = how[n].parts.emplace_back();
            part.x = a.part[i].groups.x, part.y = a.part[i].groups.y, part.z = a.part[i].groups.z;
            for (const View& v : a.part[i].views)
                if (v.base) part.bound.push_back(reinterpret_cast<const std::byte*>(v.base + v.offset));
        }
    }
    Ordered other;
    if (may_move) {
        other = order_pass(works, how, rows);
        if (!other.order.empty()) {
            const std::vector<Work*> recorded = works;
            const std::vector<Dispatched> dispatched = how;
            for (std::size_t k = 0; k < other.order.size(); ++k) works[k] = recorded[other.order[k]], how[k] = dispatched[other.order[k]];
        }
    }
    const PassPlan made = plan_pass(works, how, rows, card_of(lanes.main(0).get_device()), on);
    Plan plan;
    plan.order = other.order;
    plan.steps = made.steps;
    plan.progress = made.progress;
    if (!made.reads.empty()) {
        plan.logged = [reads = made.reads, sink = lanes.sink()](std::uint64_t* log) {
            std::vector<Reader> readers;
            for (AheadLaunch& r : read_ahead_launches(reads, sink, log)) readers.push_back({r.behind, std::move(r.launch)});
            return readers;
        };
        plan.readers = plan.logged(nullptr);
    }
    static const char* log = shifter::host::sycl_diagnostics.replay_log.get();
    if (log && *log && *log != '0') {
        std::uint64_t bytes = 0;
        for (const auto& r : made.reads) bytes += r.bytes();
        std::fprintf(stderr, "native plan: %d rows, %zu launches, %u beside the one in front, %u waits (%u more not worth it), %zu readers with %.0f MB (%u more dropped by the pacing; longest backlog %.1f us, %u launches)\n", rows, pass.size(), made.siblings, made.waits, made.declined,
                     plan.readers.size(), double(bytes) * 1e-6, made.dropped, made.backlog_us, made.backlog_launches);
        if (may_move) {
            std::fprintf(stderr, "native plan: another order, %u launches at another place, %.0f us by the table\n", other.moved, other.saved_us);
            std::map<std::string, int> pairs;
            for (std::size_t k = 1; k < works.size(); ++k)
                if (made.steps[k].after == After::frontier) ++pairs[std::string(works[k - 1]->name) + " | " + works[k]->name];
            for (const auto& [name, times] : pairs) std::fprintf(stderr, "  beside %3d  %s\n", times, name.c_str());
        }
        for (std::size_t n = 0; n < made.sites.size(); ++n)
            std::fprintf(stderr, "  site %zu: %s, %u spans, %.1f MB\n", n, made.sites[n].name.c_str(), made.sites[n].spans, double(made.sites[n].bytes) * 1e-6);
        for (const auto& l : made.unknown) std::fprintf(stderr, "  no entry: %s\n", l.c_str());
        print_held(made);
    }
    return plan;
}

[[maybe_unused]] const bool registered = [] { set_planner(&plan_launches); return true; }();
}  // namespace
}  // namespace shifter_sycl::native
#endif
