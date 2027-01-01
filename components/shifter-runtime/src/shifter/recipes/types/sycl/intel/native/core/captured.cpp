#include "shifter/native/host/sycl_overrides.h"
#include "captured.h"

#include "../../captured_pass.h"
#include "adapt.h"
#include "clocks.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string_view>

namespace shifter_sycl::native {
namespace {

Planner& planner() {
    static Planner registered = nullptr;
    return registered;
}

const char* form_name(Form f) { return f == Form::order ? "order" : f == Form::edges ? "edges" : f == Form::unread ? "unread" : f == Form::moved ? "moved" : "plan"; }

// One form, or several with commas between them: these take turns.
struct Wanted {
    Form form;
    std::string name;
    std::optional<PlanWords> words;                                              // plan=ON/OFF, moved=ON/OFF
    std::size_t plan = 0;                                                        // which of the plans made
};
std::vector<Wanted> wanted() {
    const char* s = shifter::host::sycl_diagnostics.replay.get();
    std::vector<Wanted> forms;
    for (std::string_view left = s ? s : ""; !left.empty();) {
        const std::string_view word = left.substr(0, left.find(','));
        left.remove_prefix(std::min(left.size(), word.size() + 1));
        const std::size_t before = forms.size();
        for (const Form f : {Form::order, Form::edges, Form::plan, Form::moved, Form::unread})
            if (word == form_name(f)) forms.push_back({f, std::string(word), {}});
        for (const Form f : {Form::plan, Form::moved}) {
            const std::string_view name = form_name(f);
            if (word.substr(0, name.size()) != name || word.size() == name.size() || word[name.size()] != '=') continue;
            const std::string_view all = word.substr(name.size() + 1);
            const std::size_t cut = std::min(all.find('/'), all.size());
            PlanWords words{std::string(all.substr(0, cut)), std::string(all.substr(std::min(cut + 1, all.size())))};
            std::replace(words.on.begin(), words.on.end(), '+', ',');
            std::replace(words.off.begin(), words.off.end(), '+', ',');
            forms.push_back({f, std::string(word), std::move(words)});
        }
        if (forms.size() == before) throw std::invalid_argument("SHIFTER_NATIVE_REPLAY: order, edges, plan, moved, plan=ON/OFF, moved=ON/OFF or unread");
    }
    return forms;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

// The timeline file, JSON objects in a row: first what the launches and readers are (as planned), then one for every pass run. Times in the card's ticks.
struct Timeline {
    std::FILE* file = nullptr;
    int rows;
    std::size_t launches = 0;
    Timeline(const char* path, int rows) : rows(rows) {
        if (path && *path && !(file = std::fopen(path, "a"))) throw std::runtime_error("native replay: cannot write SHIFTER_NATIVE_REPLAY_TIMELINE");
    }
    Timeline(const Timeline&) = delete;
    Timeline& operator=(const Timeline&) = delete;
    ~Timeline() { if (file) std::fclose(file); }

    void ranges(const std::vector<Range>& all) {
        std::fputc('[', file);
        const char* comma = "";
        for (const Range& r : all) {
            if (r.kind == Kind::state) continue;
            std::fprintf(file, "%s[%llu,%llu,%u,%u]", comma, (unsigned long long)reinterpret_cast<std::uintptr_t>(r.at), (unsigned long long)r.bytes, r.blocks, r.block_bytes);
            comma = ",";
        }
        std::fputc(']', file);
    }
    void describe(const std::vector<Launch>& pass, const Plan& plan) {
        launches = pass.size();
        std::fprintf(file, "{\"rows\":%d,\"launches\":[", rows);
        for (std::size_t n = 0; n < pass.size(); ++n) {
            const Launch& l = pass[n];
            const bool beside = n < plan.steps.size() && plan.steps[n].after == After::frontier;
            std::fprintf(file, "%s{\"name\":\"%s\",\"layer\":%d,\"groups\":%u,\"threads\":%u,\"registers\":%u,\"early\":%u,\"beside\":%d,\"clocks\":%d,\"weights\":", n ? ",\n" : "", l.name, l.layer,
                         l.shape.groups, l.shape.threads, l.shape.registers, l.early_bytes, int(beside), int(l.signals || l.waits || l.clocked));
            ranges(l.ranges);
            std::fputc('}', file);
        }
        std::fputs("],\n\"readers\":[", file);
        for (std::size_t n = 0; n < plan.readers.size(); ++n) {
            const Reader& r = plan.readers[n];
            std::fprintf(file, "%s{\"behind\":%u,\"threads\":%u,\"weights\":", n ? ",\n" : "", r.behind, r.launch.shape.groups * r.launch.shape.threads);
            ranges(r.launch.ranges);
            std::fputc('}', file);
        }
        std::fputs("]}\n", file);
    }
    void pass(Form form, int round, const Replayed& r, const Clocks* clocks, int variant) {
        std::fprintf(file, "{\"rows\":%d,\"form\":\"%s\",\"variant\":%d,\"round\":%d,\"clocks\":%d,\"total_us\":%.1f,\"host_us\":%.1f", rows, form_name(form), variant, round, int(clocks != nullptr), r.total_us, r.host_us);
        if (clocks) {
            std::fprintf(file, ",\"length\":%lld,\"main\":[", (long long)clocks->length());      // a launch: its groups, [start, ready, end, state register]
            for (std::size_t n = 0; n < launches; ++n) {
                std::fputs(n ? ",[" : "[", file);
                const char* comma = "";
                for (const Stamped& s : clocks->main(n)) std::fprintf(file, "%s[%lld,%lld,%lld,%u]", comma, (long long)s.start, (long long)s.ready, (long long)s.end, s.place), comma = ",";
                std::fputc(']', file);
            }
            std::fputs("],\"readers\":[", file);                     // [first start, last start, first end, last end, threads, loads]
            for (std::size_t n = 0; form == Form::plan && n < clocks->readers().size(); ++n) {
                const std::vector<Stamped> all = clocks->reader(n);
                Stamped first, last;
                std::uint64_t loads = 0;
                if (!all.empty()) first = last = all[0];
                for (const Stamped& s : all) {
                    first.start = std::min(first.start, s.start), last.start = std::max(last.start, s.start);
                    first.end = std::min(first.end, s.end), last.end = std::max(last.end, s.end);
                    loads += s.loads;
                }
                std::fprintf(file, "%s[%lld,%lld,%lld,%lld,%zu,%llu]", n ? "," : "", (long long)first.start, (long long)last.start, (long long)first.end, (long long)last.end, all.size(), (unsigned long long)loads);
            }
            std::fputc(']', file);
            std::fputs(",\"placed\":[", file);                      // [lane, behind, hold, edge]: launches of this pass are 0 ..; < 0: before the pass, or none
            for (std::size_t n = 0; n < r.placed.size(); ++n)
                std::fprintf(file, "%s[%u,%lld,%d,%lld]", n ? "," : "", r.placed[n].lane, (long long)(r.placed[n].behind - std::int64_t(r.placed[0].number)), int(r.placed[n].hold),
                             (long long)(r.placed[n].edge < 0 ? -1 : r.placed[n].edge - std::int64_t(r.placed[0].number)));
            std::fputc(']', file);
        }
        std::fputs("}\n", file);
    }
};

// Lanes with their chain, started.
struct Track {
    Lanes lanes;
    Chain chain;
    explicit Track(sycl::queue& engine) : lanes(engine), chain(lanes) {
        lanes.main(1).ext_oneapi_submit_barrier();                               // the first command of a new queue is slow
        lanes.reader().ext_oneapi_submit_barrier();
        if (chain.finish() != Outcome::good) throw std::runtime_error("native replay: the lanes do not start");
    }
};

void run(sycl::queue& engine, const CapturedPass& captured) {
    static const char* log = shifter::host::sycl_diagnostics.replay_log.get();
    std::vector<Wanted> forms = wanted();
    const char* n = shifter::host::sycl_diagnostics.replay_rounds.get();
    const int rounds = n ? std::clamp(std::atoi(n), 1, 100) : 1;
    const std::vector<Launch> recorded = launches(engine, captured);
    Timeline timeline(shifter::host::sycl_diagnostics.replay_timeline.get(), captured.rows);
    Track track(engine);
    Chain& chain = track.chain;
    // Plan 0: by the environment. A plan takes links away from its launches, so each has its own.
    struct Made { std::vector<Launch> pass; Plan plan; };
    std::vector<Made> plans;
    plans.push_back({recorded, {}});
    if (planner() && std::count_if(forms.begin(), forms.end(), [](const Wanted& f) { return !f.words && (f.form == Form::plan || f.form == Form::unread); }))
        plans[0].plan = planner()(track.lanes, plans[0].pass, captured.rows, nullptr, false);
    for (Wanted& f : forms)
        if (f.words || f.form == Form::moved) {
            if (timeline.file) throw std::invalid_argument("SHIFTER_NATIVE_REPLAY_TIMELINE: one plan only, from the environment, in the recorded order");
            if (log && *log && *log != '0') std::fprintf(stderr, "native replay: %s:\n", f.name.c_str());
            f.plan = plans.size();
            plans.push_back({recorded, {}});
            Made& made = plans.back();
            if (planner()) made.plan = planner()(track.lanes, made.pass, captured.rows, f.words ? &*f.words : nullptr, f.form == Form::moved);
            made.pass = reordered(made.pass, made.plan.order);
        }
    if (timeline.file) timeline.describe(plans[0].pass, plans[0].plan);
    // The same passes with clocks in the kernels, in turn with the others: what the measurement itself costs is seen in the same run.
    const std::unique_ptr<Clocks> clocks = timeline.file ? std::make_unique<Clocks>(track.lanes, plans[0].pass, plans[0].plan) : nullptr;
    if (clocks) std::erase_if(forms, [](const Wanted& f) { return f.form == Form::edges; });                                  // its kernels have no link, so no clocks
    if (forms.empty()) throw std::invalid_argument("SHIFTER_NATIVE_REPLAY_TIMELINE: order, plan or unread");
    const std::size_t kinds = forms.size() * (clocks ? 2 : 1);                   // form k % forms.size(), with clocks from forms.size() on
    // Round 0 warms the lanes and is not counted. Every round turns the order of the forms round. The last pass leaves the bytes that are compared.
    // A pass whose wait gave up is named and left out; it is run again, so that the last one stands. More than three: stop.
    std::vector<std::vector<double>> total(kinds), host(kinds);
    int voids = 0;
    for (int round = 0; round < (rounds > 1 ? rounds + 1 : 1); ++round)
        for (std::size_t at = 0; at < kinds; ++at) {
            const std::size_t k = round % 2 ? kinds - 1 - at : at;
            const Form form = forms[k % forms.size()].form;
            const char* const name = forms[k % forms.size()].name.c_str();
            const auto& [pass, plan] = plans[forms[k % forms.size()].plan];
            const bool timed = k >= forms.size();
            shifter_sycl::replay_variant() = int(k % forms.size());                 // kernels with forms of their own under test (kernel.h)
            const Replayed r = replay(track.lanes, chain, pass, form, plan, timed ? clocks.get() : nullptr);
            if (r.outcome == Outcome::good && timeline.file && (round || rounds == 1)) timeline.pass(form, round, r, timed ? clocks.get() : nullptr, int(k % forms.size()));
            if (log && *log && *log != '0' && !round) {   // the first round is the cold one
                std::fprintf(stderr, "native replay: %s%s, %d rows, %zu launches, %.1f us (host %.1f), held by wait %u, edge %u, join %u, lane %u; readers %zu; counted %u of %u%s\n",
                             name, timed ? " (clocks)" : "", captured.rows, pass.size(), r.total_us, r.host_us, r.waits, r.edges, r.joins, r.lane, plan.readers.size(), chain.arrived(), chain.issued(),
                             r.outcome == Outcome::good ? "" : r.outcome == Outcome::missed ? "; MISSED" : r.outcome == Outcome::miscounted ? "; MISCOUNTED" : "; LOST");
                if (*log == '2')
                    for (std::size_t n = 0; n < r.placed.size(); ++n) {
                        const Placed& p = r.placed[n];
                        std::fprintf(stderr, "  %4u %-60.60s layer %2d lane %u behind %4lld %s edge %4lld target %u\n", p.number, pass[n].name, pass[n].layer, p.lane, (long long)p.behind,
                                     p.hold == Hold::wait ? "wait" : p.hold == Hold::join ? "join" : "edge", (long long)p.edge, p.target);
                    }
            }
            if (round && r.outcome == Outcome::good) total[k].push_back(r.total_us), host[k].push_back(r.host_us);
            if (r.outcome != Outcome::good) {
                std::fprintf(stderr, "native replay: %s, %d rows, round %d is void: %s, counted %u of %u, %.1f us\n", name, captured.rows, round,
                             r.outcome == Outcome::missed ? "a wait gave up" : r.outcome == Outcome::miscounted ? "miscounted" : "lost", chain.arrived(), chain.issued(), r.total_us);
                for (std::size_t n = 0; n < r.placed.size(); ++n)
                    if (chain.missed() && r.placed[n].hold == Hold::wait && (r.placed[n].target | 1u) == chain.missed()) {
                        std::fprintf(stderr, "  it was launch %zu: %s, layer %d, behind launch %lld\n", n, pass[n].name, pass[n].layer, (long long)(r.placed[n].behind - std::int64_t(r.placed[0].number)));
                        for (const Reader& reader : plan.readers)
                            if (reader.behind + 12 > n && reader.behind <= n) {
                                std::uint64_t bytes = 0;
                                for (const Range& range : reader.launch.ranges) bytes += range.bytes;
                                std::fprintf(stderr, "    reader behind launch %u: %.2f MB, %u threads\n", reader.behind, double(bytes) * 1e-6, reader.launch.shape.groups * reader.launch.shape.threads);
                            }
                    }
                if (r.outcome != Outcome::missed || rounds == 1 || ++voids > 3) throw std::runtime_error("native replay: the run is void");
                --at;                                                            // the same again
            }
        }
    if (log && *log && *log != '0') {
        const std::size_t k = (rounds > 1 ? rounds : 0) % 2 ? 0 : kinds - 1;
        std::fprintf(stderr, "native replay: %d rows, the last pass, whose bytes are compared, is form %s%s\n", captured.rows, forms[k % forms.size()].name.c_str(), k < forms.size() ? "" : " (clocks)");
    }
    if (rounds > 1)
        for (std::size_t k = 0; k < kinds; ++k)
            std::fprintf(stderr, "native replay: %s%s, %d rows, %d rounds: median %.1f us, least %.1f, host %.1f\n", forms[k % forms.size()].name.c_str(), k < forms.size() ? "" : " (clocks)", captured.rows, rounds,
                         median(total[k]), *std::min_element(total[k].begin(), total[k].end()), median(host[k]));
}

[[maybe_unused]] const bool registered = [] {
    const char* s = shifter::host::sycl_diagnostics.replay.get();
    if (s && *s) set_replayer(&run);
    return true;
}();

// What the kernel says of itself for this dispatch, where this build's kernels say it (kernel.h: link_use).
template <class D> void describe(Launch& l, shifter_sycl::Kernel kernel, const D& d) {
    if constexpr (requires { link_use(kernel, d); }) {
        const auto use = link_use(kernel, d);
        l.signals = use.signals;
        l.waits = use.waits;
        l.early_bytes = use.early_bytes;
        l.shape = {use.signals, use.threads, use.slm, use.registers};            // every group signals once
        if constexpr (requires { use.slm_unwaited; }) l.slm_unwaited = use.slm_unwaited;
        if constexpr (requires { use.groups; }) if (use.groups) l.shape.groups = use.groups;
    }
}
// Several dispatches of one kernel in one launch: the sum of what each says; nothing unless every one of them signals and waits.
template <class D> void describe_multi(Launch& l, const std::vector<shifter_sycl::Kernel>& kernels, const D* d, std::size_t n) {
    if constexpr (requires { link_use(kernels[0], d[0]); }) {
        const auto c = native::combined_use(n, [&](std::size_t i) { return link_use(kernels[i], d[i]); });
        if (!c.signals) return;                                                   // the kernel falls back as a whole (work.h)
        l.signals = c.signals;
        l.waits = true;
        l.early_bytes = c.early;
        l.shape = {c.signals, c.threads, c.slm, 128};                             // every group signals once
        l.slm_unwaited = c.slm_unwaited;
    }
}
}  // namespace

void set_planner(Planner p) { planner() = p; }
Planner registered_planner() { return planner(); }

// The launches without a link whose kernels have a form with clocks: those side by side, those beside which readers run, and those that use the bytes read.
bool clocked(const CapturedOp& op) {
    if (op.pair) return false;
    if (op.multi) return op.label.rfind("dense_xmx_b8/", 0) == 0;
    for (const char* name : {"dense_xmx_b16/", "dense_xmx_b8/", "moe_rotate_gate_output_bf16/", "moefuse_down_join_per_token_bf16/", "commitQsaKeys", "prepareQsaRows", "protected_append_rdna4", "attn_split"})
        if (const std::size_t n = std::strlen(name); op.label.compare(0, n, name) == 0 && (name[n - 1] == '/' || op.label.size() == n || op.label[n] == '/')) return true;
    return false;
}

std::vector<Launch> launches(const sycl::queue& engine, const CapturedPass& captured) {
    using Op = CapturedOp;
    const auto range = [](std::uintptr_t begin, std::uintptr_t end, Access access) { return Range{reinterpret_cast<const std::byte*>(begin), end - begin, access}; };
    std::vector<Launch> out;
    std::vector<bool> declared;                                                  // of out: the kinds come from a declaration
    out.reserve(captured.ops.size());
    for (const Op& op : captured.ops) {
        if (op.kind == Op::Kind::barrier) continue;                              // the ranges say more
        Launch l;
        switch (op.kind) {
        case Op::Kind::launch: {
            const bool single = !op.pair && !op.multi;
            if (single && op.kernels.size() != 1) throw std::invalid_argument("native replay: no way to launch \"" + op.label + "\"");
            l = adapt(single ? op.kernels[0] : nullptr, op.pair, op.multi, op.dispatches.data(), op.dispatches.size());
            if (single) describe(l, op.kernels[0], op.dispatches[0]);
            else if (op.multi && op.kernels.size() == op.dispatches.size())
                describe_multi(l, op.kernels, op.dispatches.data(), op.dispatches.size());
            if (op.declared) {
                // No link_use: the declared size, so the fit rule knows the launch. A launch that waits has said the size of its waiting part, also where it
                // does not signal (the router: 17 groups wait, the declared size at 8 rows is 41, and the planner then found room that is not there).
                if (!l.signals && !l.waits) l.shape = op.access.shape;
                l.ranges = op.access.ranges;
            } else {
                for (const auto& r : op.ranges) l.ranges.push_back(range(r.begin, r.end, r.write ? Access::update : Access::read));
            }
            l.complete = complete_with(op.complete, op.kernels, unchecked_access());
            break;
        }
        case Op::Kind::copy:
            l = copy(op.destination, op.source, op.bytes);
            break;
        case Op::Kind::fill:
            if (op.bytes % 4 || reinterpret_cast<std::uintptr_t>(op.destination) % 4) throw std::invalid_argument("native replay: a fill that is not in words");
            l = fill(static_cast<std::uint32_t*>(op.destination), op.bytes / 4, op.word);
            break;
        default:
            throw std::invalid_argument("native replay: cannot run \"" + op.label + "\"");
        }
        declared.push_back(op.declared);
        l.name = op.label.c_str();                                               // the captured pass outlives its launches
        l.layer = op.layer;
        // Not a kernel that signals: its clocks are in its linked form, which adds to the count, and the planner may take the link from such a launch.
        l.clocked = op.kind == Op::Kind::launch && op.declared && l.shape.groups && !l.signals && clocked(op);
        out.push_back(std::move(l));
    }
    // A declaration says what is a weight. Of the others: what no launch of the pass writes is a weight for the pass's length. A reader
    // may take a weight if the card holds it.
    std::vector<Range> written;
    for (const Launch& l : out)
        for (const Range& r : l.ranges)
            if (r.access != Access::read && r.bytes) written.push_back(r);
    std::sort(written.begin(), written.end(), [](const Range& a, const Range& b) { return a.at < b.at; });
    std::size_t kept = 0;                                                        // joined into ranges that do not touch
    for (std::size_t i = 0; i < written.size(); ++i) {
        if (kept && written[i].at <= written[kept - 1].at + written[kept - 1].bytes)
            written[kept - 1].bytes = std::max<std::uint64_t>(written[kept - 1].bytes, std::uint64_t(written[i].at - written[kept - 1].at) + written[i].bytes);
        else written[kept++] = written[i];
    }
    written.resize(kept);
    for (std::size_t n = 0; n < out.size(); ++n)
        for (Range& r : out[n].ranges) {
            if (r.access != Access::read || (declared[n] && r.kind == Kind::state)) continue;
            const auto after = std::upper_bound(written.begin(), written.end(), r, [](const Range& a, const Range& b) { return a.at < b.at; });
            if ((after != written.end() && overlap(*after, r)) || (after != written.begin() && overlap(*std::prev(after), r))) {
                r.kind = Kind::state;
                continue;
            }
            if (r.kind != Kind::named) r.kind = Kind::weight;
            r.resident = sycl::get_pointer_type(r.at, engine.get_context()) == sycl::usm::alloc::device;
        }
    return out;
}

}  // namespace shifter_sycl::native
