#include "shifter/native/host/sycl_overrides.h"
#include "live.h"

#include "adapt.h"
#include "../pass/read_ahead.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace shifter_sycl::native {
namespace {

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h = (h ^ v) * 0x9e3779b97f4a7c15ull;
    return h ^ h >> 29;
}
template <class F> std::uint64_t mix_function(std::uint64_t h, F f) { return mix(h, std::uint64_t(reinterpret_cast<std::uintptr_t>(f))); }

std::uint64_t groups_of(const Call& c) {
    std::uint64_t n = 0;
    for (std::size_t i = 0; i < c.count; ++i) n += std::uint64_t(c.dispatches[i].groups.x) * c.dispatches[i].groups.y * c.dispatches[i].groups.z;
    return n;
}

// What this launch does with a link, all its dispatches together: the rules of launches() (captured.cpp), asked of this pass's dispatches.
LinkUse use_of(const Call& c) {
    if (c.kind != CapturedOp::Kind::launch || c.pair || !c.count) return {};
    if (!c.multi) return link_use(c.kernels[0], c.dispatches[0]);
    const Combined all = combined_use(c.count, [&](std::size_t i) { return link_use(c.kernels[i], c.dispatches[i]); });
    return {all.signals, all.signals != 0, all.early, all.threads, all.slm, 128, all.signals};
}

// Which launch it is. What it can do with a link belongs to it, the number of its groups does not: some grow with the text (scoreQsa, attn_split), and
// follow() gives the ledger the count of this pass.
std::uint64_t mix_call(std::uint64_t h, const Call& c, const LinkUse& use) {
    h = mix(h, std::uint64_t(c.kind));
    if (c.kind != CapturedOp::Kind::launch) return mix(h, c.bytes);
    h = mix_function(mix_function(h, c.pair), c.multi);
    for (std::size_t i = 0; i < c.count; ++i) {
        const Dispatch& d = c.dispatches[i];
        h = mix(mix(mix_function(h, c.kernels[i]), d.push_bytes), d.indirect != nullptr);
    }
    return mix(h, std::uint64_t(use.signals != 0) << 1 | std::uint64_t(use.waits));
}

// What a launch of this pass touches, by the rules of launches(): the recorded op says how, the call says where. Returns the bindings counted.
std::uint32_t touches(const CapturedOp& recorded, const Call& c, Work& out) {
    out.ranges.clear();
    out.complete = true;
    const auto add = [&](const void* at, std::uint64_t bytes, Access access) {
        if (at && bytes) out.ranges.push_back({static_cast<const std::byte*>(at), bytes, access});
    };
    if (c.kind != CapturedOp::Kind::launch) {
        add(c.source, c.bytes, Access::read);
        add(c.destination, c.bytes, Access::write);
        return ~0u;
    }
    CapturedOp now;
    now.kernels.assign(c.kernels, c.kernels + c.count);
    now.dispatches.assign(c.dispatches, c.dispatches + c.count);
    if (declare(now)) {
        out.ranges = std::move(now.access.ranges);
        return ~0u;
    }
    out.complete = recorded.complete && !recorded.declared;          // declared then and not now: not the same launch after all
    std::uint32_t counted = 0;
    for (std::size_t i = 0; i < c.count; ++i) {
        const auto [reads, writes] = recorded.bound[i];
        counted |= reads;
        for (int b = 0; b < 12; ++b) {
            const View& v = c.dispatches[i].bindings[b];
            if (reads >> b & 1 && v.base) add(v.base + v.offset, v.range, writes >> b & 1 ? Access::update : Access::read);
        }
        add(c.dispatches[i].indirect, 12, Access::read);
    }
    return counted;
}

long number(const shifter::host::SyclDiagnostics::Value& setting, long fallback) {
    const char* s = setting.get();
    return s && *s ? std::atol(s) : fallback;
}
}  // namespace

Live::Form Live::form(std::string_view word) {
    if (word == "edges") return Form::edges;
    if (word == "plan") return Form::plan;
    if (word == "readers") return Form::readers;
    if (word == "eager") return Form::eager;
    if (word == "moved") return Form::moved;
    throw std::invalid_argument("SHIFTER_NATIVE_CHAIN: off, edges, plan, readers, eager or moved, or several with commas");
}

const char* Live::name(Form f) { return f == Form::edges ? "edges" : f == Form::plan ? "plan" : f == Form::readers ? "readers" : f == Form::eager ? "eager" : "moved"; }

Live::Live(const sycl::queue& engine) : lanes_(engine), chain_(lanes_) {
    log_ = number(shifter::host::sycl_diagnostics.chain_log, 0) != 0;
    chain_.every_event = probe_ = number(shifter::host::sycl_diagnostics.chain_log, 0) > 1;
    chain_.miss_every = std::uint32_t(std::max(0l, number(shifter::host::sycl_diagnostics.chain_miss, 0)));
    chain_.bound_us = std::clamp(number(shifter::host::sycl_diagnostics.chain_bound_us, 50), 0l, 50l);
    testing_ = chain_.miss_every || chain_.bound_us < 50;
    lanes_.main(1).ext_oneapi_submit_barrier();                      // the first command of a new queue is slow
    lanes_.reader().ext_oneapi_submit_barrier();
    if (chain_.finish() != Outcome::good) throw std::runtime_error("native chain: the lanes do not start");
    chain_.end();
}

Live::~Live() {
    if (log_ && count_.passes) log();
    if (log_ && late_) std::fprintf(stderr, "native chain: a lane was still busy behind %llu passes\n", (unsigned long long)late_);
}

void Live::begin(int rows, Form form) {
    chain_.every_event = probe_ || form == Form::eager;
    chain_.begin();
    form_ = form;
    rows_ = std::clamp(rows, 0, 32);
    if (follows() && plain_[slot()]) form_ = Form::readers;                     // a wait of this width gave up once: the same without waits, and in the engine's order
    unseen_ = true;
    ++count_.passes;
    ++total_;
    index_ = reader_ = 0;
    side_ = count_.side;
    pass_launches_ = 0;
    last_ = given_ = std::chrono::steady_clock::now();
    hash_ = 0;
    beside_.clear();
    current_ = nullptr;
    upto_.clear();
    waiting_.clear();
    held_.clear(), done_.clear();
    next_ = 0;
    const bool wanted = planning() && !plain_[slot()];
    if (wanted)
        for (const auto& p : plans_)                                 // the first launch says whether it is this one
            if (p->form == form_ && p->rows == rows_ && !current_) take(p.get(), 0);
    recording_ = wanted && tried_[slot()] < kPlans && recorded_[slot()] < kRecorded && (!current_ || strayed_[slot()]);
    if (recording_) current_ = nullptr, strayed_[slot()] = false;            // the recorded pass is the plain one
}

void Live::come() {
    tick(Part::engine);
    const std::size_t n = pass_launches_++;
    if (n && chain_.ended(1)) {
        ++count_.idle;
        ++count_.idle_at[std::min<std::size_t>(n / 100, 7)];
        count_.idle_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - given_).count();
    } else if (n >= 8 && chain_.ended(8)) ++count_.shallow;
    last_ = std::chrono::steady_clock::now();                        // the asking is in no part
}

void Live::take(const Planned* plan, std::size_t from) {
    current_ = plan;
    if (!plan) return;
    done_.assign(plan->ops.size(), false);
    std::fill(done_.begin(), done_.begin() + std::ptrdiff_t(std::min(from, done_.size())), true);
    next_ = 0;
}

// Every launch that is kept back goes now, in the order the engine made them, each behind everything.
void Live::flush() {
    if (held_.empty()) return;
    static const Work plain;
    for (auto& h : held_) {
        touched_bindings() = 0;
        const Placed p = chain_.launch(plain, After::issued, Hold::edge, [&](sycl::queue& q, const Link* link) { h.launch(q, link); });
        if (touched_bindings() & ~h.allowed) chain_.doubt();         // another may have passed it by its ranges, and it read more than they say
        ++count_.launches;
        ++(p.hold == Hold::join ? count_.joins : p.edge >= 0 ? count_.edges : count_.lane);
        ++count_.flushed;
        if (h.n < done_.size()) done_[h.n] = true;
    }
    held_.clear();
    beside_.clear();
    beside_.emplace_back();                                          // unknown: nothing is independent of it
    touched_bindings() = 0;                                          // of the launches above; one that the engine makes now starts anew
}

// May launch n, whose ranges are in mine_, go in front of those kept back that the engine made before it?
bool Live::passes(std::size_t n) const {
    return std::all_of(held_.begin(), held_.end(), [&](const Held& h) { return h.n >= n || independent(mine_, h.touches); });
}

// The launches whose place has come behind the one just made.
void Live::release() {
    while (current_ && !held_.empty()) {
        while (next_ < done_.size() && done_[current_->at[next_]]) ++next_;
        if (next_ >= done_.size()) return flush();
        const auto h = std::find_if(held_.begin(), held_.end(), [&](const Held& x) { return x.n == current_->at[next_]; });
        if (h == held_.end()) return;                                // the engine has not made it yet
        const Held now = std::move(*h);
        held_.erase(h);
        mine_ = now.touches;
        allowed_ = now.allowed;
        use_ = now.use;
        if (!passes(now.n)) {                                        // no plan of ours does that; the ranges of this pass are others
            held_.insert(std::upper_bound(held_.begin(), held_.end(), now.n, [](std::size_t a, const Held& b) { return a < b.n; }), now);
            flush();
            current_ = nullptr;
            ++count_.strays;
            return;
        }
        const Work* const known = ready(now.n, now.groups);
        touched_bindings() = 0;                                      // made() looks at this launch's own
        const Placed p = chain_.launch(*known, step_.after, step_.hold, [&](sycl::queue& q, const Link* link) { now.launch(q, link); });
        ++count_.launches, ++count_.moved;
        ++(p.hold == Hold::wait ? count_.waits : p.hold == Hold::join ? count_.joins : p.edge >= 0 ? count_.edges : count_.lane);
        made(p);
    }
}

const Work* Live::follow(const Call& call) {
    const std::size_t n = index_++;
    kept_ = false;
    chain_.next_beside = false;                                      // ready() says when one may
    if (!current_ && !recording_) return nullptr;
    if (probe_) tick(Part::follow);
    use_ = reading() ? LinkUse{} : use_of(call);                     // form readers has no links
    hash_ = mix_call(hash_, call, use_);
    if (probe_) tick(Part::hash);
    if (recording_) {
        upto_.push_back(hash_);
        return nullptr;
    }
    if (n >= current_->upto.size() || current_->upto[n] != hash_) {
        const Planned* const was = current_;
        flush();                                                     // made in front of this launch, which no plan knows yet
        current_ = nullptr;
        for (const auto& p : plans_)                                 // another sequence that began like this one
            if (p->form == form_ && p->rows == rows_ && n < p->upto.size() && p->upto[n] == hash_ && !current_) take(p.get(), n);
        if (!current_) {
            strayed_[slot()] = true;
            ++count_.strays;
            if (log_) std::fprintf(stderr, "native chain: pass %llu (%d rows) leaves its plans at launch %zu, a launch of %llu groups; the plan it followed has %s\n", (unsigned long long)total_, rows_, n,
                                   (unsigned long long)groups_of(call), n < was->launches.size() ? was->launches[n].name : "no more launches");
            return nullptr;
        }
        for (reader_ = 0; reader_ < current_->plan.readers.size() && current_->plan.readers[reader_].behind < current_->place[n];) ++reader_;
    }
    while (next_ < done_.size() && done_[current_->at[next_]]) ++next_;
    const std::size_t k = current_->place[n];
    const bool early = k > next_;                                    // launches that the plan puts in front of it are still to come
    allowed_ = ~0u;
    if (current_->compared[k] || early || !held_.empty()) {
        allowed_ = touches(*current_->ops[n], call, mine_);
        if (probe_) tick(Part::compare);
    }
    const bool copied = call.kind == CapturedOp::Kind::launch && call.count <= Adapted::kParts &&       // adapt() has room for it
                        std::all_of(call.dispatches, call.dispatches + call.count, [](const Dispatch& d) { return d.push_bytes <= Adapted::kConstants; });
    if (early && copied) {
        const bool single = !call.pair && !call.multi;
        held_.push_back({n, adapt(single ? call.kernels[0] : nullptr, call.pair, call.multi, call.dispatches, call.count), mine_, allowed_, groups_of(call), use_});
        kept_ = true;
        return nullptr;
    }
    if (early || !passes(n)) {                                       // it cannot be kept; or it touches what one that is kept back touches
        flush();
        current_ = nullptr;
        ++count_.strays;
        if (log_) std::fprintf(stderr, "native chain: pass %llu (%d rows) may not follow its order at launch %zu\n", (unsigned long long)total_, rows_, n);
        return nullptr;
    }
    return ready(n, groups_of(call));
}

// Launch n goes now, at its place: sets step_ and place_. mine_ and allowed_ are its own where the place is one of those compared.
const Work* Live::ready(std::size_t n, std::uint64_t now) {
    const std::size_t k = place_ = current_->place[n];
    done_[n] = true;
    step_ = k < current_->plan.steps.size() ? current_->plan.steps[k] : Step{};
    chain_.progress(current_->plan.progress);
    chain_.next_beside = k + 1 < current_->plan.steps.size() && current_->plan.steps[k + 1].after == After::frontier;
    if (step_.after == After::frontier) {
        const bool free = current_->compared[k] && !beside_.empty() && std::all_of(beside_.begin(), beside_.end(), [&](const Work& w) { return independent(mine_, w); });
        if (free) ++count_.side;
        else {
            step_.after = After::issued, ++count_.refused;
            if (log_) ++count_.lost[std::string(current_->launches[current_->at[k ? k - 1 : 0]].name) + " | " + current_->launches[n].name];
        }
    }
    const Launch& known = current_->launches[n];
    const std::uint64_t then = current_->groups[n];
    const bool linked = known.signals || known.waits;                // else it gets none: the kernel takes no link, or the plan took it away
    if (!linked && (now == then || !known.shape.groups)) return &known;
    sized_ = Work{};                                                 // what the ledger looks at, no ranges
    sized_.name = known.name;
    if (linked) {                                                    // as the kernel will run in this pass: the counter gets exactly these signals
        sized_.shape = {use_.groups ? use_.groups : use_.signals, use_.threads, use_.slm, use_.registers};
        sized_.signals = use_.signals;
        sized_.waits = known.waits;
        sized_.early_bytes = known.early_bytes ? use_.early_bytes : 0;
        sized_.early_chunk = known.early_chunk;
    } else {
        sized_.shape = known.shape;
        sized_.shape.groups = then ? std::uint32_t(std::min<std::uint64_t>((known.shape.groups * now + then - 1) / then, ~0u)) : 0;
    }
    return &sized_;
}

void Live::made(const Placed& p) {
    if (p.hold == Hold::wait) waiting_.insert(waiting_.end(), {p.target, std::uint32_t(place_)});
    else if (current_->waits[place_]) ++count_.unfit;                // a launch in front of it has grown and leaves the wait no room
    if (touched_bindings() & ~allowed_) chain_.doubt();              // it read a binding that the comparison did not count
    if (p.hold == Hold::join) beside_.clear();                       // everything later is behind it
    else {
        if (step_.after == After::issued) beside_.clear();
        beside_.emplace_back();                                      // not compared: nothing is independent of it
        if (current_->compared[place_]) beside_.back() = mine_;
    }
    const auto& readers = current_->plan.readers;
    while (reader_ < readers.size() && readers[reader_].behind < place_) ++reader_;
    for (; reader_ < readers.size() && readers[reader_].behind == place_; ++reader_, ++count_.readers) chain_.read_ahead(readers[reader_].launch);
}

void Live::end() {
    if (!chain_.open()) return;
    if (probe_) tick(Part::engine);
    flush();
    chain_.end();
    beside_.clear();
    const std::uint64_t bit = std::uint64_t(1) << rows_;
    ran_ = recording_ ? "recorded" : current_ ? name(form_) : planning() && index_ && strayed_[slot()] ? "left" : "edges";
    if (current_) ++count_.width[std::size_t(rows_)][0], count_.width[std::size_t(rows_)][1] += count_.side - side_;
    const bool first = !(seen_ & bit) && !recording_;
    if (first) seen_ |= bit;
    if (log_ && (first || count_.passes >= 256)) {
        log();
        count_ = {};
    }
}

Outcome Live::look() {
    if (!unseen_) return Outcome::good;
    unseen_ = false;
    const Outcome outcome = chain_.look();
    if (probe_) tick(Part::card);
    if (outcome == Outcome::lost) throw std::runtime_error("native chain: a queue of the card failed");
    if (outcome != Outcome::good) {
        ++count_.bad;
        ran_ = "void";
        recording_ = false;
        std::fprintf(stderr, "native chain: pass %llu (%d rows) %s: counted %u of %u\n", (unsigned long long)total_, rows_,
                     outcome == Outcome::missed ? "missed an input" : "is not whole", chain_.arrived(), chain_.issued());
        for (std::size_t w = 0; w + 1 < waiting_.size(); w += 2)
            if (current_ && chain_.missed() && (waiting_[w] | 1u) == chain_.missed()) {
                const std::uint32_t at = waiting_[w + 1];
                std::fprintf(stderr, "  it was the launch at place %u of the plan: %s\n", at, current_->launches[current_->at[at]].name);
                for (const Reader& r : current_->plan.readers)
                    if (r.behind <= at && r.behind + 12 > at) {
                        std::uint64_t bytes = 0;
                        for (const Range& x : r.launch.ranges) bytes += x.bytes;
                        std::fprintf(stderr, "    reader behind launch %u: %.2f MB, %u threads\n", r.behind, double(bytes) * 1e-6, r.launch.shape.groups * r.launch.shape.threads);
                    }
            }
        if (planning() && !testing_ && !plain_[slot()]) {
            plain_[slot()] = true;
            std::fprintf(stderr, "native chain: passes of %d rows run %s from now on\n", rows_, follows() ? "with readers and no waits" : "as edges");
        }
    }
    return outcome;
}

const char* Live::ran() {
    if (chain_.open() || unseen_) throw std::logic_error("native chain: ran() before look()");
    for (int lane = 0; lane < 2; ++lane)
        if (!lanes_.main(lane).ext_oneapi_empty()) {
            ++late_;
            lanes_.main(lane).wait_and_throw();
        }
    return ran_;
}

void Live::recover() {
    if (chain_.finish() == Outcome::lost) throw std::runtime_error("native chain: a queue of the card failed");
    chain_.end();
    held_.clear();                                                   // of a pass that ended by an exception: never made
    current_ = nullptr;
    kept_ = false;
    unseen_ = recording_ = false;
}

void Live::learn(CapturedPass&& pass) {
    if (!recording_) return;
    recording_ = false;
    ++recorded_[slot()];
    for (const auto& known : plans_)
        if (known->form == form_ && known->rows == rows_ && known->upto == upto_) {
            strayed_[slot()] = true;                                 // not the sequence that left the plans: the next pass is recorded again
            return;
        }
    ++tried_[slot()];
    try {
        auto p = std::make_unique<Planned>();
        p->form = form_;
        p->rows = rows_;
        p->pass = std::move(pass);
        for (const CapturedOp& op : p->pass.ops)
            if (op.kind != CapturedOp::Kind::barrier) p->ops.push_back(&op);
        p->upto = std::move(upto_);
        if (p->upto.size() != p->ops.size()) throw std::invalid_argument("it has launches that were not recorded");
        p->launches = shifter_sycl::native::launches(lanes_.main(0), p->pass);
        static const PlanWords no_waits{"readers", "waits"};
        if (registered_planner()) p->plan = registered_planner()(lanes_, p->launches, rows_, reading() ? &no_waits : nullptr, moves());
        if (reading())
            for (const Launch& l : p->launches)
                if (l.signals || l.waits) throw std::invalid_argument(std::string("a launch would wait or signal: ") + l.name);
        for (const CapturedOp* op : p->ops) {
            Call c;
            c.dispatches = op->dispatches.data();
            c.count = op->dispatches.size();
            p->groups.push_back(groups_of(c));
        }
        std::vector<const Work*> works;
        std::vector<std::pair<std::uint32_t, const Work*>> readers;
        for (const auto& l : p->launches) works.push_back(&l);
        for (std::uint32_t n = 0; n < works.size(); ++n) p->at.push_back(n);
        if (!p->plan.order.empty()) {
            if (const auto wrong = check_order(works, p->plan.order); !wrong.empty()) throw std::invalid_argument(wrong);
            p->at = p->plan.order;
            for (std::size_t k = 0; k < works.size(); ++k) works[k] = &p->launches[p->at[k]];
        }
        p->place.assign(works.size(), 0);
        for (std::uint32_t k = 0; k < works.size(); ++k) p->place[p->at[k]] = k;
        for (const auto& r : p->plan.readers) readers.push_back({r.behind, &r.launch});
        if (const auto wrong = check(works, p->plan.steps, readers); !wrong.empty()) throw std::invalid_argument(wrong);
        Ledger ledger(card_of(lanes_.main(0).get_device()), light());        // how the chain will hold them at the recorded sizes
        ledger.progress(p->plan.progress);
        ledger.join();
        for (std::size_t n = 0, r = 0; n < works.size(); ++n) {
            const Step s = n < p->plan.steps.size() ? p->plan.steps[n] : Step{};
            p->waits.push_back(ledger.place(*works[n], s.after, s.hold).hold == Hold::wait);
            for (; r < readers.size() && readers[r].first == n; ++r) ledger.reader(readers[r].second->shape);
        }
        p->compared.assign(works.size(), false);
        for (std::size_t n = 0, first = 0; n < works.size(); ++n) {  // first: the first launch of the row that runs side by side
            const Step s = n < p->plan.steps.size() ? p->plan.steps[n] : Step{};
            if (s.after == After::issued) first = n;
            else for (std::size_t m = first; m <= n; ++m) p->compared[m] = true;
        }
        if (log_) {
            std::map<std::string, int> pairs;
            for (std::size_t n = 1; n < p->plan.steps.size(); ++n)
                if (p->plan.steps[n].after == After::frontier) ++pairs[std::string(works[n - 1]->name) + " | " + works[n]->name];
            std::fprintf(stderr, "native chain: a plan (%s) for %d rows, %zu launches, %zu waits, %zu readers, side by side:\n", name(form_), rows_, p->launches.size(),
                         std::size_t(std::count(p->waits.begin(), p->waits.end(), true)), p->plan.readers.size());
            for (const auto& [name, times] : pairs) std::fprintf(stderr, "    %3d  %s\n", times, name.c_str());
        }
        plans_.push_back(std::move(p));
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "native chain: no plan for this pass of %d rows, it stays with edges: %s\n", rows_, error.what());
    }
}

void Live::rest_behind(const sycl::event& front) {
    if (!chain_.open() && behind_passes_) chain_.read_behind(front, *behind_passes_);
}

void Live::read_behind_passes(const std::byte* at, std::uint32_t blocks, std::uint32_t block_bytes) {
    behind_passes_.reset();
    if (!blocks) return;
    const std::uint32_t each = std::min(block_bytes, 16'000'000u / blocks) / 512 * 512;
    AheadRead read;
    read.threads = 1088, read.limit = std::uint32_t(AheadLimits{}.limit_us * AheadLimits{}.ticks_us);
    read.spans.push_back({at, std::uint64_t(each) * blocks, blocks, block_bytes, 0});
    for (AheadLaunch& r : read_ahead_launches({read}, lanes_.sink())) behind_passes_ = std::move(r.launch);
}

void Live::freeing(const void* at, std::uint64_t bytes) {
    if (chain_.open()) flush();                                      // one that is kept back may use it
    chain_.quiet();
    const Range gone{static_cast<const std::byte*>(at), bytes};
    const auto touches = [&](const Launch& l) { return std::any_of(l.ranges.begin(), l.ranges.end(), [&](const Range& x) { return overlap(x, gone); }); };
    if (behind_passes_ && touches(*behind_passes_)) behind_passes_.reset();
    std::erase_if(plans_, [&](const auto& p) {
        const bool reads = std::any_of(p->plan.readers.begin(), p->plan.readers.end(), [&](const Reader& r) {
            return std::any_of(r.launch.ranges.begin(), r.launch.ranges.end(), [&](const Range& x) { return overlap(x, gone); });
        });
        if (reads) {
            if (current_ == p.get()) current_ = nullptr;
            tried_[slot(p->form, p->rows)] = recorded_[slot(p->form, p->rows)] = 0;   // other memory, a new plan
        }
        return reads;
    });
}

void Live::log() const {
    const auto n = [](std::uint64_t v) { return (unsigned long long)v; };
    const Count& c = count_;
    std::fprintf(stderr, "native chain: %llu passes (the last of %d rows), %llu launches: held by wait %llu, edge %llu, join %llu, lane %llu; "
                         "waits that lost their room %llu; side by side %llu (refused %llu); readers %llu; asides %llu; passes off the plan %llu, void %llu; "
                         "made later than the engine did %llu, of them without their place %llu\n",
                 n(c.passes), rows_, n(c.launches), n(c.waits), n(c.edges), n(c.joins), n(c.lane), n(c.unfit), n(c.side), n(c.refused), n(c.readers), n(c.asides), n(c.strays), n(c.bad),
                 n(c.moved + c.flushed), n(c.flushed));
    for (std::size_t r = 0; r < c.width.size(); ++r)
        if (c.width[r][0]) std::fprintf(stderr, "    %zu rows: %llu passes on a plan, %.1f side by side a pass\n", r, n(c.width[r][0]), double(c.width[r][1]) / double(c.width[r][0]));
    if (probe_ && c.passes && c.launches) {
        static constexpr const char* kParts[] = {"engine", "follow", "hash", "compare", "ledger", "submit", "event", "made", "card"};
        std::string line;
        double all = 0;
        for (std::size_t i = 0; i < c.us.size(); ++i) {
            char text[64];
            std::snprintf(text, sizeof text, " %s %.0f", kParts[i], c.us[i] / double(c.passes));
            line += text, all += c.us[i];
        }
        std::fprintf(stderr, "    host, us a pass:%s, all %.0f\n    the card had ended all at %.1f launches a pass (at most %.0f us), all but the last seven at %.1f; the first by hundreds of the pass:",
                     line.c_str(), all / double(c.passes), double(c.idle) / double(c.passes), c.idle_us / double(c.passes), double(c.shallow) / double(c.passes));
        for (const auto v : c.idle_at) std::fprintf(stderr, " %.1f", double(v) / double(c.passes));
        std::fprintf(stderr, "\n");
    }
    for (const auto& [name, times] : c.lost) std::fprintf(stderr, "    refused %llu  %s\n", n(times), name.c_str());
}

}  // namespace shifter_sycl::native
