#pragma once
// The chain of a running engine: the launches of a pass go to it as the engine makes them. One belongs to the queue of one card, with everything it knows:
// lanes, plans, the outcome of the last pass.
//   SHIFTER_NATIVE_CHAIN=edges      passes on two lanes, every launch behind the one in front of it (unset or off: the engine's queue alone)
//   SHIFTER_NATIVE_CHAIN=plan       the first pass of a width runs as edges and is recorded; behind it the registered planner (captured.h) plans it, and
//                                   later passes with the same sequence of launches follow the plan
//   SHIFTER_NATIVE_CHAIN=readers    as plan, with launches side by side and weight readers and no kernel that waits, whatever SHIFTER_NATIVE_PLAN_ON says
//   SHIFTER_NATIVE_CHAIN=eager      measurement: readers, but the event of every launch is asked for also with SHIFTER_NATIVE_CHAIN_LIGHT=1 (chain.h)
//   SHIFTER_NATIVE_CHAIN=moved      as plan, by the same switches, and launches may pass each other where their ranges allow it (pass/planner.h: order_pass)
//   SHIFTER_NATIVE_CHAIN_LOG=1      a line to stderr for the first pass of a width, and after every 256 passes
//   SHIFTER_NATIVE_CHAIN_LOG=2      also the host's time a launch by part, and how often the card had nothing left to do when a launch came (asks the
//                                   driver twice a launch: measurement only)
//   tests: SHIFTER_NATIVE_CHAIN_MISS=n: about one wait in n gives up. SHIFTER_NATIVE_CHAIN_BOUND_US=n: the longest wait, 0 to 50
//
// The caller says the form of every pass and may change it from one to the next (the engine takes a list, SHIFTER_NATIVE_CHAIN=off,plan, in turn). Every form has its
// own plans, and a void pass takes only its own form and width off the plan.
//
//   live.begin(rows, Live::Form::plan);            // behind what is on the engine's queue
//   live.launch(call, submit) ...                  // submit(queue, link): one launch
//   live.aside([&] { ... });                       // work that must be on the engine's queue: behind everything, and everything later behind it
//   live.end();                                    // the engine's queue is behind the whole pass
//   if (live.look() != Outcome::good) { live.recover(); ... }      // before any result of the pass is used
//   else if (live.recording()) live.learn(captured pass);
//
// A plan names launches by their place. It holds for a pass as long as every launch so far is the same as in the recorded one: kernels, size of the
// constants, whether the kernel can signal and wait. How many groups it has may differ, some grow with the text: the ledger gets the count of this pass, so
// targets are always what the kernels add, and a wait that no longer has room becomes an edge (the log counts them).
// Addresses may differ (cache rows, halves that take turns), so launches that the plan lets run side by side are compared again with the ranges of this
// pass, and the later one goes behind if they touch. Readers read memory that no launch of the pass writes, and
// write nothing. A reader ends by itself (stream_ahead.cpp: bounded loads and clocks) and may outlast its pass: quiet() waits for it in front of any
// submission outside a chain, freeing() before its memory goes, recover() after a void pass, ~Lanes at the end. When a sequence leaves every known plan, the rest of the pass runs as edges.
// After a void pass of form plan or moved its width goes on as form readers, after a void pass of any other form as edges, for good.
#include "../../captured_pass.h"
#include "captured.h"

#include <chrono>
#include <map>
#include <string>
#include <string_view>

namespace shifter_sycl::native {

struct Call {                                       // a launch as the engine makes it, before it is made
    CapturedOp::Kind kind = CapturedOp::Kind::launch;
    const shifter_sycl::Kernel* kernels = nullptr;  // of every dispatch
    FusedPair pair = nullptr;
    MultiKernel multi = nullptr;
    const Dispatch* dispatches = nullptr;
    std::size_t count = 0;
    const void* source = nullptr;                   // copy, fill
    void* destination = nullptr;
    std::uint64_t bytes = 0;
};

class Live {
public:
    enum class Form : std::uint8_t { edges, plan, readers, eager, moved };       // moved: a plan in which launches may pass each other
    static Form form(std::string_view word);                         // throws std::invalid_argument for a word it does not know

    static const char* name(Form form);

    explicit Live(const sycl::queue& engine);
    ~Live();
    void begin(int rows, Form form);
    void end();
    bool open() const { return chain_.open(); }
    bool planning() const { return form_ != Form::edges; }            // every launch must then be a Call of its own
    bool reading() const { return form_ == Form::readers || form_ == Form::eager; }
    bool recording() const { return recording_; }                    // this pass is wanted as a CapturedPass

    template <class Submit> void launch(const Call& call, const Submit& submit) {
        static const Work plain;                                     // nothing known: behind everything
        if (probe_) come();
        const Work* const known = planning() ? follow(call) : nullptr;       // also says whether the next may run beside it
        if (!planning()) chain_.next_beside = false;
        if (kept_) { kept_ = false; return; }                         // its place in the plan is behind launches still to come: release() makes it
        if (probe_) tick(Part::follow);
        const auto timed = [&](sycl::queue& q, const Link* link) {
            if (probe_) tick(Part::chain);
            submit(q, link);
            if (probe_) tick(Part::submit);
        };
        const Placed p = known ? chain_.launch(*known, step_.after, step_.hold, timed) : chain_.launch(plain, After::issued, Hold::edge, timed);
        if (probe_) tick(Part::event), given_ = last_;
        ++count_.launches;
        ++(p.hold == Hold::wait ? count_.waits : p.hold == Hold::join ? count_.joins : p.edge >= 0 ? count_.edges : count_.lane);
        if (known) made(p);
        if (!held_.empty()) release();
        if (probe_) tick(Part::made);
    }
    template <class Do> void aside(const Do& work) {
        flush();
        chain_.end();
        beside_.clear();
        ++count_.asides;
        work();                                                      // if it throws, the chain stays closed
        chain_.begin();
    }

    std::array<std::optional<sycl::event>, 2> newest() { return chain_.newest(); }
    // Of the last pass; good when there was none since the last look. Throws after an error of the card.
    Outcome look();
    // After look(): what the last pass was from its first launch to its last: the name of its form, recorded, void, or left (it left its plans on the way).
    // Both main lanes are empty when it returns (it waits, and counts how often it had to), so the next pass may have another form.
    const char* ran();
    void recover();                                                  // drains every lane and makes the chain ready
    void learn(CapturedPass&& pass);                                 // plans the recorded pass; what cannot be planned stays with edges
    void quiet() { chain_.quiet(); }                                 // before memory that a reader may read is written
    void freeing(const void* at, std::uint64_t bytes);               // the same before it is freed; plans that read it ahead are dropped
    bool drain() { return lanes_.drain(); }
    // Weights read while the card waits for the host: behind `front`, the end of a pass, those that the owner of the next work named (no blocks: none).
    // The same for the first projection of a pass, behind the draft in front of it, gained nothing (2026-12-30).
    void rest_behind(const sycl::event& front);
    void read_behind_passes(const std::byte* at, std::uint32_t blocks, std::uint32_t block_bytes);

private:
    struct Planned {
        Form form = Form::plan;
        int rows = 0;
        CapturedPass pass;                                           // the launches point into it
        std::vector<const CapturedOp*> ops;                          // of every launch
        std::vector<Launch> launches;
        Plan plan;
        std::vector<std::uint64_t> upto;                             // the hash of the launches 0 .. n
        std::vector<std::uint64_t> groups;                           // of every launch as it was recorded, all dispatches; copies: 0
        std::vector<std::uint32_t> at, place;                        // the launch at every place of the plan, the place of every launch. All else here counts
                                                                     // by launch, as the engine makes them; plan.steps, readers, compared and waits by place
        std::vector<bool> compared;                                  // the launch at place k may run beside another
        std::vector<bool> waits;                                     // the launch at place k waits in its kernel, at the recorded sizes
    };
    struct Count { std::uint64_t passes = 0, launches = 0, waits = 0, edges = 0, joins = 0, lane = 0, asides = 0, side = 0, refused = 0, readers = 0, moved = 0, flushed = 0, strays = 0, bad = 0, unfit = 0;
        std::array<std::array<std::uint64_t, 2>, 33> width{};        // of every width: passes that ended on a plan, launches side by side in them
        std::array<double, 9> us{};                                  // by Part, all passes
        std::uint64_t idle = 0, shallow = 0;                         // launches that came when the card had ended all, all but the last seven
        double idle_us = 0;                                          // at most this long was it idle in front of them
        std::array<std::uint64_t, 8> idle_at{};                      // the same launches by their place in the pass, a hundred a box
        std::map<std::string, std::uint64_t> lost;                   // the pairs that were refused (with the log on)
    };

    // The host's time: outside the chain between two launches; follow() without the next two; the hash; the comparison of ranges; the ledger and the
    // edge; the kernel's own submission; its event; made(); and from the last launch until the outcome is known.
    enum class Part : std::uint8_t { engine, follow, hash, compare, chain, submit, event, made, card };
    void tick(Part part) {
        const auto now = std::chrono::steady_clock::now();
        count_.us[std::size_t(part)] += std::chrono::duration<double, std::micro>(now - last_).count();
        last_ = now;
    }
    void come();                                                     // a launch comes: is the card still busy?
    const Work* follow(const Call& call);                            // null: no plan for it. Sets step_
    void made(const Placed& p);
    // Form::moved: a launch whose place is behind some that are still to come is kept back on the host, with a copy of its arguments, and made when its
    // turn comes. A launch goes in front of one kept back only if the two are independent by the ranges of THIS pass; else, and wherever the engine leaves
    // the chain, all that is kept back goes first, in the engine's order.
    struct Held { std::size_t n; Launch launch; Work touches; std::uint32_t allowed; std::uint64_t groups; LinkUse use; };
    bool moves() const { return form_ == Form::moved; }
    bool follows() const { return form_ == Form::plan || moves(); }  // the plan by the switches of the environment, waits and all
    void take(const Planned* plan, std::size_t from);                // the launches in front of `from` are made
    const Work* ready(std::size_t n, std::uint64_t groups);
    bool passes(std::size_t n) const;
    void release();
    void flush();
    void log() const;

    static constexpr std::size_t kPlans = 4;                         // of a width; more sequences than that are not planned
    static constexpr std::size_t kRecorded = 32;                     // of a width: passes recorded for them. One that turns out to be known costs no plan
    static constexpr std::size_t kWidths = 33, kForms = std::size_t(Form::moved) + 1;
    static std::size_t slot(Form form, int rows) { return std::size_t(form) * kWidths + std::size_t(rows); }
    std::size_t slot() const { return slot(form_, rows_); }

    Lanes lanes_;
    Chain chain_;
    Form form_ = Form::edges;                                        // of this pass
    const char* ran_ = "none";
    std::uint64_t late_ = 0;                                         // passes behind which ran() found a lane busy
    std::chrono::steady_clock::time_point last_{}, given_{};         // of the probe: the last tick; when the last launch had been handed over
    bool probe_ = false, log_ = false, testing_ = false, unseen_ = false, recording_ = false;
    int rows_ = 0;
    std::vector<std::unique_ptr<Planned>> plans_;
    std::optional<Launch> behind_passes_;                            // read_behind_passes
    std::array<std::uint8_t, kForms * kWidths> tried_{};                  // by slot(): plans made for a width, also those that failed
    std::array<std::uint8_t, kForms * kWidths> recorded_{};               // by slot(): passes recorded
    const Planned* current_ = nullptr;
    std::size_t pass_launches_ = 0;
    std::uint64_t side_ = 0;                                         // of count_.side: before this pass
    std::size_t index_ = 0, reader_ = 0;                             // the next launch, the next reader
    std::vector<Held> held_;                                         // in the engine's order
    std::vector<bool> done_;                                         // of current_, by launch: made
    std::size_t next_ = 0, place_ = 0;                               // the first place that is not made; that of the launch being made
    bool kept_ = false;                                              // the launch that came was put into held_
    std::uint64_t hash_ = 0;
    Step step_;
    LinkUse use_;                                                    // of the launch being made: what it does with a link in this pass
    Work sized_;                                                     // the launch being made, where its group count is not the recorded one
    Work mine_;                                                      // what the launch being made touches, where that is compared
    std::uint32_t allowed_ = ~0u;                                    // the bindings it was compared with
    std::vector<Work> beside_;                                       // the launches that the next one may run beside
    std::vector<std::uint64_t> upto_;                                // Planned::upto of the pass that is recorded
    std::vector<std::uint32_t> waiting_;                             // Link::target and place of the launches that wait in this pass, two words each
    std::array<bool, kForms * kWidths> strayed_{};                        // by slot(): a pass left every plan: the next ones are recorded until its sequence is planned
    std::array<bool, kForms * kWidths> plain_{};                          // by slot(): widths that had a void pass
    std::uint64_t seen_ = 0;                                         // bit r: a pass of r rows was logged
    std::uint64_t total_ = 0;
    Count count_;                                                    // since the last line
};

}  // namespace shifter_sycl::native
