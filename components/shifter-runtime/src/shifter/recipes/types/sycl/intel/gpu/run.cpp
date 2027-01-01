// Submission: the order of the two lanes against each other, and recorded work as launches of an in-order queue.
#include "copies.h"
#include "work.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

namespace shifter_sycl::gpu {
namespace syclex = sycl::ext::oneapi::experimental;
namespace {

constexpr std::uint64_t kSideCopy = 1 << 20;                        // copies out of host memory from this size on run beside the kernels
constexpr std::uint64_t kSmallCopy = 16384;                         // copies of the copy lane up to this size are gathered into one kernel
constexpr std::uint32_t kGraphLaunches = 4;                         // recordings with fewer launches are not worth a graph

using native::Call;
using native::Live;
using Link = chain::Link;

bool on_host(const void* pointer, const sycl::queue& queue) { return sycl::get_pointer_type(pointer, queue.get_context()) == sycl::usm::alloc::host; }

bool launches(const Op& op) { return op.kind == Op::Kind::launch; }

Call transfer_call(CapturedOp::Kind kind, void* to, const void* from, std::uint64_t bytes) {
    Call call;
    call.kind = kind;
    call.destination = to;
    call.source = from;
    call.bytes = bytes;
    return call;
}

// Recorded work on the compute lane. `graph`: it is being captured into a command graph, which orders all its launches.
class ComputeRun {
public:
    ComputeRun(Gpu::Native& gpu, bool graph)
        : gpu_(gpu), queue_(gpu.compute.queue), graph_(graph), live_(!graph && gpu.live && gpu.live->open() ? gpu.live.get() : nullptr),
          clock_(graph || live_ ? nullptr : gpu.clock.get()) {}

    void run(Recording::Work& work) {
        for (std::size_t at = 0; at < work.ops.size();) {
            const Op& op = work.ops[at];
            auto* const capture = graph_ ? nullptr : gpu_.capture.get();
            if (capture) capture->start(queue_);
            recorder_ = capture ? capture : live_ && live_->recording() ? gpu_.live_recorder.get() : nullptr;
            if (cut_here(op)) { ++at; continue; }
            // copies into slot banks wait for each other; whatever could depend on them launches them
            LaneWrite lane;
            const bool converts = op.kind == Op::Kind::copy && gpu_.banks.converts(op.to, op.from, op.bytes, lane);
            if (!lane_copies_.empty() && !converts && (op.kind != Op::Kind::copy || gpu_.banks.touches(op.to, op.from))) flush_lane_copies();
            if (converts) {
                if (recorder_) recorder_->other("lane copy");
                lane_copies_.add(op.to, op.from, op.bytes, lane);
                ++at;
                continue;
            }
            at += one(work, at);
        }
        if (!lane_copies_.empty()) flush_lane_copies();
        if (!graph_) join_side();
    }

private:
    // The op at `at`, or the group that begins there; how many ops that was.
    std::size_t one(Recording::Work& work, std::size_t at) {
        const Op& op = work.ops[at];
        switch (op.kind) {
        case Op::Kind::order:
            if (!graph_) join_side();
            if (recorder_) recorder_->order();
            return 1;
        case Op::Kind::launch: {
            std::size_t end = at + 1;
            while (end < work.ops.size() && launches(work.ops[end])) ++end;
            if (!cut_group(work, at, end)) group(work, at, end);
            return end - at;
        }
        case Op::Kind::counted: counted(work, op); return 1;
        case Op::Kind::copy: return copy(work, at);
        case Op::Kind::fill:
            if (recorder_) recorder_->transfer(CapturedOp::Kind::fill, op.to, nullptr, op.bytes, op.word, "fill");
            label_ = "fill";
            submit(transfer_call(CapturedOp::Kind::fill, op.to, nullptr, op.bytes), [&](sycl::queue& q, const Link*) {
                if (graph_) q.fill(reinterpret_cast<std::uint32_t*>(op.to), op.word, op.bytes / 4);
                else fill_by_kernel(q, op.to, op.bytes, op.word);
            });
            return 1;
        case Op::Kind::write:
            if (recorder_)      // the data goes with the pass: the recording may be cleared before the pass is run again
                recorder_->transfer(CapturedOp::Kind::copy, op.to, recorder_->pass.keep(op.from, op.bytes), op.bytes, 0, "update");
            label_ = "write";
            submit(transfer_call(CapturedOp::Kind::copy, op.to, op.from, op.bytes), [&](sycl::queue& q, const Link*) { plain_copy(q, op); });
            return 1;
        case Op::Kind::play: play(*op.part); return 1;
        }
        return 1;
    }

    // One launch: through the open chain, which picks the lane, or on the queue itself.
    template<class Submit> void submit(const Call& call, const Submit& make) {
        if (live_) return live_->launch(call, make);
        if (!clock_) return make(queue_, nullptr);
        if (!clock_->follows()) return make(queue_, nullptr), clock_->skip();
        const double from = RoundClock::now();
        make(queue_, nullptr);
        clock_->launch(queue_, from, label_);
    }
    // What the chain cannot take runs behind all and in front of all.
    template<class Do> void aside(const Do& work) { if (live_) live_->aside(work); else work(); }
    void flush_lane_copies() { aside([&] { lane_copies_.launch(queue_); }); }

    void join_side() {
        gpu_.side_after.reset();
        if (gpu_.side_running.empty()) return;
        queue_.ext_oneapi_submit_barrier(gpu_.side_running);
        gpu_.side_running.clear();
    }

    void plain_copy(sycl::queue& queue, const Op& op) {
        if (graph_) queue.memcpy(op.to, op.from, op.bytes);
        else copy_by_kernel(queue, op.to, op.from, op.bytes);
    }

    std::size_t copy(Recording::Work& work, std::size_t at) {
        const Op& op = work.ops[at];
        const auto back = gpu_.banks.converts_back(op.to, op.from, op.bytes);
        if (recorder_) {
            if (back) recorder_->other("lane copy");
            else recorder_->transfer(CapturedOp::Kind::copy, op.to, op.from, op.bytes, 0, "copy");
        }
        if (back) {
            aside([&] { copy_rows_back(queue_, op.to, op.from, op.bytes, back); });
            return 1;
        }
        const bool planned = live_ && live_->planning();            // a plan counts single copies
        if (!graph_ && !gpu_.capture && !planned && lane_copies_.empty()) {
            std::array<CopyItem, kBatch> items;
            std::size_t count = 0;
            for (std::size_t next = at; next < work.ops.size() && count < kBatch; ++next) {
                const auto& other = work.ops[next];
                const CopyItem item{other.to, other.from, other.bytes};
                LaneWrite lane;
                if (other.kind != Op::Kind::copy || !batchable(item) || gpu_.banks.converts(item.to, item.from, item.bytes, lane) ||
                    gpu_.banks.converts_back(item.to, item.from, item.bytes))
                    break;
                items[count++] = item;
            }
            if (count >= 2) {
                if (live_) live_->launch({}, [&](sycl::queue& q, const Link*) { copy_batch(q, items.data(), count); });
                else copy_batch(queue_, items.data(), count);
                return count;
            }
        }
        label_ = "copy";
        if (!graph_ && !live_ && op.bytes >= kSideCopy && on_host(op.from, queue_)) {
            if (!gpu_.side_after) gpu_.side_after = queue_.ext_oneapi_submit_barrier();
            gpu_.side_running.push_back(gpu_.side.memcpy(op.to, op.from, op.bytes, *gpu_.side_after));
        } else {
            submit(transfer_call(CapturedOp::Kind::copy, op.to, op.from, op.bytes), [&](sycl::queue& q, const Link*) { plain_copy(q, op); });
        }
        return 1;
    }

    void counted(const Recording::Work& work, const Op& op) {
        if (graph_) throw std::logic_error("a launch counted on the card cannot be part of a graph");
        if (live_) throw std::logic_error("a launch counted on the card cannot be part of a chained pass");
        auto dispatch = work.dispatch(op);
        const Op* const ops[] = {&op};
        if (device_indirect().contains(op.kernel)) {                // the kernel reads the counts: the host must not stall, or uploads fall behind
            dispatch.indirect = reinterpret_cast<const std::uint32_t*>(op.from);
            touched_bindings() = 0;
            op.kernel(queue_, dispatch);
            if (recorder_) recorder_->launch(ops, &dispatch, 1, touched_bindings(), op.kernel, nullptr, nullptr);
            return;
        }
        if (recorder_) recorder_->other("indirect launch with counts read by the host");
        std::array<std::uint32_t, 3> counts{};
        queue_.memcpy(counts.data(), op.from, sizeof(counts)).wait();
        dispatch.groups = {counts[0], counts[1], counts[2]};
        if (counts[0] && counts[1] && counts[2]) op.kernel(queue_, dispatch);
    }

    // Launches that do not depend on each other, as fewer kernels where their files offer one (kernel.h: fused launches).
    void group(const Recording::Work& work, std::size_t first, std::size_t end) {
        std::vector<const Op*> ops;
        std::vector<Dispatch> dispatches;
        for (std::size_t k = first; k < end; ++k) {
            ops.push_back(&work.ops[k]);
            dispatches.push_back(work.dispatch(work.ops[k]));
        }
        if (ops.size() == 2)
            for (const std::size_t a : {std::size_t(0), std::size_t(1)}) {
                const auto found = fused_pairs().find({ops[a]->kernel, ops[1 - a]->kernel});
                if (found == fused_pairs().end()) continue;
                const Op* const both[] = {ops[a], ops[1 - a]};
                Dispatch pair[] = {dispatches[a], dispatches[1 - a]};
                return together(both, pair, 2, found->second, nullptr);
            }
        std::vector<bool> done(ops.size(), false);
        for (std::size_t i = 0; i < ops.size(); ++i) {              // those of one kernel: one launch for up to four
            if (done[i]) continue;
            std::vector<const Op*> same;
            std::vector<Dispatch> theirs;
            for (std::size_t j = i; j < ops.size(); ++j)
                if (!done[j] && ops[j]->kernel == ops[i]->kernel) { same.push_back(ops[j]); theirs.push_back(dispatches[j]); done[j] = true; }
            const auto multi = multi_kernels().find(ops[i]->kernel);
            for (std::size_t at = 0; at < same.size();) {
                const std::size_t count = multi == multi_kernels().end() ? 1 : std::min<std::size_t>(4, same.size() - at);
                together(same.data() + at, theirs.data() + at, count, nullptr, count >= 2 ? multi->second : nullptr);
                at += count;
            }
        }
    }

    // One launch for `count` recorded ones: by `pair`, by `multi`, or the kernel of the only one.
    void together(const Op* const* ops, Dispatch* dispatches, std::size_t count, FusedPair pair, MultiKernel multi) {
        std::array<Kernel, 4> kernels{};
        for (std::size_t k = 0; k < count; ++k) kernels[k] = ops[k]->kernel;
        if (recorder_) recorder_->before(queue_, dispatches, kernels.data(), count);
        if (clock_) label_ = ops[0]->entry->label;
        const auto set_link = [&](const Link* link) { for (std::size_t k = 0; k < count; ++k) dispatches[k].link = link; };
        touched_bindings() = 0;
        try {
            submit({CapturedOp::Kind::launch, kernels.data(), pair, multi, dispatches, count}, [&](sycl::queue& q, const Link* link) {
                set_link(link);
                if (pair) pair(q, dispatches[0], dispatches[1]);
                else if (multi) multi(q, dispatches, count);
                else kernels[0](q, dispatches[0]);
            });
        } catch (const sycl::exception& error) {                    // the queue's own message does not name the kernel
            const auto& g = dispatches[0].groups;
            throw std::runtime_error("launch of " + ops[0]->entry->label + " " + std::to_string(g.x) + "x" + std::to_string(g.y) + "x" + std::to_string(g.z) +
                                     " failed: " + error.what());
        }
        set_link(nullptr);
        if (recorder_) recorder_->launch(ops, dispatches, count, touched_bindings(), pair ? nullptr : kernels[0], pair, multi);
    }

    void play(Recording::Work& part) {
        if (graph_) throw std::logic_error("a recording inside a graph cannot play another");
        join_side();                                                // a graph has its own order inside
        if (gpu_.capture || live_ || (clock_ && RoundClock::first() > 60)) return ComputeRun(gpu_, false).run(part);     // launch by launch
        const bool wanted = !part.no_graph && part.played >= 1 && part.launches >= kGraphLaunches;
        ++part.played;
        if (wanted && !part.graph) {
            syclex::command_graph<syclex::graph_state::modifiable> graph(queue_.get_context(), queue_.get_device());
            graph.begin_recording(queue_);
            try {
                ComputeRun(gpu_, true).run(part);
            } catch (const std::exception&) { part.no_graph = true; }       // it runs launch by launch from now on
            graph.end_recording(queue_);
            if (!part.no_graph) try {
                part.graph.emplace(graph.finalize());
            } catch (const std::exception&) { part.no_graph = true; }
        }
        label_ = "graph";
        if (part.graph) submit({}, [&](sycl::queue& q, const Link*) { q.ext_oneapi_graph(*part.graph); });
        else ComputeRun(gpu_, false).run(part);
    }

    // ---- the test of unfinished passes (Gpu::cut) ----
    bool cutting() const { return gpu_.cut.on && !graph_; }
    void count_as_missed() { if (!gpu_.chain_paused) gpu_.chain_missed = true; }
    bool cut_here(const Op& op) {
        if (!cutting() || gpu_.cut.left != 0 || gpu_.cut.what == 2 || op.kind == Op::Kind::order) return false;
        if (gpu_.cut.what == 1) count_as_missed();
        return true;
    }
    bool cut_group(const Recording::Work& work, std::size_t first, std::size_t end) {
        auto& cut = gpu_.cut;
        if (!cutting()) return false;
        const bool out = cut.what == 2 && cut.left == 0;            // the one group that is left out
        if (out) {
            cut.left = -1;
            count_as_missed();
        }
        if (cut.left > 0) --cut.left;
        for (std::size_t k = first; k < end; ++k) cut.names += (k > first ? "+" : "") + work.ops[k].entry->label;
        cut.names += '\n';
        return out;
    }

    Gpu::Native& gpu_;
    sycl::queue& queue_;
    const bool graph_;
    Live* const live_;
    RoundClock* const clock_;
    PassRecorder* recorder_ = nullptr;
    LaneCopies lane_copies_;
    std::string label_;
};

// Copies on the copy lane. The events in `after` go with the first copy: a barrier across queues in front of the copy engine kept it in step with the
// compute queue (40 layers of uploads: 90.8 ms against 56.9 ms). Returns the small copies, which the compute queue takes.
std::vector<SmallCopy> run_copies(Gpu::Native& gpu, const Recording::Work& work, std::vector<sycl::event> after) {
    auto& queue = gpu.copies.queue;
    LaneCopies lane_copies;
    std::vector<SmallCopy> small;
    const auto wait_first = [&] {
        if (!after.empty()) queue.ext_oneapi_submit_barrier(after);
        after.clear();
    };
    if (gpu.capture) gpu.capture->copy_lane_ops += work.ops.size();
    for (const Op& op : work.ops) {
        if (op.kind != Op::Kind::copy && op.kind != Op::Kind::order) throw std::logic_error("the copy lane takes copies only");
        LaneWrite lane;
        const bool copies = op.kind == Op::Kind::copy;
        const bool converts = copies && gpu.banks.converts(op.to, op.from, op.bytes, lane);
        if (!copies || converts) wait_first();
        if (!lane_copies.empty() && !converts && (!copies || gpu.banks.touches(op.to, op.from))) {
            wait_first();
            lane_copies.launch(queue);
        }
        if (!copies) continue;
        if (converts) {
            lane_copies.add(op.to, op.from, op.bytes, lane);
        } else if (const auto back = gpu.banks.converts_back(op.to, op.from, op.bytes)) {
            wait_first();
            copy_rows_back(queue, op.to, op.from, op.bytes, back);
        } else if (op.bytes <= kSmallCopy && on_host(op.from, queue)) {
            small.push_back({op.from, op.to, op.bytes});
        } else {
            queue.memcpy(op.to, op.from, op.bytes, after);
            after.clear();
        }
    }
    if (!lane_copies.empty()) lane_copies.launch(queue);
    wait_first();                                                   // what follows is behind them too
    return small;
}

// The events a submission waits for; false while nothing raises the value yet.
bool resolve(const Point& point, std::vector<sycl::event>& after) {
    after.clear();
    if (!point.line || !point.value) return true;
    auto& line = point.line->state();
    const std::lock_guard lock(line.mutex);
    line.look();
    if (line.value >= point.value) return true;
    const auto found = std::find_if(line.coming.begin(), line.coming.end(), [&](const auto& each) { return each.first >= point.value; });
    if (found == line.coming.end()) return false;
    after.push_back(found->second.first);
    if (found->second.second) after.push_back(*found->second.second);
    return true;
}

}  // namespace

// ---- completion -----------------------------------------------------------------------------------------------------

Done::Done() : state_(std::make_unique<State>()) {}
Done::~Done() = default;
void Done::reset() {
    const std::lock_guard lock(state_->mutex);
    state_->ended.reset();
    state_->failed = nullptr;
    state_->reached = false;
}
bool Done::ready() {
    std::optional<Ended> ended;
    {
        const std::lock_guard lock(state_->mutex);
        if (state_->reached) return true;
        ended = state_->ended;
    }
    if (!ended || !ended->complete()) return false;
    const std::lock_guard lock(state_->mutex);
    return state_->reached = true;
}
void Done::wait() {
    for (;;) {
        std::optional<Ended> ended;
        {
            const std::lock_guard lock(state_->mutex);
            if (state_->failed) std::rethrow_exception(state_->failed);
            if (state_->reached) return;
            ended = state_->ended;
        }
        if (ended) {
            ended->wait();
            const std::lock_guard lock(state_->mutex);
            state_->reached = true;
            return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));     // another thread raises what the submission waits for
    }
}

void Timeline::State::look() {
    for (; !coming.empty() && coming.front().second.complete(); coming.pop_front()) value = std::max(value, coming.front().first);
}
Timeline::Timeline() : state_(std::make_unique<State>()) {}
Timeline::~Timeline() = default;
void Timeline::wait(std::uint64_t target) {
    auto& line = *state_;
    std::unique_lock lock(line.mutex);
    for (;;) {
        line.look();
        if (line.value >= target) return;
        const auto found = std::find_if(line.coming.begin(), line.coming.end(), [&](const auto& each) { return each.first >= target; });
        if (found != line.coming.end()) {
            auto ended = found->second;
            lock.unlock();
            ended.wait();
            lock.lock();
            line.value = std::max(line.value, target);
            return;
        }
        line.changed.wait_for(lock, std::chrono::microseconds(200));
    }
}

// ---- submission -----------------------------------------------------------------------------------------------------

std::optional<sycl::event> Gpu::Native::gather(const std::vector<SmallCopy>& small, const std::vector<sycl::event>& after) {
    if (small.empty()) return std::nullopt;
    // The copy engine takes about 3.7 us for each copy whatever its size, and a layer of experts has some 290 of 1 to 4 KiB (the scales). The
    // submission's end carries this kernel's event as its second, so the copy lane never waits for the compute queue.
    std::optional<sycl::event> last;
    const std::lock_guard lock(compute.mutex);
    for (std::size_t first = 0; first < small.size(); first += kEntries) {
        const std::size_t count = std::min(kEntries, small.size() - first), slot = next_table++ % kTables;
        if (table_busy[slot]) table_busy[slot]->wait();             // kTables submissions back
        auto*& table = tables[slot];
        if (!table && !(table = static_cast<GatherEntry*>(sycl::malloc_host(kEntries * sizeof(GatherEntry), card.context)))) throw std::bad_alloc();
        for (std::size_t i = 0; i < count; ++i) {
            const auto& copy = small[first + i];
            table[i] = {reinterpret_cast<std::uint64_t>(copy.from), reinterpret_cast<std::uint64_t>(copy.to), std::uint32_t(copy.bytes), 0};
        }
        table_busy[slot] = last = copy_table(compute.queue, table, count, after);
    }
    return last;
}

void Gpu::Native::execute(Lane which, const Submission& submission, const std::vector<sycl::event>& after) {
    auto& queue = lane(which).queue;
    const bool on_compute = which == Lane::compute;
    std::optional<sycl::event> gathered;
    bool chained = false, passed = false;
    if (on_compute) {
        chained = live && live->open();
        if (live && !chained) live->quiet();                        // what follows a pass may write what its last reader reads
        if (!after.empty()) {
            const auto wait = [&] { queue.ext_oneapi_submit_barrier(after); };
            if (chained) live->aside(wait); else wait();
        }
        if (RoundClock::wanted() && !clock) clock = std::make_unique<RoundClock>();
        if (submission.work) {
            const double from = clock && !chained ? RoundClock::now() : 0;
            ComputeRun(*this, false).run(submission.work->work());
            if (clock && !chained) clock->submitted(queue, from);
            if (chain_last.exchange(false) && chained) live->end(), passed = true;
        }
    } else if (submission.work) {
        gathered = gather(run_copies(*this, submission.work->work(), after), after);
    } else if (!after.empty()) {
        queue.ext_oneapi_submit_barrier(after);
    }
    if (!submission.done && !submission.raise.line) return;
    // The end of this submission: a barrier on its queue, or inside a chain the newest launch of each of its lanes.
    Ended ended;
    if (chained && live->open()) {
        const auto [first, second] = live->newest();
        ended = {first ? *first : sycl::event(), second};
    } else {
        ended = {queue.ext_oneapi_submit_barrier(), gathered};
        if (passed && submission.done) live->rest_behind(ended.first);      // the host waits for it: the card is about to have nothing to do
    }
    if (auto* line = submission.raise.line) {
        {
            const std::lock_guard lock(line->state().mutex);
            line->state().coming.emplace_back(submission.raise.value, ended);
        }
        line->state().changed.notify_all();
    }
    if (submission.done) {
        auto& done = submission.done->state();
        const std::lock_guard lock(done.mutex);
        done.ended = ended;
        done.reached = false;
    }
}

// One submission at a time, the copy lane first: a compute submission can hold up the host (counts that it reads back), so an upload that one has just
// released goes out before the next is executed. The other way round the next layer's experts came only behind the present layer's kernels.
void Gpu::Native::flush() {
    std::vector<sycl::event> after;
    const auto step = [&](Lane which) {
        auto& state = lane(which);
        const std::lock_guard lock(state.mutex);
        if (state.deferred.empty() || !resolve(state.deferred.front().wait, after)) return false;
        const Submission submission = state.deferred.front();
        state.deferred.pop_front();
        try {
            execute(which, submission, after);
        } catch (...) {                                             // whoever waits for its end must not wait for ever
            if (submission.done) {
                auto& done = submission.done->state();
                const std::lock_guard held(done.mutex);
                done.failed = std::current_exception();
            }
            if (auto* line = submission.raise.line) {
                { const std::lock_guard held(line->state().mutex); line->state().value = std::max(line->state().value, submission.raise.value); }
                line->state().changed.notify_all();
            }
            throw;
        }
        return true;
    };
    while (step(Lane::copies) || step(Lane::compute)) {}
}

void Gpu::Native::wait_deferred(LaneState& state) {
    for (;;) {
        {
            const std::lock_guard lock(state.mutex);
            if (state.deferred.empty()) return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void Gpu::submit(Lane lane, Recording* work, Done* done, Point wait, Point raise) {
    if (done) done->reset();
    {
        auto& state = native_->lane(lane);
        const std::lock_guard lock(state.mutex);
        state.deferred.push_back({work, done, wait.value ? wait : Point{}, raise.value ? raise : Point{}});
    }
    native_->flush();
}

void Gpu::raise(Point point) {
    auto& line = point.line->state();
    {
        const std::lock_guard lock(line.mutex);
        line.value = std::max(line.value, point.value);
    }
    line.changed.notify_all();
    native_->flush();
}

void Gpu::wait_idle(Lane which) {
    auto& state = native_->lane(which);
    native_->wait_deferred(state);
    if (which == Lane::compute) {
        const std::lock_guard lock(state.mutex);
        if (native_->live && !native_->live->drain()) throw std::runtime_error("a lane of the chain failed");
    }
    state.queue.wait_and_throw();
}
void Gpu::wait_idle() {
    native_->wait_deferred(native_->copies);
    wait_idle(Lane::compute);
    wait_idle(Lane::copies);
}

// ---- the opened card ------------------------------------------------------------------------------------------------

Gpu::Native::Native(Gpu& of)
    : gpu(of), card(*of.card().native), compute(sycl::queue(card.context, card.device, sycl::property::queue::in_order{})),
      copies(sycl::queue(card.context, card.device, sycl::property::queue::in_order{})),
      // immediate: a batched command list held the copies back until the host waited, and the join with them
      side(card.context, card.device, sycl::property_list{sycl::property::queue::in_order{}, sycl::ext::intel::property::queue::immediate_command_list{}}) {}

Gpu::Native::~Native() {
    clock.reset();
    live.reset();                                                   // waits for its lanes; keeps its memory if one failed
    try {
        compute.queue.wait();
        copies.queue.wait();
        side.wait();
    } catch (const sycl::exception& error) { std::fprintf(stderr, "shifter: closing the GPU: %s\n", error.what()); }
    for (auto* table : tables) if (table) sycl::free(table, card.context);
}

Gpu::Gpu(Card& card) : card_(card), native_(std::make_unique<Native>(*this)) {}
Gpu::~Gpu() = default;

// ---- chained passes -------------------------------------------------------------------------------------------------

void Gpu::chain_begin(int rows, const std::string& form) {
    auto& n = *native_;
    const auto wanted = Live::form(form);
    if (RoundClock::wanted()) throw std::invalid_argument("SHIFTER_ROUND_CLOCK is for passes without a chain: SHIFTER_NATIVE_CHAIN=off");
    const std::lock_guard lock(n.compute.mutex);
    if (n.chain_paused || n.capture) return;
    if (!n.live) n.live = std::make_unique<Live>(n.compute.queue);
    n.live->begin(rows, wanted);
    n.live_recorder = n.live->recording() ? std::make_unique<PassRecorder>(rows, false) : nullptr;
}
void Gpu::chain_last() { native_->chain_last = true; }

void Gpu::read_behind_passes(const std::byte* at, std::uint32_t blocks, std::uint32_t block_bytes) {
    auto& n = *native_;
    const std::lock_guard lock(n.compute.mutex);
    if (!n.live && !blocks) return;
    if (!n.live) n.live = std::make_unique<Live>(n.compute.queue);
    n.live->read_behind_passes(at, blocks, block_bytes);
}

bool Gpu::chain_missed() {
    auto& n = *native_;
    {
        const std::lock_guard lock(n.compute.mutex);
        if (n.live) {
            n.live->end();
            if (n.live->look() != native::Outcome::good) n.chain_missed = true;     // its words came to the host with the pass's results
            if (!n.chain_missed && n.live_recorder) n.live->learn(std::move(n.live_recorder->pass));
            n.live_recorder.reset();
        }
    }
    if (!n.chain_missed) return false;
    n.wait_deferred(n.compute);
    n.wait_deferred(n.copies);
    const std::lock_guard lock(n.compute.mutex);
    if (n.live) n.live->recover();
    n.compute.queue.wait_and_throw();
    n.side.wait_and_throw();
    n.copies.queue.wait_and_throw();
    n.chain_missed = false;
    n.cut.left = -1;
    return true;
}

void Gpu::chain_pause(bool on) {
    auto& n = *native_;
    n.chain_paused = on;
    if (!on) return;
    n.chain_last = false;
    const std::lock_guard lock(n.compute.mutex);
    if (n.live) n.live->end();                                      // a pass that was given up
}

std::string Gpu::chain_ran() {
    const std::lock_guard lock(native_->compute.mutex);
    return native_->live ? native_->live->ran() : "none";
}

std::string Gpu::cut(long launches, int what) {
    const std::lock_guard lock(native_->compute.mutex);
    auto& cut = native_->cut;
    cut.left = launches, cut.what = what, cut.on = true;
    return std::exchange(cut.names, {});
}

void Gpu::host_waited(bool ended) {
    const std::lock_guard lock(native_->compute.mutex);
    auto* const clock = native_->clock.get();
    if (!clock) return;
    clock->mark(ended ? "waited" : "result");
    if (ended) clock->waited();
}

}  // namespace shifter_sycl::gpu
