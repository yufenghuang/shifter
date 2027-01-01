#include <fstream>
#include "shifter/recipes/shifter/qwen4_moe/draft_costs.h"
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/recipes/shifter/qwen4_moe/sycl_native/token_forward.h"
#include "shifter/recipes/shifter/qwen4_moe/sycl_native/attention_policy.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/linear/bf16_project.h"
#include "shifter/kernels/sycl/linear/pquant/expert_decode.h"
#include "shifter/kernels/sycl/linear/pquant/expert_lanes_decode.h"
#include "shifter/kernels/sycl/linear/pquant/moe_prefill.h"
#include "shifter/kernels/sycl/linear/pquant/planar_rows.h"
#include "shifter/kernels/sycl/linear/pquant/sq8_fixed.h"
#include "shifter/kernels/sycl/linear_attention/gated_delta.h"
#include "shifter/kernels/sycl/sampling/argmax_confidence.h"
#include "shifter/recipes/shifter/qwen4_moe/geometry.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/attention.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/engram.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/experts.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/gdn.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_gpu.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/attention_xmx.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/attention_sparse_xmx.h"
#include "shifter/kernels/sycl/linear_attention/gated_delta_chunked.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_index.h"
#include "qwen4_bank.h"
#include "shifter/native/host/mapped_file.h"

#include "shifter/regions/shifter/qwen4_moe/sycl/matrix_attention.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <source_location>
#include <cstring>
#include <future>
#include <condition_variable>
#include <deque>
#include <tuple>
#include <functional>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <atomic>
#include <dlfcn.h>
#include <sys/time.h>
#include <signal.h>
#include <execinfo.h>
#include <set>
#include <mutex>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {
namespace ops = shifter_native::ops::sycl_backend;
using Bf16 = std::uint16_t;

// Every device, shared-USM and host-USM block this module allocates is entered here, so the session can say what it holds and keep
// to a budget (D51). Blocks that the kernel headers allocate themselves are not seen; the driver's own accounting shows the rest.
struct MemoryLedger {
    enum Kind { device, shared, host, kinds };
    struct Entry { std::size_t bytes; Kind kind; const char* tag; const char* function; unsigned line; };
    std::mutex mutex;
    std::unordered_map<const void*, Entry> live;
    std::array<std::size_t, kinds> current{}, peak{};
    std::size_t gpu_peak = 0;   // device + shared (shared pages may sit in device memory)
    std::size_t limit = 0;      // the grant for device + shared bytes (0: none); an allocation beyond it fails
    bool fits(std::size_t bytes) {
        const std::lock_guard lock(mutex);
        return !limit || current[device] + current[shared] + bytes <= limit;
    }
    std::size_t idle_device = 0;      // device bytes sitting in the scratch pool's cache (allocated, unused)
    std::size_t in_use_peak = 0;      // peak of device + shared minus the idle cache: the working set
    // A cached block handed to another call site is that site's from now on.
    void note_use(const void* pointer, const std::source_location& where) {
        const std::lock_guard lock(mutex);
        const auto found = live.find(pointer);
        if (found == live.end()) return;
        found->second.function = where.function_name();
        found->second.line = where.line();
    }
    // The blocks that were in use when the working set peaked: (kind, tag, function, line) -> bytes, count.
    std::map<std::tuple<int, const char*, const char*, unsigned>, std::pair<std::size_t, std::size_t>> peak_sites;
    std::size_t peak_snapshot_bytes = 0;
    bool snapshot_peaks = std::getenv("SHIFTER_B70_PEAK_SITES") != nullptr;
    void touch_in_use() {
        const auto total = current[device] + current[shared];
        const auto idle = std::min(total, idle_device);
        in_use_peak = std::max(in_use_peak, total - idle);
        if (snapshot_peaks && total - idle > peak_snapshot_bytes) {
            peak_snapshot_bytes = total - idle;
            peak_sites.clear();
            for (const auto& [pointer, entry] : live) {
                auto& site = peak_sites[{int(entry.kind), entry.tag, entry.function, entry.line}];
                site.first += entry.bytes;
                ++site.second;
            }
        }
    }
    void note_idle(std::ptrdiff_t delta) {
        const std::lock_guard lock(mutex);
        idle_device = std::size_t(std::ptrdiff_t(idle_device) + delta);
        touch_in_use();
    }
    void note_alloc(const void* pointer, std::size_t bytes, Kind kind, const char* tag, const std::source_location& where) {
        if (!pointer) return;
        const std::lock_guard lock(mutex);
        live[pointer] = {bytes, kind, tag, where.function_name(), where.line()};
        current[kind] += bytes;
        peak[kind] = std::max(peak[kind], current[kind]);
        gpu_peak = std::max(gpu_peak, current[device] + current[shared]);
        touch_in_use();
    }
    // Blocks the stream-ordered arena serves (they are inside one device allocation, so they do not count in `current`).
    std::unordered_map<const void*, Entry> arena_live;
    void note_arena_alloc(const void* pointer, std::size_t bytes, const std::source_location& where) {
        const std::lock_guard lock(mutex);
        arena_live[pointer] = {bytes, device, "in-arena", where.function_name(), where.line()};
    }
    void note_arena_free(const void* pointer) {
        const std::lock_guard lock(mutex);
        arena_live.erase(pointer);
    }
    void note_free(const void* pointer) {
        const std::lock_guard lock(mutex);
        const auto found = live.find(pointer);
        if (found == live.end()) return;
        current[found->second.kind] -= found->second.bytes;
        live.erase(found);
    }
    void reset_peaks() {
        const std::lock_guard lock(mutex);
        peak = current;
        gpu_peak = current[device] + current[shared];
        in_use_peak = 0;
        peak_snapshot_bytes = 0;
        touch_in_use();
    }
};
// The state one engine shares with the free functions below it: what it allocated against its grant, how it synchronizes and how
// it submits. The engine's owner keeps it alive around the engine and binds it (EngineScope) to the thread of every call.
struct EngineState;
MemoryLedger& memory_ledger();
[[noreturn]] inline void throw_bad_alloc(int line) {
    std::fprintf(stderr, "sycl prefill: allocation failed at token_forward.cpp:%d\n", line);
    throw std::bad_alloc();
}
// An allocation beyond the grant: say which one (the caller sees only std::bad_alloc).
[[noreturn]] inline void refuse(std::size_t bytes, const std::source_location& where) {
    auto& ledger = memory_ledger();
    // The owner answers with smaller pieces of the prompt or a smaller plan, and says so: which allocation it was is for whoever tunes them.
    static const bool told = std::getenv("SHIFTER_SYCL_ALLOCATIONS") != nullptr;
    if (told) std::fprintf(stderr, "sycl prefill: allocation of %zu MiB refused at %s:%u (holds %zu MiB device + %zu MiB shared, grant %zu MiB)\n",
                 bytes >> 20, where.function_name(), where.line(), ledger.current[MemoryLedger::device] >> 20,
                 ledger.current[MemoryLedger::shared] >> 20, ledger.limit >> 20);
    throw std::bad_alloc();
}

template<class T>
T* tracked_malloc_device(std::size_t count, sycl::queue& q, std::source_location where = std::source_location::current()) {
    if (!memory_ledger().fits(count * sizeof(T))) refuse(count * sizeof(T), where);
    T* pointer = sycl::malloc_device<T>(count, q);
    memory_ledger().note_alloc(pointer, count * sizeof(T), MemoryLedger::device, nullptr, where);
    return pointer;
}
inline void* tracked_malloc_device(std::size_t bytes, sycl::queue& q, const char* tag = nullptr,
                                   std::source_location where = std::source_location::current()) {
    if (!memory_ledger().fits(bytes)) refuse(bytes, where);
    void* pointer = sycl::malloc_device(bytes, q);
    memory_ledger().note_alloc(pointer, bytes, MemoryLedger::device, tag, where);
    return pointer;
}
template<class T>
T* tracked_malloc_shared(std::size_t count, sycl::queue& q, std::source_location where = std::source_location::current()) {
    if (!memory_ledger().fits(count * sizeof(T))) refuse(count * sizeof(T), where);
    T* pointer = sycl::malloc_shared<T>(count, q);
    memory_ledger().note_alloc(pointer, count * sizeof(T), MemoryLedger::shared, nullptr, where);
    return pointer;
}
inline void* tracked_malloc_shared(std::size_t bytes, sycl::queue& q, const char* tag = nullptr,
                                   std::source_location where = std::source_location::current()) {
    if (!memory_ledger().fits(bytes)) refuse(bytes, where);
    void* pointer = sycl::malloc_shared(bytes, q);
    memory_ledger().note_alloc(pointer, bytes, MemoryLedger::shared, tag, where);
    return pointer;
}
template<class T>
T* tracked_malloc_host(std::size_t count, sycl::queue& q, std::source_location where = std::source_location::current()) {
    T* pointer = sycl::malloc_host<T>(count, q);
    memory_ledger().note_alloc(pointer, count * sizeof(T), MemoryLedger::host, nullptr, where);
    return pointer;
}
inline void* tracked_malloc_host(std::size_t bytes, sycl::queue& q, const char* tag = nullptr,
                                 std::source_location where = std::source_location::current()) {
    void* pointer = sycl::malloc_host(bytes, q);
    memory_ledger().note_alloc(pointer, bytes, MemoryLedger::host, tag, where);
    return pointer;
}
template<class P>
void tracked_free(P* pointer, sycl::queue& q) {
    memory_ledger().note_free(pointer);
    sycl::free(const_cast<std::remove_const_t<P>*>(pointer), q);
}
struct Bank : qwen4_artifact::BankDescriptor {
    std::string name;
};
using Field = qwen4_artifact::Field;
using Tree = nlohmann::json;
using ops::bf16_bits;
using ops::bf16_value;

constexpr std::string_view text = "model.language_model.";


// Device-order points. Ops on one in-order queue already run in submission order, so a settle is only a
// host wait (and an error check) in the synchronous mode. With SHIFTER_B70_PROFILE_OPS set it also
// accumulates the device time of each call site's event (the queue needs enable_profiling).

// In-process CPU sampler (SHIFTER_B70_CPU_PROF=<file>): SIGPROF every millisecond of CPU time after the warm marker.
namespace cpu_prof {
constexpr int max_samples = 200000, depth = 28;
inline void* frames[max_samples][depth];
inline short counts[max_samples];
inline std::atomic<int> total{0};
inline void handler(int) {
    const int index = total.fetch_add(1, std::memory_order_relaxed);
    if (index >= max_samples) return;
    counts[index] = short(backtrace(frames[index], depth));
}
inline void start() {
    static bool started = false;
    if (started || !std::getenv("SHIFTER_B70_CPU_PROF")) return;
    started = true;
    void* prime[4]; backtrace(prime, 4);
    struct sigaction action{}; action.sa_handler = handler; sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    sigaction(SIGPROF, &action, nullptr);
    itimerval timer{{0, 1000}, {0, 1000}};
    setitimer(ITIMER_PROF, &timer, nullptr);
}
inline void dump() {
    const char* path = std::getenv("SHIFTER_B70_CPU_PROF");
    if (!path || !total.load()) return;
    itimerval off{}; setitimer(ITIMER_PROF, &off, nullptr);
    Dl_info info{}; dladdr(reinterpret_cast<void*>(&dump), &info);
    if (auto* file = std::fopen(path, "w")) {
        std::fprintf(file, "base %p\n", info.dli_fbase);
        const int n = std::min(total.load(), max_samples);
        for (int i = 0; i < n; ++i) {
            std::fprintf(file, "s");
            for (int j = 0; j < counts[i]; ++j) std::fprintf(file, " %p", frames[i][j]);
            std::fprintf(file, "\n");
        }
        std::set<void*> seen;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < counts[i]; ++j)
                if (seen.insert(frames[i][j]).second) {
                    Dl_info where{};
                    if (dladdr(frames[i][j], &where) && where.dli_sname)
                        std::fprintf(file, "sym %p %s %s\n", frames[i][j], where.dli_sname,
                                     where.dli_fname ? where.dli_fname : "?");
                }
        std::fclose(file);
    }
}
}  // namespace cpu_prof
extern "C" SYCL_EXTERNAL std::uint64_t __builtin_IB_read_cycle_counter();

struct OpSync {
    struct Stat { double ns = 0; long count = 0; };
    bool trace_sites = std::getenv("SHIFTER_B70_TRACE_SITES") != nullptr;
    int trace_count = 0;
    std::vector<sycl::event>* capture = nullptr;  // diagnostic: events passing through settle() are also appended here
    sycl::queue* extra_queue = nullptr;  // SHIFTER_B70_EXTRA_EMPTY=N: N empty kernels after every settled op (boundary-cost probe)
    int extra_empty = std::getenv("SHIFTER_B70_EXTRA_EMPTY") ? std::atoi(std::getenv("SHIFTER_B70_EXTRA_EMPTY")) : 0;
    bool enabled = std::getenv("SHIFTER_B70_SYNC") == nullptr;  // decode regions skip per-op waits on in-order queues (SHIFTER_B70_SYNC=1 restores them)
    bool active = false;                                          // inside such a region now
    bool profile = std::getenv("SHIFTER_B70_PROFILE_OPS") != nullptr;
    std::string label;
    bool stats_on = std::getenv("SHIFTER_B70_SYNC_STATS") != nullptr;
    bool gaps = std::getenv("SHIFTER_B70_GAP_STATS") != nullptr;
    std::vector<sycl::event> region_events;
    // SHIFTER_B70_MARK_EVENTS=1 (with SHIFTER_B70_GAP_STATS=1 for a profiling queue): an empty kernel at every mark();
    // the time between consecutive marks covers every kernel and idle gap of the stage, recorded or not.
    bool mark_events_on = std::getenv("SHIFTER_B70_MARK_EVENTS") != nullptr;
    std::vector<std::pair<const char*, sycl::event>> mark_list;
    bool mark_dump = std::getenv("SHIFTER_B70_MARK_DUMP") != nullptr;
    std::vector<std::tuple<int, std::string, double>> mark_sequence;
    std::map<std::pair<int, std::string>, std::pair<double, long>> mark_totals;
    std::vector<unsigned> region_lines;  // call site of each recorded event (SHIFTER_B70_GAP_LINES)
    bool gap_lines_on = std::getenv("SHIFTER_B70_GAP_LINES") != nullptr;
    int gap_pass = 0;
    struct LineGap { double idle = 0, busy = 0; long count = 0; };
    std::map<std::pair<int, unsigned>, LineGap> gap_lines;  // [pass, line] -> idle time before the kernel + its own duration
    struct Gap { double busy = 0, span = 0, idle = 0, wall = 0; long kernels = 0, regions = 0; std::vector<std::array<double, 4>> samples; };
    std::map<std::string, Gap> gap_by_region;
    std::string region_label;
    // GPU-side timeline: one-work-item kernels stamp the device clock between stages (SHIFTER_B70_TIMELINE=1).
    bool timeline = std::getenv("SHIFTER_B70_TIMELINE") != nullptr;
    std::uint64_t* timeline_slots = nullptr;
    std::vector<const char*> timeline_labels;
    std::map<std::string, std::pair<double, long>> timeline_totals;
    std::map<std::string, double> timeline_region_ticks;
    std::vector<double> timeline_host_ns;
    std::map<std::string, double> timeline_host_totals;
    struct Section { double ns = 0; long count = 0; std::vector<double> samples; };
    std::map<std::string, Section> sections;
    bool sections_on = std::getenv("SHIFTER_B70_SECTIONS") != nullptr;
    double wait_ns = 0, region_ns = 0; long waits = 0;
    std::map<std::pair<std::string, unsigned>, Stat> stats;
    // Memory released while kernels may still be queued is kept until the next full synchronization, or until the
    // epoch it was released in has completed on the device (prefill closes one epoch per layer).
    std::vector<std::pair<sycl::queue*, void*>> deferred_free;
    std::vector<std::function<void()>> deferred_release;
    struct Epoch {
        sycl::event done;
        std::vector<std::pair<sycl::queue*, void*>> frees;
        std::vector<std::function<void()>> releases;
    };
    std::deque<Epoch> epochs;
    static void retire_epoch(Epoch& epoch) {
        for (auto& [queue, pointer] : epoch.frees) tracked_free(pointer, *queue);
        for (auto& release : epoch.releases) release();
        epoch.frees.clear(); epoch.releases.clear();
    }
    // Closes the current epoch with a barrier on the in-order queue and waits for the oldest epoch when more than
    // `in_flight` are outstanding, so the host runs ahead of the device by a bounded amount of scratch memory.
    void close_epoch(sycl::queue& queue, std::size_t in_flight) {
        Epoch epoch;
        epoch.done = queue.ext_oneapi_submit_barrier();
        epoch.frees = std::move(deferred_free);
        epoch.releases = std::move(deferred_release);
        deferred_free.clear();
        deferred_release.clear();
        epochs.push_back(std::move(epoch));
        while (epochs.size() > in_flight) {
            epochs.front().done.wait_and_throw();
            retire_epoch(epochs.front());
            epochs.pop_front();
        }
    }
    ~OpSync() {
        cpu_prof::dump();
        for (const auto& [region, ticks] : timeline_region_ticks) {
            std::fprintf(stderr, "timeline region %s total ticks %.0f\n", region.c_str(), ticks);
            for (const auto& [key, value] : timeline_totals)
                if (key.rfind(region + "|", 0) == 0)
                    std::fprintf(stderr, "timeline %-28s share %6.2f%%  n=%ld  avg ticks %.0f  host-us %.1f\n", key.c_str(), 100.0 * value.first / ticks, value.second, value.first / value.second, timeline_host_totals[key] / value.second * 1e-3);
        }
        for (auto& [name, section] : sections) {
            std::sort(section.samples.begin(), section.samples.end());
            const double median = section.samples.empty() ? 0.0 : section.samples[section.samples.size() / 2] * 1e-3;
            std::fprintf(stderr, "section %-28s n=%-6ld total %9.2f ms avg %8.1f us median %8.1f us\n", name.c_str(), section.count, section.ns * 1e-6, section.ns * 1e-3 / double(section.count), median);
        }
        for (auto& [label, gap] : gap_by_region) {
            std::fprintf(stderr, "gap stats %-22s regions %5ld kernels %7ld busy %9.2f ms span %9.2f ms idle-in-span %9.2f ms wall %9.2f ms\n",
                         label.c_str(), gap.regions, gap.kernels, gap.busy * 1e-6, gap.span * 1e-6, gap.idle * 1e-6, gap.wall * 1e-6);
            if (gap.samples.size() >= 4) {
                // Median of the later half of the regions (the earlier ones are cold).
                std::vector<std::array<double, 4>> warm(gap.samples.begin() + gap.samples.size() / 2, gap.samples.end());
                const auto median = [&](int field) {
                    std::vector<double> values; for (const auto& sample : warm) values.push_back(sample[field]);
                    std::sort(values.begin(), values.end()); return values[values.size() / 2];
                };
                std::fprintf(stderr, "gap warm  %-22s n=%zu median: kernels %6.0f busy %8.3f ms span %8.3f ms idle-in-span %8.3f ms\n",
                             label.c_str(), warm.size(), median(3), median(0) * 1e-6, median(1) * 1e-6, median(2) * 1e-6);
            }
        }
        if (mark_dump) {
            int last_pass = 0;
            for (const auto& [pass, label, us] : mark_sequence) last_pass = std::max(last_pass, pass);
            std::map<int, long> counts;
            for (const auto& [pass, label, us] : mark_sequence) ++counts[pass];
            for (const auto& [pass, count] : counts) if (count > 100) last_pass = pass;
            for (const auto& [pass, label, us] : mark_sequence)
                if (pass == last_pass) std::fprintf(stderr, "markseq %-10s %9.1f us\n", label.c_str(), us);
        }
        if (mark_events_on || !mark_totals.empty()) {
            std::map<int, double> pass_total; std::map<int, long> pass_marks;
            for (const auto& [key, value] : mark_totals) { pass_total[key.first] += value.first; pass_marks[key.first] += value.second; }
            int last = 0;
            for (const auto& [pass, marks] : pass_marks) if (marks > 100) last = pass;
            std::vector<std::pair<std::string, std::pair<double, long>>> rows;
            for (const auto& [key, value] : mark_totals) if (key.first == last) rows.emplace_back(key.second, value);
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
            std::fprintf(stderr, "mark intervals (pass %d, total %.2f ms):\n", last, pass_total[last] * 1e-6);
            for (const auto& [label, value] : rows)
                std::fprintf(stderr, "  mark %-12s n=%-4ld total %9.3f ms  avg %9.1f us\n", label.c_str(), value.second, value.first * 1e-6, value.first * 1e-3 / double(value.second));
        }
        if (gap_lines_on) {
            std::vector<std::pair<unsigned, LineGap>> rows;
            double idle = 0, busy = 0;
            std::map<int, long> pass_counts;
            for (const auto& [key, value] : gap_lines) pass_counts[key.first] += value.count;
            int last_big = gap_pass;
            for (const auto& [pass, count] : pass_counts) if (count > 1000) last_big = pass;
            for (const auto& [key, value] : gap_lines)
                if (key.first == last_big) { rows.emplace_back(key.second, value); idle += value.idle; busy += value.busy; }
            gap_pass = last_big;
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.idle > b.second.idle; });
            std::fprintf(stderr, "gap lines (pass %d): busy %.2f ms, idle-before-kernel %.2f ms\n", gap_pass, busy * 1e-6, idle * 1e-6);
            for (std::size_t i = 0; i < rows.size() && i < 40; ++i)
                std::fprintf(stderr, "  line %-5u n=%-5ld idle %8.3f ms (%6.1f us each)  busy %8.3f ms (%6.1f us each)\n", rows[i].first, rows[i].second.count,
                             rows[i].second.idle * 1e-6, rows[i].second.idle * 1e-3 / double(rows[i].second.count),
                             rows[i].second.busy * 1e-6, rows[i].second.busy * 1e-3 / double(rows[i].second.count));
        }
        if (stats_on) std::fprintf(stderr, "sync stats: %ld region waits, host blocked %.2f ms of %.2f ms in regions\n", waits, wait_ns * 1e-6, region_ns * 1e-6);
        if (!profile || stats.empty()) return;
        std::vector<std::pair<std::pair<std::string, unsigned>, Stat>> rows(stats.begin(), stats.end());
        if (std::getenv("SHIFTER_B70_PROFILE_LAST_PASS")) {  // keep only the highest pass index that ran a window region
            int last = 0;
            for (const auto& row : rows)
                if (row.first.first.find("|window") != std::string::npos) last = std::max(last, std::atoi(row.first.first.c_str()));
            std::erase_if(rows, [&](const auto& row) { return std::atoi(row.first.first.c_str()) != last; });
        }
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
        double total = 0;
        for (const auto& row : rows) total += row.second.ns;
        std::fprintf(stderr, "op profile: %zu call sites, %.3f ms device time in settled events\n", rows.size(), total * 1e-6);
        for (const auto& row : rows)
            std::fprintf(stderr, "  line %-5u n=%-6ld total %9.3f ms  avg %8.2f us  %s\n", row.first.second, row.second.count,
                         row.second.ns * 1e-6, row.second.ns * 1e-3 / double(row.second.count), row.first.first.c_str());
    }
    void consume_events() {
        if (!gaps || region_events.empty()) return;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
        spans.reserve(region_events.size());
        std::vector<std::uint64_t> submits;
        try {
            for (auto& event : region_events) {
                spans.emplace_back(event.get_profiling_info<sycl::info::event_profiling::command_start>(),
                                   event.get_profiling_info<sycl::info::event_profiling::command_end>());
                submits.push_back(event.get_profiling_info<sycl::info::event_profiling::command_submit>());
            }
        } catch (const sycl::exception&) { gaps = false; region_events.clear(); return; }
        if (gap_lines_on && region_lines.size() == region_events.size()) {
            std::vector<std::array<std::uint64_t, 4>> order;
            for (std::size_t i = 0; i < spans.size(); ++i) order.push_back({spans[i].first, spans[i].second, region_lines[i], submits[i]});
            std::sort(order.begin(), order.end());
            std::uint64_t cursor = order.front()[0];
            static const long dump_line = std::getenv("SHIFTER_B70_GAP_DUMP") ? std::atol(std::getenv("SHIFTER_B70_GAP_DUMP")) : 0;
            for (const auto& item : order) {
                auto& entry = gap_lines[{gap_pass, unsigned(item[2])}];
                if (dump_line && (dump_line < 0 || long(item[2]) == dump_line))
                    std::fprintf(stderr, "GAPDUMP pass %d line %u busy_us %.1f idle_us %.1f ahead_us %.1f\n", gap_pass, unsigned(item[2]), double(item[1] - item[0]) * 1e-3,
                                 item[0] > cursor ? double(item[0] - cursor) * 1e-3 : 0.0, (double(cursor) - double(item[3])) * 1e-3);
                if (item[0] > cursor) entry.idle += double(item[0] - cursor);
                entry.busy += double(item[1] - item[0]);
                ++entry.count;
                cursor = std::max(cursor, item[1]);
            }
        }
        region_lines.clear();
        region_events.clear();
        std::sort(spans.begin(), spans.end());
        double busy = 0; std::uint64_t cursor = spans.front().first, covered = 0;
        for (const auto& [start, end] : spans) {
            busy += double(end - start);
            if (end > cursor) { covered += end - std::max(start, cursor); cursor = end; }
        }
        auto& gap = gap_by_region[region_label];
        gap.busy += busy; gap.span += double(cursor - spans.front().first);
        gap.idle += double(cursor - spans.front().first) - double(covered);
        gap.kernels += long(spans.size()); ++gap.regions;
        gap.samples.push_back({busy, double(cursor - spans.front().first), double(cursor - spans.front().first) - double(covered), double(spans.size())});
    }
    // Called with the queue idle.
    void flush() {
        while (!epochs.empty()) { retire_epoch(epochs.front()); epochs.pop_front(); }
        auto frees = std::move(deferred_free);
        auto releases = std::move(deferred_release);
        deferred_free.clear();
        deferred_release.clear();
        for (auto& [queue, pointer] : frees) tracked_free(pointer, *queue);
        for (auto& release : releases) release();
    }
};
struct EngineState {
    MemoryLedger ledger;
    OpSync sync;
    ops::Submission submission;
};
inline EngineState*& bound_engine() {
    thread_local EngineState* bound = nullptr;
    return bound;
}
inline EngineState& engine_state() {
    if (auto* bound = bound_engine()) return *bound;
    throw std::logic_error("the SYCL engine was entered outside its EngineScope");
}
inline OpSync& op_sync() { return engine_state().sync; }
MemoryLedger& memory_ledger() { return engine_state().ledger; }
class EngineScope {
public:
    explicit EngineScope(EngineState& state) : previous_(std::exchange(bound_engine(), &state)), submission_(state.submission) {}
    ~EngineScope() { bound_engine() = previous_; }
    EngineScope(const EngineScope&) = delete;
    EngineScope& operator=(const EngineScope&) = delete;

private:
    EngineState* previous_;
    ops::SubmissionScope submission_;
};
// Window sizes below which the matrix kernels and the wide-window fusions give way to the narrow ones. SHIFTER_SYCL_MATRIX_FLOOR: the A8 matrix
// projections; SHIFTER_SYCL_WIDE: the fused mixer, the BF16 matrix-unit projections, the router and the GDN output fusion. Both default to 32 tokens,
// the smallest window the import accepts (D74: at 32-127 tokens the narrow kernels cost 50-100% more than the wide ones; 128 and up is unchanged).
inline int env_floor(const char* name, int fallback) { const char* value = std::getenv(name); return value ? std::atoi(value) : fallback; }
inline int matrix_floor() { static const int value = env_floor("SHIFTER_SYCL_MATRIX_FLOOR", 32); return value; }
inline int wide_floor() { static const int value = env_floor("SHIFTER_SYCL_WIDE", 32); return value; }
struct TimedSection {
    const char* name; std::chrono::steady_clock::time_point begin;
    explicit TimedSection(const char* section) : name(section), begin(std::chrono::steady_clock::now()) {}
    ~TimedSection() {
        auto& sync = op_sync();
        if (!sync.sections_on) return;
        auto& section = sync.sections[name];
        const double elapsed = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count();
        section.ns += elapsed;
        section.samples.push_back(elapsed);
        ++section.count;
    }
};

inline void settle(sycl::event event, std::source_location where = std::source_location::current()) {
    auto& sync = op_sync();
    if (sync.capture) sync.capture->push_back(event);
    if (sync.active && !sync.profile) {
        if (sync.gaps) { sync.region_events.push_back(event); if (sync.gap_lines_on) sync.region_lines.push_back(unsigned(where.line())); }
        if (sync.trace_sites && sync.region_label == "window3" && sync.trace_count < 2000) {
            std::fprintf(stderr, "site %u\n", unsigned(where.line()));
            ++sync.trace_count;
        }
        if (sync.extra_empty > 0 && sync.extra_queue)
            for (int i = 0; i < sync.extra_empty; ++i) sync.extra_queue->single_task([] {});
        return;
    }
    event.wait_and_throw();
    if (!sync.profile) return;
    try {
        const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
        auto& stat = sync.stats[{std::to_string(sync.gap_pass) + "|" + sync.region_label + "|" + sync.label, where.line()}];
        stat.ns += double(end - start);
        ++stat.count;
    } catch (const sycl::exception& e) {
        static bool warned = false;  // an event without profiling data is skipped; the remaining ops keep their timings
        if (!warned) { warned = true; std::fprintf(stderr, "event at line %u has no profiling data: %s\n", unsigned(where.line()), e.what()); }
    }
}

struct PendingQueueGuard {
    sycl::queue& queue;
    bool pending = false;
    ~PendingQueueGuard() { if (pending) try { queue.wait(); } catch (...) {} }
};

// Stream-ordered scratch for the large device blocks of one window (D51). Every block lives and dies on the main in-order queue, so a
// block released on the host is reusable by the next kernel submitted after the kernels that used it, without waiting for the device.
// One device allocation is carved by best fit with coalescing; the memory bound is the arena, not the host's run-ahead.
struct StreamArena {
    std::byte* base = nullptr;
    std::size_t capacity = 0, used = 0, peak = 0, served = 0, refused = 0;
    std::map<std::size_t, std::size_t> by_offset;          // free extents: offset -> bytes
    std::multimap<std::size_t, std::size_t> by_size;       // free extents: bytes -> offset
    std::mutex mutex;
    static constexpr std::size_t grain = 4096;
    static std::size_t round(std::size_t bytes) { return (bytes + grain - 1) / grain * grain; }
    bool contains(const void* pointer) const {
        const auto* at = static_cast<const std::byte*>(pointer);
        return base && at >= base && at < base + capacity;
    }
    void reset(std::byte* memory, std::size_t bytes) {
        const std::lock_guard lock(mutex);
        base = memory; capacity = bytes; used = 0;
        by_offset.clear(); by_size.clear();
        if (memory) { by_offset[0] = bytes; by_size.emplace(bytes, 0); }
    }
    void* allocate(std::size_t bytes) {
        bytes = round(bytes);
        const std::lock_guard lock(mutex);
        const auto fit = by_size.lower_bound(bytes);
        if (fit == by_size.end()) { ++refused; return nullptr; }
        const auto size = fit->first, offset = fit->second;
        by_size.erase(fit);
        by_offset.erase(offset);
        if (size > bytes) { by_offset[offset + bytes] = size - bytes; by_size.emplace(size - bytes, offset + bytes); }
        used += bytes; peak = std::max(peak, used); ++served;
        return base + offset;
    }
    void erase_size(std::size_t bytes, std::size_t offset) {
        for (auto [it, end] = by_size.equal_range(bytes); it != end; ++it)
            if (it->second == offset) { by_size.erase(it); return; }
    }
    void release(void* pointer, std::size_t bytes) {
        bytes = round(bytes);
        std::size_t offset = static_cast<std::byte*>(pointer) - base;
        const std::lock_guard lock(mutex);
        used -= bytes;
        auto next = by_offset.lower_bound(offset);
        if (next != by_offset.begin()) {
            const auto before = std::prev(next);
            if (before->first + before->second == offset) {
                offset = before->first; bytes += before->second;
                erase_size(before->second, before->first);
                by_offset.erase(before);
            }
        }
        if (next != by_offset.end() && offset + bytes == next->first) {
            bytes += next->second;
            erase_size(next->second, next->first);
            by_offset.erase(next);
        }
        by_offset[offset] = bytes;
        by_size.emplace(bytes, offset);
    }
};

struct ScratchPool {
    sycl::queue* queue;
    // Whether allocate() gives memory the host may touch too. Such pages migrate: the driver moves every one the host touched, of any
    // GPU of the process, inside the next kernel launch on whatever GPU, under one lock for the process while it waits for the owner
    // GPU's copy engine; two submitting threads have stopped for good there. So in process it gives plain device memory, and what
    // the host writes or reads is pinned (host_input).
    bool migrating = true;
    StreamArena arena;
    std::size_t arena_bytes = [] { const char* v = std::getenv("SHIFTER_B70_ARENA_MB"); return v ? std::size_t(std::atoll(v)) << 20 : std::size_t(0); }();
    std::size_t arena_min_block = [] { const char* v = std::getenv("SHIFTER_B70_ARENA_MIN_KB"); return v ? std::size_t(std::atoll(v)) << 10 : std::size_t(8) << 20; }();
    // Driver calls made for the pool's blocks (seconds and counts), for the in-process prefill report.
    struct Calls { double allocate_seconds = 0, free_seconds = 0; long allocates = 0, frees = 0; } calls;
    void* timed_malloc(std::size_t bytes, int kind, const std::source_location& where = std::source_location::current()) {
        const auto begin = std::chrono::steady_clock::now();
        void* pointer = kind == 0 ? tracked_malloc_device(bytes, *queue, "pool", where) : kind == 1 && migrating ? tracked_malloc_shared(bytes, *queue, "pool", where) :
            kind == 1 ? tracked_malloc_device(bytes, *queue, "pool", where) : tracked_malloc_host(bytes, *queue, "pool", where);
        calls.allocate_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        ++calls.allocates;
        static const bool trace = std::getenv("SHIFTER_B70_ALLOC_TRACE") != nullptr;
        if (trace) std::fprintf(stderr, "pool allocate kind %d bytes %zu line %u\n", kind, bytes, unsigned(where.line()));
        return pointer;
    }
    void timed_free(void* pointer) {
        const auto begin = std::chrono::steady_clock::now();
        tracked_free(pointer, *queue);
        calls.free_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        ++calls.frees;
    }
    // Size classes (eight per octave, at most 12.5% above the request). With no device grant (a full card) a block is allocated and
    // cached by its class, so a prompt of another length reuses the blocks of the previous one: by exact size every new length
    // allocated its own 130-270 blocks (20-50 ms of driver calls, the first prompt of each length). Under a grant the blocks stay
    // exact: the share is sized to the byte. Decided once, before the pool makes its first block, never changed: a block's key
    // must be the same when it is made and when it comes back.
    bool classes = false, classes_decided = false;
    std::size_t size_class(std::size_t bytes) const {
        if (!classes || !bytes) return bytes;
        constexpr std::size_t finest = 256;
        const std::size_t step = std::max(finest, std::bit_floor(bytes) / 8);
        return (bytes + step - 1) / step * step;
    }
    void decide_classes(bool wanted) {
        if (classes_decided) return;
        classes_decided = true;
        classes = wanted && calls.allocates == 0;
    }
    std::map<std::size_t, std::vector<void*>> available;
    std::size_t cached_bytes = 0;
    std::map<std::size_t, long> large_histogram;  // SHIFTER_B70_ALLOC_STATS: shared-USM requests above the cache limit
    // Device blocks are cached by exact size: a block released inside an active region returns to the free list only
    // after the device has finished the epoch it was released in.
    std::map<std::size_t, std::vector<void*>> device_available;
    std::size_t device_cached_bytes = 0;
    // SHIFTER_B70_POISON=1 (a debugging aid): every scratch block starts as 0xA5 bytes, so a kernel that reads memory it never
    // wrote (or reads it before an asynchronous copy landed) changes the result in every call, not only in the first.
    static inline const bool poison = std::getenv("SHIFTER_B70_POISON") != nullptr;
    void* arena_allocate(std::size_t bytes) {
        if (!arena_bytes || bytes < arena_min_block) return nullptr;
        if (!arena.base) {
            std::byte* memory = nullptr;
            try { memory = static_cast<std::byte*>(tracked_malloc_device(arena_bytes, *queue, "arena")); } catch (const std::bad_alloc&) {}
            if (!memory) return nullptr;
            arena.reset(memory, arena_bytes);
        }
        return arena.allocate(bytes);
    }
    // The grant is exhausted: let the device finish, give back the idle blocks, and try once more.
    void* malloc_within_grant(std::size_t bytes, int kind, const std::source_location& where) {
        try { if (auto* pointer = timed_malloc(bytes, kind, where)) return pointer; }
        catch (const std::bad_alloc&) {}
        catch (const sycl::exception&) {}   // the driver's own refusal (out of device memory)
        queue->wait();
        op_sync().flush();
        trim_device();
        trim_shared();   // the cached blocks of other prompt lengths (size classes) are the room a card with no grant has left
        return timed_malloc(bytes, kind, where);
    }
    void trim_shared() noexcept {
        for (auto& entry : available)
            for (void* pointer : entry.second) timed_free(pointer);
        available.clear();
        cached_bytes = 0;
    }
    void* allocate_device(std::size_t bytes, const std::source_location& where = std::source_location::current()) {
        if (auto* pointer = arena_allocate(bytes)) {
            memory_ledger().note_arena_alloc(pointer, bytes, where);
            if (poison) queue->memset(pointer, 0xA5, bytes).wait();   // synchronous: the host may write the block next
            return pointer;
        }
        const auto key = size_class(bytes);
        auto found = device_available.find(key);
        if (found != device_available.end() && !found->second.empty()) {
            auto* pointer = found->second.back();
            found->second.pop_back();
            device_cached_bytes -= key;
            memory_ledger().note_use(pointer, where);
            memory_ledger().note_idle(-std::ptrdiff_t(key));
            if (poison) queue->memset(pointer, 0xA5, bytes).wait();   // synchronous: the host may write the block next
            return pointer;
        }
        auto* pointer = malloc_within_grant(key, 0, where);
        if (poison && pointer) queue->memset(pointer, 0xA5, bytes).wait();   // synchronous: the host may write the block next
        return pointer;
    }
    void release_device(void* pointer, std::size_t bytes) noexcept {
        if (arena.contains(pointer)) { memory_ledger().note_arena_free(pointer); arena.release(pointer, bytes); return; }   // stream-ordered: reusable at once
        bytes = size_class(bytes);
        if (op_sync().active) {
            try {
                op_sync().deferred_release.push_back([this, pointer, bytes] { retire_device(pointer, bytes); });
                return;
            } catch (const std::bad_alloc&) {}
        }
        retire_device(pointer, bytes);
    }
    // Returns every cached device block to the driver. Blocks are cached by exact size, so a window of another size cannot reuse
    // them; an 8,192-token window caches ~6 GB, which is more than the last (odd-sized) window of a 260K prompt can spare.
    void trim_device() noexcept {
        if (arena.base && arena.used == 0) {
            try { queue->wait(); } catch (...) {}   // released blocks may still have kernels queued on them
            tracked_free(arena.base, *queue);
            arena.reset(nullptr, 0);
        }
        for (auto& entry : device_available)
            for (void* pointer : entry.second) timed_free(pointer);
        device_available.clear();
        memory_ledger().note_idle(-std::ptrdiff_t(device_cached_bytes));
        device_cached_bytes = 0;
    }
    void retire_device(void* pointer, std::size_t bytes) noexcept {
        constexpr std::size_t max_block = 512u << 20;
        static const char* const configured = std::getenv("SHIFTER_B70_DEVICE_CACHE_MB");
        const std::size_t max_total = configured ? std::size_t(std::atoll(configured)) << 20 : std::size_t(8) << 30;
        if (bytes <= max_block && bytes <= max_total - std::min(max_total, device_cached_bytes)) {
            try {
                device_available[bytes].push_back(pointer);
                device_cached_bytes += bytes;
                memory_ledger().note_idle(std::ptrdiff_t(bytes));
                return;
            } catch (const std::bad_alloc&) {}
        }
        timed_free(pointer);
    }
    ~ScratchPool() {
        if (arena.base) tracked_free(arena.base, *queue);
        for (const auto& entry : device_available)
            for (void* pointer : entry.second) tracked_free(pointer, *queue);
        for (const auto& [bytes, count] : large_histogram)
            std::fprintf(stderr, "large allocate<T>: %zu bytes x %ld\n", bytes, count);
        for (const auto& entry : available_host)
            for (void* pointer : entry.second) tracked_free(pointer, *queue);
        for (const auto& entry : available)
            for (void* pointer : entry.second) tracked_free(pointer, *queue);
    }
    std::map<std::size_t, std::vector<void*>> available_host;
    // Host blocks come in classes an eighth of a power of two apart, so that prompts of different lengths share them.
    static std::size_t host_class(std::size_t bytes) {
        const std::size_t step = std::max<std::size_t>(256, std::bit_floor(bytes) / 8);
        return (bytes + step - 1) / step * step;
    }
    void* allocate_host(std::size_t bytes) {
        bytes = host_class(bytes);
        auto found = available_host.find(bytes);
        if (found != available_host.end() && !found->second.empty()) {
            auto* pointer = found->second.back();
            found->second.pop_back();
            return pointer;
        }
        return timed_malloc(bytes, 2);
    }
    void release_host(void* pointer, std::size_t bytes) noexcept {
        bytes = host_class(bytes);
        auto retire_host = [this, pointer, bytes]() noexcept {
            try { available_host[bytes].push_back(pointer); } catch (const std::bad_alloc&) { tracked_free(pointer, *queue); }
        };
        if (op_sync().active) {
            try { op_sync().deferred_release.push_back(retire_host); return; } catch (const std::bad_alloc&) {}
        }
        retire_host();
    }
    void* allocate(std::size_t bytes, const std::source_location& where = std::source_location::current()) {
        const auto key = size_class(bytes);
        auto found = available.find(key);
        if (found != available.end() && !found->second.empty()) {
            auto* pointer = found->second.back();
            found->second.pop_back();
            cached_bytes -= key;
            memory_ledger().note_use(pointer, where);
            if (poison) queue->memset(pointer, 0xA5, bytes).wait();   // synchronous: the host may write the block next
            return pointer;
        }
        static const bool stats = std::getenv("SHIFTER_B70_ALLOC_STATS") != nullptr;
        if (stats && bytes > (32u << 20)) ++large_histogram[bytes];
        auto* pointer = malloc_within_grant(key, 1, where);
        if (poison && pointer) queue->memset(pointer, 0xA5, bytes).wait();   // synchronous: the host may write the block next
        return pointer;
    }
    void release(void* pointer, std::size_t bytes) noexcept {
        bytes = size_class(bytes);
        if (op_sync().active) {
            try {
                op_sync().deferred_release.push_back([this, pointer, bytes] { retire(pointer, bytes); });
                return;
            } catch (const std::bad_alloc&) {}
        }
        retire(pointer, bytes);
    }
    void retire(void* pointer, std::size_t bytes) noexcept {
        // Per-window activations of an 8,192-token window are ~16 MB: a smaller limit made every window above 4,096 tokens
        // allocate and free shared USM on each layer (~0.3 ms each, and first-touch migration inside the kernels).
        // With size classes (no grant) the cache may hold the blocks of two or three prompt lengths: at 1 GiB an 8,192-token window
        // filled it, and a short prompt in between freed what the next long one allocated again (179 blocks, 25 ms).
        constexpr std::size_t max_buffer = 32u << 20;
        const std::size_t max_total = classes ? std::size_t(4096) << 20 : std::size_t(1024) << 20;
        if (bytes <= max_buffer && bytes <= max_total - std::min(max_total, cached_bytes)) {
            try {
                available[bytes].push_back(pointer);
                cached_bytes += bytes;
                return;
            } catch (const std::bad_alloc&) {}
        }
        timed_free(pointer);
    }
};

// Reuse the Engram row-read workers across token windows. Work remains owned by
// the calling thread until all workers complete, including on read errors.
struct EngramReadWorkers {
    static constexpr int count = 12;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::condition_variable done;
    std::function<void(int)> task;
    std::size_t generation = 0;
    int remaining = 0;
    bool stopping = false;
    std::array<std::jthread, count - 1> threads;

    EngramReadWorkers() {
        for (int i = 1; i < count; ++i) threads[i - 1] = std::jthread([this, i](std::stop_token stop) {
            std::size_t observed = 0;
            std::unique_lock lock(mutex);
            while (wake.wait(lock, stop, [&] { return stopping || generation != observed; })) {
                if (stopping) break;
                observed = generation;
                lock.unlock();
                task(i);
                lock.lock();
                if (--remaining == 0) done.notify_one();
            }
        });
    }
    ~EngramReadWorkers() {
        { std::lock_guard lock(mutex); stopping = true; }
        wake.notify_all();
    }
    template<class F> void run(F&& work) {
        {
            std::lock_guard lock(mutex);
            task = std::forward<F>(work);
            remaining = count - 1;
            ++generation;
        }
        wake.notify_all();
        task(0);
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return remaining == 0; });
        task = {};
    }
};

template<class T>
struct Release {
    sycl::queue* queue;
    ScratchPool* pool = nullptr;
    std::size_t bytes = 0;
    bool host = false;
    bool device = false;
    bool borrowed = false;
    void operator()(T* ptr) const {
        if (borrowed) return;
        if (pool && device) { pool->release_device(ptr, bytes); return; }
        if (pool && host) { pool->release_host(ptr, bytes); return; }
        if (pool) { pool->release(ptr, bytes); return; }
        if (ptr && op_sync().active) {
            try { op_sync().deferred_free.emplace_back(queue, static_cast<void*>(ptr)); return; }
            catch (const std::bad_alloc&) { queue->wait(); }
        }
        tracked_free(ptr, *queue);
    }
};
template<class T>
using Buffer = std::unique_ptr<T[], Release<T>>;

class TokenForward {
public:
    TokenForward(sycl::queue& q, const std::filesystem::path& path, const Tree& inventory,
                 std::size_t resident_weight_budget = 0, bool protected_kv = false, bool allow_fresh = true, bool xmx_router = false, bool gpu_attention_prepare = false, bool fast_router = false, bool matrix_attention = false)
        : queue(q), file(path), tables(path), banks(inventory.at("banks")), g(inventory), scratch{&q}, states(g.layers.size()),
          use_xmx_router(xmx_router), use_gpu_attention_prepare(gpu_attention_prepare), use_fast_router(fast_router), use_matrix_attention(matrix_attention), use_protected_kv(protected_kv), allow_fresh_prefill(allow_fresh),
          router_workgroup_supported(q.get_device().get_info<sycl::info::device::max_work_group_size>() >= 512),
          mixer_subgroup_supported([&] { const auto sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
              return std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end(); }()),
          resident_remaining(resident_weight_budget), resident_total(resident_weight_budget) {
        if (!g.sigmoid_gdn)
            throw std::invalid_argument("SYCL Qwen4 eager forward requires sigmoid GDN");
        ops::submission().skip_dependencies = q.has_property<sycl::property::queue::in_order>();
        op_sync().extra_queue = &queue;
    }

    // Drop the row-major expert copies once their lane layout exists (see moe_lanes); for runs that never use the legacy kernels.
    const char* export_dir = std::getenv("SHIFTER_B70_EXPORT_STATE");
    // In process (D50) the exported state goes to a pinned host arena instead of files; the importer reads it in place, layer by
    // layer; see wait_window_adopted for when it may submit work of its own.
    bool export_in_memory = false;
    struct PendingExport { std::string name; std::size_t at, bytes; };
    std::vector<PendingExport> export_pending;        // guarded by export_mutex once a prompt runs
    char* export_arena = nullptr;
    std::size_t export_arena_bytes = 0, export_used = 0;
    struct ExportedLayer { int layer; std::size_t first, last; sycl::event done; };
    std::vector<ExportedLayer> export_layers;
    std::size_t export_marked = 0;                   // entries of export_pending covered by a layer mark
    bool export_closed = false;
    // D74: a prompt longer than one window runs window by window inside one run(). Each window's layers export their rows as they end (the
    // KV rows behind the earlier windows' rows, the QSA index rows into one of two stage slots) and the importer takes them unit by unit,
    // unit = window * layers + layer. `export_window_tokens` is the window size (0: the prompt is one window); `export_consumed` counts the
    // units the importer is done with (it asks for the next one only then); a window waits for all units before it (wait_window_adopted).
    // `export_abandoned`: the importer is gone (the run must not wait).
    int export_window_tokens = 0;
    std::size_t export_consumed = 0;
    bool export_abandoned = false;
    std::mutex export_mutex;
    std::condition_variable export_signal;
    void set_export_window(int tokens) { export_window_tokens = tokens; }
    // The layers this card runs, [first_layer, stop_layer): all of them, or a stage of a split model, which takes its prompt in chunks.
    using StageChunk = InProcessPrefill::Chunk;
    int stage_end = 0;                               // tokens the kept state covers
    const char* stage_output() const { return stage_out.get(); }
    void set_layers(int first, int stop) {
        if (first < 0 || stop <= first || stop > int(g.layers.size())) throw std::invalid_argument("invalid layer range");
        first_layer = first; stop_layer = stop;
    }
    bool owns(int layer) const { return layer >= first_layer && layer < stop_layer; }
    int export_unit(int first, int layer) const {
        return export_window_tokens > 0 ? first / export_window_tokens * int(g.layers.size()) + layer : layer;
    }
    // The stage slot (in rows) of the window starting at `first`: two slots, alternating.
    std::size_t export_stage_row(int first) const {
        if (stage) return 0;                         // each chunk is adopted before the next one starts
        return export_window_tokens > 0 ? std::size_t(first / export_window_tokens % 2) * std::size_t(export_window_tokens) : std::size_t(first);
    }
    // One thread at a time submits to the device during a prompt: the importer submits kernels of its own when it adopts a window's
    // state. So a window starts only when the importer has taken every unit of the windows before it, and the importer
    // gets the last unit of a window only when this thread waits here, or has ended (wait_exported).
    std::size_t export_held = 0;                     // windows finished when this thread last waited here
    void wait_window_adopted(int first) {
        if (export_window_tokens <= 0 || !export_in_memory || first == 0) return;
        const auto window = std::size_t(first / export_window_tokens);
        std::unique_lock lock(export_mutex);
        export_held = window;
        export_signal.notify_all();
        export_signal.wait(lock, [&] { return export_abandoned || export_consumed >= window * g.layers.size(); });
    }
    void abandon_exports() {
        { const std::lock_guard lock(export_mutex); export_abandoned = true; }
        export_signal.notify_all();
    }
    void mark_layer_exported(int layer, std::size_t first) {
        auto done = queue.ext_oneapi_submit_barrier();
        {
            const std::lock_guard lock(export_mutex);
            export_layers.push_back({layer, first, export_pending.size(), std::move(done)});
            export_marked = export_pending.size();
        }
        export_signal.notify_all();
    }
public:
    struct PlaneView { std::string name; const char* data; std::size_t bytes; };
    // The planes exported by `layer` (after its copies finished), or, for layer -1, the ones exported after the last layer.
    std::vector<PlaneView> wait_exported(int layer) {
        sycl::event done;
        std::size_t first = 0, last = 0;
        {
            std::unique_lock lock(export_mutex);
            // Asking for a unit means every unit before it has been taken (layer -1: all of them).
            export_consumed = layer >= 0 ? std::max(export_consumed, std::size_t(layer)) : std::size_t(-1);
            export_signal.notify_all();
            const auto marked = [&] { return std::any_of(export_layers.begin(), export_layers.end(), [&](const auto& e) { return e.layer == layer; }); };
            const auto layers = std::size_t(stop_layer);     // of a stage (one window): its last layer ends the chunk
            const bool ends_window = layer >= 0 && std::size_t(layer + 1) % layers == 0;
            export_signal.wait(lock, [&] {
                return export_closed || (layer >= 0 && marked() && (!ends_window || export_held >= std::size_t(layer + 1) / layers));
            });
            if (layer < 0) { first = export_marked; last = export_pending.size(); }
            else {
                const auto found = std::find_if(export_layers.begin(), export_layers.end(), [&](const auto& e) { return e.layer == layer; });
                if (found == export_layers.end()) throw std::runtime_error("the prefill ended before layer " + std::to_string(layer) + " was exported");
                done = found->done; first = found->first; last = found->last;
            }
        }
        if (layer >= 0) done.wait_and_throw();
        const std::lock_guard lock(export_mutex);
        std::vector<PlaneView> views;
        for (auto i = first; i < last; ++i) views.push_back({export_pending[i].name, export_arena + export_pending[i].at, export_pending[i].bytes});
        return views;
    }
    void close_exports() {
        { const std::lock_guard lock(export_mutex); export_closed = true; }
        export_signal.notify_all();
    }
    // Everything exported this prompt (after the queue drained).
    std::vector<PlaneView> exported_planes() {
        const std::lock_guard lock(export_mutex);
        std::vector<PlaneView> views;
        for (const auto& plane : export_pending) views.push_back({plane.name, export_arena + plane.at, plane.bytes});
        return views;
    }
    std::vector<int> feature_layers = layer_list(std::getenv("SHIFTER_B70_EXPORT_FEATURES"));    // whose token mixers' inputs a caller wants
    static std::vector<int> layer_list(const char* text) {
        std::vector<int> layers;
        while (text && *text) {
            layers.push_back(std::atoi(text));
            text = std::strchr(text, ',');
            if (text) ++text;
        }
        return layers;
    }
    // Device to pinned host memory by a kernel. A queue memcpy goes through the DMA engine, which is busy with the weight copies of
    // the next layers during an in-process prefill; every kernel queued behind such a copy would wait for them.
    void copy_to_host(void* dst, const void* src, std::size_t bytes, bool widen = false) {
        if (!bytes) return;
        if (widen) {   // BF16 words become FP32 words (the engine keeps FP32 histories and index inputs)
            auto* out = static_cast<std::uint32_t*>(dst); const auto* in = static_cast<const std::uint16_t*>(src);
            queue.parallel_for(sycl::range<1>(bytes / 2), [=](sycl::id<1> i) { out[i] = std::uint32_t(in[i]) << 16; });
            return;
        }
        const auto bits = reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | bytes;
        if ((bits & 15) == 0) {
            auto* out = static_cast<sycl::uint4*>(dst); const auto* in = static_cast<const sycl::uint4*>(src);
            queue.parallel_for(sycl::range<1>(bytes / 16), [=](sycl::id<1> i) { out[i] = in[i]; });
        } else if ((bits & 3) == 0) {
            auto* out = static_cast<std::uint32_t*>(dst); const auto* in = static_cast<const std::uint32_t*>(src);
            queue.parallel_for(sycl::range<1>(bytes / 4), [=](sycl::id<1> i) { out[i] = in[i]; });
        } else {
            auto* out = static_cast<std::uint8_t*>(dst); const auto* in = static_cast<const std::uint8_t*>(src);
            queue.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> i) { out[i] = in[i]; });
        }
    }

    // Device buffers of the receiving process (its own allocations) that planes of the exported state are written
    // into directly, in their final layout, instead of travelling through the host: "<layer>.rec" (recurrent state, fp32),
    // "<layer>.conv" (convolution history, widened to fp32), "<layer>.kv" (kv516 rows: key 256 | value 256 | key scale 2 |
    // value scale 2), "<layer>.qsa" (the index input rows, widened to fp32), "features.ring" (the rows of the feature layers, BF16
    // [tap][4096][width], a row at its position modulo 4096).
    struct DirectSink { std::uint8_t* pointer = nullptr; std::size_t bytes = 0; };
    std::unordered_map<std::string, DirectSink> direct_sinks;
    void set_media(PromptMedia next) {
        for (const auto& rows : next.rows)
            if (rows.values.size() != std::size_t(rows.count) * g.width) throw std::invalid_argument("image rows do not have the model's width");
        media = std::move(next);
        attention_rotary_factors.clear();           // both hold factors of the prompt before
        rotary_chunk = {};
    }
    void set_direct_sink(const std::string& key, void* pointer, std::size_t bytes) { direct_sinks[key] = {static_cast<std::uint8_t*>(pointer), bytes}; }
    void clear_direct_sinks() { direct_sinks.clear(); }
    bool save_direct(const std::string& name, const void* source, std::size_t bytes, bool append, bool widen, std::size_t at = 0) {
        if (direct_sinks.empty()) return false;

        const auto dot = name.find('.');
        if (dot == std::string::npos) return false;
        const auto layer = name.substr(0, dot), plane = name.substr(dot + 1);
        const auto find = [&](const char* role) -> const DirectSink* {
            const auto found = direct_sinks.find(layer + "." + role);
            return found == direct_sinks.end() ? nullptr : &found->second;
        };
        if (plane == "rec" || plane == "conv" || plane == "qsaf") {
            const auto* sink = find(plane == "qsaf" ? "qsa" : plane.c_str());
            if (!sink) return false;
            if (plane == "conv") widen = true;   // the engine's history is FP32, the SYCL convolution keeps BF16
            if (append || at + (widen ? bytes * 2 : bytes) > sink->bytes) throw std::runtime_error("direct state plane does not fit: " + name);
            copy_to_host(sink->pointer + at, source, bytes, widen);
            return true;
        }
        if (plane == "k" || plane == "v" || plane == "ks" || plane == "vs") {
            const auto* sink = find("kv");
            if (!sink) return false;
            const bool scale = plane.size() == 2;
            // `at`: the byte offset of these rows in the plane (a window after the first writes its rows behind the earlier ones)
            const std::size_t rows = bytes / (scale ? 2 : 256), row0 = at / (scale ? 2 : 256), column = plane == "k" ? 0 : plane == "v" ? 256 : plane == "ks" ? 512 : 514;
            if (append || (row0 + rows) * 516 > sink->bytes) throw std::runtime_error("direct state plane does not fit: " + name);
            if (!scale) {
                auto* out = reinterpret_cast<std::uint32_t*>(sink->pointer) + column / 4 + row0 * 129; const auto* in = static_cast<const std::uint32_t*>(source);
                queue.parallel_for(sycl::range<1>(rows * 64), [=](sycl::id<1> i) { out[(i[0] / 64) * 129 + i[0] % 64] = in[i[0]]; });
            } else {
                auto* out = reinterpret_cast<std::uint16_t*>(sink->pointer) + column / 2 + row0 * 258; const auto* in = static_cast<const std::uint16_t*>(source);
                queue.parallel_for(sycl::range<1>(rows), [=](sycl::id<1> i) { out[i[0] * 258] = in[i[0]]; });
            }
            return true;
        }
        return false;
    }

    // The rows of the feature layer number `tap` at positions first..first+count-1 (at most 4,096), into the caller's ring on the card.
    // False: there is none.
    bool save_feature_rows(int tap, const Bf16* rows, int first, int count) {
        const auto found = direct_sinks.find("features.ring");
        if (!export_in_memory || found == direct_sinks.end()) return false;
        constexpr std::size_t length = 4096, row = 2048 * sizeof(Bf16);
        if (count > int(length) || std::size_t(tap + 1) * length * row > found->second.bytes) throw std::runtime_error("the feature rows do not fit the ring");
        for (int done = 0; done < count;) {
            const std::size_t at = std::size_t(first + done) % length;
            const int part = int(std::min(std::size_t(count - done), length - at));
            copy_to_host(found->second.pointer + (std::size_t(tap) * length + at) * row, rows + std::size_t(done) * 2048, std::size_t(part) * row);
            done += part;
        }
        return true;
    }

    // `at`: the byte offset of this part in a direct sink (a prefill window whose layers run in slices writes its rows in parts).
    void save_plane(std::string name, const void* ptr, size_t bytes, bool append=false, bool widen=false, std::size_t at=0) {
        if (!ptr) throw std::runtime_error("missing SYCL state " + name);
        if (export_in_memory) {
            if (save_direct(name, ptr, bytes, at ? false : append, widen, at)) return;
            // Queue-ordered copy into the pinned arena. The arena is fixed for the prompt (the importer holds views into it), and
            // a prompt is one window here, so no plane is appended to.
            if (append) throw std::runtime_error("in-process export does not append planes: " + name);
            const std::size_t stored = widen ? bytes * 2 : bytes;
            export_used = (export_used + 63) & ~std::size_t(63);
            if (export_used + stored > export_arena_bytes) throw std::runtime_error("the state export arena is too small for " + name);
            copy_to_host(export_arena + export_used, ptr, bytes, widen);
            {
                const std::lock_guard lock(export_mutex);
                export_pending.push_back({std::move(name), export_used, stored});
            }
            export_used += stored;
            return;
        }
        std::vector<char> host(bytes);
        queue.memcpy(host.data(),ptr,bytes).wait_and_throw();
        std::ofstream out(std::filesystem::path(export_dir)/name, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
        if (!out.write(host.data(),bytes) || !out.flush()) throw std::runtime_error("cannot export " + name);
    }
    void set_lanes_only_default(bool value) { lanes_only_default = value; }
    // D50: run over external weights and keep the exported state in memory.
    void enable_in_process(std::shared_ptr<ExternalWeights> weights) {
        export_in_memory = true;
        scratch.trim_shared();
        scratch.migrating = false;
        export_dir = "";
        jit_dense = true;
        external = std::move(weights);
        register_draft_layer();
    }
    // What a caller can read of every prompt token: the token embeddings ([tokens][width]) and the final residual streams
    // ([tokens][streams * width]) of a window, on the device, valid until the call returns its queued work. A prompt
    // names a registered reader or none; it queues its work before the window's last layer is handed to the importer.
    struct FinalRows { const Bf16* embedding; const Bf16* residual; int first, tokens; bool last; };
    std::function<void(const FinalRows&)> final_rows;
    std::map<std::string, std::function<void(const FinalRows&)>> final_row_readers;
    void begin_external_prompt(const PromptFeatures& features) {
        feature_layers = features.layers;
        final_rows = nullptr;
        if (!features.reader.empty()) {
            const auto reader = final_row_readers.find(features.reader);
            if (reader == final_row_readers.end()) throw std::invalid_argument("no reader of the final rows named " + features.reader);
            final_rows = reader->second;
        }
        // Pinned host memory for the planes that travel through the host: every plane of a prompt without direct sinks; with them only
        // the route histories, the PLE history and the draft layer's last row.
        const std::size_t wanted = std::size_t(direct_sinks.empty() ? 768 : 256) << 20;
        if (export_arena && export_arena_bytes != wanted) {
            queue.wait();
            tracked_free(export_arena, queue);
            export_arena = nullptr;
        }
        if (!export_arena) {
            export_arena_bytes = wanted;
            export_arena = static_cast<char*>(tracked_malloc_host(export_arena_bytes, queue));
            if (!export_arena) throw_bad_alloc(__LINE__);
        }
        export_used = 0;
        external_miss_bytes = external_file_bytes = 0;
        external_begin_prompt();
        trace_origin = std::chrono::steady_clock::now();
    }
    void wait_queue() { queue.wait_and_throw(); }
    std::size_t row_bytes() const { return std::size_t(g.full_width()) * sizeof(Bf16); }
    ScratchPool::Calls take_scratch_calls() { auto calls = scratch.calls; scratch.calls = {}; return calls; }
    std::size_t take_dense_built() { const auto built = jit_dense_built; jit_dense_built = 0; return built; }
    // Device memory the module keeps between prompts: weights built or loaded for the resident set (dense A8 layouts, head, engram)
    // and the rotating expert banks.
    std::size_t resident_bytes() const { return resident_total - resident_remaining; }
    std::pair<std::size_t, std::size_t> cached_bytes() const { return {scratch.device_cached_bytes, scratch.cached_bytes}; }
    // The device grant (bytes of device + shared USM this module may hold; 0: none) and the stream-ordered scratch arena's size.
    // Maps the pages of the Engram tables, which the page cache holds by now: a prompt reads ten rows or more a token at random places, and a
    // first touch is a page fault each (20 ms of a prompt of 7,691 tokens on 12 threads).
    void map_tables() {
        if (!tables.mapped() || !owns(g.ple_layer)) return;
        const auto lookup = std::string(text) + "layers." + std::to_string(g.ple_layer) + ".ple.ple_embedding.ngram_embedding.shard_";
        for (int i = 0; i < g.ple_shards; ++i)
            for (const auto& [name, field] : desc(lookup + std::to_string(i) + ".weight").fields)
                for (const auto& part : field.segments) tables.populate(part[0], std::size_t(part[1]) * part[2]);
    }
    void set_slice(int tokens) { prefill_slice = std::max(0, tokens); }
    // D67: the expert banks of every layer are resident in the lane layout (converted in place by the engine's store): the lane
    // GEMMs read them directly. The row-major readers of the session refuse these banks (require_row_major).
    void set_lane_store(bool enabled) {
        lane_store = enabled;
        lane_store_layers.assign(g.layers.size(), {});
        lane_store_tables.clear();
        lane_store_tables.resize(g.layers.size());
        if (!enabled) return;
        for (int layer = first_layer; layer < stop_layer; ++layer)
            for (const char* name : {"gate_up_proj", "down_proj"})
                row_major_released.insert("model.language_model.layers." + std::to_string(layer) + ".mlp.experts." + name);
    }
    bool lane_store_enabled() const { return lane_store; }
    // D72 A3: the layers whose slot banks hold the lane layout (the engine's store converts on write): the lane GEMMs read the
    // resident experts in place through the per-expert tables, and only the misses (staged row-major) are converted, into miss banks.
    void set_lane_slots(const std::vector<bool>& layers) { lane_slot_layers.assign(layers.begin(), layers.end()); }
    bool lane_slot_layer(int layer) const { return layer < int(lane_slot_layers.size()) && lane_slot_layers[layer]; }
    std::vector<char> lane_slot_layers;
    // `resident`: every weight is on the card, so what is built from them stays between prompts, inside the grant (0: no limit).
    void configure_memory(std::size_t grant_bytes, std::size_t arena_bytes, bool resident) {
        memory_ledger().limit = grant_bytes;
        scratch.arena_bytes = arena_bytes;
        resident |= grant_bytes == 0;
        scratch.decide_classes(resident && !std::getenv("SHIFTER_B70_NO_SIZE_CLASSES"));
        const bool keep = resident && !std::getenv("SHIFTER_B70_NO_KEEP_LAZY");
        if (keep_lazy && !keep) { queue.wait_and_throw(); drop_lazy(true); }
        keep_lazy = keep;
    }
    struct ArenaStats { std::size_t capacity, used, peak, served, refused; };
    ArenaStats arena_stats() const { return {scratch.arena.capacity, scratch.arena.used, scratch.arena.peak, scratch.arena.served, scratch.arena.refused}; }
    std::size_t bank_bytes() const { return external_bank_bytes * external_bank.size(); }
    // Before the prefill thread starts: forget the previous prompt's marks, so a waiter never sees them.
    void begin_exports() {
        const std::lock_guard lock(export_mutex);
        export_pending.clear(); export_layers.clear(); export_marked = 0; export_closed = false;
        export_consumed = 0; export_held = 0; export_abandoned = false; export_window_tokens = 0;
    }
    std::array<std::uint64_t, 3> external_counters() const { return {external_miss_bytes, external_file_bytes, external_copied_bytes}; }
    void reset() {
        states.clear();
        states.resize(g.layers.size());
        engram_history.reset();
        capacity = 0;
        stage_end = 0;
    }

    // Host memory to pinned memory, on a few threads: a chunk of 8,192 rows is 128 MiB.
    static void copy_rows(char* to, const char* from, std::size_t bytes) {
        const int workers = int(std::clamp<std::size_t>(bytes >> 23, 1, 4));
        const auto part = (bytes / workers + 63) / 64 * 64;
        std::vector<std::jthread> threads;
        for (int i = 1; i < workers; ++i)
            threads.emplace_back([=] { const auto at = std::min(bytes, i * part); std::memcpy(to + at, from + at, std::min(part, bytes - at)); });
        std::memcpy(to, from, std::min(part, bytes));
    }
    void pin_rows(Buffer<char>& buffer, std::size_t& held, std::size_t bytes) {
        if (bytes <= held) return;
        queue.wait();
        buffer.reset();
        held = 0;
        buffer.reset(static_cast<char*>(tracked_malloc_host(bytes, queue)));
        if (!buffer) throw_bad_alloc(__LINE__);
        held = bytes;
    }
    // Takes the rows of a chunk from the caller's memory, before the chunk's thread starts.
    void stage_rows(const StageChunk& chunk, int tokens) {
        if (!chunk.rows) return;
        const auto bytes = std::size_t(tokens) * g.full_width() * (chunk.rows_bf16 ? sizeof(Bf16) : sizeof(float));
        pin_rows(stage_in, stage_in_bytes, bytes);
        copy_rows(stage_in.get(), static_cast<const char*>(chunk.rows), bytes);
    }
    // The residual rows a stage receives. Kernels read the pinned rows when expert copies keep the copy engine busy (see copy_to_host).
    Buffer<Bf16> received_rows(int tokens) {
        const auto values = std::size_t(tokens) * g.full_width();
        auto residual = gpu_workspace<Bf16>(values);
        auto* out = residual.get();
        if (!stage->rows_bf16) {
            const auto* in = reinterpret_cast<const std::uint32_t*>(stage_in.get());
            // An explicit group size: the wrapper around a plain range has a load that the gate (rule7.py) does not pass.
            settle(queue.parallel_for(sycl::nd_range<1>(values, 32), [=](sycl::nd_item<1> item) {      // to the nearest, ties to even
                const auto i = item.get_global_id(0);
                const auto bits = in[i];
                out[i] = Bf16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            }));
        } else if (lane_store) settle(queue.memcpy(out, stage_in.get(), values * sizeof(Bf16)));
        else copy_to_host(out, stage_in.get(), values * sizeof(Bf16));
        return residual;
    }
    // Room for `needed` positions in the planes that grow with the prompt. A chunk does not tell how long the prompt will be, so they double.
    void reserve_positions(int needed, int limit) {
        if (needed <= capacity) return;
        const int before = capacity;
        const int grown = std::max(needed, std::min(std::max(2 * capacity, 16384), limit));
        const auto enlarge = [&](auto& buffer, std::size_t held, std::size_t wanted) {
            using T = std::remove_reference_t<decltype(buffer[0])>;
            if (!buffer) return;
            auto larger = allocate_device<T>(wanted);
            queue.memcpy(larger.get(), buffer.get(), held * sizeof(T)).wait_and_throw();
            buffer = std::move(larger);
        };
        const auto rows = std::size_t(before) * g.kv_heads, more = std::size_t(grown) * g.kv_heads;
        const auto pairs = [&](int positions) { return ((std::size_t(positions) + 1) / 2) * 2 * g.kv_heads * g.attn_dim; };
        const int blocks = grown / g.compression + 64;
        for (auto& state : states) {
            enlarge(state.protected_key, rows * g.attn_dim, more * g.attn_dim);
            enlarge(state.protected_value, rows * g.attn_dim, more * g.attn_dim);
            enlarge(state.protected_key_scale, rows, more);
            enlarge(state.protected_value_scale, rows, more);
            enlarge(state.protected_key_pair, pairs(before), pairs(grown));
            if (state.index_pooled && state.index_blocks_capacity < blocks) {
                auto larger = Buffer<std::uint16_t>(tracked_malloc_device<std::uint16_t>(std::size_t(blocks) * g.index_dim, queue),
                                                    Release<std::uint16_t>{&queue});
                if (!larger) throw_bad_alloc(__LINE__);
                queue.memcpy(larger.get(), state.index_pooled.get(),
                             std::size_t(state.index_blocks_capacity) * g.index_dim * sizeof(std::uint16_t)).wait_and_throw();
                state.index_pooled = std::move(larger);
                state.index_blocks_capacity = blocks;
            }
        }
        capacity = grown;
    }
    // See InProcessPrefill::adopt.
    void adopt(int position, int limit, const std::map<std::string, std::vector<char>>& planes) {
        if (position < 1 || position % g.compression || position > std::min(limit, int(g.max_context)))
            throw std::invalid_argument("a kept state ends with a block of the index, within the context");
        reset();
        reserve_positions(position, limit);
        const auto load = [&](void* to, const std::string& name, std::size_t bytes) {
            const auto found = planes.find(name);
            if (found == planes.end() || found->second.size() != bytes) throw std::invalid_argument("missing or wrong state plane: " + name);
            queue.memcpy(to, found->second.data(), bytes);
        };
        const int blocks = position / g.compression, blocks_capacity = capacity / g.compression + 64;
        for (int layer = first_layer; layer < stop_layer; ++layer) {
            auto& state = states[layer];
            const auto name = std::to_string(layer);
            // The recurrent states lie in the owner's buffers on this card, where the session leaves them after a prompt.
            if (const auto conv = direct_sinks.find(name + ".conv"); conv != direct_sinks.end()) {
                const auto& rec = direct_sinks.at(name + ".rec");
                const std::size_t values = 3 * std::size_t(g.gdn_channels()), recurrent = std::size_t(g.v_heads) * g.gdn_value_dim * g.gdn_dim;
                if (conv->second.bytes != values * sizeof(float) || rec.bytes != recurrent * sizeof(float))
                    throw std::invalid_argument("the owner's recurrent state has another size");
                state.conv_history = zero_state<Bf16>(values, true);
                state.recurrence = zero_state<float>(recurrent, true);
                queue.memcpy(state.recurrence.get(), rec.pointer, rec.bytes);
                narrow_rows(reinterpret_cast<const std::uint32_t*>(conv->second.pointer), state.conv_history.get(), values);
                continue;
            }
            const auto cache = protected_cache(state);
            if (!cache.rows) throw std::invalid_argument("a kept state needs the owner's attention cache");
            adopt_rows(cache, position);
            state.index_pooled = allocate_device<std::uint16_t>(std::size_t(blocks_capacity) * g.index_dim);
            state.index_pending = allocate_device<std::uint16_t>(std::size_t(g.compression) * g.index_dim);
            state.index_blocks_capacity = blocks_capacity;
            load(state.index_pooled.get(), name + ".keys", std::size_t(blocks) * g.index_dim * sizeof(std::uint16_t));
            state.index_position = position;
        }
        if (owns(g.ple_layer)) {
            const auto values = std::size_t(g.ple_taps - 1) * g.ngrams * g.full_width();
            engram_history = zero_state<Bf16>(values, true);
            load(engram_history.get(), "ple", values * sizeof(Bf16));
        }
        if (planes.contains("mtp.tap")) {
            const auto values = std::size_t(g.full_width());
            if (!draft_carry) draft_carry = allocate_device<Bf16>(values);
            load(draft_carry.get(), "mtp.tap", values * sizeof(Bf16));
        }
        queue.wait_and_throw();
        stage_end = position;
    }
    // FP32 to BF16, to the nearest, ties to even.
    void narrow_rows(const std::uint32_t* from, Bf16* to, std::size_t values) {
        queue.parallel_for(sycl::nd_range<1>((values + 31) / 32 * 32, 32), [=](sycl::nd_item<1> item) {
            const auto i = item.get_global_id(0);
            if (i >= values) return;
            const auto bits = from[i];
            to[i] = Bf16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        });
    }
    // The session's own copies of what the owner's rows hold: the scales, and the key codes with the two positions of a pair side by side.
    void adopt_rows(const ops::ProtectedVectorKv& cache, std::size_t positions) {
        constexpr std::size_t words = ops::ProtectedVectorKv::owner_row / 4, chunk = 8;     // of 32 channels
        const auto* from = reinterpret_cast<const std::uint32_t*>(cache.rows);
        auto* pair = reinterpret_cast<std::uint32_t*>(cache.key_pair);
        auto* key_scale = reinterpret_cast<std::uint16_t*>(cache.key_scale); auto* value_scale = reinterpret_cast<std::uint16_t*>(cache.value_scale);
        const std::size_t heads = g.kv_heads, rows = positions * heads;
        queue.parallel_for(sycl::nd_range<1>((rows + 31) / 32 * 32, 32), [=](sycl::nd_item<1> item) {
            const auto row = item.get_global_id(0);
            if (row >= rows) return;
            const auto scales = from[row * words + 128];
            key_scale[row] = std::uint16_t(scales); value_scale[row] = std::uint16_t(scales >> 16);
        });
        // Positions and heads are two axes of the range: a kernel of this card must not divide integers.
        if (pair) queue.parallel_for(sycl::nd_range<3>({positions, heads, 64}, {1, 1, 64}), [=](sycl::nd_item<3> item) {
            const auto position = item.get_group(0), head = item.get_group(1), word = item.get_local_id(2);
            pair[((position >> 1) * heads + head) * 128 + (word >> 3) * 16 + (position & 1) * chunk + (word & 7)] =
                from[(position * heads + head) * words + word];
        });
    }

    // One chunk of a stage. Returns the last position's scores, or leaves the rows for the next stage in stage_out.
    std::vector<float> run_chunk(std::span<const int> ids, const StageChunk& chunk, ForwardTiming& timing) {
        const int first = chunk.first, tokens = int(ids.size()) - first;
        if (first == 0) reset();
        if (first != stage_end || tokens < 1 || int(ids.size()) > std::min(chunk.limit, int(g.max_context)))
            throw std::invalid_argument("a stage's chunk must continue its state within the context");
        if (bool(chunk.rows) != (first_layer > 0) || chunk.scores && stop_layer != int(g.layers.size()))
            throw std::invalid_argument("a stage needs the rows of the one before it, and only the last one has scores");
        for (const int id : ids)
            if (id < 0 || id >= g.vocab) throw std::invalid_argument("Qwen4 token ID outside the vocabulary");
        reserve_positions(first + tokens, chunk.limit);
        struct Running {
            TokenForward& forward;
            ~Running() { forward.stage = nullptr; }
        } running{*this};
        stage = &chunk;
        active_timing = nullptr;
        prefill_timing = &timing;
        use_a8_projections = true;
        auto residual = window(ids, first, tokens, {});
        allow_prepacked_experts = true;
        std::vector<float> logits;
        if (chunk.scores) {
            auto scores = score_window(residual.get() + std::size_t(tokens - 1) * g.full_width(), 1);
            logits.resize(g.vocab);
            std::transform(scores.get(), scores.get() + g.vocab, logits.begin(), bf16_value);
        } else if (stop_layer < int(g.layers.size())) {
            const auto bytes = std::size_t(tokens) * g.full_width() * sizeof(Bf16);
            pin_rows(stage_out, stage_out_bytes, bytes);
            queue.memcpy(stage_out.get(), residual.get(), bytes);
        }
        if (owns(g.ple_layer))
            save_plane("ple", engram_history.get(), std::size_t(g.ple_taps - 1) * g.ngrams * g.full_width() * sizeof(Bf16));
        queue.wait_and_throw();
        stage_end = first + tokens;
        return logits;
    }

    std::vector<float> run(std::span<const int> ids, const LayerObserver& observe,
                           const ScoreObserver& observe_scores, int score_from,
                           int prefill_tokens = 0, int prefill_chunk = 64, ForwardTiming* timing = nullptr,
                           bool a8_projections = false) {
        if (ids.empty() || ids.size() > std::size_t(g.max_context))
            throw std::invalid_argument("SYCL Qwen4 eager forward requires a nonempty sequence within model capacity");
        for (int id : ids)
            if (id < 0 || id >= g.vocab) throw std::invalid_argument("Qwen4 token ID outside the vocabulary");
        capacity = int(ids.size());
        if (score_from < 0 || score_from >= capacity)
            throw std::invalid_argument("Qwen4 score start lies outside the sequence");
        if (timing && (prefill_tokens <= 0 || prefill_tokens > capacity || prefill_chunk <= 0))
            throw std::invalid_argument("Invalid Qwen4 benchmark prefill size or chunk");
        const int prefill_end = timing ? prefill_tokens : capacity;
        using Clock = std::chrono::steady_clock;
        auto phase_start = Clock::now();
        std::vector<float> logits;
        auto process = [&](int first, int count) {
            const bool decoding = first >= prefill_end;
            active_timing = decoding ? timing : nullptr;
            prefill_timing = decoding ? nullptr : timing;
            use_a8_projections = a8_projections && !decoding;
            auto residual = window(ids, first, count, observe);
            allow_prepacked_experts = true;
            static const bool window_times = std::getenv("SHIFTER_B70_WINDOW_TIMES") != nullptr;
            if (window_times && !decoding) {
                static auto previous_end = Clock::now();
                queue.wait();
                const auto now = Clock::now();
                std::fprintf(stderr, "WINDOW first %d count %d %.2f ms (cached device %.0f MB, shared %.0f MB)\n", first, count,
                             std::chrono::duration<double, std::milli>(now - (first == 0 ? phase_start : previous_end)).count(),
                             double(scratch.device_cached_bytes) / 1048576.0, double(scratch.cached_bytes) / 1048576.0);
                previous_end = now;
            }
            if (observe_scores && first + count > score_from) {
                const int skip = std::max(0, score_from - first);
                logits.resize(g.vocab);
                if (a8_projections) {
                    // Score each position using the same single-row head as timed prefill.
                    for (int row = skip; row < count; ++row) {
                        auto scores = score_window(residual.get() + std::size_t(row) * g.full_width(), 1);
                        std::transform(scores.get(), scores.get() + g.vocab, logits.begin(), bf16_value);
                        observe_scores(logits);
                    }
                } else {
                    auto scores = score_window(residual.get() + std::size_t(skip) * g.full_width(), count - skip);
                    for (int row = 0; row < count - skip; ++row) {
                        const auto* begin = scores.get() + std::size_t(row) * g.vocab;
                        std::transform(begin, begin + g.vocab, logits.begin(), bf16_value);
                        observe_scores(logits);
                    }
                }
            } else if (decoding || first + count == prefill_end) {
                const auto head_start = Clock::now();
                const auto* last = residual.get() + std::size_t(count - 1) * g.full_width();
                logits.resize(g.vocab);
                auto scores = score_window(last, 1);
                std::transform(scores.get(), scores.get() + g.vocab, logits.begin(), bf16_value);
                if (timing && decoding)
                    timing->decode_head_seconds += std::chrono::duration<double>(Clock::now() - head_start).count();
                if (timing && !decoding)
                    timing->prefill_head_seconds += std::chrono::duration<double>(Clock::now() - head_start).count();
            }
            first += count;
            if (timing && first == prefill_end) {
                const auto now = Clock::now();
                timing->prefill_seconds = std::chrono::duration<double>(now - phase_start).count();
                phase_start = now;
            }
        };
        for (int pos = 0; pos < capacity;) {
            const int count = pos >= prefill_end ? 1 : std::min(prefill_chunk, prefill_end - pos);
            process(pos, count);
            pos += count;
        }
        if (timing && prefill_end < capacity)
            timing->decode_seconds = std::chrono::duration<double>(Clock::now() - phase_start).count();
        if (export_dir) {
            save_plane("ple",engram_history.get(),size_t(g.ple_taps-1)*g.ngrams*g.full_width()*sizeof(Bf16));
        }
        if (timing) timing->resident_bytes_remaining = resident_remaining;
        return logits;
    }

    VerifierParity check_transaction(std::span<const int> ids, int prefix, int count, int keep) {
        if (prefix <= 0 || count <= 1 || keep < 0 || keep >= count ||
            std::size_t(prefix) + std::size_t(count) > ids.size() || ids.size() > std::size_t(g.max_context))
            throw std::invalid_argument("Invalid verifier transaction test geometry");
        for (int id : ids)
            if (id < 0 || id >= g.vocab) throw std::invalid_argument("Qwen4 token ID outside the vocabulary");
        capacity = int(ids.size());
        auto prior = window(ids, 0, prefix, {});
        allow_prepacked_experts = true;
        auto checkpoint = save_state();
        VerifierPrefixes prefixes;
        auto verified = verifier_window(ids, prefix, count, prefixes);
        auto verified_scores = score_window(verified.get(), count);
        const auto kept_values = std::size_t(keep) * g.vocab;
        std::vector<Bf16> expected(verified_scores.get(), verified_scores.get() + kept_values);
        VerifierParity result;
        const auto compare = [&](const Bf16* actual, const Bf16* reference, std::size_t n) {
            for (std::size_t i = 0; i < n; ++i) {
                if (actual[i] != reference[i]) ++result.mismatches;
                result.max_absolute_difference = std::max(result.max_absolute_difference,
                    std::fabs(bf16_value(actual[i]) - bf16_value(reference[i])));
            }
            result.values += n;
        };
        std::vector<int> committed(ids.begin(), ids.end());
        committed[prefix + keep] = (committed[prefix + keep] + 1) % g.vocab;
        std::vector<Bf16> prefix_resumed;
        if (keep) {
            restore_prefix(prefixes, keep);
            auto continuation = window(committed, prefix + keep, 1, {});
            auto scores = score_window(continuation.get(), 1);
            prefix_resumed.assign(scores.get(), scores.get() + g.vocab);
        }
        restore_state(checkpoint);
        if (keep) {
            auto accepted = window(ids, prefix, keep, {});
            const auto hidden_values = std::size_t(keep) * g.full_width();
            for (std::size_t i = 0; i < hidden_values; ++i)
                if (accepted[i] != verified[i]) ++result.state_mismatches;
            result.state_values += hidden_values;
            auto accepted_scores = score_window(accepted.get(), keep);
            compare(accepted_scores.get(), expected.data(), kept_values);
        }
        auto continuation = window(committed, prefix + keep, 1, {});
        auto continuation_scores = score_window(continuation.get(), 1);
        std::vector<Bf16> resumed(continuation_scores.get(), continuation_scores.get() + g.vocab);
        if (keep) compare(continuation_scores.get(), prefix_resumed.data(), g.vocab);
        reset();
        capacity = int(ids.size());
        auto causal_prefix = use_protected_kv ? window(committed, 0, prefix, {}) : allocate<Bf16>(0);
        auto causal = use_protected_kv ? window(committed, prefix, keep + 1, {})
                                       : window(committed, 0, prefix + keep + 1, {});
        const auto causal_row = use_protected_kv ? keep : prefix + keep;
        auto causal_scores = score_window(causal.get() + std::size_t(causal_row) * g.full_width(), 1);
        compare(causal_scores.get(), resumed.data(), g.vocab);
        result.rows = keep + 1 + (keep ? 1 : 0);
        return result;
    }

    MtpProbe probe_draft(std::span<const int> ids, int prefix, int depth) {
        if (prefix < 2 || depth <= 0 || depth > 3 || std::size_t(prefix) > ids.size() ||
            std::size_t(prefix) + std::size_t(depth) + 1 > std::size_t(g.max_context))
            throw std::invalid_argument("Invalid Qwen4 MTP probe geometry");
        for (int i = 0; i < prefix; ++i)
            if (ids[i] < 0 || ids[i] >= g.vocab) throw std::invalid_argument("Qwen4 token ID outside the vocabulary");
        if (!banks.contains("mtp.fc_embedding.weight") || !banks.contains("mtp.layers.0.self_attn.q_proj.weight"))
            throw std::invalid_argument("Checkpoint does not contain a Qwen4 MTP draft block");
        capacity = prefix + depth + 1;
        auto target = window(ids, 0, prefix, {});
        auto target_scores = score_window(target.get() + std::size_t(prefix - 1) * g.full_width(), 1);
        const auto argmax = [](const Bf16* scores, int count) {
            int best = 0;
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(bf16_value(scores[i]))) throw std::runtime_error("MTP probe produced nonfinite logits");
                if (bf16_value(scores[i]) > bf16_value(scores[best])) best = i;
            }
            return best;
        };
        MtpProbe result;
        result.pending = argmax(target_scores.get(), g.vocab);
        allow_prepacked_experts = true;
        auto checkpoint = save_state();

        LayerState draft_state;
        const auto& embedding_bank = desc(std::string(text) + "embed_tokens.weight");
        auto context_embeddings = allocate<Bf16>(std::size_t(prefix - 1) * g.width);
        for (int i = 1; i < prefix; ++i) {
            auto row = packed(embedding_bank, ids[i], 1);
            if (row.view.signs || row.view.width != g.width) throw std::invalid_argument("Invalid MTP embedding bank");
            settle(ops::materialize_packed_rows(queue, row.view, row.encoding, 0, 1,
                                         context_embeddings.get() + std::size_t(i - 1) * g.width));
        }
        mtp_block(context_embeddings.get(), target.get(), draft_state, 0, prefix - 1, true);

        const bool reduced_head = banks.contains("mtp.proposal_head.weight") && banks.contains("mtp.proposal_token_ids");
        const auto head_name = reduced_head ? std::string("mtp.proposal_head.weight") : std::string("lm_head.weight");
        const int head_rows = desc(head_name).rows;
        if (reduced_head && desc("mtp.proposal_token_ids").fields.at("weight").bytes !=
                                std::size_t(head_rows) * sizeof(std::int32_t))
            throw std::invalid_argument("MTP proposal token map does not match the proposal head");
        const std::int32_t* token_map = reduced_head ? proposal_map() : nullptr;
        const Bf16* prior = target.get() + std::size_t(prefix - 1) * g.full_width();
        auto previous = allocate<Bf16>(0);
        int token = result.pending;
        const auto draft_start = std::chrono::steady_clock::now();
        for (int i = 0; i < depth; ++i) {
            auto embedding = allocate<Bf16>(g.width);
            auto row = packed(embedding_bank, token, 1);
            settle(ops::materialize_packed_rows(queue, row.view, row.encoding, 0, 1, embedding.get()));
            auto [draft, scores] = mtp_block(embedding.get(), prior, draft_state, prefix - 1 + i, 1, false);
            const int index = argmax(scores.get(), head_rows);
            token = reduced_head ? token_map[index] : index;
            if (token < 0 || token >= g.vocab) throw std::runtime_error("MTP proposal token is outside the vocabulary");
            result.proposals.push_back(token);
            previous = std::move(draft);
            prior = previous.get();
        }
        result.draft_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - draft_start).count();

        std::vector<int> history(ids.begin(), ids.begin() + prefix);
        history.push_back(result.pending);
        history.insert(history.end(), result.proposals.begin(), result.proposals.end());
        const auto verify_start = std::chrono::steady_clock::now();
        auto verified = window(history, prefix, depth + 1, {});
        auto scores = score_window(verified.get(), depth + 1);
        result.verify_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - verify_start).count();
        const auto score_count = std::size_t(depth + 1) * g.vocab;
        std::vector<Bf16> batched(scores.get(), scores.get() + score_count);
        for (int i = 0; i < depth; ++i) {
            if (argmax(batched.data() + std::size_t(i) * g.vocab, g.vocab) != result.proposals[i]) break;
            ++result.accepted;
        }
        restore_state(checkpoint);
        for (int i = 0; i <= depth; ++i) {
            auto causal = window(history, prefix + i, 1, {});
            auto causal_scores = score_window(causal.get(), 1);
            for (int j = 0; j < g.vocab; ++j) {
                const auto expected = batched[std::size_t(i) * g.vocab + j];
                const auto actual = causal_scores[j];
                if (expected != actual) ++result.verification.mismatches;
                result.verification.max_absolute_difference = std::max(result.verification.max_absolute_difference,
                    std::fabs(bf16_value(expected) - bf16_value(actual)));
            }
            ++result.verification.rows;
            result.verification.values += g.vocab;
        }
        return result;
    }

    MtpRounds check_draft_rounds(std::span<const int> ids, int prefix, int depth, int rounds, bool adaptive,
                                 const std::vector<double>& depth_costs_ms, bool exercise_sparse_index) {
        if (prefix < 2 || depth <= 0 || depth > 3 || rounds <= 0 || rounds > 512 ||
            std::size_t(prefix) > ids.size() ||
            std::size_t(prefix) + std::size_t(rounds) * (depth + 1) + 1 > std::size_t(g.max_context))
            throw std::invalid_argument("Invalid Qwen4 MTP rounds geometry");
        for (int i = 0; i < prefix; ++i)
            if (ids[i] < 0 || ids[i] >= g.vocab) throw std::invalid_argument("Qwen4 token ID outside the vocabulary");
        if (!banks.contains("mtp.fc_embedding.weight") || !banks.contains("mtp.layers.0.self_attn.q_proj.weight"))
            throw std::invalid_argument("Checkpoint does not contain a Qwen4 MTP draft block");
        const int required_capacity = prefix + rounds * (depth + 1) + 1;
        const int max_capacity = exercise_sparse_index
            ? std::max(required_capacity, g.selection_budget + g.compression) : required_capacity;
        if (max_capacity > g.max_context) throw std::invalid_argument("Sparse MTP test exceeds model context");
        capacity = max_capacity;
        std::vector<int> history(ids.begin(), ids.begin() + prefix);
        auto target = window(history, 0, prefix, {});
        auto initial_scores = score_window(target.get() + std::size_t(prefix - 1) * g.full_width(), 1);
        const auto argmax = [](const Bf16* scores, int count) {
            int best = 0;
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(bf16_value(scores[i]))) throw std::runtime_error("MTP rounds produced nonfinite logits");
                if (bf16_value(scores[i]) > bf16_value(scores[best])) best = i;
            }
            return best;
        };
        MtpRounds result;
        int pending = argmax(initial_scores.get(), g.vocab);
        result.initial_pending = pending;
        allow_prepacked_experts = true;
        auto retained_taps = allocate<Bf16>(0);
        const Bf16* tap = target.get() + std::size_t(prefix - 1) * g.full_width();
        LayerState draft_state;
        const auto& embedding_bank = desc(std::string(text) + "embed_tokens.weight");
        const auto embed = [&](std::span<const int> tokens) {
            auto output = allocate<Bf16>(tokens.size() * g.width);
            embed_rows(tokens, output.get());
            return output;
        };
        auto context_embeddings = embed(std::span(history).subspan(1));
        mtp_block(context_embeddings.get(), target.get(), draft_state, 0, prefix - 1, true);
        const bool reduced_head = banks.contains("mtp.proposal_head.weight") && banks.contains("mtp.proposal_token_ids");
        const auto head_name = reduced_head ? std::string("mtp.proposal_head.weight") : std::string("lm_head.weight");
        const int head_rows = desc(head_name).rows;
        if (reduced_head && desc("mtp.proposal_token_ids").fields.at("weight").bytes !=
                                std::size_t(head_rows) * sizeof(std::int32_t))
            throw std::invalid_argument("MTP proposal token map does not match the proposal head");
        const std::int32_t* token_map = reduced_head ? proposal_map() : nullptr;

        std::map<int, VerifierPrefixes> prefix_workspaces;
        DraftPolicy draft_policy(draft_costs());
        // A window token costs about 1.5 ms on this device; measured fits outside this band come from skewed round timings.
        draft_policy.slope_min = 0.3; draft_policy.slope_max = 2.5;
        draft_policy.configure(adaptive, depth_costs_ms, depth);
        const auto draft_winner = [&](const Bf16* logits) {
            constexpr int lanes = 256;
            const int blocks = std::min(32, (head_rows + lanes - 1) / lanes);
            auto keys = allocate<std::uint64_t>(blocks);
            auto sums = allocate<float>(blocks);
            auto invalid = allocate<int>(blocks);
            auto winner = allocate<int>(1);
            auto confidence = allocate<float>(1);
            settle(ops::argmax_confidence(queue, logits, head_rows, keys.get(), sums.get(), invalid.get(),
                                   winner.get(), confidence.get()));
            sync_queue();
            if (winner[0] < 0) throw std::runtime_error("MTP rounds produced nonfinite logits");
            return std::pair{winner[0], confidence[0]};
        };
        const bool chained_drafts = adaptive && reduced_head && device_embedding() &&
            std::getenv("SHIFTER_B70_NO_CHAINED_DRAFT") == nullptr;
        const bool merged_verify = std::getenv("SHIFTER_B70_NO_MERGED_VERIFY") == nullptr;
        // The commit of a round is left unsynchronized and completes together with the next round's draft chain.
        // Opt-in: the carried commit moves the commit's device time into the next round's wall clock, which skews the policy's
        // per-width cost fit (it measured a 4.4 ms slope per window token and then stopped drafting); it is also neutral in speed.
        const bool carried_commits = chained_drafts && merged_verify && std::getenv("SHIFTER_B70_CARRIED_COMMIT") != nullptr;
        std::optional<AsyncRegion> carried_commit;
        for (int round = 0; round < rounds; ++round) {
            if (round == 4) { cpu_prof::start(); if (std::getenv("SHIFTER_B70_MARK_WARM")) std::fprintf(stderr, "WARM\n"); }
            const int frontier = int(history.size());
            const auto round_start = std::chrono::steady_clock::now();
            if (adaptive) draft_policy.begin_round();
            auto started = std::chrono::steady_clock::now();
            const auto draft_index = draft_state.index;
            std::optional<QsaIndex> first_draft_index;
            std::vector<int> candidates{pending};
            warm_engram(history, candidates, frontier);
            const Bf16* prior = tap;
            auto previous = allocate<Bf16>(0);
            draft_policy.bins.clear();
            double survival = 1, expected = 1;
            int attempts = 0;
            started = std::chrono::steady_clock::now();
            if (chained_drafts) {
                // The draft steps are submitted back to back: the winner of a step feeds the embedding of the next one on the
                // device, so the host synchronizes once per round instead of once per step. The depth policy then trims the
                // chain with the recorded confidences.
                AsyncRegion chain_region(*this, !use_a8_projections, "draft_chain", depth);
                auto winners = allocate<int>(depth);
                auto confidences = allocate<float>(depth);
                std::vector<Buffer<std::uint64_t>> chain_keys; std::vector<Buffer<float>> chain_sums; std::vector<Buffer<int>> chain_invalid;
                std::vector<Buffer<Bf16>> chain_drafts, chain_embeddings;
                const auto* map_device = device_proposal_map();
                const auto* table = device_embedding();
                const bool expanded = table->encoding == shifter_native::ops::PackedRowEncoding::SQ8;
                const std::size_t embedding_code_bytes = expanded ? std::size_t(g.width) : embedding_bank.fields.at("q").row_bytes;
                const std::size_t embedding_group_bytes = expanded ? 0 : embedding_bank.fields.at("r").row_bytes;
                for (int i = 0; i < depth; ++i) {
                    ++attempts;
                    AsyncRegion step_region(*this, !use_a8_projections, "draft_step", 1);
                    std::optional<TimedSection> section_embed(std::in_place, "draft.embed");
                    chain_embeddings.push_back(allocate<Bf16>(g.width));
                    if (i == 0) embed_rows(std::span(candidates).last(1), chain_embeddings.back().get());
                    else settle(ops::materialize_indexed_packed_row(queue, table->view, table->encoding, embedding_code_bytes,
                        embedding_group_bytes, winners.get() + (i - 1), map_device, chain_embeddings.back().get()));
                    section_embed.reset();
                    active_timing = &result.draft_detail;
                    std::optional<TimedSection> section_block(std::in_place, "draft.mtp_block");
                    auto [draft, scores] = mtp_block(chain_embeddings.back().get(), prior, draft_state, frontier - 1 + i, 1, false);
                    section_block.reset();
                    active_timing = nullptr;
                    if (i == 0) first_draft_index = draft_state.index;
                    std::optional<TimedSection> section_winner(std::in_place, "draft.winner");
                    constexpr int lanes = 256;
                    const int blocks = std::min(32, (head_rows + lanes - 1) / lanes);
                    chain_keys.push_back(allocate<std::uint64_t>(blocks));
                    chain_sums.push_back(allocate<float>(blocks));
                    chain_invalid.push_back(allocate<int>(blocks));
                    settle(ops::argmax_confidence(queue, scores.get(), head_rows, chain_keys.back().get(), chain_sums.back().get(),
                                                  chain_invalid.back().get(), winners.get() + i, confidences.get() + i));
                    section_winner.reset();
                    chain_drafts.push_back(std::move(draft));
                    prior = chain_drafts.back().get();
                    step_region.finish();
                }
                chain_region.finish();
                if (carried_commit) { carried_commit->finish(); carried_commit.reset(); }
                const auto chain_done = std::chrono::steady_clock::now();
                const double chain_ms = std::chrono::duration<double, std::milli>(chain_done - started).count();
                if (draft_policy.measured) {
                    const double per_step = chain_ms / depth;
                    if (per_step < 3 * draft_policy.draft_ms) {
                        draft_policy.step_weight = draft_policy.step_weight * 0.98 + 1;
                        draft_policy.step_sum = draft_policy.step_sum * 0.98 + per_step;
                        draft_policy.draft_ms = draft_policy.step_sum / draft_policy.step_weight;
                    }
                    draft_policy.last_steps = depth;
                }
                bool widened = false;
                for (int i = 0; i < depth && !widened; ++i) {
                    const int index = winners[i];
                    if (index < 0) throw std::runtime_error("MTP proposal token is outside the vocabulary");
                    const int token = token_map[index];
                    if (token < 0 || token >= g.vocab) throw std::runtime_error("MTP proposal token is outside the vocabulary");
                    const int bin = DraftPolicy::bin(confidences[i]);
                    // The draft steps are sunk costs: only the verification window grows with each kept candidate.
                    const double next = survival * draft_policy.acceptance(bin);
                    const double with = chain_ms + draft_policy.round_ms[i + 2], without = chain_ms + draft_policy.round_ms[i + 1];
                    if ((expected + next) / with < expected / without && !(widened = i > 0 && draft_policy.widen())) break;
                    candidates.push_back(token); draft_policy.bins.push_back(bin);
                    survival = next; expected += next;
                }
                if (depth > 0 && draft_policy.refresh(candidates.size() > 1) && winners[0] >= 0) {
                    const int token = token_map[winners[0]];
                    if (token >= 0 && token < g.vocab) {
                        candidates.push_back(token); draft_policy.bins.push_back(DraftPolicy::bin(confidences[0]));
                    }
                }
                warm_engram(history, candidates, frontier + 1, int(candidates.size()) - 1);
            }
            bool widened = false;
            for (int i = 0; !chained_drafts && i < depth; ++i) {
                ++attempts;
                AsyncRegion step_region(*this, !use_a8_projections, "draft_step", 1);
                std::optional<TimedSection> section_embed(std::in_place, "draft.embed");
                auto embedding = embed(std::span(candidates).last(1));
                section_embed.reset();
                active_timing = &result.draft_detail;
                std::optional<TimedSection> section_block(std::in_place, "draft.mtp_block");
                auto [draft, scores] = mtp_block(embedding.get(), prior, draft_state, frontier - 1 + i, 1, false);
                section_block.reset();
                active_timing = nullptr;
                if (i == 0) first_draft_index = draft_state.index;
                std::optional<TimedSection> section_winner(std::in_place, "draft.winner");
                if (!adaptive) sync_queue();
                const auto [index, confidence] = adaptive ? draft_winner(scores.get())
                                                          : std::pair{argmax(scores.get(), head_rows), 0.0f};
                section_winner.reset();
                const int token = reduced_head ? token_map[index] : index;
                if (token < 0 || token >= g.vocab) throw std::runtime_error("MTP proposal token is outside the vocabulary");
                candidates.push_back(token);
                warm_engram(history, candidates, frontier + int(candidates.size()) - 1);
                previous = std::move(draft);
                prior = previous.get();
                step_region.finish();
                if (adaptive) {
                    draft_policy.step_done(i);
                    const int bin = DraftPolicy::bin(confidence);
                    draft_policy.bins.push_back(bin);
                    const double next = survival * draft_policy.acceptance(bin);
                    const double with = draft_policy.draft_ms * (i + 1) + draft_policy.round_ms[i + 2];
                    const double without = draft_policy.draft_ms * (i + 1) + draft_policy.round_ms[i + 1];
                    if (widened) break;
                    if ((expected + next) / with < expected / without) {
                        candidates.pop_back(); draft_policy.bins.pop_back();
                        break;
                    }
                    survival = next; expected += next;
                    if (i + 1 < depth) {
                        const double more = draft_policy.draft_ms * (i + 2) + draft_policy.round_ms[i + 3];
                        if ((expected + survival * draft_policy.mean) / more <= expected / with && !(widened = draft_policy.widen())) break;
                    }
                }
            }
            const int draft_count = int(candidates.size()) - 1;
            result.draft_widths.push_back(draft_count);
            result.draft_attempts.push_back(attempts);
            if (adaptive) draft_policy.last_width = draft_count + 1;
            const double draft_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            result.draft_seconds += draft_seconds;
            result.round_draft_seconds.push_back(draft_seconds);
            if (round == 0) result.first_draft_detail = result.draft_detail;
            history.insert(history.end(), candidates.begin(), candidates.end());
            started = std::chrono::steady_clock::now();
            active_timing = &result.verifier_detail;
            auto& prefixes = prefix_workspaces[draft_count + 1];
            // The verification window and its arg-max share one region: a single host synchronization per round.
            std::optional<AsyncRegion> verify_region;
            if (merged_verify) verify_region.emplace(*this, !use_a8_projections, "verify", draft_count + 1);
            std::optional<TimedSection> section_verify(std::in_place, "verify.window");
            auto verified = verifier_window(history, frontier, draft_count + 1, prefixes);
            section_verify.reset();
            const auto head_start = std::chrono::steady_clock::now();
            result.verify_forward_seconds += std::chrono::duration<double>(head_start - started).count();
            std::optional<TimedSection> section_score(std::in_place, "verify.score");
            std::vector<int> verified_winners;
            Buffer<Bf16> scores;
            if (merged_verify) {
                auto scored = score_window_deferred(verified.get(), draft_count + 1);
                verify_region->finish();
                verify_region.reset();
                verified_winners.assign(scored.picked.get(), scored.picked.get() + draft_count + 1);
                scores = std::move(scored.scores);
            } else {
                scores = score_window(verified.get(), draft_count + 1, &verified_winners);
            }
            section_score.reset();
            active_timing = nullptr;
            const auto verify_done = std::chrono::steady_clock::now();
            result.verify_head_seconds += std::chrono::duration<double>(verify_done - head_start).count();
            result.verify_seconds += std::chrono::duration<double>(verify_done - started).count();
            std::vector<int> verified_tokens(std::size_t(draft_count + 1), -1);
            const auto verified_token = [&](int row) {
                auto& token = verified_tokens[std::size_t(row)];
                if (token < 0) {
                    token = verified_winners[std::size_t(row)];
                    if (token < 0) throw std::runtime_error("MTP rounds produced nonfinite logits");
                }
                return token;
            };
            std::optional<TimedSection> section_accept(std::in_place, "verify.host_argmax");
            int accepted = 0;
            while (accepted < draft_count && verified_token(accepted) == candidates[accepted + 1])
                ++accepted;
            const int keep = accepted + 1;
            if (std::getenv("SHIFTER_B70_DEBUG_DRAFTS")) {
                std::fprintf(stderr, "DRAFTS round %d frontier %d: pending %d drafts", round, frontier, candidates[0]);
                for (std::size_t i = 1; i < candidates.size(); ++i) std::fprintf(stderr, " %d", candidates[i]);
                std::fprintf(stderr, " | verified");
                for (std::size_t i = 0; i < verified_winners.size(); ++i) std::fprintf(stderr, " %d", verified_winners[i]);
                std::fprintf(stderr, " | accepted %d | policy draft_ms %.2f round_ms", accepted, draft_policy.draft_ms);
                for (int w = 1; w <= draft_policy.widths(); ++w) std::fprintf(stderr, " %.2f", draft_policy.round_ms[w]);
                std::fprintf(stderr, " acc");
                for (int b = 0; b < DraftPolicy::kBins; ++b) std::fprintf(stderr, " %.2f", draft_policy.acceptance(b));
                std::fprintf(stderr, " mean %.2f\n", draft_policy.mean);
            }
            result.accepted_per_round.push_back(accepted);
            if (adaptive) {
                for (int i = 0; i < accepted; ++i) draft_policy.observe(draft_policy.bins[i], true);
                if (accepted < draft_count) draft_policy.observe(draft_policy.bins[accepted], false);
            }
            for (int i = 0; i < keep; ++i)
                result.emitted.push_back(verified_token(i));
            pending = result.emitted.back();
            section_accept.reset();

            started = std::chrono::steady_clock::now();
            std::optional<AsyncRegion> local_commit;
            if (!carried_commits) local_commit.emplace(*this, !use_a8_projections, "commit", keep);
            else carried_commit.emplace(*this, !use_a8_projections, "commit", keep);
            const Bf16* committed_taps = verified.get();
            {
                TimedSection section("commit.restore");
                restore_prefix(prefixes, keep);
            }
            history.resize(std::size_t(frontier + keep));
            const int skip = draft_count > 0 ? 1 : 0;
            draft_state.index = skip ? first_draft_index : draft_index;
            if (keep > skip) {
                if (!skip && keep != 1) throw std::logic_error("Invalid uncached MTP commit width");
                std::optional<TimedSection> section_commit_embed(std::in_place, "commit.embed");
                auto committed_embeddings = embed(std::span(candidates).subspan(skip, keep - skip));
                section_commit_embed.reset();
                TimedSection section_commit_block("commit.mtp_block");
                const auto* prior_taps = skip ? committed_taps : tap;
                mtp_block(committed_embeddings.get(), prior_taps, draft_state,
                          frontier - 1 + skip, keep - skip, true);
            }
            if (local_commit) local_commit->finish();
            retained_taps = std::move(verified);
            tap = retained_taps.get() + std::size_t(keep - 1) * g.full_width();
            result.commit_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            result.round_seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - round_start).count());
        }

        if (carried_commit) { carried_commit->finish(); carried_commit.reset(); }
        reset();
        reference_phase = true;
        capacity = max_capacity;
        std::vector<int> causal_history(ids.begin(), ids.begin() + prefix);
        auto causal_prefix = window(causal_history, 0, prefix, {});
        auto causal_initial = score_window(causal_prefix.get() + std::size_t(prefix - 1) * g.full_width(), 1);
        int causal_pending = argmax(causal_initial.get(), g.vocab);
        const bool dump_gaps = std::getenv("SHIFTER_B70_DUMP_GAPS") != nullptr;
        if (causal_pending != result.initial_pending) ++result.sequence_mismatches;
        for (const int expected : result.emitted) {
            const int position = int(causal_history.size());
            causal_history.push_back(causal_pending);
            auto row = window(causal_history, position, 1, {});
            auto scores = score_window(row.get(), 1);
            causal_pending = argmax(scores.get(), g.vocab);
            if (causal_pending != expected) ++result.sequence_mismatches;
            if (dump_gaps) {
                int second = causal_pending == 0 ? 1 : 0;
                for (int i = 0; i < g.vocab; ++i)
                    if (i != causal_pending && bf16_value(scores[i]) > bf16_value(scores[second])) second = i;
                std::fprintf(stderr, "gap step %d top %d %.4f second %d %.4f\n", position - prefix, causal_pending,
                             bf16_value(scores[causal_pending]), second, bf16_value(scores[second]));
            }
        }
        return result;
    }

private:
    // The window's logits and their device arg-max, submitted without waiting when an enclosing region is active (the
    // caller reads `picked` once that region has synchronized).
    struct ScoredWindow { Buffer<Bf16> scores; Buffer<int> picked, invalid; Buffer<float> confidence, sums; Buffer<std::uint64_t> keys; };
    ScoredWindow score_window_deferred(const Bf16* residual, int tokens) {
        AsyncRegion region(*this, tokens <= 8 && !use_a8_projections, "score_window", tokens);
        auto [hidden, unused] = mix(residual, std::string(text) + "hyper_connection_mixer.", false, tokens);
        ScoredWindow out;
        out.scores = linear(hidden.get(), "lm_head.weight", tokens);
        constexpr int lanes = 256;
        const int blocks = std::min(32, (g.vocab + lanes - 1) / lanes);
        out.keys = allocate<std::uint64_t>(std::size_t(blocks) * tokens);
        out.sums = allocate<float>(std::size_t(blocks) * tokens);
        out.invalid = allocate<int>(std::size_t(blocks) * tokens);
        out.picked = allocate<int>(tokens);
        out.confidence = allocate<float>(tokens);
        for (int row = 0; row < tokens; ++row)
            settle(ops::argmax_confidence(queue, out.scores.get() + std::size_t(row) * g.vocab, g.vocab,
                out.keys.get() + std::size_t(row) * blocks, out.sums.get() + std::size_t(row) * blocks,
                out.invalid.get() + std::size_t(row) * blocks, out.picked.get() + row, out.confidence.get() + row));
        region.finish();
        return out;
    }

    // When `winners` is given, the arg-max of each row is computed on the device (lowest index on ties);
    // a negative entry marks a row with non-finite logits.
    Buffer<Bf16> score_window(const Bf16* residual, int tokens, std::vector<int>* winners = nullptr) {
        AsyncRegion region(*this, tokens <= 8 && !use_a8_projections, "score_window", tokens);
        auto [hidden, unused] = mix(residual, std::string(text) + "hyper_connection_mixer.", false, tokens);
        auto scores = linear(hidden.get(), "lm_head.weight", tokens);
        if (winners) {
            constexpr int lanes = 256;
            const int blocks = std::min(32, (g.vocab + lanes - 1) / lanes);
            auto keys = allocate<std::uint64_t>(std::size_t(blocks) * tokens);
            auto sums = allocate<float>(std::size_t(blocks) * tokens);
            auto invalid = allocate<int>(std::size_t(blocks) * tokens);
            auto picked = allocate<int>(tokens);
            auto confidence = allocate<float>(tokens);
            for (int row = 0; row < tokens; ++row)
                settle(ops::argmax_confidence(queue, scores.get() + std::size_t(row) * g.vocab, g.vocab,
                    keys.get() + std::size_t(row) * blocks, sums.get() + std::size_t(row) * blocks,
                    invalid.get() + std::size_t(row) * blocks, picked.get() + row, confidence.get() + row));
            region.finish();
            winners->assign(picked.get(), picked.get() + tokens);
            return scores;
        }
        region.finish();
        if (!export_in_memory) return scores;
        const auto count = std::size_t(tokens) * g.vocab;       // the host reads the logits
        auto host = allocate_pinned<Bf16>(count);
        queue.memcpy(host.get(), scores.get(), count * sizeof(Bf16)).wait_and_throw();
        return host;
    }

    struct LayerState {
        Buffer<Bf16> conv_history, key, value;
        Buffer<float> recurrence;
        Buffer<std::int8_t> protected_key, protected_value, protected_key_pair;
        Buffer<sycl::half> protected_key_scale, protected_value_scale;
        std::optional<QsaIndex> index;
        // Device copy of the QSA index (prefill chunks run it on the GPU): pooled block keys and the raw-key ring of the
        // incomplete block. `index_position` is the number of rows it consumed (-1: no valid device state); `index`
        // (host) catches up lazily through mirror_index().
        Buffer<std::uint16_t> index_pooled, index_pending;
        int index_position = -1;
        int index_blocks_capacity = 0;
    };

    struct LayerCheckpoint {
        Buffer<Bf16> conv_history;
        Buffer<float> recurrence;
        std::optional<QsaIndex> index;
    };
    struct StateCheckpoint {
        std::vector<LayerCheckpoint> layers;
        Buffer<Bf16> engram_history;
    };
    struct LayerPrefixes {
        Buffer<Bf16> convolution;
        Buffer<float> recurrence;
        // Compact GDN prefix (fused decode kernel): the window writes its final state to `next` and leaves the
        // pre-window state in the layer; `delta`, `alpha` and `key` rebuild any shorter prefix exactly.
        bool compact = false;
        Buffer<float> next, delta, alpha, key;
        std::vector<QsaIndex> index;
    };
    struct VerifierPrefixes {
        int tokens = 0;
        std::vector<LayerPrefixes> layers;
        Buffer<Bf16> engram_history;
    };

    template<class T>
    Buffer<T> allocate_device(std::size_t count, std::source_location where = std::source_location::current()) {
        if (!count) return {nullptr, Release<T>{&queue}};
        static const bool stats = std::getenv("SHIFTER_B70_ALLOC_STATS") != nullptr;
        const auto begin = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        Buffer<T> result(static_cast<T*>(scratch.allocate_device(count * sizeof(T), where)), Release<T>{&queue, &scratch, count * sizeof(T), false, true});
        if (!result) throw_bad_alloc(__LINE__);
        if (stats) {
            static double total_us = 0; static long calls = 0; static double megabytes = 0;
            total_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
            ++calls; megabytes += double(count * sizeof(T)) / 1048576.0;
            if (calls % 500 == 0) std::fprintf(stderr, "alloc stats: %ld calls, %.1f MB, %.1f ms host time\n", calls, megabytes, total_us * 1e-3);
        }
        return result;
    }

    ops::ProtectedVectorKv protected_cache(LayerState& state) {
        if (g.attn_dim != 256) throw std::invalid_argument("Protected KV requires attention width 256");
        const auto rows = std::size_t(capacity) * g.kv_heads;
        std::int8_t* const owner = owner_rows(state, rows);
        if (!owner && !state.protected_key) state.protected_key = allocate_device<std::int8_t>(rows * g.attn_dim);
        if (!owner && !state.protected_value) state.protected_value = allocate_device<std::int8_t>(rows * g.attn_dim);
        if (!state.protected_key_scale) state.protected_key_scale = allocate_device<sycl::half>(rows);
        if (!state.protected_value_scale) state.protected_value_scale = allocate_device<sycl::half>(rows);
        // The sparse prefill attention reads the key codes from a second copy that stores the two positions of a pair side by side
        // (whole 64-byte lines per gather message); decode and the reference paths keep reading the plain rows.
        static const bool paired = std::getenv("SHIFTER_B70_NO_PAIRED_KEYS") == nullptr;
        if (paired && !state.protected_key_pair)
            state.protected_key_pair = allocate_device<std::int8_t>(((std::size_t(capacity) + 1) / 2) * 2 * g.kv_heads * g.attn_dim);
        return {state.protected_key.get(), state.protected_value.get(), state.protected_key_scale.get(),
                state.protected_value_scale.get(), capacity, state.protected_key_pair.get(), owner};
    }

    // The rows of the receiving engine's own cache for this layer, when the prompt writes its state there directly: the codes are
    // encoded in place and attention reads them from there, so a prompt does not hold a second cache (2.7 GiB at 260K tokens).
    std::int8_t* owner_rows(const LayerState& state, std::size_t rows) const {
        static const bool disabled = std::getenv("SHIFTER_B70_NO_OWNER_KV") != nullptr;
        if (disabled || !export_in_memory || !export_dir || direct_sinks.empty()) return nullptr;
        const auto found = direct_sinks.find(std::to_string(&state - states.data()) + ".kv");
        rows += 3 * std::size_t(g.kv_heads);     // the readers load whole quads of positions
        if (found == direct_sinks.end() || rows * ops::ProtectedVectorKv::owner_row > found->second.bytes ||
            reinterpret_cast<std::uintptr_t>(found->second.pointer) % 64) return nullptr;
        return reinterpret_cast<std::int8_t*>(found->second.pointer);
    }

    Buffer<Bf16> verifier_window(std::span<const int> ids, int first, int tokens, VerifierPrefixes& prefixes) {
        if (active_prefixes) throw std::logic_error("Nested Qwen4 verifier windows are not supported");
        if (!prefixes.tokens) {
            prefixes.tokens = tokens;
            prefixes.layers.resize(states.size());
        } else if (prefixes.tokens != tokens || prefixes.layers.size() != states.size()) {
            throw std::invalid_argument("Verifier prefix workspace shape changed");
        }
        for (auto& layer : prefixes.layers) layer.index.clear();
        active_prefixes = &prefixes;
        try {
            auto output = window(ids, first, tokens, {});
            active_prefixes = nullptr;
            return output;
        } catch (...) {
            active_prefixes = nullptr;
            throw;
        }
    }

    void process_mark_events() {
        auto& os = op_sync();
        if (os.mark_list.empty()) return;
        try {
            std::uint64_t previous = 0;
            for (std::size_t i = 0; i < os.mark_list.size(); ++i) {
                const auto end = os.mark_list[i].second.get_profiling_info<sycl::info::event_profiling::command_end>();
                if (i && end >= previous) {
                    auto& entry = os.mark_totals[{os.gap_pass, std::string(os.mark_list[i].first)}];
                    entry.first += double(end - previous); ++entry.second;
                    if (os.mark_dump) os.mark_sequence.emplace_back(os.gap_pass, std::string(os.mark_list[i].first), double(end - previous) * 1e-3);
                }
                previous = end;
            }
        } catch (const sycl::exception&) { os.mark_events_on = false; }
        os.mark_list.clear();
    }

    void sync_queue() {
        const auto start = std::chrono::steady_clock::now();
        queue.wait_and_throw();
        process_mark_events();
        op_sync().consume_events();
        if (op_sync().stats_on) {
            op_sync().wait_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
            ++op_sync().waits;
        }
        op_sync().flush();
    }

    // Decode-sized regions skip the per-op host waits (the queue is in order) and finish with one wait.
    // Runs a dependency-free branch on a second in-order queue so its small kernels overlap the main chain.
    // Fork and join are queue barriers; the caller's queue handle is restored on every exit path.
    struct SideScope {
        sycl::queue& main_queue;
        sycl::queue saved;
        sycl::queue& side;
        SideScope(sycl::queue& main, sycl::queue& side_queue) : main_queue(main), saved(main), side(side_queue) {
            const auto fork = saved.ext_oneapi_submit_barrier();
            side.ext_oneapi_submit_barrier({fork});
            main_queue = side;
        }
        ~SideScope() {
            try {
                const auto join = side.ext_oneapi_submit_barrier();
                main_queue = saved;
                saved.ext_oneapi_submit_barrier({join});
            } catch (...) { main_queue = saved; }
        }
    };
    sycl::queue& side_queue() {
        if (!side_queue_storage) {
            if (queue.has_property<sycl::property::queue::enable_profiling>())
                side_queue_storage.emplace(queue.get_context(), queue.get_device(),
                    sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
            else
                side_queue_storage.emplace(queue.get_context(), queue.get_device(),
                    sycl::property_list{sycl::property::queue::in_order{}});
        }
        return *side_queue_storage;
    }
    std::optional<sycl::queue> side_queue_storage;
    std::optional<sycl::queue> ooo_queue_storage;
    // An out-of-order queue for branches whose kernels should overlap (see gdn()); it carries the main queue's profiling property.
    sycl::queue& gdn_ooo_queue() {
        if (!ooo_queue_storage) {
            if (queue.has_property<sycl::property::queue::enable_profiling>())
                ooo_queue_storage.emplace(queue.get_context(), queue.get_device(), sycl::property_list{sycl::property::queue::enable_profiling{}});
            else
                ooo_queue_storage.emplace(queue.get_context(), queue.get_device());
        }
        return *ooo_queue_storage;
    }
    // Submits a dependency-free branch to the side queue, starting after `fork` (an earlier barrier on the main queue).
    // The caller restores the main queue with finish(), which returns the event the main queue must wait on to join.
    struct SideBranch {
        sycl::queue& handle;
        sycl::queue saved;
        bool open = true;
        SideBranch(TokenForward& owner, const sycl::event& fork) : handle(owner.queue), saved(owner.queue) {
            auto& side = owner.side_queue();
            side.ext_oneapi_submit_barrier({fork});
            handle = side;
        }
        sycl::event finish() {
            const auto join = handle.ext_oneapi_submit_barrier();
            handle = saved;
            open = false;
            return join;
        }
        ~SideBranch() { if (open) handle = saved; }
    };
    struct AsyncRegion {
        TokenForward& owner;
        bool previous, finished = false;
        std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
        std::string label;
        AsyncRegion(TokenForward& forward, bool allowed, const char* name = "region", int tokens = 0)
            : owner(forward), previous(op_sync().active), label(std::string(forward.reference_phase ? "ref:" : "") + name),
              outer_label(op_sync().region_label) {
            if (tokens > 0) label += std::to_string(tokens);
            op_sync().region_label = label;
            if (allowed && op_sync().enabled && owner.queue.has_property<sycl::property::queue::in_order>()) op_sync().active = true;
            if (!previous) ++op_sync().gap_pass;
        }
        std::string outer_label;
        void finish() {
            if (finished) return;
            finished = true;
            if (previous) {  // nested in an active region: the outer region synchronizes
                op_sync().region_label = outer_label;
                return;
            }
            const bool was_active = op_sync().active;
            op_sync().region_label = label;
            const auto submitted = std::chrono::steady_clock::now();
            if (std::getenv("SHIFTER_B70_SUBMIT_STATS") && was_active) {
                static std::map<std::string, std::array<double, 3>> totals;
                try { owner.sync_queue(); } catch (...) { op_sync().active = previous; throw; }
                const auto done = std::chrono::steady_clock::now();
                auto& t = totals[label];
                t[0] += 1; t[1] += std::chrono::duration<double, std::milli>(submitted - begin).count();
                t[2] += std::chrono::duration<double, std::milli>(done - submitted).count();
                std::fprintf(stderr, "submit-call %-16s host-submit %.2f ms  wait-after-submit %.2f ms\n", label.c_str(), std::chrono::duration<double, std::milli>(submitted - begin).count(), std::chrono::duration<double, std::milli>(done - submitted).count());
            } else
            try { owner.sync_queue(); } catch (...) { op_sync().active = previous; throw; }
            if (was_active) owner.flush_timeline(label);
            op_sync().active = previous;
            op_sync().region_label = outer_label;
            if (op_sync().gaps && was_active && !previous)
                op_sync().gap_by_region[label].wall += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count();
            if (op_sync().stats_on && was_active && !previous)
                op_sync().region_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count();
        }
        ~AsyncRegion() {
            if (finished) return;
            if (previous) { op_sync().region_label = outer_label; return; }
            try { owner.queue.wait(); } catch (...) {}
            try { op_sync().flush(); } catch (...) {}
            op_sync().active = previous;
            op_sync().region_label = outer_label;
        }
    };

    void mark(const char* label) {
        auto& os = op_sync();
        static const bool trace_marks = std::getenv("SHIFTER_B70_TRACE_MARKS") != nullptr;
        if (trace_marks) {
            queue.wait_and_throw();
            std::fprintf(stderr, "mark %s\n", label);
        }
        if (os.mark_events_on && os.active) os.mark_list.emplace_back(label, queue.single_task([] {}));
        if (!os.timeline || !os.active) return;
        constexpr std::size_t capacity_slots = 16384;
        if (!os.timeline_slots) os.timeline_slots = tracked_malloc_device<std::uint64_t>(capacity_slots, queue);
        if (os.timeline_labels.size() >= capacity_slots) return;
        auto* slot = os.timeline_slots + os.timeline_labels.size();
        queue.single_task([=] { *slot = __builtin_IB_read_cycle_counter(); });
        os.timeline_labels.push_back(label);
        os.timeline_host_ns.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }
    void flush_timeline(const std::string& region) {
        auto& os = op_sync();
        if (!os.timeline || os.timeline_labels.size() < 2) { os.timeline_labels.clear(); os.timeline_host_ns.clear(); return; }
        std::vector<std::uint64_t> stamps(os.timeline_labels.size());
        queue.memcpy(stamps.data(), os.timeline_slots, stamps.size() * sizeof(std::uint64_t)).wait();
        for (std::size_t i = 1; i < stamps.size(); ++i) {
            const double ticks = double(stamps[i] - stamps[i - 1]);
            auto& entry = os.timeline_totals[region + "|" + os.timeline_labels[i]];
            entry.first += ticks; ++entry.second;
            os.timeline_host_totals[region + "|" + os.timeline_labels[i]] += os.timeline_host_ns[i] - os.timeline_host_ns[i - 1];
            os.timeline_region_ticks[region] += ticks;
        }
        os.timeline_labels.clear(); os.timeline_host_ns.clear();
    }

    // Commits the first `keep` tokens of the last verifier window. Layers that ran the fused GDN kernel left the pre-window
    // state in place and the full-window state in their `next` buffer: keeping the whole window is a pointer swap, and a
    // shorter prefix is rebuilt exactly from the compact terms in one launch. Other layers copy stored prefix states.
    void restore_prefix(VerifierPrefixes& prefixes, int keep) {
        if (keep <= 0 || keep > prefixes.tokens || prefixes.layers.size() != states.size())
            throw std::invalid_argument("Invalid Qwen4 verifier prefix");
        const bool whole = keep == prefixes.tokens;
        const auto conv_count = std::size_t(3) * g.gdn_channels();
        const auto recurrence_count = std::size_t(g.v_heads) * g.gdn_value_dim * g.gdn_dim;
        if (whole) {
            // The in-place histories, indexes and Engram history already describe the full window.
            for (std::size_t i = 0; i < states.size(); ++i)
                if (prefixes.layers[i].compact) std::swap(states[i].recurrence, prefixes.layers[i].next);
            return;
        }
        AsyncRegion region(*this, true, "restore_prefix");
        ops::GatedDeltaReplay replay;
        std::vector<std::size_t> swapped;
        for (std::size_t i = 0; i < states.size(); ++i) {
            auto& state = states[i];
            auto& prefix = prefixes.layers[i];
            if (prefix.convolution && prefix.compact) {
                if (!state.conv_history || !state.recurrence || !prefix.next)
                    throw std::runtime_error("Incomplete GDN verifier prefix");
                if (replay.count == ops::gated_delta_replay_capacity) {
                    settle(ops::gated_delta_replay(queue, replay, keep, g.qk_heads, g.v_heads, conv_count));
                    replay.count = 0;
                }
                replay.layers[replay.count++] = {state.recurrence.get(), prefix.next.get(), prefix.delta.get(),
                                                 prefix.alpha.get(), prefix.key.get(), state.conv_history.get(),
                                                 prefix.convolution.get() + std::size_t(keep - 1) * conv_count};
                swapped.push_back(i);
            } else if (prefix.convolution) {
                if (!state.conv_history || !state.recurrence || !prefix.recurrence)
                    throw std::runtime_error("Incomplete GDN verifier prefix");
                settle(queue.copy(prefix.convolution.get() + std::size_t(keep - 1) * conv_count,
                           state.conv_history.get(), conv_count));
                settle(queue.copy(prefix.recurrence.get() + std::size_t(keep - 1) * recurrence_count,
                           state.recurrence.get(), recurrence_count));
            }
            if (!prefix.index.empty()) {
                if (prefix.index.size() != std::size_t(prefixes.tokens))
                    throw std::runtime_error("Incomplete QSA verifier prefix");
                state.index = prefix.index[keep - 1];
            }
        }
        if (replay.count) settle(ops::gated_delta_replay(queue, replay, keep, g.qk_heads, g.v_heads, conv_count));
        for (const auto i : swapped) std::swap(states[i].recurrence, prefixes.layers[i].next);
        const auto history_count = std::size_t(g.ple_taps - 1) * g.ngrams * g.full_width();
        if (prefixes.engram_history) {
            if (!engram_history) throw std::runtime_error("Incomplete Engram verifier prefix");
            settle(queue.copy(prefixes.engram_history.get() + std::size_t(keep - 1) * history_count,
                       engram_history.get(), history_count));
        }
        region.finish();
    }

    QsaGeometry qsa_geometry() const {
        return {g.index_dim, g.index_heads, g.compression, g.selection_budget, g.rotary, g.theta, g.eps};
    }

    // Brings the host index up to the device copy (a no-op when there is no device copy or it is not ahead).
    void mirror_index(LayerState& state) {
        if (state.index_position < 0 || !state.index_pooled) return;
        if (!state.index)
            state.index.emplace(g.index_dim, g.index_heads, g.compression, g.selection_budget, g.rotary, g.theta, g.eps);
        if (state.index->position() >= state.index_position) return;
        const int have = state.index->completed_blocks(), want = state.index_position / g.compression;
        std::vector<std::uint16_t> blocks(std::size_t(want - have) * g.index_dim);
        std::vector<std::uint16_t> pending(std::size_t(g.compression) * g.index_dim);
        if (!blocks.empty())
            queue.memcpy(blocks.data(), state.index_pooled.get() + std::size_t(have) * g.index_dim,
                         blocks.size() * sizeof(std::uint16_t));
        queue.memcpy(pending.data(), state.index_pending.get(), pending.size() * sizeof(std::uint16_t)).wait();
        state.index->absorb(state.index_position, pending, blocks);
    }

    void sync_index_mirrors() {
        for (auto& state : states) mirror_index(state);
    }

    // Runs the QSA index for a prefill chunk on the device. Returns the shortlist rows ([tokens][stride] ints on the
    // device) and sets `stride`; the buffer is empty (stride 0) when every row of the chunk attends densely. A non-null
    // `blocks` allows the compact form (rows list block numbers, four times fewer bytes; only the sparse XMX attention reads
    // it) and receives whether it was used.
    Buffer<int> qsa_chunk_on_device(LayerState& state, const std::string& base, const Bf16* input, int tokens, int first,
                                    int& stride, bool* blocks = nullptr) {
        const auto geometry = qsa_geometry();
        const bool blocks_allowed = blocks != nullptr;
        if (blocks) *blocks = false;
        static const bool host_times = std::getenv("SHIFTER_B70_QSA_HOST") != nullptr;
        const auto host_t0 = std::chrono::steady_clock::now();
        std::array<double, 8> host_marks{};
        int host_mark_count = 0;
        const auto host_mark = [&]() {
            if (host_times && host_mark_count < 8)
                host_marks[host_mark_count++] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - host_t0).count();
        };
        const int blocks_capacity = capacity / g.compression + 64;
        if (state.index_pooled && state.index_blocks_capacity < blocks_capacity) {
            mirror_index(state);
            state.index_pooled.reset();
            state.index_pending.reset();
            state.index_position = -1;
        }
        if (!state.index_pooled) {
            state.index_pooled = Buffer<std::uint16_t>(
                tracked_malloc_device<std::uint16_t>(std::size_t(blocks_capacity) * g.index_dim, queue), Release<std::uint16_t>{&queue});
            state.index_pending = Buffer<std::uint16_t>(
                tracked_malloc_device<std::uint16_t>(std::size_t(g.compression) * g.index_dim, queue), Release<std::uint16_t>{&queue});
            if (!state.index_pooled || !state.index_pending) throw_bad_alloc(__LINE__);
            state.index_blocks_capacity = blocks_capacity;
            state.index_position = -1;
        }
        if (first == 0) {
            state.index.reset();
            state.index_position = 0;
        } else if (state.index_position != first) {
            if (!state.index || state.index->position() != first)
                throw std::runtime_error("QSA index is out of step with the attention window");
            const auto pooled = state.index->pooled();
            const auto pending = state.index->pending();
            if (!pooled.empty())
                queue.memcpy(state.index_pooled.get(), pooled.data(), pooled.size() * sizeof(std::uint16_t));
            queue.memcpy(state.index_pending.get(), pending.data(), pending.size() * sizeof(std::uint16_t)).wait();
            state.index_position = first;
        }
        host_mark();   // 0: state set up
        auto projected = [&] {
            return linear(input, base + "indexer.index_qk_proj.weight", tokens);
        }();
        auto q_index_gain = raw_bf16(desc(base + "indexer.q_layernorm.weight"));
        auto k_index_gain = raw_bf16(desc(base + "indexer.k_layernorm.weight"));
        host_mark();   // 1: projection submitted
        const int projected_stride = g.index_dim * (g.index_heads + 1);
        if (export_dir) {
            if (!export_in_memory) sync_queue();
            // In process the plane is widened on the device (".qsaf", FP32): the importer feeds it to the engine's index as is.
            save_plane(std::to_string(&state-states.data())+(export_in_memory ? ".qsaf" : ".qsa"),projected.get(),
                       size_t(tokens)*projected_stride*sizeof(Bf16),first!=0&&!export_in_memory,true,
                       (export_in_memory ? export_stage_row(first) : size_t(first))*projected_stride*sizeof(float));
        }
        static const bool check_index = std::getenv("SHIFTER_B70_QSA_CHECK") != nullptr;
        std::vector<std::vector<int>> reference_rows;
        if (check_index) {  // reference shortlists from the host index, advanced from the same starting state
            mirror_index(state);
            if (!state.index)
                state.index.emplace(g.index_dim, g.index_heads, g.compression, g.selection_budget, g.rotary, g.theta, g.eps);
            QsaIndex reference = *state.index;
            sync_queue();
            reference_rows.resize(tokens);
            std::vector<Bf16> index_rows(std::size_t(tokens) * projected_stride);
            queue.memcpy(index_rows.data(), projected.get(), index_rows.size() * sizeof(Bf16)).wait();
            for (int row = 0; row < tokens; ++row)
                reference_rows[row] = reference.advance({index_rows.data() + std::size_t(row) * projected_stride, std::size_t(projected_stride)},
                    {k_index_gain.get(), std::size_t(g.index_dim)}, {q_index_gain.get(), std::size_t(g.index_dim)});
        }
        const int table_base = qsa_rotary_base(geometry, first), positions = first + tokens - table_base;
        auto frequency = host_input<float>(std::size_t(g.rotary / 2));
        for (int col = 0; col < g.rotary / 2; ++col) frequency[col] = std::pow(g.theta, -2.0f * float(col) / g.rotary);
        auto table = allocate_device<float>(std::size_t(positions) * g.rotary);
        static const bool qsa_times = std::getenv("SHIFTER_B70_QSA_TIMES") != nullptr;
        const auto qsa_time = [&](const char* name, sycl::event& e) {
            if (!qsa_times) return;
            e.wait();
            std::fprintf(stderr, "QSA_TIME %s first %d tokens %d %.1f us\n", name, first, tokens,
                         double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1000.0);
        };
        host_mark();   // 2: table allocated
        sycl::event ready = [&] {
            if (!media.positions.empty()) {
                auto factors = host_input<float>(std::size_t(positions) * g.rotary);
                rotary_factors(table_base, positions, factors.get());
                auto copied = queue.memcpy(table.get(), factors.get(), std::size_t(positions) * g.rotary * sizeof(float));
                settle(copied);
                return copied;
            }
            return qsa_rotary_table(queue, geometry, frequency.get(), table_base, positions, table.get());
        }();
        qsa_time("rotary_table", ready);
        ready = qsa_commit_blocks(queue, geometry, projected.get(), projected_stride, tokens, first, k_index_gain.get(),
                                  table.get(), table_base, state.index_pending.get(), state.index_pooled.get(), ready);
        qsa_time("commit_blocks", ready);
        state.index_position = first + tokens;
        const int max_blocks = (first + tokens) / g.compression;
        if (max_blocks <= g.selection_budget / g.compression) {  // every row still attends densely
            settle(ready);
            stride = 0;
            return allocate<int>(0);
        }
        host_mark();   // 3: commit submitted
        const int padded = (tokens + 15) / 16 * 16;
        const int score_stride = (max_blocks + 31) / 32 * 32;
        auto rotated = allocate_device<std::uint16_t>(std::size_t(padded) * g.index_heads * g.index_dim);
        static const bool xmx_scores = std::getenv("SHIFTER_B70_QSA_SCORES_XMX") != nullptr;
        static const bool fp32_scores = std::getenv("SHIFTER_B70_QSA_FP32_SCORES") != nullptr;
        // FP16 scores halve the traffic of the score matrix (written by one kernel, read by the next) and the selection
        // works on 16-bit keys; the FP32 pipeline stays available for comparison. The matrix is also half the size, which is
        // what lets 4,096-8,192 token windows fit next to the weights at 260K context.
        const bool half_scores = !xmx_scores && !fp32_scores && qsa_select_half_supported(geometry, first + tokens);
        // The diagnostics below read the rows as positions.
        static const bool position_diagnostics = check_index || std::getenv("SHIFTER_B70_QSA_DUMP") || std::getenv("SHIFTER_B70_QSA_STATS");
        static const bool score_table = std::getenv("SHIFTER_B70_QSA_TABLE") != nullptr;
        const bool block_rows = blocks_allowed && half_scores && !position_diagnostics &&
                                (qsa_select_blocks_form_supported(geometry, first, tokens) ||
                                 (!score_table && qsa_select_listed_supported(geometry, first, tokens)));
        stride = block_rows ? qsa_selected_stride_blocks(geometry) : qsa_selected_stride(geometry);
        if (blocks) *blocks = block_rows;
        // Capacity in FP32 elements; the half-precision matrix needs half of that.
        // The matrix is tokens x blocks: 1 GiB for 8,192 tokens at 260K. Long contexts score and select in parts of the rows.
        constexpr std::size_t score_limit = std::size_t(256) << 20;
        const std::size_t score_row = std::size_t(score_stride) * (half_scores ? 2 : 4);
        const int score_rows = half_scores && padded * score_row > score_limit
            ? std::max(1024, int(score_limit / score_row) / 1024 * 1024) : padded;
        // Deep contexts list the blocks that can be among the chosen ones instead of storing the score of every block.
        const bool listed = block_rows && !score_table && qsa_select_listed_supported(geometry, first, tokens);
        const std::size_t score_elements = listed ? (qsa_select_listed_bytes(queue, first, tokens) + 3) / 4
            : (std::size_t(score_rows) * score_stride + (half_scores ? 1 : 0)) / (half_scores ? 2 : 1);
        if (qsa_scores_capacity < score_elements) {
            qsa_scores_buffer.reset();
            qsa_scores_capacity = score_elements + score_elements / 8;     // headroom: growth is rare
            qsa_scores_buffer = Buffer<float>(tracked_malloc_device<float>(qsa_scores_capacity, queue), Release<float>{&queue});
            if (!qsa_scores_buffer) { qsa_scores_capacity = 0; throw_bad_alloc(__LINE__); }
        }
        float* scores = qsa_scores_buffer.get();
        auto selected = allocate_device<int>(std::size_t(tokens) * stride);
        host_mark();   // 4: buffers allocated
        ready = qsa_rotate_queries(queue, geometry, projected.get(), projected_stride, tokens, first, q_index_gain.get(),
                                   table.get(), table_base, rotated.get(), ready);
        qsa_time("rotate_queries", ready);
        if (listed) {
            ready = qsa_select_listed(queue, geometry, rotated.get(), state.index_pooled.get(), state.index_blocks_capacity, tokens, first,
                                      scores, selected.get(), stride, ready);
            qsa_time("select_listed", ready);
        } else if (half_scores) {
            auto* scores16 = reinterpret_cast<std::uint16_t*>(scores);
            for (int row = 0; row < tokens; row += score_rows) {
            const int part = std::min(score_rows, tokens - row);
            ready = qsa_block_scores_esimd_half(queue, geometry, rotated.get() + std::size_t(row) * g.index_heads * g.index_dim,
                                                state.index_pooled.get(), state.index_blocks_capacity, part, first + row, scores16,
                                                score_stride, ready);
            qsa_time("block_scores", ready);
            ready = qsa_select_blocks_half(queue, geometry, scores16, score_stride, part, first + row,
                                                selected.get() + std::size_t(row) * stride, stride, ready, block_rows);
            qsa_time("select_blocks", ready);
            }
        } else {
            ready = xmx_scores ? qsa_block_scores(queue, geometry, rotated.get(), state.index_pooled.get(), tokens, first, scores,
                                                  score_stride, ready)
                               : qsa_block_scores_esimd(queue, geometry, rotated.get(), state.index_pooled.get(),
                                                        state.index_blocks_capacity, tokens, first, scores, score_stride, ready);
            qsa_time("block_scores", ready);
            ready = qsa_select_blocks(queue, geometry, scores, score_stride, tokens, first, selected.get(), stride, ready);
            qsa_time("select_blocks", ready);
        }
        host_mark();   // 5: kernels submitted
        settle(ready);
        host_mark();   // 6: settled
        if (const char* dump_path = std::getenv("SHIFTER_B70_QSA_DUMP")) {   // diagnostic: selected rows of the window starting at SHIFTER_B70_QSA_DUMP_FIRST
            static int dumped = 0;
            const char* want = std::getenv("SHIFTER_B70_QSA_DUMP_FIRST");
            if (want && std::atoi(want) == first && dumped < 3) {
                std::vector<int> rows(std::size_t(tokens) * stride);
                queue.memcpy(rows.data(), selected.get(), rows.size() * sizeof(int)).wait();
                const std::string path = std::string(dump_path) + "." + std::to_string(dumped++);
                if (FILE* f = std::fopen(path.c_str(), "wb")) {
                    const int header[4] = {tokens, stride, first, g.compression};
                    std::fwrite(header, sizeof(int), 4, f);
                    std::fwrite(rows.data(), sizeof(int), rows.size(), f);
                    std::fclose(f);
                }
            }
        }
        if (host_times && (first % 16384) < tokens)
            std::fprintf(stderr, "QSA_HOST first %d tokens %d | state %.0f proj %.0f table %.0f commit %.0f alloc %.0f submit %.0f settle %.0f us\n", first, tokens,
                         host_marks[0], host_marks[1], host_marks[2], host_marks[3], host_marks[4], host_marks[5], host_marks[6]);
        static const bool score_stats = std::getenv("SHIFTER_B70_QSA_SCORE_STATS") != nullptr;
        static int score_stats_calls = 0;
        if (score_stats && (score_stats_calls++ % 40) == 7) {   // temporary diagnostic: score ranges and the effect of FP16 keys
            ready.wait();
            const int ratio = g.compression, keep = g.selection_budget / g.compression;
            for (int row : {tokens / 10, tokens * 4 / 10, tokens * 7 / 10, tokens - 1}) {
                const int completed = (first + row + 1) / ratio;
                if (completed <= keep) continue;
                std::vector<float> row_scores(completed);
                queue.memcpy(row_scores.data(), scores + std::size_t(row) * score_stride, std::size_t(completed) * sizeof(float)).wait();
                std::vector<int> order(completed);
                for (int i = 0; i < completed; ++i) order[i] = i;
                auto half_key = [&](float v) { sycl::half h = static_cast<sycl::half>(v); return sycl::bit_cast<std::uint16_t>(h); };
                std::vector<std::uint16_t> hk(completed);
                int overflow = 0; float max_score = 0.0f, min_score = 1e30f;
                for (int i = 0; i < completed; ++i) {
                    hk[i] = half_key(row_scores[i]);
                    if (row_scores[i] > 65504.0f) ++overflow;
                    max_score = std::max(max_score, row_scores[i]); min_score = std::min(min_score, row_scores[i]);
                }
                auto exact_top = [&](auto&& key) {
                    std::vector<int> idx = order;
                    std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(), [&](int a, int b) { return key(a) != key(b) ? key(a) > key(b) : a < b; });
                    idx.resize(keep); std::sort(idx.begin(), idx.end()); return idx;
                };
                const auto top32 = exact_top([&](int i) { return row_scores[i]; });
                const auto top16 = exact_top([&](int i) { return hk[i]; });
                std::vector<int> diff; std::set_difference(top32.begin(), top32.end(), top16.begin(), top16.end(), std::back_inserter(diff));
                std::vector<float> sorted_scores(row_scores); std::sort(sorted_scores.begin(), sorted_scores.end(), std::greater<float>());
                int equal16 = 0; for (int i = 0; i < completed; ++i) if (hk[i] == hk[top16.empty() ? 0 : top16.back()]) ++equal16;
                std::fprintf(stderr, "QSA_SCORE_STATS %s first %d row %d blocks %d max %.4f min %.5f top512 %.4f top1 %.4f p50 %.4f overflow16 %d diff_blocks_fp16 %zu\n",
                             base.c_str(), first, row, completed, max_score, min_score, sorted_scores[keep - 1], sorted_scores[0],
                             sorted_scores[completed / 2], overflow, diff.size());
            }
        }
        static const bool union_stats = std::getenv("SHIFTER_B70_QSA_STATS") != nullptr;
        if (union_stats) {  // overlap of the selected blocks of consecutive rows (diagnostic)
            ready.wait();
            std::vector<int> mine(std::size_t(tokens) * stride);
            queue.memcpy(mine.data(), selected.get(), mine.size() * sizeof(int)).wait();
            for (int R : {1, 2, 4, 8, 16, 32}) {
                double total = 0, count = 0;
                for (int row0 = 0; row0 + R <= tokens; row0 += R) {
                    if (first + row0 + 1 < 2052) continue;
                    std::set<int> blocks;
                    for (int r = row0; r < row0 + R; ++r)
                        for (int i = 0; i < stride; ++i) {
                            const int p = mine[std::size_t(r) * stride + i];
                            if (p >= 0) blocks.insert(p / g.compression);
                        }
                    total += double(blocks.size()); count += 1;
                }
                if (count) std::fprintf(stderr, "QSA_STATS %s first %d R %d avg union blocks %.1f over %.0f groups\n", base.c_str(), first, R, total / count, count);
            }
        }
        if (check_index) {
            ready.wait();
            std::vector<int> mine(std::size_t(tokens) * stride);
            queue.memcpy(mine.data(), selected.get(), mine.size() * sizeof(int)).wait();
            long compared = 0, differing = 0, missing = 0;
            for (int row = 0; row < tokens; ++row) {
                if (reference_rows[row].empty()) continue;
                auto expected = reference_rows[row];
                std::vector<int> actual;
                for (int i = 0; i < stride; ++i) if (mine[std::size_t(row) * stride + i] >= 0) actual.push_back(mine[std::size_t(row) * stride + i]);
                std::sort(expected.begin(), expected.end());
                std::sort(actual.begin(), actual.end());
                ++compared;
                if (expected != actual) {
                    ++differing;
                    std::vector<int> gone;
                    std::set_difference(expected.begin(), expected.end(), actual.begin(), actual.end(), std::back_inserter(gone));
                    missing += long(gone.size());
                }
            }
            std::fprintf(stderr, "QSA_CHECK %s first %d tokens %d sparse rows %ld differing rows %ld missing positions %ld\n",
                         base.c_str(), first, tokens, compared, differing, missing);
        }
        return selected;
    }

    bool use_gpu_qsa_index = std::getenv("SHIFTER_B70_HOST_QSA_INDEX") == nullptr;
    bool xmx_fresh_attention = std::getenv("SHIFTER_B70_PROTECTED_PREFILL") == nullptr;
    bool shortlist_observed = false;

    template<class T>
    Buffer<T> copy_state(const Buffer<T>& source, std::size_t count) {
        if (!source) return allocate<T>(0);
        Buffer<T> result(tracked_malloc_device<T>(count, queue), Release<T>{&queue});
        if (!result) throw_bad_alloc(__LINE__);
        settle(queue.copy(source.get(), result.get(), count));
        return result;
    }

    StateCheckpoint save_state() {
        sync_index_mirrors();
        StateCheckpoint result;
        result.layers.reserve(states.size());
        const auto conv_count = std::size_t(3) * g.gdn_channels();
        const auto recurrence_count = std::size_t(g.v_heads) * g.gdn_value_dim * g.gdn_dim;
        for (const auto& state : states)
            result.layers.push_back({copy_state(state.conv_history, conv_count),
                                     copy_state(state.recurrence, recurrence_count), state.index});
        const auto history_count = std::size_t(g.ple_taps - 1) * g.ngrams * g.full_width();
        result.engram_history = copy_state(engram_history, history_count);
        return result;
    }

    void restore_state(const StateCheckpoint& checkpoint) {
        if (checkpoint.layers.size() != states.size()) throw std::invalid_argument("Invalid verifier checkpoint");
        const auto conv_count = std::size_t(3) * g.gdn_channels();
        const auto recurrence_count = std::size_t(g.v_heads) * g.gdn_value_dim * g.gdn_dim;
        for (std::size_t i = 0; i < states.size(); ++i) {
            auto& state = states[i];
            const auto& saved = checkpoint.layers[i];
            if (saved.conv_history) {
                if (!state.conv_history) state.conv_history = allocate<Bf16>(conv_count);
                settle(queue.copy(saved.conv_history.get(), state.conv_history.get(), conv_count));
            } else state.conv_history.reset();
            if (saved.recurrence) {
                if (!state.recurrence) state.recurrence = allocate<float>(recurrence_count);
                settle(queue.copy(saved.recurrence.get(), state.recurrence.get(), recurrence_count));
            } else state.recurrence.reset();
            state.index = saved.index;
            state.index_position = -1;  // the device copy no longer matches
        }
        const auto history_count = std::size_t(g.ple_taps - 1) * g.ngrams * g.full_width();
        if (checkpoint.engram_history) {
            if (!engram_history) engram_history = allocate<Bf16>(history_count);
            settle(queue.copy(checkpoint.engram_history.get(), engram_history.get(), history_count));
        } else engram_history.reset();
    }

    std::pair<Buffer<Bf16>, Buffer<Bf16>> mtp_block(const Bf16* embedding, const Bf16* prior,
                                                    LayerState& state, int first, int tokens, bool kv_only) {
        AsyncRegion region(*this, tokens <= 8 && !use_a8_projections, "mtp_block", tokens);
        const auto embedding_gain_ref = bf16_gain(desc("mtp.pre_fc_norm_embedding.weight"));
        const auto hidden_gain_ref = bf16_gain(desc("mtp.pre_fc_norm_hidden.weight"));
        const auto* embedding_gain = embedding_gain_ref.pointer;
        const auto* hidden_gain = hidden_gain_ref.pointer;
        auto embedding_norm = allocate<Bf16>(std::size_t(tokens) * g.width);
        auto hidden_norm = allocate<Bf16>(std::size_t(tokens) * g.full_width());
        auto embedding_ready = normalize_mtp_input(queue, embedding, embedding_gain, tokens, g.width, g.eps,
                                                   embedding_norm.get());
        auto hidden_ready = normalize_mtp_input(queue, prior, hidden_gain, tokens, g.full_width(), g.eps,
                                                hidden_norm.get());
        settle(embedding_ready);
        settle(hidden_ready);
        auto projected_embedding = linear(embedding_norm.get(), "mtp.fc_embedding.weight", tokens);
        auto residual = linear(hidden_norm.get(), "mtp.fc_hidden.weight", tokens * g.streams);
        settle(add_mtp_embedding(queue, streams(tokens), projected_embedding.get(), residual.get()));
        const std::string base = "mtp.layers.0.";
        auto [mixed, inject] = mix(residual.get(), base + "attn_hyper_connection.", true, tokens);
        if (kv_only) {
            cache_attention(mixed.get(), base + "self_attn.", state, first, tokens);
            region.finish();
            return {allocate<Bf16>(0), allocate<Bf16>(0)};
        }
        std::vector<std::vector<int>> shortlist(tokens);
        const auto attention_start = std::chrono::steady_clock::now();
        auto update = attention(mixed.get(), base + "self_attn.", state, first, tokens, shortlist);
        if (active_timing) active_timing->decode_attention_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - attention_start).count();
        auto [mlp_input, mlp_inject] = mix(residual.get(), base + "mlp_hyper_connection.", true, tokens,
                                          residual.get(), update.get(), inject.get());
        auto [mlp_update, routes] = experts(mlp_input.get(), base + "mlp.", tokens);
        settle(inject_streams(queue, streams(tokens), residual.get(), mlp_update.get(), mlp_inject.get()));
        auto [hidden, unused] = mix(residual.get(), "mtp.hyper_connection_mixer.", false, tokens);
        const auto head = banks.contains("mtp.proposal_head.weight") && banks.contains("mtp.proposal_token_ids")
            ? "mtp.proposal_head.weight" : "lm_head.weight";
        const auto head_start = std::chrono::steady_clock::now();
        auto scores = linear(hidden.get(), head, tokens);
        if (active_timing) active_timing->decode_head_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - head_start).count();
        region.finish();
        return {std::move(residual), std::move(scores)};
    }

    // Fill the draft layer's cache for one prompt window. Pair q is (final streams at position q, embedding of the token at q + 1) and
    // belongs at draft position q, so a window's first pair takes the last final row of the window before it (`draft_carry`), and
    // the first window has one pair fewer. Only keys, values and index rows are needed: no query, no attention, no experts.
    static constexpr int draft_slice = 2048;     // pairs at a time: the four streams of a pair are four rows of the hidden projection
    void register_draft_layer() {
        if (banks.contains("mtp.fc_hidden.weight")) final_row_readers["mtp"] = [this](const FinalRows& rows) { fill_draft_cache(rows); };
    }
    void fill_draft_cache(const FinalRows& rows) {
        if (!direct_sinks.contains("mtp.kv")) throw std::invalid_argument("the draft layer's cache is not bound");
        const std::string base = "mtp.layers.0.", attention_base = base + "self_attn.";
        const auto width = std::size_t(g.width), full = std::size_t(g.full_width());
        const int skip = rows.first == 0 ? 1 : 0, pairs = rows.tokens - skip, start = rows.first + skip - 1;
        const auto embedding_gain = bf16_gain(desc("mtp.pre_fc_norm_embedding.weight"));
        const auto hidden_gain = bf16_gain(desc("mtp.pre_fc_norm_hidden.weight"));
        const auto& gain_bank = desc(attention_base + "k_norm.weight");
        const auto* gain_device = resident_bf16(gain_bank);
        const auto gain_host = gain_device ? allocate<Bf16>(0) : raw_bf16(gain_bank);
        const bool indexed = direct_sinks.contains("mtp.qsa");
        auto factors = allocate_pinned<float>(std::size_t(std::max(pairs, 1)) * g.rotary);
        rotary_factors(start, pairs, factors.get());
        // A short remainder joins the slice before it: a few rows alone would leave the wide matrix kernels.
        for (int done = 0, n = 0; done < pairs; done += n) {
            n = pairs - done < 2 * draft_slice ? pairs - done > draft_slice + draft_slice / 4 ? draft_slice : pairs - done : draft_slice;
            auto embedding = gpu_workspace<Bf16>(n * width), hidden = gpu_workspace<Bf16>(n * full);
            settle(normalize_mtp_input(queue, rows.embedding + (skip + done) * width, embedding_gain.pointer, n, g.width, g.eps, embedding.get()));
            const int carried = !skip && done == 0 ? 1 : 0;      // the pair whose final row is the previous window's
            if (carried) settle(normalize_mtp_input(queue, draft_carry.get(), hidden_gain.pointer, 1, g.full_width(), g.eps, hidden.get()));
            if (n > carried)
                settle(normalize_mtp_input(queue, rows.residual + (std::size_t(done) + skip - 1 + carried) * full, hidden_gain.pointer, n - carried,
                                           g.full_width(), g.eps, hidden.get() + carried * full));
            auto projected = linear(embedding.get(), "mtp.fc_embedding.weight", n);
            auto residual = linear(hidden.get(), "mtp.fc_hidden.weight", n * g.streams);
            settle(add_mtp_embedding(queue, streams(n), projected.get(), residual.get()));
            // Without the inject gates: they scale the attention's output, which is not computed here.
            auto mixed = std::move(mix(residual.get(), base + "attn_hyper_connection.", false, n).first);
            auto key = linear(mixed.get(), attention_base + "k_proj.weight", n);
            auto value = linear(mixed.get(), attention_base + "v_proj.weight", n);
            settle(prepare_attention_rows(queue, nullptr, key.get(), nullptr, gain_device ? gain_device : gain_host.get(),
                factors.get() + std::size_t(done) * g.rotary, n, start + done, 0, g.kv_heads, g.attn_dim, g.rotary, g.eps, nullptr, nullptr));
            const auto count = std::size_t(n) * g.kv_heads, at = std::size_t(start + done) * g.kv_heads;
            auto keys = gpu_workspace<std::int8_t>(count * g.attn_dim), values = gpu_workspace<std::int8_t>(count * g.attn_dim);
            auto key_scale = allocate<sycl::half>(count), value_scale = allocate<sycl::half>(count);
            settle(ops::append_protected_vector_kv(queue, key.get(), value.get(), n, g.kv_heads, 0,
                                                   {keys.get(), values.get(), key_scale.get(), value_scale.get(), n}));
            save_plane("mtp.k", keys.get(), count * 256, false, false, at * 256);
            save_plane("mtp.v", values.get(), count * 256, false, false, at * 256);
            save_plane("mtp.ks", key_scale.get(), count * 2, false, false, at * 2);
            save_plane("mtp.vs", value_scale.get(), count * 2, false, false, at * 2);
            if (indexed) {
                const auto stride = std::size_t(g.index_dim) * (g.index_heads + 1);
                auto index = linear(mixed.get(), attention_base + "indexer.index_qk_proj.weight", n);
                save_plane("mtp.qsaf", index.get(), n * stride * sizeof(Bf16), false, true,
                           (export_stage_row(rows.first) + done) * stride * sizeof(float));
            }
            op_sync().close_epoch(queue, 2);         // bounds the temporaries whose release waits for the queue
        }
        const auto* tail = rows.residual + std::size_t(rows.tokens - 1) * full;
        if (rows.last || stage) save_plane("mtp.tap", tail, full * sizeof(Bf16), false, true);      // a stage does not know which chunk is the last
        if (!rows.last || stage) {
            if (!draft_carry) draft_carry = allocate_device<Bf16>(full);
            settle(queue.copy(tail, draft_carry.get(), full));
        }
    }

    Buffer<Bf16> window(std::span<const int> ids, int first, int tokens, const LayerObserver& observe) {
        wait_window_adopted(first);
        if (tokens >= 128) {   // a wide window of a new size starts from an empty device cache (see ScratchPool::trim_device)
            // ... except with size classes (no grant): the blocks and the arena of another length are reused, not given back
            if (!scratch.classes && last_wide_window_tokens != 0 && last_wide_window_tokens != tokens) scratch.trim_device();
            last_wide_window_tokens = tokens;
        }
        shortlist_observed = bool(observe);
        static const bool async_prefill = std::getenv("SHIFTER_B70_SYNC_PREFILL") == nullptr;
        { static int big_passes = 0; if (tokens > 8 && ++big_passes == 2) cpu_prof::start(); }  // SHIFTER_B70_CPU_PROF covers the second (timed) prefill pass
        const bool prefill_async = async_prefill && tokens > 8 && use_a8_projections && !observe;
        AsyncRegion region(*this, (tokens <= 8 && !use_a8_projections && !observe) || prefill_async, "window", tokens);
        using Clock = std::chrono::steady_clock;
        const auto shape = streams(tokens);
        const auto width = std::size_t(g.width), full_width = std::size_t(g.full_width());
        const auto embedding_start = Clock::now();
        Buffer<Bf16> residual, embedding_rows = allocate<Bf16>(0);
        // The token embeddings of the window: of a stage that starts from the tokens, and of the last one for a reader of the final rows.
        const auto embed_window = [&](Bf16* embed) {
            const auto& embedding = desc(std::string(text) + "embed_tokens.weight");
            if (embedding.width != g.width || embedding.fields.contains("signs"))
                throw std::invalid_argument("Invalid Qwen4 token embedding bank");
            if (tokens <= 8 && device_embedding()) {
                embed_rows(ids.subspan(std::size_t(first), std::size_t(tokens)), embed);
            } else if (tokens > 8 && device_embedding() && !std::getenv("SHIFTER_B70_HOST_PREFILL_EMBEDDING")) {
                // One gather from the resident table: no file reads, so the cost does not depend on what the page cache holds.
                const auto* table = device_embedding();
                auto device_ids = allocate_device<int>(std::size_t(tokens));
                auto staged_ids = allocate_pinned<int>(std::size_t(tokens));
                std::copy(ids.begin() + first, ids.begin() + first + tokens, staged_ids.get());
                auto copied = queue.memcpy(device_ids.get(), staged_ids.get(), std::size_t(tokens) * sizeof(int));
                const bool expanded = table->encoding == shifter_native::ops::PackedRowEncoding::SQ8;
                settle(ops::materialize_gathered_packed_rows(queue, table->view, table->encoding,
                    expanded ? std::size_t(g.width) : embedding.fields.at("q").row_bytes,
                    expanded ? 0 : embedding.fields.at("r").row_bytes, device_ids.get(), tokens, embed, copied));
            } else if (tokens > 1 && batched_table(embedding)) {
                const auto& q = embedding.fields.at("q");
                const auto state = state_bytes(embedding);
                const auto& co = embedding.fields.at("co");
                // The card has nothing to do before these rows arrive: threads that already run read them straight into the pinned
                // memory the device reads (written by the host every window and read once, so no page migrates).
                auto device_codes = allocate_pinned<std::uint8_t>(std::size_t(tokens) * q.row_bytes);
                auto device_groups = allocate_pinned<std::uint8_t>(std::size_t(tokens) * state);
                auto device_scales = allocate_pinned<Bf16>(tokens);
                if (embedding_scales.empty()) {
                    std::vector<Bf16> all(embedding.rows);
                    co.read(file, 0, std::as_writable_bytes(std::span(all)));
                    for (const auto* field : {&q, &embedding.fields.at(embedding.grouped ? "r" : "q")})      // map the whole table once, at start-up's first prompt
                        for (const auto& part : field->segments) tables.populate(part[0], std::size_t(part[1]) * part[2]);
                    embedding_scales = std::move(all);
                }
                const auto gather = [&](int begin, int end) {
                    for (int row = begin; row < end; ++row) {
                        const auto id = std::size_t(ids[first + row]);
                        read_table_row(embedding, id,
                            std::as_writable_bytes(std::span(device_codes.get() + row * q.row_bytes, q.row_bytes)),
                            std::as_writable_bytes(std::span(device_groups.get() + row * state, state)));
                        device_scales.get()[row] = embedding_scales.at(id);
                    }
                };
                {
                    TimedSection read_section("embed.read");
                    if (tokens >= 512) read_in_parallel(embedding_workers, tokens, gather);
                    else gather(0, tokens);
                }
                TimedSection submit_section("embed.submit");
                const ops::PackedRowView view{device_codes.get(), device_groups.get(), device_scales.get(),
                                              nullptr, nullptr, nullptr, g.width, false};
                settle(ops::materialize_packed_rows(queue, view, embedding.encoding, 0, tokens, embed));
            } else {
                for (int row = 0; row < tokens; ++row) {
                    auto bank = packed(embedding, ids[first + row], 1);
                    settle(ops::materialize_packed_rows(queue, bank.view, bank.encoding, 0, 1, embed + row * width));
                }
            }
        };
        if (stage && stage->rows) {
            residual = received_rows(tokens);
            if (final_rows) {
                embedding_rows = gpu_workspace<Bf16>(tokens * width);
                embed_window(embedding_rows.get());
                overlay_media(first, tokens, embedding_rows.get());
            }
        } else {
            auto embed = gpu_workspace<Bf16>(tokens * width);
            residual = gpu_workspace<Bf16>(tokens * full_width);
            { TimedSection window_section("embed.window"); embed_window(embed.get()); overlay_media(first, tokens, embed.get()); }
            { TimedSection expand_section("embed.expand"); settle(expand_streams(queue, shape, embed.get(), residual.get())); }
            if (final_rows) embedding_rows = std::move(embed);
        }
        if (prefill_timing) prefill_timing->prefill_embedding_seconds += std::chrono::duration<double>(Clock::now() - embedding_start).count();
        // The Engram rows are read beside the first layers, straight into the pinned memory the device reads. The embedding rows come first: the card
        // waits for those.
        if (engram_warm.valid()) engram_warm.get();
        if (g.ple_layer > 0 && owns(g.ple_layer) && engram_batchable && std::getenv("SHIFTER_B70_NO_ENGRAM_PREFETCH") == nullptr) {
            const auto prefetch_base = std::string(text) + "layers." + std::to_string(g.ple_layer) + ".ple.";
            auto pinned = tokens >= 128 ? std::make_shared<EngramRows>(engram_pinned(prefetch_base, tokens)) : nullptr;
            engram_prefetch = std::async(std::launch::async, [this, &engine = engine_state(), ids, first, tokens, prefetch_base, pinned] {
                EngineScope scope(engine);
                return engram_host(ids, first, tokens, prefetch_base, nullptr, false, pinned);
            });
        }
        static const double spin_layer_us = std::getenv("SHIFTER_B70_HOSTSPIN") ? std::atof(std::getenv("SHIFTER_B70_HOSTSPIN")) : 0.0;
        static const double spin_start_us = std::getenv("SHIFTER_B70_HOSTSPIN0") ? std::atof(std::getenv("SHIFTER_B70_HOSTSPIN0")) : 0.0;
        const auto spin = [](double microseconds) {
            if (microseconds <= 0) return;
            const auto begin = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() < microseconds) {}
        };
        spin(spin_start_us);
        static const bool trace_layers = std::getenv("SHIFTER_B70_TRACE_LAYERS") != nullptr;
        // The previous layer's MLP update is injected by the first mixer of the next layer (its preparation kernel
        // already applies the attention update the same way), which saves a full pass over the streams per layer.
        Buffer<Bf16> pending_update = allocate<Bf16>(0), pending_gates = allocate<Bf16>(0);
        static const bool no_deferred_inject = std::getenv("SHIFTER_B70_NO_DEFERRED_INJECT") != nullptr;
        const bool sliced = prefill_slice > 0 && tokens > prefill_slice && !observe && prefill_async;
        // Where the exported state ends: with the prompt, or, on a stage, with every chunk (it does not know which one is the last).
        const int exported_end = stage ? first + tokens : capacity;
        const auto range_stop = std::size_t(stop_layer);
        for (auto layer = std::size_t(first_layer); layer < range_stop; ++layer) {
            spin(spin_layer_us);
            host_mark(int(layer), 0);
            const std::size_t exports_before = export_pending.size();
            auto started = Clock::now();
            const auto base = std::string(text) + "layers." + std::to_string(layer) + ".";
            if (trace_layers) std::fprintf(stderr, "layer %zu (%s) tokens %d first %d resident_remaining %zu\n", layer, g.layers[layer].c_str(), tokens, first, std::size_t(resident_remaining));
            if (pending_update && int(layer) == g.ple_layer) {  // the Engram update reads the residual: inject first
                settle(inject_streams(queue, shape, residual.get(), pending_update.get(), pending_gates.get()));
                pending_update = allocate<Bf16>(0); pending_gates = allocate<Bf16>(0);
            }
            if (int(layer) == g.ple_layer && !ablating("noengram")) { TimedSection engram_section(tokens == 3 ? "window3.engram" : tokens == 2 ? "window2.engram" : "windowN.engram"); engram(ids, first, tokens, base + "ple.", residual.get(), active_prefixes); }
            mark("start");
            if (active_timing) active_timing->decode_engram_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            if (prefill_timing) prefill_timing->prefill_engram_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            // D52: the layer's tokens run in slices of prefill_slice: the weights (and the layer's expert misses) are fetched once per
            // layer, while the activations scale with the slice, not with the prompt.
            const int slice = sliced ? prefill_slice : tokens;
            Buffer<int> all_routes = allocate<int>(sliced && export_dir ? std::size_t(tokens) * g.paths : 0);
            Buffer<int> routes = allocate<int>(0);
            for (int s0 = 0; s0 < tokens; s0 += slice) {
            const int n = std::min(slice, tokens - s0);
            Bf16* const res = residual.get() + std::size_t(s0) * full_width;
            started = Clock::now();
            plan_prefetch(base, g.layers[layer] == "linear_attention", n);
            auto [mixed, inject] = pending_update
                ? mix(res, base + "attn_hyper_connection.", true, n, res, pending_update.get(), pending_gates.get())
                : mix(res, base + "attn_hyper_connection.", true, n);
            pending_update = allocate<Bf16>(0); pending_gates = allocate<Bf16>(0);
            if (const auto feature = std::find(feature_layers.begin(), feature_layers.end(), int(layer)); export_dir && feature != feature_layers.end()) {
                if (!export_in_memory) sync_queue();
                const int row0 = first + s0, begin = std::max(0, exported_end-4096-row0);      // the ring keeps the last 4,096 positions
                if (begin<n && !save_feature_rows(int(feature-feature_layers.begin()),mixed.get()+size_t(begin)*2048,row0+begin,n-begin))
                    save_plane(std::to_string(layer)+".features",mixed.get()+size_t(begin)*2048,
                               size_t(n-begin)*4096,s0>0 || (!stage && first>std::max(0,capacity-4096)));
            }
            mark("mix1");
            if (active_timing) active_timing->decode_mix_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            if (prefill_timing) prefill_timing->prefill_mix_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            started = Clock::now();
            auto& state = states[layer];
            auto* prefixes = active_prefixes ? &active_prefixes->layers[layer] : nullptr;
            std::vector<std::vector<int>> shortlist(n);
            const bool linear_attention = g.layers[layer] == "linear_attention";
            auto update = linear_attention
                ? gdn(mixed.get(), base + "linear_attn.", state, n, prefixes)
                : attention(mixed.get(), base + "self_attn.", state, first + s0, n, shortlist, prefixes);
            pf_stream.clear();
            mark(linear_attention ? "gdn" : "attention");
            const auto attention_time = std::chrono::duration<double>(Clock::now() - started).count();
            if (active_timing) {
                active_timing->decode_attention_seconds += attention_time;
                (linear_attention ? active_timing->decode_gdn_seconds : active_timing->decode_full_attention_seconds) += attention_time;
            }
            if (prefill_timing) {
                prefill_timing->prefill_attention_seconds += attention_time;
                (linear_attention ? prefill_timing->prefill_gdn_seconds : prefill_timing->prefill_full_attention_seconds) += attention_time;
            }
            started = Clock::now();

            auto [mlp_input, mlp_inject] = mix(res, base + "mlp_hyper_connection.", true, n,
                                              res, update.get(), inject.get());
            mark("mix2");
            if (active_timing) active_timing->decode_mix_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            if (prefill_timing) prefill_timing->prefill_mix_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            started = Clock::now();
            host_mark(int(layer), 1);
            auto [mlp_update, slice_routes] = experts(mlp_input.get(), base + "mlp.", n);
            host_mark(int(layer), 2);
            if (all_routes) queue.memcpy(all_routes.get() + std::size_t(s0) * g.paths, slice_routes.get(), std::size_t(n) * g.paths * sizeof(int));
            else routes = std::move(slice_routes);
            mark("experts");
            if (active_timing) active_timing->decode_experts_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            if (prefill_timing) prefill_timing->prefill_experts_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            // Decode windows defer it too (the next layer's first mixer kernel injects it, as for prefill): one kernel per layer less.
            static const bool decode_defer = std::getenv("SHIFTER_B70_NO_DECODE_DEFER") == nullptr;
            const bool defer_inject = !sliced && !no_deferred_inject && !observe && layer + 1 < range_stop &&
                ((prefill_async && tokens >= 128) || (decode_defer && op_sync().active && tokens <= 4 && mixer_subgroup_supported &&
                                                       !use_a8_projections));
            if (defer_inject) {
                pending_update = std::move(mlp_update); pending_gates = std::move(mlp_inject);
            } else {
                settle(inject_streams(queue, sliced ? streams(n) : shape, res, mlp_update.get(), mlp_inject.get()));
            }
            mark("inject");
            if (prefill_async) {  // bounds the temporaries whose release is deferred while the region is active
                static const std::size_t in_flight = std::getenv("SHIFTER_B70_EPOCHS") ? std::size_t(std::atoi(std::getenv("SHIFTER_B70_EPOCHS"))) : 2;
                if (in_flight == 0) sync_queue(); else op_sync().close_epoch(queue, in_flight);
            }
            if (observe) {   // never sliced
                for (int row = 0; row < n; ++row)
                    observe(first + s0 + row, int(layer), {
                        {res + row * full_width, full_width}, {mixed.get() + row * width, width},
                        {update.get() + row * width, width}, {mlp_input.get() + row * width, width},
                        {mlp_update.get() + row * width, width},
                        {(all_routes ? all_routes.get() : routes.get()) + std::size_t(s0 + row) * g.paths, std::size_t(g.paths)}, shortlist[row]});
            }
            }
            if (all_routes) routes = std::move(all_routes);
            if (export_dir) {
                // Append each KV plane once. Only the final recurrent state survives.
                if (!export_in_memory) sync_queue();
                const auto name = std::to_string(layer);
                auto& live = states[layer];
                if (g.layers[layer] == "linear_attention" && first+tokens==exported_end) {
                    save_plane(name+".conv",live.conv_history.get(),3*g.gdn_channels()*sizeof(Bf16));
                    save_plane(name+".rec",live.recurrence.get(),g.v_heads*g.gdn_value_dim*g.gdn_dim*sizeof(float));
                } else if (g.layers[layer] != "linear_attention") {
                    const size_t offset=size_t(first)*g.kv_heads;
                    const size_t rows=size_t(tokens)*g.kv_heads;
                    // In process the rows go behind the earlier windows' rows (`at`), not appended.
                    const bool append_rows = first!=0&&!export_in_memory;
                    if (!owner_rows(live, std::size_t(capacity) * g.kv_heads)) {
                    save_plane(name+".k",live.protected_key.get()+offset*256,rows*256,append_rows,false,export_in_memory?offset*256:0);
                    save_plane(name+".v",live.protected_value.get()+offset*256,rows*256,append_rows,false,export_in_memory?offset*256:0);
                    }
                    save_plane(name+".ks",live.protected_key_scale.get()+offset,rows*2,append_rows,false,export_in_memory?offset*2:0);
                    save_plane(name+".vs",live.protected_value_scale.get()+offset,rows*2,append_rows,false,export_in_memory?offset*2:0);
                }
                const int start=std::max(0,exported_end-512);
                const int begin=std::max(0,start-first);
                if (begin<tokens)
                    save_plane(name+".ids",routes.get()+begin*g.paths,(tokens-begin)*g.paths*sizeof(int),!stage && first>start);
                // External banks hold only signs and codebooks here; reloading them would sync the queue per bank.
                for (auto suffix : {"gate_up_proj","down_proj"}) {
                    if (external) break;
                    auto key=desc(base+"mlp.experts."+suffix).name;
                    if (resident_weights.count(key))
                        for (const auto& [_, field] : desc(base+"mlp.experts."+suffix).fields)
                            resident_remaining += field.bytes;
                    moe_lane_banks.erase(key);
                    resident_weights.erase(key);
                    row_major_released.erase(key);
                }
            }
            if (final_rows && layer + 1 == g.layers.size())
                final_rows({embedding_rows.get(), residual.get(), first, tokens, first + tokens == capacity});
            if (export_in_memory) mark_layer_exported(export_unit(first, int(layer)), exports_before);
            if (jit_dense) {
                jit_dense_release();
                drop_lazy();
                if (layer + 1 == g.layers.size() && std::getenv("SHIFTER_B70_JIT_DENSE_TRACE")) {
                    std::fprintf(stderr, "jit dense rebuilt %.1f MiB this window\n", jit_dense_built / 1048576.0);
                    jit_dense_built = 0;
                }
            }
        }
        region.finish();
        return residual;
    }

    struct Packed {
        mutable Buffer<std::uint8_t> codes, groups;     // mutable: the lazy fields below are built when the bank is looked up
        Buffer<Bf16> scales;
        Buffer<std::int8_t> signs, first_book, second_book;
        mutable ops::PackedRowView view;
        shifter_native::ops::PackedRowEncoding encoding;
        Buffer<std::uint32_t> table;
        // Planar decode layout of native SQ4/5/6 rows (see planar_rows.h); `planar_groups` owns the group states
        // when the standard view was expanded to int8.
        Buffer<std::uint8_t> planar_nibbles, planar_high, planar_groups;
        ops::PlanarRows planar{};
        bool has_planar = false;
        // Prefill A8 operand: the whole bank in the matrix units' VNNI layout [width / 4][rows][4], built on the first dense
        // projection (the repack otherwise runs again for every call).
        mutable Buffer<std::int8_t> vnni;
        mutable Buffer<std::int8_t> vnni_mix;   // stream-interleaved copy for the fused mixer's up projection
        mutable int vnni_rows = 0;
        bool persistent = false;
        // D51: fields the external owner holds in a layout the kernels cannot read in place (segments strided between other tensors'
        // bytes, blocks that interleave codes and group states) are built per layer from its device memory and dropped with the dense
        // layouts: kept, the linear-attention projections and the head are 1.1 GB.
        struct Lazy { std::optional<Field> codes, groups; };
        mutable Lazy lazy;
        mutable bool lazy_live = false;
        // SQ8 codes of several segments (the linear-attention projections, whose value heads the GGUF tiles) read in place:
        // the A8 repack gathers each row from its segment, so no built copy exists. `view.codes` points at the first segment
        // only to satisfy validation; nothing else may read it (project_prepared_a8 is the only consumer, the others throw).
        struct Gather { const std::uint8_t* source[40]; int begin[41]; int count = 0; };
        mutable Gather gather;
        mutable bool gathered = false;
    };

    sycl::queue& queue;
    io::ReadOnlyFile file;
    io::MappedFile tables;          // the same file, for the rows of its lookup tables
    void read_table(const Field& field, std::size_t offset, std::span<std::byte> out) const {
        field.read(offset, out, [&](std::size_t at, std::span<std::byte> part) { tables.mapped() ? tables.read_exact(at, part) : file.read_exact(at, part); });
    }
    const Tree& banks;
    Geometry g;
    ScratchPool scratch;
    int last_wide_window_tokens = 0;
    // D52: a prefill window's layers run their tokens in slices of this many (0: the whole window), so the activations follow
    // the device budget while each layer's weights are still fetched once. SHIFTER_B70_SLICE or set_budget's slice.
    int prefill_slice = std::getenv("SHIFTER_B70_SLICE") ? std::atoi(std::getenv("SHIFTER_B70_SLICE")) : 0;
    std::vector<LayerState> states;
    Buffer<Bf16> engram_history;
    int first_layer = 0, stop_layer = int(g.layers.size());      // see set_layers
    const InProcessPrefill::Chunk* stage = nullptr;              // the chunk that runs now
    Buffer<char> stage_in{nullptr, Release<char>{&queue}}, stage_out{nullptr, Release<char>{&queue}};   // pinned rows from and to the other cards
    std::size_t stage_in_bytes = 0, stage_out_bytes = 0;
    int capacity = 0;
    bool use_a8_projections = false;
    bool use_xmx_router = false;
    bool use_gpu_attention_prepare = false;
    bool use_fast_router = false;
    bool use_matrix_attention = false;
    bool use_protected_kv = false;
    bool allow_fresh_prefill = true;
    bool allow_prepacked_experts = false;
    bool expand_sub8_weights = std::getenv("SHIFTER_B70_NO_INT8_EXPAND") == nullptr;
    bool use_planar_decode = std::getenv("SHIFTER_B70_NO_PLANAR") == nullptr;
    static constexpr int planar_max_tokens = 8;
    // Decode-window projections of SQ8 rows run on 16-bit fixed-point activations (sq8_fixed.h): two dp4a per weight quad
    // and token instead of the float multiply-add chain, which reads the BF16 activations once per weight row.
    bool use_fixed_sq8 = std::getenv("SHIFTER_B70_NO_FIXED_SQ8") == nullptr;
    bool fixed_sq8_rows(const Packed* resident, int width, int rows, int tokens) const {
        return use_fixed_sq8 && resident && resident->encoding == shifter_native::ops::PackedRowEncoding::SQ8 &&
               !resident->view.tiled && resident->view.codes && resident->view.scales && tokens >= 1 && tokens <= planar_max_tokens &&
               width >= 512 && width <= 4096 && width % 512 == 0 && rows > 0 && rows % 2 == 0 && resident->view.width == width;
    }
    static ops::FixedRows fixed_rows(const Packed& packed, int rows, std::uint16_t* output, int stride) {
        return {reinterpret_cast<const std::int8_t*>(packed.view.codes), packed.view.scales, output, rows, stride};
    }
    // Dense low-bit banks streamed by the decode-time planar kernels: the heads and the linear-attention inputs.
    static bool planar_wanted(const Bank& bank) {
        const auto ends_with = [&](std::string_view suffix) {
            return bank.name.size() >= suffix.size() && bank.name.compare(bank.name.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        return ends_with("lm_head.weight") || ends_with("proposal_head.weight") ||
               ends_with("in_proj_qkv.weight") || ends_with("in_proj_z.weight");
    }
    bool use_fast_experts = std::getenv("SHIFTER_B70_NO_FAST_EXPERTS") == nullptr;
    // Decode-window expert projections read the lane layout of the prefill GEMM (expert_lanes_decode.h); the banks are repacked when they become resident.
    bool use_lane_decode = std::getenv("SHIFTER_B70_NO_LANE_DECODE") == nullptr;
    // L2 prefetch of the next dense projection's weights, carried by the latency-bound kernels that precede it (decode
    // windows only; see shifter/kernels/sycl/common/prefetch.h). SHIFTER_B70_PF=norm,ctl,up,prepare gives each carrier's
    // byte budget in KiB.
    struct PrefetchStream {
        ops::PrefetchJob job;
        std::uint32_t total = 0, next = 0;
        int ranges = 0;
        void clear() { job = {}; total = next = 0; ranges = 0; }
        void add(const void* base, std::size_t bytes) {
            bytes &= ~std::size_t(ops::PrefetchJob::chunk - 1);
            if (!base || !bytes || ranges == ops::PrefetchJob::max_ranges) return;
            job.base[ranges] = static_cast<const std::uint8_t*>(base);
            total += std::uint32_t(bytes);
            job.end[ranges++] = total;
            for (int r = ranges; r < ops::PrefetchJob::max_ranges; ++r) job.end[r] = total;
        }
        ops::PrefetchJob take(std::size_t bytes) {
            auto slice = job;
            slice.first = next;
            next = std::uint32_t(std::min<std::size_t>(total, std::size_t(next) + (bytes & ~std::size_t(ops::PrefetchJob::chunk - 1))));
            slice.last = next;
            return slice;
        }
    };
    PrefetchStream pf_stream;
    std::array<std::size_t, 4> pf_budget = [] {   // norm, controls, up, prepare
        std::array<std::size_t, 4> bytes{};
        if (const char* spec = std::getenv("SHIFTER_B70_PF")) {
            std::size_t kib[4] = {0, 0, 0, 0};
            std::sscanf(spec, "%zu,%zu,%zu,%zu", &kib[0], &kib[1], &kib[2], &kib[3]);
            for (int i = 0; i < 4; ++i) bytes[i] = kib[i] * 1024;
        }
        return bytes;
    }();
    bool pf_enabled = pf_budget[0] + pf_budget[1] + pf_budget[2] + pf_budget[3] > 0;
    ops::PrefetchJob pf_take(int carrier) { return pf_enabled && pf_stream.total ? pf_stream.take(pf_budget[carrier]) : ops::PrefetchJob{}; }
    bool use_fused_mixer = std::getenv("SHIFTER_B70_FUSED_MIXER") != nullptr;  // persistent mixer kernel: no faster than the three kernels (see decisions D21)
    Buffer<std::uint32_t> grid_counters{nullptr, Release<std::uint32_t>{nullptr}};
    const char* ablate = std::getenv("SHIFTER_B70_ABLATE");
    bool ablating(const char* what) const { return ablate && std::strstr(ablate, what); }
    bool router_workgroup_supported;
    bool mixer_subgroup_supported;
    ForwardTiming* active_timing = nullptr;
    ForwardTiming* prefill_timing = nullptr;
    VerifierPrefixes* active_prefixes = nullptr;
    std::size_t resident_remaining;
    std::size_t resident_total;
    std::map<std::string, Packed> resident_weights;
    std::map<std::string, Buffer<Bf16>> router_prefill_weights;  // router + shared gate rows, padded to 32 rows, per layer
    std::map<std::string, Buffer<std::uint32_t>> router_prefill_vnni;  // the same in the VNNI layout of the ESIMD BF16 projection
    std::map<std::string, Buffer<std::uint32_t>> bf16_vnni_cache;      // VNNI copies of resident BF16 banks (Engram key/value)
    Buffer<Bf16> draft_carry{nullptr, Release<Bf16>{}};                  // the last final row of the window before (fill_draft_cache)
    std::map<std::string, Buffer<std::uint32_t>> control_pair_vnni;    // VNNI copy of each GDN layer's control matrices [a; b]
    std::map<std::string, Buffer<std::int8_t>> prepacked_experts;
    std::optional<Buffer<std::int8_t>> xmx_scratch;
    std::size_t xmx_scratch_bytes = 0;
    std::map<std::string, Bank> descriptors;
    std::map<std::string, bool> matching_rotations;
    std::map<std::string, Buffer<Bf16>> gdn_control_weights;
    std::map<std::string, Buffer<Bf16>> gdn_convolution_weights;
    std::map<std::string, Buffer<std::int8_t>> gdn_control_signs;
    std::map<std::string, std::vector<std::byte>> control_weights;
    std::map<std::string, std::vector<Bf16>> bf16_controls;
    std::map<std::string, Buffer<Bf16>> device_bf16_controls;
    std::map<std::string, Buffer<float>> device_norm_weights;
    std::map<int, std::vector<float>> attention_rotary_factors;
    // Rotary (sine, cosine) table of the current prefill chunk: it depends only on the positions, so every full-attention
    // layer of the chunk shares one table.
    struct RotaryChunk { int first = -1, tokens = 0; Buffer<float> factors{nullptr, Release<float>{nullptr}}; };
    RotaryChunk rotary_chunk;
    PromptMedia media;                              // the images of the prompt, if it has any
    // Where rotary pair `col` of a cell stands: the cell's index, or for an image its position on the pair's own axis.
    int rotary_position(int cell, int col) const {
        const auto at = std::size_t(cell) * PromptMedia::axes + std::size_t(col % PromptMedia::axes);
        return at < media.positions.size() ? media.positions[at] : cell;
    }
    // sin and cos of every pair of `cells` cells from `first` on: out[cell][2 * pair].
    void rotary_factors(int first, int cells, float* out) const {
        std::vector<float> frequency(g.rotary / 2);
        for (int col = 0; col < g.rotary / 2; ++col) frequency[col] = std::pow(g.theta, -2.0f * float(col) / g.rotary);
        const auto fill = [&](int begin, int end) {
            for (int row = begin; row < end; ++row) {
                float* to = out + std::size_t(row) * g.rotary;
                for (int col = 0; col < g.rotary / 2; ++col) {
                    const float angle = rotary_position(first + row, col) * frequency[col];
                    to[2 * col] = std::sin(angle);
                    to[2 * col + 1] = std::cos(angle);
                }
            }
        };
        constexpr int workers = 8;
        if (cells < 128) return fill(0, cells);
        std::array<std::jthread, workers - 1> threads;
        for (int i = 1; i < workers; ++i) threads[i - 1] = std::jthread(fill, cells * i / workers, cells * (i + 1) / workers);
        fill(0, cells / workers);
    }
    // The image rows of cells [first, first + tokens) over their token embeddings in embed[token][width].
    void overlay_media(int first, int tokens, Bf16* embed) {
        const auto width = std::size_t(g.width);
        for (const auto& rows : media.rows) {
            const int low = std::max(first, rows.first), high = std::min(first + tokens, rows.first + rows.count);
            if (low >= high) continue;
            const auto count = std::size_t(high - low) * width;
            auto values = host_input<Bf16>(count);
            std::memcpy(values.get(), rows.values.data() + std::size_t(low - rows.first) * width, count * sizeof(Bf16));
            settle(queue.memcpy(embed + std::size_t(low - first) * width, values.get(), count * sizeof(Bf16)));
        }
    }
    // Block scores of the QSA index (padded rows x blocks, up to 1 GB at long contexts): one persistent device block shared
    // by every layer and chunk (the in-order queue serializes its users) instead of a fresh allocation per layer.
    Buffer<float> qsa_scores_buffer{nullptr, Release<float>{nullptr}};
    std::size_t qsa_scores_capacity = 0;
    // fp32 accumulator of the scattered expert reduction ([token][width]): all zero between uses (the finalizing kernel clears
    // what the atomics wrote), so one persistent block serves every layer.
    Buffer<float> moe_scatter_acc{nullptr, Release<float>{nullptr}};
    std::size_t moe_scatter_capacity = 0;
    float* moe_scatter_buffer(std::size_t elements) {
        if (moe_scatter_capacity < elements) {
            queue.wait();
            moe_scatter_acc.reset();
            moe_scatter_acc = Buffer<float>(tracked_malloc_device<float>(elements, queue), Release<float>{&queue});
            if (!moe_scatter_acc) { moe_scatter_capacity = 0; throw_bad_alloc(__LINE__); }
            queue.memset(moe_scatter_acc.get(), 0, elements * sizeof(float)).wait();
            moe_scatter_capacity = elements;
        }
        return moe_scatter_acc.get();
    }
    std::optional<EngramReadWorkers> engram_workers, embedding_workers;
    std::vector<Bf16> embedding_scales;             // the scale of every row of the embedding table (2 bytes a token of the vocabulary)

    // Run `work(begin, end)` over 0..count-1 on the threads of `workers`, which are kept between prompts.
    template<class F> static void read_in_parallel(std::optional<EngramReadWorkers>& workers, int count, const F& work) {
        constexpr int parts = EngramReadWorkers::count;
        std::array<std::exception_ptr, parts> errors{};
        if (!workers) workers.emplace();
        workers->run([&](int part) {
            try { work(int(std::int64_t(count) * part / parts), int(std::int64_t(count) * (part + 1) / parts)); }
            catch (...) { errors[part] = std::current_exception(); }
        });
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
    }
    std::unordered_map<std::int64_t, std::vector<std::byte>> engram_rows;
    struct EngramRows { Buffer<std::uint8_t> codes, groups; Buffer<Bf16> scales; };
    struct EngramHost {
        std::shared_ptr<EngramRows> pinned;            // the rows of a wide prompt; the vectors are empty then
        bool batch_rows = false;
        std::size_t code_bytes = 0, group_bytes = 0, selected_count = 0;
        ::shifter_native::ops::PackedRowEncoding encoding{};
        int width = 0;
        std::vector<std::uint8_t> codes, groups;
        std::vector<Bf16> scales;
    };
    std::future<EngramHost> engram_prefetch;
    // Pinned room for the packed Engram rows of `tokens` tokens. The pool belongs to the thread that runs the pass, so it is taken before a helper reads.
    EngramRows engram_pinned(const std::string& base, int tokens) {
        const auto& layout = desc(base + "ple_embedding.ngram_embedding.shard_0.weight");
        const auto rows = std::size_t(tokens) * (g.ngrams - 1) * g.ngram_heads;
        return {allocate_pinned<std::uint8_t>(rows * layout.fields.at("q").row_bytes), allocate_pinned<std::uint8_t>(rows * state_bytes(layout)),
                allocate_pinned<Bf16>(rows)};
    }
    std::future<void> engram_warm;
    // Reads the Engram rows of one position into the host row cache while the draft steps keep running.
    void warm_engram(const std::vector<int>& history, const std::vector<int>& candidates, int position, int count = 1) {
        if (!engram_batchable || std::getenv("SHIFTER_B70_NO_ENGRAM_WARM") != nullptr) return;
        if (engram_warm.valid()) engram_warm.get();
        std::vector<int> ids = history;
        ids.insert(ids.end(), candidates.begin(), candidates.end());
        if (position >= int(ids.size())) return;
        count = std::min(count, int(ids.size()) - position);
        const auto base = std::string(text) + "layers." + std::to_string(g.ple_layer) + ".ple.";
        engram_warm = std::async(std::launch::async, [this, &engine = engine_state(), ids = std::move(ids), position, count, base] {
                EngineScope scope(engine);
            engram_host(ids, position, count, base, nullptr, true);
        });
    }
    bool engram_batchable = false;
    std::size_t engram_row_cache_bytes = 0;

    StreamShape streams(int tokens) const { return {tokens, g.streams, g.width}; }

    template<class T>
    Buffer<T> allocate(std::size_t count, std::source_location where = std::source_location::current()) {
        const auto bytes = count * sizeof(T);
        static const bool alloc_trace = std::getenv("SHIFTER_B70_ALLOC_TRACE") != nullptr;
        if (alloc_trace && bytes > (8u << 20)) std::fprintf(stderr, "large allocate line %u bytes %zu\n", unsigned(where.line()), bytes);
        T* ptr = count ? static_cast<T*>(scratch.allocate(bytes, where)) : nullptr;
        if (count && !ptr) throw_bad_alloc(__LINE__);
        return {ptr, Release<T>{&queue, &scratch, bytes}};
    }

    // Small inputs the host writes and the device reads: pinned host memory never migrates.
    template<class T>
    Buffer<T> allocate_pinned(std::size_t count) {
        const auto bytes = count * sizeof(T);
        T* ptr = count ? static_cast<T*>(scratch.allocate_host(bytes)) : nullptr;
        if (count && !ptr) throw_bad_alloc(__LINE__);
        return {ptr, Release<T>{&queue, &scratch, bytes, true}};
    }

    // Large GPU-only workspaces exceed the shared scratch pool's per-buffer
    // cache limit; keep those in device USM to avoid shared-memory migration.
    template<class T>
    Buffer<T> gpu_workspace(std::size_t count, std::source_location where = std::source_location::current()) {
        return count > (8u << 20) / sizeof(T) ? allocate_device<T>(count, where) : allocate<T>(count, where);
    }

    template<class T>
    Buffer<T> zero(std::size_t count) {
        auto ptr = allocate<T>(count);
        std::fill_n(ptr.get(), count, T{});
        return ptr;
    }

    // Zeroed sequence state. On the device a kernel writes it, not queue.memset: a memset may be offloaded to the copy engine, behind
    // the weight copies of an in-process prefill.
    template<class T>
    Buffer<T> zero_state(std::size_t count, bool on_device) {
        if (!on_device) return zero<T>(count);
        auto state = allocate_device<T>(count);
        auto* values = state.get();
        settle(queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { values[i] = T{}; }));
        return state;
    }

    // A small copy the host writes and kernels read. In process it is pinned host memory: see ScratchPool::migrating.
    template<class T>
    Buffer<T> host_input(std::size_t count) { return export_in_memory ? allocate_pinned<T>(count) : allocate<T>(count); }

    const Bank& desc(std::string_view key) {
        const std::string name(key);
        auto found = descriptors.find(name);
        if (found == descriptors.end())
            found = descriptors.emplace(name, Bank{qwen4_artifact::describe_bank(banks.at(name), name), name}).first;
        return found->second;
    }

    template<class T>
    Buffer<T> resident_copy(const Buffer<T>& source, std::size_t count) {
        if (!source) return {nullptr, Release<T>{&queue}};
        Buffer<T> destination(tracked_malloc_device<T>(count, queue), Release<T>{&queue});
        if (!destination) throw_bad_alloc(__LINE__);
        settle(queue.copy(source.get(), destination.get(), count));
        return destination;
    }

    template<class T>
    Buffer<T> rows(const Field& field, int first, int count, std::span<const int> experts = {}) {
        const auto bytes = std::size_t(count) * field.row_bytes;
        if (bytes % sizeof(T)) throw std::invalid_argument("Qwen4 field does not align to its element type");
        const auto elements = bytes / sizeof(T);
        const auto count_elements = elements * std::max(std::size_t{1}, experts.size());
        Buffer<T> output(!count_elements ? nullptr : export_in_memory ? tracked_malloc_host<T>(count_elements, queue)
                                                              : tracked_malloc_shared<T>(count_elements, queue), Release<T>{&queue});
        if (count_elements && !output) throw_bad_alloc(__LINE__);
        if (experts.empty()) {
            field.read(file, std::size_t(first) * field.row_bytes,
                       std::as_writable_bytes(std::span(output.get(), elements)));
        } else {
            for (std::size_t i = 0; i < experts.size(); ++i)
                field.read(file, std::size_t(experts[i]) * bytes,
                           std::as_writable_bytes(std::span(output.get() + i * elements, elements)));
        }
        return output;
    }

    template<class T>
    Buffer<T> optional_field(const Bank& bank, std::string_view key) {
        const auto it = bank.fields.find(key);
        if (it == bank.fields.end()) return allocate<T>(0);
        const auto& field = it->second;
        return rows<T>(field, 0, field.bytes / field.row_bytes);
    }

    // Token table rows that are read and decoded as one batch: SQ4, SQ5 and SQ6 with their state bytes, SQ8 without.
    static bool batched_table(const Bank& bank) {
        return bank.packed && (bank.grouped || (bank.encoding == shifter_native::ops::PackedRowEncoding::SQ8 && bank.fields.contains("q"))) &&
            !bank.fields.contains("signs") && !bank.fields.contains("book") && !bank.fields.contains("book1") &&
            bank.fields.at("co").row_bytes == sizeof(Bf16);
    }
    static std::size_t state_bytes(const Bank& bank) { return bank.grouped ? bank.fields.at("r").row_bytes : 0; }
    void read_table_row(const Bank& bank, std::size_t row, std::span<std::byte> codes, std::span<std::byte> groups) {
        const auto& q = bank.fields.at("q");
        if (bank.grouped) read_grouped_row(q, bank.fields.at("r"), row, codes, groups);
        else read_table(q, row * q.row_bytes, codes);
    }

    void read_grouped_row(const Field& q, const Field& r, std::size_t row,
                          std::span<std::byte> codes, std::span<std::byte> groups) {
        // Some GGUF layouts interleave the code and group fields in the same
        // physical row. Read it once when both descriptors prove that layout.
        constexpr std::size_t max_row = 4096;
        if (q.segments.size() == 1 && q.segments == r.segments && q.repeats == 1 && r.repeats == 1 &&
            q.values.empty() && r.values.empty() && q.transform == Field::Transform::None &&
            r.transform == Field::Transform::None && q.block[0] && q.block[0] == r.block[0] &&
            q.block[2] && r.block[2] && codes.size() == q.row_bytes && groups.size() == r.row_bytes &&
            codes.size() % q.block[2] == 0 && groups.size() % r.block[2] == 0 &&
            codes.size() / q.block[2] == groups.size() / r.block[2] &&
            q.block[1] <= q.block[0] && q.block[2] <= q.block[0] - q.block[1] &&
            r.block[1] <= r.block[0] && r.block[2] <= r.block[0] - r.block[1] &&
            q.segments[0][2] <= max_row && row < q.segments[0][1] &&
            codes.size() / q.block[2] <= q.segments[0][2] / q.block[0]) {
            std::array<std::byte, max_row> physical;
            const auto& segment = q.segments[0];
            const auto whole = std::span(physical).first(segment[2]);
            if (tables.mapped()) tables.read_exact(segment[0] + row * segment[2], whole);
            else file.read_exact(segment[0] + row * segment[2], whole);
            for (std::size_t i = 0; i < codes.size() / q.block[2]; ++i) {
                std::memcpy(codes.data() + i * q.block[2], physical.data() + i * q.block[0] + q.block[1], q.block[2]);
                std::memcpy(groups.data() + i * r.block[2], physical.data() + i * r.block[0] + r.block[1], r.block[2]);
            }
        } else {
            read_table(q, row * q.row_bytes, codes);
            read_table(r, row * r.row_bytes, groups);
        }
    }

    Packed packed(const Bank& bank, int first, int count, std::span<const int> experts = {}) {
        if (!bank.packed || first < 0 || count <= 0 || count > bank.rows || first > bank.rows - count)
            throw std::invalid_argument("Invalid packed Qwen4 bank row slice");
        const auto& fields = bank.fields;
        auto codes = rows<std::uint8_t>(fields.at(bank.grouped || fields.contains("q") ? "q" : "fields"), first, count, experts);
        auto groups = bank.grouped ? rows<std::uint8_t>(fields.at("r"), first, count, experts) : allocate<std::uint8_t>(0);
        auto scales = rows<Bf16>(fields.at("co"), first, count, experts);
        auto signs = optional_field<std::int8_t>(bank, "signs");
        auto book = optional_field<std::int8_t>(bank, "book");
        auto alternative = optional_field<std::int8_t>(bank, "book1");
        const ops::PackedRowView view{codes.get(), groups.get(), scales.get(), signs.get(), book.get(),
                                      alternative.get(), bank.width, false};
        return {std::move(codes), std::move(groups), std::move(scales), std::move(signs), std::move(book),
                std::move(alternative), view, bank.encoding};
    }

    static std::optional<std::size_t> resident_bank_bytes(const Bank& bank, std::size_t available) {
        std::size_t bytes = 0;
        for (const auto& [_, field] : bank.fields) {
            if (field.bytes > available - bytes) return std::nullopt;
            bytes += field.bytes;
        }
        return bytes;
    }

    const Packed* resident_packed(const Bank& bank, std::size_t reserved = 0) {
        if (bank.host_resident) return nullptr;
        const auto found = resident_weights.find(bank.name);
        if (found != resident_weights.end()) { materialize(found->second); return &found->second; }
        if (reserved >= resident_remaining) return nullptr;
        const auto available = resident_remaining - reserved;
        const auto bank_bytes = resident_bank_bytes(bank, available);
        if (!bank_bytes) return nullptr;
        auto bytes = *bank_bytes;

        // First use: stage and upload synchronously so the host staging memory is freed per bank.
        struct LoadScope {
            TokenForward& owner; bool previous;
            explicit LoadScope(TokenForward& o) : owner(o), previous(op_sync().active) {
                if (previous) owner.sync_queue();
                op_sync().active = false;
            }
            ~LoadScope() { op_sync().active = previous; }
        } load_scope(*this);
        const auto length = [&](std::string_view key, std::size_t item_size) {
            const auto field = bank.fields.find(key);
            return field == bank.fields.end() ? 0 : field->second.bytes / item_size;
        };
        const auto codes_key = bank.fields.contains("q") ? "q" : "fields";
        Buffer<std::uint8_t> codes(nullptr, Release<std::uint8_t>{&queue}), groups(nullptr, Release<std::uint8_t>{&queue});
        Buffer<Bf16> scales(nullptr, Release<Bf16>{&queue});
        Buffer<std::int8_t> signs(nullptr, Release<std::int8_t>{&queue}), book(nullptr, Release<std::int8_t>{&queue}),
                            alternative(nullptr, Release<std::int8_t>{&queue});
        std::optional<Field> lazy_codes, lazy_groups;
        bool interleaved_rows = false;
        if (external) {
            // D50: alias fields the external owner holds in device memory; routed expert codes and scales come per layer
            // from its expert sources (external_lanes), so only their signs and codebooks load here.
            const bool routed = bank.name.find(".mlp.experts.") != std::string::npos && bank.name.find("mtp.") == std::string::npos;
            const auto field_buffer = [&]<class T>(std::string_view key, Buffer<T>& out, std::optional<Field>* lazy = nullptr) {
                const auto it = bank.fields.find(key);
                if (it == bank.fields.end()) return;
                const auto& field = it->second;
                if (routed && (key == "q" || key == "fields" || key == "r" || key == "co")) return;
                if (lazy && lazy_device_field(field)) {
                    // A field of one contiguous device range (every byte of it in the owner's memory) is read in place: no copy, no
                    // second memory. Only fields of several segments or of another block layout are built (per layer, or kept when
                    // the card is not capped: keep_lazy).
                    static const bool no_borrow = std::getenv("SHIFTER_B70_NO_BORROW_DENSE") != nullptr;
                    if (!no_borrow && field.segments.size() == 1 && !field.block[0] && field.transform == Field::Transform::None && field.values.empty()) {
                        const auto& [base, rows, stride] = field.segments.front();
                        if (const void* at = external->device_range(base, rows * stride)) {
                            Release<T> borrowed{&queue};
                            borrowed.borrowed = true;
                            out = Buffer<T>(static_cast<T*>(const_cast<void*>(at)), borrowed);
                            return;
                        }
                    }
                    *lazy = field;
                    return;
                }
                if (field.segments.size() == 1 && !field.block[0] && field.transform == Field::Transform::None && field.values.empty())
                    if (const void* at = external->device_range(field.segments[0][0], field.bytes)) {
                        Release<T> borrowed{&queue};
                        borrowed.borrowed = true;
                        out = Buffer<T>(static_cast<T*>(const_cast<void*>(at)), borrowed);
                        return;
                    }
                external_copied_bytes += field.bytes;
                static const bool trace_copied = std::getenv("SHIFTER_B70_TRACE_COPIED") != nullptr;
                if (trace_copied)
                    std::fprintf(stderr, "copied dense %-48s %-7s %9zu bytes: segments %zu block %zu/%zu/%zu transform %d values %zu repeats %zu\n",
                                 bank.name.c_str(), std::string(key).c_str(), std::size_t(field.bytes), field.segments.size(),
                                 std::size_t(field.block[0]), std::size_t(field.block[1]), std::size_t(field.block[2]),
                                 int(field.transform), field.values.size(), std::size_t(field.repeats));
                if (trace_copied && field.segments.size() > 1) {
                    bool contiguous = true;
                    for (std::size_t i = 1; i < field.segments.size(); ++i)
                        contiguous = contiguous && field.segments[i][0] == field.segments[i - 1][0] + field.segments[i - 1][1] * field.segments[i - 1][2] / field.repeats;
                    std::fprintf(stderr, "   segments (offset, total, stride): [0] %zu %zu %zu  [1] %zu %zu %zu  contiguous(guess) %d device_range(whole) %d\n",
                                 std::size_t(field.segments[0][0]), std::size_t(field.segments[0][1]), std::size_t(field.segments[0][2]),
                                 std::size_t(field.segments[1][0]), std::size_t(field.segments[1][1]), std::size_t(field.segments[1][2]),
                                 int(contiguous), int(external->device_range(field.segments[0][0], field.bytes) != nullptr));
                }
                out = resident_copy(rows<T>(field, 0, int(field.bytes / field.row_bytes)), field.bytes / sizeof(T));
            };
            field_buffer(codes_key, codes, &lazy_codes);
            field_buffer("r", groups, &lazy_groups);
            // The head's SQ4/5/6 rows in the GGUF block layout (per 32 columns the code bytes, then two group bytes) are read in
            // place by the single-pass A16 projection: no separated copy of codes and group states.
            static const bool no_interleaved = std::getenv("SHIFTER_B70_NO_INTERLEAVED_HEAD") != nullptr;
            using RowEncoding = shifter_native::ops::PackedRowEncoding;
            if (!no_interleaved && lazy_codes && lazy_groups && lazy_codes->block[0] && lazy_groups->block[0] &&
                (bank.encoding == RowEncoding::SQ4 || bank.encoding == RowEncoding::SQ5 || bank.encoding == RowEncoding::SQ6) &&
                lazy_codes->segments.size() == 1 && lazy_groups->segments.size() == 1 &&
                lazy_codes->segments[0] == lazy_groups->segments[0] && bank.width % 256 == 0) {
                const std::size_t bits = std::size_t(bank.encoding), block = 4 * bits + 2;
                const auto& [base, rows, stride] = lazy_codes->segments[0];
                if (lazy_codes->block[0] == block && lazy_codes->block[1] == 0 && lazy_codes->block[2] == 4 * bits &&
                    lazy_groups->block[0] == block && lazy_groups->block[1] == 4 * bits && lazy_groups->block[2] == 2 &&
                    stride == std::size_t(bank.width / 32) * block && rows == std::size_t(bank.rows))
                    if (const void* at = external->device_range(base, rows * stride)) {
                        Release<std::uint8_t> borrowed{&queue};
                        borrowed.borrowed = true;
                        codes = Buffer<std::uint8_t>(static_cast<std::uint8_t*>(const_cast<void*>(at)), borrowed);
                        Release<std::uint8_t> borrowed_groups{&queue};
                        borrowed_groups.borrowed = true;
                        groups = Buffer<std::uint8_t>(static_cast<std::uint8_t*>(const_cast<void*>(at)), borrowed_groups);
                        lazy_codes.reset();
                        lazy_groups.reset();
                        interleaved_rows = true;
                    }
            }
            field_buffer("co", scales);
            field_buffer("signs", signs);
            field_buffer("book", book);
            field_buffer("book1", alternative);
        } else {
            const auto staged = packed(bank, 0, bank.rows);
            codes = resident_copy(staged.codes, length(codes_key, 1));
            groups = resident_copy(staged.groups, length("r", 1));
            scales = resident_copy(staged.scales, length("co", sizeof(Bf16)));
            signs = resident_copy(staged.signs, length("signs", 1));
            book = resident_copy(staged.first_book, length("book", 1));
            alternative = resident_copy(staged.second_book, length("book1", 1));
        }
        ops::PackedRowView view{codes.get(), groups.get(), scales.get(), signs.get(), book.get(),
                                alternative.get(), bank.width, false};
        view.interleaved = interleaved_rows;
        auto encoding = bank.encoding;
        using RowEncoding = shifter_native::ops::PackedRowEncoding;
        Buffer<std::uint8_t> planar_nibbles(nullptr, Release<std::uint8_t>{&queue}), planar_high(nullptr, Release<std::uint8_t>{&queue});
        ops::PlanarRows planar{};
        bool has_planar = false;
        if (use_planar_decode && mixer_subgroup_supported && planar_wanted(bank) && groups && !interleaved_rows && !bank.host_resident &&
            bank.rows > 0 && bank.rows % 2 == 0 && bank.width == ops::planar_width &&
            (encoding == RowEncoding::SQ4 || encoding == RowEncoding::SQ5 || encoding == RowEncoding::SQ6)) {
            const int bits = encoding == RowEncoding::SQ4 ? 4 : encoding == RowEncoding::SQ5 ? 5 : 6;
            const auto nibble_bytes = ops::planar_nibble_bytes(bank.rows), high_bytes = ops::planar_high_bytes(bank.rows, bits);
            if (nibble_bytes + high_bytes <= available - bytes) {
                planar_nibbles.reset(static_cast<std::uint8_t*>(tracked_malloc_device(nibble_bytes, queue)));
                if (high_bytes) planar_high.reset(static_cast<std::uint8_t*>(tracked_malloc_device(high_bytes, queue)));
                if (!planar_nibbles || (high_bytes && !planar_high)) throw_bad_alloc(__LINE__);
                settle(ops::repack_planar_rows(queue, view, encoding, bank.rows, planar_nibbles.get(), planar_high.get()));
                planar = ops::PlanarRows{planar_nibbles.get(), planar_high.get(), groups.get(), scales.get(), bits};
                has_planar = true;
                bytes += nibble_bytes + high_bytes;
            }
        }
        // Bit-packed SQ4/5/6 rows decode slowly on the device. Keep their exact effective weights as
        // signed bytes instead, so the memory-bound SQ8 kernels serve them with the same reduction order.
        Buffer<std::uint8_t> planar_groups(nullptr, Release<std::uint8_t>{&queue});
        if (expand_sub8_weights && groups && !interleaved_rows && !bank.host_resident && bank.rows > 0 &&
            (encoding == RowEncoding::SQ4 || encoding == RowEncoding::SQ5 || encoding == RowEncoding::SQ6)) {
            const auto expanded_bytes = std::size_t(bank.rows) * bank.width;
            const auto original_codes = length(bank.fields.contains("q") ? "q" : "fields", 1);
            const auto original_groups = length("r", 1);
            const auto extra = expanded_bytes > original_codes + original_groups
                ? expanded_bytes - original_codes - original_groups : 0;
            if (extra <= available - bytes) {
                Buffer<std::uint8_t> expanded(static_cast<std::uint8_t*>(tracked_malloc_device(expanded_bytes, queue)),
                                              Release<std::uint8_t>{&queue});
                if (!expanded) throw_bad_alloc(__LINE__);
                settle(ops::expand_packed_rows_to_int8(queue, view, encoding, bank.rows,
                    reinterpret_cast<std::int8_t*>(expanded.get())));
                codes = std::move(expanded);
                if (has_planar) planar_groups = std::move(groups);   // the planar planes keep using the native group states
                groups = allocate<std::uint8_t>(0);
                view.codes = codes.get();
                view.groups = nullptr;
                encoding = RowEncoding::SQ8;
                bytes = bytes - original_codes - (has_planar ? 0 : original_groups) + expanded_bytes;
            }
        }
        Buffer<std::uint32_t> table(nullptr, Release<std::uint32_t>{&queue});
        if (use_fast_experts && encoding == RowEncoding::SIQ300 && book && bank.width == 2048) {
            table.reset(tracked_malloc_device<std::uint32_t>(4096, queue));
            if (!table) throw_bad_alloc(__LINE__);
            settle(ops::build_siq300_table(queue, book.get(), table.get()));
            view.table = table.get();
        }
        if (use_fast_experts && encoding == RowEncoding::SIQ350 && book && bank.width == 512) {
            table.reset(tracked_malloc_device<std::uint32_t>(1024, queue));
            if (!table) throw_bad_alloc(__LINE__);
            settle(ops::build_siq350_table(queue, book.get(), table.get()));
            view.table = table.get();
        } else if (use_fast_experts && encoding == RowEncoding::SIQ425 && book && alternative && bank.width == 512) {
            table.reset(tracked_malloc_device<std::uint32_t>(384, queue));
            if (!table) throw_bad_alloc(__LINE__);
            settle(ops::build_siq425_table(queue, book.get(), alternative.get(), table.get()));
            view.table = table.get();
        }
        const auto it = resident_weights.try_emplace(bank.name, Packed{
            std::move(codes), std::move(groups), std::move(scales), std::move(signs), std::move(book),
            std::move(alternative), view, encoding, std::move(table), std::move(planar_nibbles), std::move(planar_high),
            std::move(planar_groups), planar, has_planar}).first;
        it->second.persistent = true;
        it->second.lazy = {std::move(lazy_codes), std::move(lazy_groups)};
        resident_remaining -= bytes;
        if (static const bool trace = std::getenv("SHIFTER_B70_TRACE_RESIDENT") != nullptr; trace)
            std::fprintf(stderr, "resident %s %zu\n", bank.name.c_str(), std::size_t(bytes));
        if (!use_a8_projections && use_lane_decode && use_fast_experts && use_moe_lanes &&
            bank.packed && g.experts > 0 && bank.rows % g.experts == 0 &&
            (bank.name.find("experts.gate_up_proj") != std::string::npos || bank.name.find("experts.down_proj") != std::string::npos))
            moe_lanes(bank, it->second, bank.rows / g.experts);
        materialize(it->second);
        return &it->second;
    }

    // Whether `field` can be built from the external owner's device memory (every byte of it resolves to one device range).
    static constexpr int lazy_segments_max = 40;
    bool lazy_device_field(const Field& field) const {
        static const bool disabled = std::getenv("SHIFTER_B70_NO_LAZY_DENSE") != nullptr;
        if (disabled || !external || (field.bytes < (std::size_t(1) << 20) && !field.block[0]) || field.repeats != 1 || field.transform != Field::Transform::None ||
            !field.values.empty() || field.segments.empty() || field.segments.size() > lazy_segments_max) return false;
        if (field.block[0]) {
            // Packed rows (codes and state bytes interleaved) are read in place too, from one segment or several (`materialize`).
            if (!field.block[2] || field.row_bytes % field.block[2]) return false;
            std::size_t rows_held = 0;
            for (const auto& [base, rows, stride] : field.segments) {
                if (stride != field.row_bytes / field.block[2] * field.block[0] || !external->device_range(base, rows * stride)) return false;
                rows_held += rows;
            }
            return rows_held * field.row_bytes == field.bytes;
        }
        std::size_t total = 0;
        for (const auto& [base, rows, stride] : field.segments) {
            if (stride != field.row_bytes || !external->device_range(base, rows * stride)) return false;
            total += rows * stride;
        }
        return total == field.bytes;
    }
    // Device-to-device build of a lazy field into `out`: one kernel on the main queue, however many segments the field has
    // (a copy per segment costs a command each: 1,900 of them per prompt were 30% of the prefill).
    void fill_from_external(const Field& field, std::uint8_t* out) {
        if (field.block[0] && field.segments.size() != 1) throw std::logic_error("packed rows of several segments are only read in place");
        if (!field.block[0]) {
            struct Table { const std::uint8_t* source[lazy_segments_max]; std::uint64_t begin[lazy_segments_max + 1]; int count; } table{};
            std::uint64_t at = 0;
            bool aligned = true;
            for (const auto& [base, rows, stride] : field.segments) {
                const auto bytes = rows * stride;
                table.source[table.count] = static_cast<const std::uint8_t*>(external->device_range(base, bytes));
                table.begin[table.count++] = at;
                aligned = aligned && (reinterpret_cast<std::uintptr_t>(table.source[table.count - 1]) % 16 == 0) && bytes % 16 == 0;
                at += bytes;
            }
            table.begin[table.count] = at;
            if (aligned) {
                queue.parallel_for(sycl::range<1>(at / 16), [=](sycl::id<1> id) {
                    const std::uint64_t offset = std::uint64_t(id[0]) * 16;
                    int s = 0;
                    while (s + 1 < table.count && offset >= table.begin[s + 1]) ++s;
                    const auto* from = reinterpret_cast<const sycl::uint4*>(table.source[s] + (offset - table.begin[s]));
                    *reinterpret_cast<sycl::uint4*>(out + offset) = *from;
                });
            } else {
                queue.parallel_for(sycl::range<1>(at), [=](sycl::id<1> id) {
                    const std::uint64_t offset = id[0];
                    int s = 0;
                    while (s + 1 < table.count && offset >= table.begin[s + 1]) ++s;
                    out[offset] = table.source[s][offset - table.begin[s]];
                });
            }
            return;
        }
        const auto& [base, rows, stride] = field.segments.front();
        const auto* source = static_cast<const std::uint8_t*>(external->device_range(base, rows * stride));
        const std::size_t blocks = field.row_bytes / field.block[2], row_bytes = field.row_bytes;
        const std::size_t b0 = field.block[0], b1 = field.block[1], b2 = field.block[2], stride_bytes = stride;
        queue.parallel_for(sycl::range<1>(rows * blocks), [=](sycl::id<1> id) {
            const std::size_t item = id[0], row = item / blocks, block = item % blocks;
            const auto* from = source + row * stride_bytes + block * b0 + b1;
            auto* to = out + row * row_bytes + block * b2;
            for (std::size_t k = 0; k < b2; ++k) to[k] = from[k];
        });
    }
    std::vector<const Packed*> lazy_live_list;
    // Without a device grant (a full card) the fields built from several segments stay built between layers and prompts: a copy of
    // them per prompt cost a launch each and about 1.1 GB of device traffic. Under a grant they are built per layer and dropped.
    bool keep_lazy = false;
    Buffer<std::uint8_t> lazy_buffer(std::size_t bytes) {
        if (!keep_lazy) return allocate_device<std::uint8_t>(bytes);
        Buffer<std::uint8_t> kept(static_cast<std::uint8_t*>(tracked_malloc_device(bytes, queue, "lazy")), Release<std::uint8_t>{&queue});
        if (!kept) throw_bad_alloc(__LINE__);
        return kept;
    }
    void materialize(const Packed& packed) {
        if (packed.lazy_live || (!packed.lazy.codes && !packed.lazy.groups)) return;
        static const bool no_gather = std::getenv("SHIFTER_B70_NO_GATHER_DENSE") != nullptr;
        const auto in_place = [&] {
            if (no_gather || !packed.lazy.codes || packed.view.tiled) return false;
            const auto& codes = *packed.lazy.codes;
            const std::size_t bytes = ops::dense_row_bytes(packed.encoding, packed.view.width);
            if (!bytes) return false;
            if (!packed.lazy.groups) return !codes.block[0] && codes.row_bytes == bytes;      // SQ8, SQ9
            // SQ4, SQ5, SQ6: blocks of 32 codes and their two state bytes, the rows of one table
            const auto& groups = *packed.lazy.groups;
            const std::size_t code_bytes = 4 * std::size_t(packed.encoding);
            if (packed.encoding == shifter_native::ops::PackedRowEncoding::SQ8 || codes.segments != groups.segments ||
                codes.block[0] != code_bytes + 2 || codes.block[1] != 0 || codes.block[2] != code_bytes ||
                groups.block[0] != code_bytes + 2 || groups.block[1] != code_bytes || groups.block[2] != 2) return false;
            return std::all_of(codes.segments.begin(), codes.segments.end(), [&](const auto& segment) { return segment[2] == bytes; });
        };
        if (in_place()) {
            auto& table = packed.gather;
            int row = 0;
            for (const auto& [base, rows, stride] : packed.lazy.codes->segments) {
                table.source[table.count] = static_cast<const std::uint8_t*>(external->device_range(base, rows * stride));
                table.begin[table.count++] = row;
                row += int(rows);
            }
            table.begin[table.count] = row;
            packed.view.codes = table.source[0];
            packed.gathered = true;
            packed.lazy.codes.reset();   // read in place from now on: never built, never dropped
            packed.lazy.groups.reset();
            return;
        }
        if (packed.lazy.codes) {
            packed.codes = lazy_buffer(packed.lazy.codes->bytes);
            fill_from_external(*packed.lazy.codes, packed.codes.get());
            packed.view.codes = packed.codes.get();
        }
        if (packed.lazy.groups) {
            packed.groups = lazy_buffer(packed.lazy.groups->bytes);
            fill_from_external(*packed.lazy.groups, packed.groups.get());
            packed.view.groups = packed.groups.get();
        }
        packed.lazy_live = true;
        lazy_live_list.push_back(&packed);
    }
    void drop_lazy(bool force = false) {
        if (keep_lazy && !force) return;   // the built fields stay (lazy_live stays set; each is listed once)
        for (const auto* packed : lazy_live_list) {
            if (packed->lazy.codes) { packed->codes.reset(); packed->view.codes = nullptr; }
            if (packed->lazy.groups) { packed->groups.reset(); packed->view.groups = nullptr; }
            packed->lazy_live = false;
        }
        lazy_live_list.clear();
    }

    // Embedding rows are decoded on the device from a resident copy of the table; a row is addressed by
    // offsetting the view, so no file read or host wait is needed per token.
    const Packed* embedding_table = nullptr;
    bool embedding_table_checked = false;
    const Packed* device_embedding() {
        if (!embedding_table_checked) {
            embedding_table_checked = true;
            if (use_fast_experts && !std::getenv("SHIFTER_B70_HOST_EMBEDDING")) {
                auto bank = desc(std::string(text) + "embed_tokens.weight");
                if (bank.packed && bank.grouped && bank.fields.contains("q") && bank.fields.contains("r") &&
                    bank.fields.contains("co") && !bank.fields.contains("signs") && !bank.fields.contains("book") &&
                    !bank.fields.contains("book1") && bank.fields.at("co").row_bytes == sizeof(Bf16) &&
                    bank.width == g.width) {
                    bank.host_resident = false;
                    embedding_table = resident_packed(bank);
                }
            }
        }
        return embedding_table;
    }
    // Decode the embedding rows of `tokens` into out[token][width].
    void embed_rows(std::span<const int> tokens, Bf16* out) {
        if (const auto* table = device_embedding()) {
            const auto& bank = desc(std::string(text) + "embed_tokens.weight");
            const auto q_bytes = bank.fields.at("q").row_bytes, r_bytes = bank.fields.at("r").row_bytes;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                auto view = table->view;
                // The resident copy may have been expanded to one signed byte per weight (SQ8 rows).
                const bool expanded = table->encoding == shifter_native::ops::PackedRowEncoding::SQ8;
                view.codes += std::size_t(tokens[i]) * (expanded ? std::size_t(g.width) : q_bytes);
                if (!expanded) view.groups += std::size_t(tokens[i]) * r_bytes;
                view.scales += tokens[i];
                settle(ops::materialize_packed_rows(queue, view, table->encoding, 0, 1, out + i * g.width));
            }
            return;
        }
        const auto& bank = desc(std::string(text) + "embed_tokens.weight");
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            auto row = packed(bank, tokens[i], 1);
            if (row.view.signs || row.view.width != g.width) throw std::invalid_argument("Invalid MTP embedding bank");
            settle(ops::materialize_packed_rows(queue, row.view, row.encoding, 0, 1, out + i * g.width));
        }
    }

    // Persistent device copy of a small control tensor when it fits; otherwise a per-call host copy.
    struct Bf16Gain { Buffer<Bf16> owner; const Bf16* pointer; };
    Bf16Gain bf16_gain(const Bank& bank) {
        if (const auto* device = resident_bf16(bank)) return {allocate<Bf16>(0), device};
        auto host = raw_bf16(bank);
        const auto* pointer = host.get();
        return {std::move(host), pointer};
    }
    struct F32Gain { Buffer<float> owner; const float* pointer; };
    F32Gain f32_gain(const std::string& name) {
        if (const auto* device = resident_f32(name)) return {allocate<float>(0), device};
        auto host = raw<float>(name, DType::FP32);
        const auto* pointer = host.get();
        return {std::move(host), pointer};
    }
    const std::int32_t* proposal_map() {
        if (proposal_token_map.empty()) {
            const auto values = raw<std::int32_t>("mtp.proposal_token_ids", DType::I32);
            const auto count = desc("mtp.proposal_token_ids").fields.at("weight").bytes / sizeof(std::int32_t);
            proposal_token_map.assign(values.get(), values.get() + count);
            if (std::getenv("SHIFTER_B70_DUMP_PROPOSAL")) {
                std::int32_t lo = proposal_token_map[0], hi = lo; std::size_t ascending = 0, below[4] = {0, 0, 0, 0};
                for (std::size_t i = 0; i < count; ++i) {
                    lo = std::min(lo, proposal_token_map[i]); hi = std::max(hi, proposal_token_map[i]);
                    if (i && proposal_token_map[i] > proposal_token_map[i - 1]) ++ascending;
                    if (proposal_token_map[i] < 32768) ++below[0];
                    if (proposal_token_map[i] < 65536) ++below[1];
                    if (proposal_token_map[i] < 100000) ++below[2];
                    if (proposal_token_map[i] < 151000) ++below[3];
                }
                std::fprintf(stderr, "proposal map: count %zu min %d max %d ascending steps %zu below32768 %zu below65536 %zu below100000 %zu below151000 %zu first:", count, lo, hi, ascending, below[0], below[1], below[2], below[3]);
                for (int i = 0; i < 24; ++i) std::fprintf(stderr, " %d", proposal_token_map[std::size_t(i)]);
                std::fprintf(stderr, " | mid:");
                for (std::size_t i = count / 2; i < count / 2 + 8; ++i) std::fprintf(stderr, " %d", proposal_token_map[i]);
                std::fprintf(stderr, " | last:");
                for (std::size_t i = count - 8; i < count; ++i) std::fprintf(stderr, " %d", proposal_token_map[i]);
                std::fprintf(stderr, "\n");
            }
        }
        return proposal_token_map.data();
    }
    // Device copy of the proposal-head token map (the draft chain maps each winner on the device).
    const std::int32_t* device_proposal_map() {
        if (!proposal_map_device) {
            const auto* host = proposal_map();
            const auto count = proposal_token_map.size();
            proposal_map_device = Buffer<std::int32_t>(tracked_malloc_device<std::int32_t>(count, queue), Release<std::int32_t>{&queue});
            if (!proposal_map_device) throw_bad_alloc(__LINE__);
            queue.copy(host, proposal_map_device.get(), count).wait_and_throw();
        }
        return proposal_map_device.get();
    }
    Buffer<std::int32_t> proposal_map_device{nullptr, Release<std::int32_t>{nullptr}};
    bool reference_phase = false;
    std::vector<std::int32_t> proposal_token_map;
    std::vector<std::int64_t> engram_multipliers, engram_offsets, engram_sizes;

    template<class T>
    Buffer<T> raw(const std::string& name, DType expected) {
        const auto& bank = desc(name);
        const auto& field = bank.fields.at("weight");
        if (field.dtype != expected) throw std::invalid_argument("Unexpected Qwen4 control type: " + name);
        if (field.bytes > (1u << 20)) return rows<T>(field, 0, field.bytes / field.row_bytes);
        auto found = control_weights.find(name);
        if (found == control_weights.end()) {
            std::vector<std::byte> bytes(field.bytes);
            field.read(file, 0, bytes);
            found = control_weights.emplace(name, std::move(bytes)).first;
        }
        auto output = host_input<T>(field.bytes / sizeof(T));
        std::memcpy(output.get(), found->second.data(), field.bytes);
        return output;
    }

    Buffer<Bf16> raw_bf16(const Bank& bank) {
        const auto& field = bank.fields.at("weight");
        if (field.bytes <= (4u << 20)) {
            auto found = bf16_controls.find(bank.name);
            if (found != bf16_controls.end()) {
                auto output = host_input<Bf16>(found->second.size());
                std::copy(found->second.begin(), found->second.end(), output.get());
                return output;
            }
        }
        auto remember = [&](Buffer<Bf16> output, std::size_t count) {
            if (field.bytes <= (4u << 20))
                bf16_controls.emplace(bank.name, std::vector<Bf16>(output.get(), output.get() + count));
            return output;
        };
        if (field.dtype == DType::BF16)
            return remember(rows<Bf16>(field, 0, field.bytes / field.row_bytes), field.bytes / sizeof(Bf16));
        if (field.dtype == DType::FP16) {
            const auto values = rows<std::uint16_t>(field, 0, field.bytes / field.row_bytes);
            const auto count = field.bytes / sizeof(std::uint16_t);
            auto output = host_input<Bf16>(count);
            std::transform(values.get(), values.get() + count, output.get(), [](std::uint16_t bits) {
                return bf16_bits(float(sycl::bit_cast<sycl::half>(bits)));
            });
            return remember(std::move(output), count);
        }
        if (field.dtype != DType::FP32) throw std::invalid_argument("Expected floating Qwen4 weights");
        const auto values = rows<float>(field, 0, field.bytes / field.row_bytes);
        auto output = host_input<Bf16>(field.bytes / sizeof(float));
        std::transform(values.get(), values.get() + field.bytes / sizeof(float), output.get(), bf16_bits);
        return remember(std::move(output), field.bytes / sizeof(float));
    }

    void project(const Bf16* input, const Bank& bank, int first, int count, Bf16* output,
                 int tokens, int stride, bool round_rotation = false) {
        if (bank.packed) {
            if (use_a8_projections && !bank.host_resident && tokens >= matrix_floor() && count < 65536 &&
                count % 128 == 0 && first == 0 &&
                (bank.width % 512 == 0 || (bank.width % 256 == 0 && !bank.fields.contains("signs") && device_wide_rows(bank))) &&
                count == bank.rows && stride == count) {
                project_a8(input, bank, tokens, output);
                return;
            }
            // Bound file reads, but submit a resident bank in one operation.
            const auto* resident = resident_packed(bank);
            // Rows of SQ4 to SQ6 narrower than the operand repack's 512 columns (a mixer's up projection): expanded once to BF16.
            if (resident && resident->view.interleaved && !resident->view.signs && bank.width % 512 && use_a8_projections &&
                tokens >= wide_floor() && first == 0 && count == bank.rows && stride == count &&
                ops::project_bf16_esimd_supported(tokens, bank.width, count, stride)) {
                auto& vnni = bf16_vnni_cache[bank.name];
                if (!vnni) {
                    auto weights = gpu_workspace<Bf16>(std::size_t(count) * bank.width);
                    settle(ops::materialize_packed_rows(queue, resident->view, resident->encoding, 0, count, weights.get()));
                    vnni = allocate_device<std::uint32_t>(std::size_t(count) * bank.width / 2);
                    settle(ops::repack_bf16_vnni(queue, weights.get(), count, bank.width, vnni.get()));
                }
                settle(ops::project_bf16_esimd(queue, input, vnni.get(), tokens, bank.width, count, stride, output));
                return;
            }
            if (resident && resident->gathered) throw std::logic_error("A gathered bank is read only by the A8 projection: " + bank.name);
            struct LabelGuard { ~LabelGuard() { op_sync().label.clear(); } } label_guard;
            if (op_sync().profile) {
                std::string tag = bank.name;
                for (std::size_t at; (at = tag.find("layers.")) != std::string::npos;) { auto end = tag.find('.', at + 7); tag.replace(at, end - at, "L"); }
                op_sync().label = tag;
                static std::set<std::string> seen;
                const auto label = bank.name + " rows=" + std::to_string(count) + " w=" + std::to_string(bank.width) +
                                   " tok=" + std::to_string(tokens) + " enc=" + std::to_string(resident ? int(resident->encoding) : -1);
                if (seen.insert(label).second) std::fprintf(stderr, "generic project: %s\n", label.c_str());
            }
            if (resident && resident->has_planar && tokens <= planar_max_tokens && first == 0 && count == bank.rows && stride == count) {
                // Native low-bit rows streamed in planar form with per-token int8 activations (dp4a). Windows of up to
                // eight tokens run as chunks of four, so every token sees the same numerics as in a decode window.
                const auto* rotation = resident->view.signs;
                auto activation = allocate<float>(rotation ? 0 : std::size_t(tokens) * bank.width);
                auto codes = allocate<std::int8_t>(std::size_t(tokens) * bank.width);
                auto scales = allocate<float>(tokens);
                for (int begin = 0; begin < tokens; begin += 4) {
                    const int chunk = std::min(4, tokens - begin);
                    const auto offset = std::size_t(begin) * bank.width;
                    if (rotation) {
                        settle(ops::prepare_quantize_a8(queue, input + offset, rotation, chunk, bank.width, nullptr,
                                                        codes.get() + offset, scales.get() + begin));
                    } else {
                        settle(ops::prepare_packed_a16(queue, input + offset, nullptr, chunk, bank.width, activation.get() + offset));
                        settle(ops::quantize_a8_rows(queue, activation.get() + offset, chunk, bank.width, codes.get() + offset,
                                                     scales.get() + begin));
                    }
                    settle(ops::project_planar_a8(queue, resident->planar, codes.get() + offset, scales.get() + begin, chunk,
                                                  count, output + std::size_t(begin) * stride, stride));
                }
                return;
            }
            if (resident && first == 0 && count == bank.rows && stride == count && fixed_sq8_rows(resident, bank.width, count, tokens)) {
                // Windows of up to eight tokens run as chunks of four; every token is quantized and accumulated on its own.
                auto planes = allocate<std::uint8_t>(ops::fixed_activation_plane_bytes(std::min(tokens, 4), bank.width));
                auto activation_scales = allocate<float>(4);
                sycl::event previous;
                for (int begin = 0; begin < tokens; begin += 4) {
                    const int chunk = std::min(4, tokens - begin);
                    auto prepared = ops::prepare_fixed_activation(queue, input + std::size_t(begin) * bank.width, resident->view.signs,
                                                                  chunk, bank.width, planes.get(), activation_scales.get(), previous);
                    previous = ops::project_sq8_fixed(queue, fixed_rows(*resident, count, output + std::size_t(begin) * stride, stride),
                                                      planes.get(), activation_scales.get(), chunk, bank.width, prepared);
                    settle(previous);
                }
                return;
            }
            const int tile_rows = resident ? count : 4096;
            const auto signs = resident ? allocate<std::int8_t>(0) : optional_field<std::int8_t>(bank, "signs");
            const auto* rotation = resident ? resident->view.signs : signs.get();
            auto activation = allocate<float>(std::size_t(tokens) * bank.width);
            settle(ops::prepare_packed_a16(queue, input, rotation, tokens, bank.width, activation.get()));
            if (round_rotation && rotation) {
                auto* values = activation.get();
                const auto length = std::size_t(tokens) * bank.width;
                settle(queue.parallel_for(sycl::range<1>{length}, [=](sycl::id<1> i) {
                    values[i] = bf16_value(bf16_bits(values[i]));
                }));
            }
            for (int row = 0; row < count; row += tile_rows) {
                const int tile_count = std::min(tile_rows, count - row);
                if (resident && resident->view.interleaved) {
                    // the interleaved kernel takes at most eight paths per launch
                    for (int begin = 0; begin < tokens; begin += 8)
                        settle(ops::project_packed_a16(queue, resident->view, resident->encoding,
                            activation.get() + std::size_t(begin) * bank.width, first + row, tile_count, std::min(8, tokens - begin),
                            output + std::size_t(begin) * stride + row, {}, nullptr, 0, false, stride));
                    continue;
                }
                if (resident) {
                    settle(ops::project_packed_a16(queue, resident->view, resident->encoding, activation.get(),
                        first + row, tile_count, tokens, output + row, {}, nullptr, 0, false, stride));
                    continue;
                }
                auto tile = packed(bank, first + row, tile_count);
                settle(ops::project_packed_a16(queue, tile.view, tile.encoding, activation.get(), 0, tile_count, tokens,
                                        output + row, {}, nullptr, 0, false, stride));
            }
            return;
        }
        if (tokens >= wide_floor() && first == 0 && count == bank.rows && stride == count && project_bf16_window(input, bank, tokens, output)) return;
        const auto* cached = resident_bf16(bank);
        static const bool esimd_bf16 = std::getenv("SHIFTER_B70_NO_ESIMD_BF16") == nullptr;
        if (esimd_bf16 && cached && tokens >= wide_floor() && first == 0 && count == bank.rows && stride == count &&
            ops::project_bf16_esimd_supported(tokens, bank.width, count, stride)) {
            // Window-sized BF16 projections (the Engram key/value banks) on the ESIMD matrix-unit kernel with a cached VNNI copy.
            auto& vnni = bf16_vnni_cache[bank.name];
            if (!vnni) {
                vnni = allocate_device<std::uint32_t>(std::size_t(count) * bank.width / 2);
                ops::repack_bf16_vnni(queue, cached, count, bank.width, vnni.get());
            }
            if (std::getenv("SHIFTER_B70_BF16_TRACE")) { static std::set<std::string> seen; if (seen.insert(bank.name).second) std::fprintf(stderr, "bf16 esimd bank %s rows %d width %d tokens %d\n", bank.name.c_str(), count, bank.width, tokens); }
            settle(ops::project_bf16_esimd(queue, input, vnni.get(), tokens, bank.width, count, stride, output));
            return;
        }
        auto host = cached ? allocate<Bf16>(0) : raw_bf16(bank);
        const auto* weights = (cached ? cached : host.get()) + std::size_t(first) * bank.width;
        settle(ops::project_bf16(queue, input, weights, tokens, bank.width, count, stride, output));
    }

    const Bf16* resident_bf16(const Bank& bank) {
        auto found = device_bf16_controls.find(bank.name);
        const auto& field = bank.fields.at("weight");
        const auto size = std::size_t(bank.rows) * bank.width * sizeof(Bf16);
        // The Engram key/value projections (up to 32 MiB) are applied once per window: a host copy every time costs
        // more than the layer's device work.
        const std::size_t control_limit = bank.name.find(".ple.") != std::string::npos ? (std::size_t(64) << 20) : (std::size_t(4) << 20);
        if (found == device_bf16_controls.end() && !bank.host_resident &&
            (field.bytes <= control_limit || allow_prepacked_experts) &&
            size <= resident_remaining) {
            auto host = raw_bf16(bank);
            auto device = resident_copy(host, size / sizeof(Bf16));
            found = device_bf16_controls.emplace(bank.name, std::move(device)).first;
            resident_remaining -= size;
        }
        return found == device_bf16_controls.end() ? nullptr : found->second.get();
    }

    const float* resident_f32(const std::string& name) {
        auto found = device_norm_weights.find(name);
        const auto& bank = desc(name);
        const auto& field = bank.fields.at("weight");
        if (field.dtype != DType::FP32) throw std::invalid_argument("Expected FP32 Qwen4 controls");
        if (found == device_norm_weights.end() && !bank.host_resident && field.bytes <= (1u << 20) &&
            field.bytes <= resident_remaining) {
            auto host = raw<float>(name, DType::FP32);
            auto device = resident_copy(host, field.bytes / sizeof(float));
            found = device_norm_weights.emplace(name, std::move(device)).first;
            resident_remaining -= field.bytes;
        }
        return found == device_norm_weights.end() ? nullptr : found->second.get();
    }

    void project_a8(const Bf16* input, const Bank& bank, int tokens, Bf16* output) {
        TimedSection t_project(bank.name.find(".ple.") != std::string::npos ? "engram.t_project_a8" : "other.t_project_a8");
        const Packed* resident;
        { TimedSection t_res(bank.name.find(".ple.") != std::string::npos ? "engram.t_resident_lookup" : "other.t_resident_lookup"); resident = resident_packed(bank); }
        if (resident) {
            if (bank.name.find(".ple.") != std::string::npos) std::fprintf(stderr, "engram bank %s rows %d width %d resident persistent=%d enc=%d\n", bank.name.c_str(), bank.rows, bank.width, int(resident->persistent), int(resident->encoding));
            project_a8_rows(input, *resident, 0, bank.rows, tokens, output);
            return;
        }
        auto staged = packed(bank, 0, bank.rows);
        project_a8_rows(input, staged, 0, bank.rows, tokens, output);
    }

    // `gated`: `input` holds the gated delta rule's readout and the preparation applies its output normalization and gate.
    void project_a8_rows(const Bf16* input, const Packed& staged, int first, int rows, int tokens,
                         Bf16* output, int bank_count = 1, const int* tile_banks = nullptr,
                         const int* source_banks = nullptr, const std::int8_t* cached_weights = nullptr,
                         const ops::GatedGroupNorm* gated = nullptr) {
        constexpr int slots = ops::protected_a8_correction_slots;
        const int width = staged.view.width;
        if (nine_bits(staged) && !staged.view.signs && !gated && bank_count == 1) {
            project_nine_bits(staged, first, rows, input, tokens, output);
            return;
        }
        const auto elements = std::size_t(tokens) * width;
        if (nine_bits(staged) && bank_count == 1) {
            auto rows_bf16 = gpu_workspace<Bf16>(elements);
            settle(ops::prepare_bf16_rows(queue, input, staged.view.signs, tokens, width, rows_bf16.get(), gated));
            project_nine_bits(staged, first, rows, rows_bf16.get(), tokens, output);
            return;
        }
        auto codes = gpu_workspace<std::int8_t>(elements);
        auto scales = gpu_workspace<float>(tokens);
        auto counts = gpu_workspace<int>(tokens);
        auto columns = gpu_workspace<int>(std::size_t(tokens) * slots);
        auto values = gpu_workspace<float>(std::size_t(tokens) * slots);
        auto rotation = gpu_workspace<Bf16>(staged.view.signs ? elements : 0);
        const ops::ProtectedA8Workspace workspace{
            codes.get(), scales.get(), counts.get(), columns.get(), values.get(), rotation.get()};
        auto started = std::chrono::steady_clock::now();
        if (gated) settle(ops::prepare_protected_a8_gated(queue, input, *gated, staged.view.signs, tokens, width, workspace));
        else settle(ops::prepare_protected_a8(queue, input, nullptr, staged.view.signs, tokens, width,
                                 workspace));
        if (prefill_timing)
            prefill_timing->prefill_a8_prepare_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        project_prepared_a8(staged, first, rows, workspace.operands(tokens), output,
                            bank_count, tile_banks, source_banks, cached_weights);
    }

    // The bank in the matrix units' packed layout, built once for resident banks (nullptr when it does not apply).
    // D50 prototype: SHIFTER_B70_JIT_DENSE=1 frees every A8 layout a layer built once the layer is done, so each prompt
    // rebuilds them per layer from the checkpoint bytes, as the in-process path will over the store's slabs.
    bool jit_dense = std::getenv("SHIFTER_B70_JIT_DENSE") != nullptr;
    struct JitDense { const void* packed; std::size_t bytes; };
    std::vector<JitDense> jit_dense_live;
    std::size_t jit_dense_built = 0;
    // The A8 layouts of the dense tensors are built once (the first prompt) and stay on the device, as in the resident runner; the
    // resident budget bounds them. SHIFTER_B70_JIT_DENSE_RELEASE=1 frees them after every layer instead (rebuilt per prompt).
    std::vector<JitDense> jit_dense_kept;   // the layouts that stay between prompts (given back by trim_resident)
    void drop_dense(const JitDense& entry) {
        const auto& staged = *static_cast<const Packed*>(entry.packed);
        if (entry.bytes) { staged.vnni.reset(); staged.vnni_rows = 0; resident_remaining += entry.bytes; }
        else staged.vnni_mix.reset();
    }
    void jit_dense_release() {
        static const bool release = std::getenv("SHIFTER_B70_JIT_DENSE_RELEASE") != nullptr;
        for (const auto& entry : jit_dense_live) {
            jit_dense_built += entry.bytes;
            if (release) drop_dense(entry); else jit_dense_kept.push_back(entry);
        }
        jit_dense_live.clear();
    }
public:
    // Gives the device memory the module keeps between prompts back to the driver: the cached scratch blocks, the expert banks
    // and the dense A8 layouts. The next prompt allocates them again (and builds the layouts again). Between prompts only.
    void trim_resident() {
        queue.wait_and_throw();
        if (jit_copy) jit_copy->wait_and_throw();
        for (const auto& entry : jit_dense_kept) drop_dense(entry);   // into the scratch cache, so it goes first
        jit_dense_kept.clear();
        drop_lazy(true);
        // Layouts and workspaces derived from the weights: the next prompt rebuilds each in a few kernels. Nothing may stay in the
        // stream-ordered arena, or the arena cannot be given back.
        router_prefill_weights.clear();
        router_prefill_vnni.clear();
        bf16_vnni_cache.clear();
        qsa_scores_buffer.reset();
        qsa_scores_capacity = 0;
        moe_scatter_acc.reset();
        moe_scatter_capacity = 0;
        for (auto& j : jit_kind) { j.lanes.packed.reset(); j.lanes.table.reset(); j.words = 0; j.owner.clear(); }
        jit_tables.clear();
        scratch.trim_device();
        for (auto* bank : external_bank) if (bank) tracked_free(bank, queue);
        external_bank.clear();
        external_repacked.clear();
        external_bank_bytes = 0;
    }
private:
    // The operand tiles of the rows [first, first + rows) of a bank of row-major packed rows.
    sycl::event dense_tiles(const Packed& staged, int first, int rows, std::int8_t* packed) {
        return ops::repack_dense_rows(queue, staged.encoding, staged.view.width, first, rows, dense_segments(staged, first + rows), packed);
    }
    bool dense_tiles_ready(const Packed& staged, int first, int rows) const {
        using Encoding = shifter_native::ops::PackedRowEncoding;
        if (staged.view.tiled || nine_bits(staged)) return false;   // INT8 tiles
        return (staged.encoding == Encoding::SQ8 || staged.gathered || staged.view.interleaved) &&
               ops::repack_dense_rows_supported(staged.encoding, staged.view.width, first, rows, dense_segments(staged, first + rows));
    }
    const std::int8_t* dense_vnni_cache(const Packed& staged, int rows) {
        static const bool disabled = std::getenv("SHIFTER_B70_NO_DENSE_VNNI_CACHE") != nullptr;
        if (disabled || !staged.persistent || rows % 16 != 0 || staged.view.width % 32 != 0) return nullptr;
        if (staged.vnni) return staged.vnni_rows == rows ? staged.vnni.get() : nullptr;
        const auto bytes = std::size_t(rows) * staged.view.width;
        if (bytes > resident_remaining) return nullptr;
        staged.vnni = allocate_device<std::int8_t>(bytes);
        staged.vnni_rows = rows;
        if (jit_dense) jit_dense_live.push_back({&staged, bytes});
        if (staged.gathered)
            settle(dense_tiles(staged, 0, rows, staged.vnni.get()));
        else settle(ops::repack_protected_a8_xmx(queue, staged.view, staged.encoding, 0, rows, staged.vnni.get(), {}, 1, nullptr));
        resident_remaining -= bytes;
        return staged.vnni.get();
    }

    // D70: dense prefill projections read the store's row-major SQ8 codes in place (transposed 2-D block loads); no VNNI copy of
    // any dense bank exists. SHIFTER_B70_DENSE_VNNI=1 restores the cached VNNI copies.
    const bool rows_dense = std::getenv("SHIFTER_B70_DENSE_VNNI") == nullptr;
    // Windows longer than this repack each dense bank into one reused scratch per call (a transient, never a second copy): the
    // matrix units then read the VNNI tiles at full rate, and the repack is about 1% of a long window.
    const int rows_dense_max_tokens = [] { const char* v = std::getenv("SHIFTER_B70_ROWS_DENSE_MAX_TOKENS"); return v ? std::atoi(v) : 4096; }();
    // Packed rows are decoded again for every 32 or 64 tokens there, about 0.12 us a token for a 2,048-wide GDN bank against 50 us
    // for unpacking it once: only short prompts read them in place.
    int in_place_tokens(const Packed& bank) const {
        return bank.encoding == shifter_native::ops::PackedRowEncoding::SQ8 ? rows_dense_max_tokens : std::min(rows_dense_max_tokens, 384);
    }
    ops::DenseRowSegments dense_segments(const Packed& staged, int rows_needed) const {
        ops::DenseRowSegments segments;
        if (staged.gathered) {
            segments.count = staged.gather.count;
            for (int s = 0; s < segments.count; ++s) segments.source[s] = staged.gather.source[s];
            for (int s = 0; s <= segments.count; ++s) segments.begin[s] = staged.gather.begin[s];
        } else {
            segments.count = 1;
            segments.source[0] = staged.view.codes;
            segments.begin[1] = rows_needed;
        }
        return segments;
    }
    static bool nine_bits(const Packed& staged) { return staged.encoding == shifter_native::ops::PackedRowEncoding::SQ9; }
    std::int8_t* tile_scratch(std::size_t bytes) {
        if (bytes > xmx_scratch_bytes) {
            Buffer<std::int8_t> storage(tracked_malloc_device<std::int8_t>(bytes, queue), Release<std::int8_t>{&queue});
            if (!storage) throw_bad_alloc(__LINE__);
            xmx_scratch.emplace(std::move(storage));
            xmx_scratch_bytes = bytes;
        }
        return xmx_scratch->get();
    }
    // SQ9 rows for a wide window: every code is exact in BF16, so the rows expand once per call into the BF16 operand tiles of the
    // matrix units (transient) and multiply the BF16 activations of the bank's own basis; the row scales follow the FP32 sums.
    void project_nine_bits(const Packed& staged, int first, int rows, const Bf16* activations, int tokens, Bf16* output) {
        const int width = staged.view.width;
        if (staged.view.tiled || !activations || !ops::project_bf16_esimd_supported(tokens, width, rows, rows))
            throw std::logic_error("SQ9 rows need BF16 activations in their basis and whole tiles");
        auto* tiles = tile_scratch(std::size_t(rows) * width * sizeof(Bf16));
        auto ready = dense_tiles(staged, first, rows, tiles);
        settle(ready);
        settle(ops::project_bf16_esimd(queue, activations, reinterpret_cast<const std::uint32_t*>(tiles), tokens, width, rows, rows, output, ready,
                                       staged.view.scales + first));
    }
    // A bank against a prepared window: the INT8 codes, or the rotated BF16 rows (kept by the preparation) for SQ9.
    void project_window(const Packed& staged, int rows, const ops::ProtectedA8Workspace& window, int tokens, Bf16* output) {
        if (nine_bits(staged)) project_nine_bits(staged, 0, rows, window.rotated, tokens, output);
        else project_prepared_a8(staged, 0, rows, window.operands(tokens), output, 1, nullptr, nullptr, nullptr);
    }
    // Plain BF16 rows of a wide window, read where the owner of the weights holds them.
    bool project_bf16_window(const Bf16* input, const Bank& bank, int tokens, Bf16* output) {
        const auto& field = bank.fields.at("weight");
        if (!external || bank.host_resident || field.dtype != DType::BF16 || field.block[0] || field.transform != Field::Transform::None ||
            !field.values.empty() || field.repeats != 1 || field.segments.size() > std::size_t(ops::DenseRowSegments::max_segments) ||
            !ops::project_bf16_esimd_supported(tokens, bank.width, bank.rows, bank.rows))
            return false;
        ops::DenseRowSegments segments;
        int row = 0;
        for (const auto& [base, rows, stride] : field.segments) {
            const auto* at = stride == std::size_t(bank.width) * sizeof(Bf16) ? external->device_range(base, rows * stride) : nullptr;
            if (!at) return false;
            segments.source[segments.count] = static_cast<const std::uint8_t*>(at);
            segments.begin[segments.count++] = row;
            row += int(rows);
        }
        segments.begin[segments.count] = row;
        if (!ops::repack_bf16_rows_supported(bank.width, bank.rows, segments)) return false;
        auto* tiles = tile_scratch(std::size_t(bank.rows) * bank.width * sizeof(Bf16));
        auto ready = ops::repack_bf16_rows(queue, bank.width, bank.rows, segments, tiles);
        settle(ready);
        settle(ops::project_bf16_esimd(queue, input, reinterpret_cast<const std::uint32_t*>(tiles), tokens, bank.width, bank.rows, bank.rows, output, ready));
        return true;
    }
    void project_prepared_a8(const Packed& staged, int first, int rows, ops::ProtectedA8Input input,
                             Bf16* output, int bank_count, const int* tile_banks,
                             const int* source_banks, const std::int8_t* cached_weights) {
        const int tokens = input.tokens;
        const int width = staged.view.width;
        if (nine_bits(staged)) throw std::logic_error("SQ9 rows do not fit the INT8 projection");
        auto started = std::chrono::steady_clock::now();
        static const bool esimd_dense = std::getenv("SHIFTER_B70_NO_DENSE_ESIMD") == nullptr;
        if (rows_dense && esimd_dense && !cached_weights && !tile_banks && !source_banks && bank_count == 1 && tokens >= matrix_floor() &&
            tokens <= in_place_tokens(staged) &&
            (staged.encoding == shifter_native::ops::PackedRowEncoding::SQ8 || staged.gathered || staged.view.interleaved)) {
            const auto segments = dense_segments(staged, first + rows);
            if (ops::project_dense_a8_esimd_rows_supported(staged.encoding, staged.view, first, rows, tokens, segments)) {
                settle(ops::project_dense_a8_esimd_rows(queue, staged.encoding, staged.view, first, rows, segments, input, output));
                if (prefill_timing)
                    prefill_timing->prefill_a8_xmx_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                return;
            }
            static bool reported = false;
            if (!reported) {
                reported = true;
                std::fprintf(stderr, "sycl prefill: a dense bank (rows %d, %d segments) is not row-major readable; it keeps the VNNI repack\n",
                             rows, segments.count);
            }
        }
        const std::int8_t* dense_vnni = nullptr;
        if (!rows_dense && !cached_weights && !tile_banks && !source_banks && bank_count == 1 && first == 0)
            dense_vnni = dense_vnni_cache(staged, rows);
        const auto weight_bytes = cached_weights || dense_vnni ? 0 : std::size_t(rows) * width * bank_count;
        if (weight_bytes > xmx_scratch_bytes) {
            Buffer<std::int8_t> storage(tracked_malloc_device<std::int8_t>(weight_bytes, queue), Release<std::int8_t>{&queue});
            if (!storage) throw_bad_alloc(__LINE__);
            xmx_scratch.emplace(std::move(storage));
            xmx_scratch_bytes = weight_bytes;
        }
        started = std::chrono::steady_clock::now();
        sycl::event ready;
        if (!cached_weights && !dense_vnni && (staged.gathered || staged.view.interleaved ||
                                               (rows_dense && bank_count == 1 && !source_banks && dense_tiles_ready(staged, first, rows)))) {
            if (bank_count != 1 || source_banks) throw std::logic_error("A gathered bank is repacked alone");
            ready = dense_tiles(staged, first, rows, xmx_scratch->get());
        } else if (!cached_weights && !dense_vnni)
            ready = ops::repack_protected_a8_xmx(queue, staged.view, staged.encoding, first,
                                                  rows, xmx_scratch->get(), {}, bank_count, source_banks);
        if (prefill_timing) {
            if (!cached_weights && !dense_vnni) settle(ready);
            const double repack_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            prefill_timing->prefill_a8_repack_seconds += repack_seconds;
            static const bool trace_repack = std::getenv("SHIFTER_B70_TRACE_REPACK") != nullptr;
            if (trace_repack) std::fprintf(stderr, "REPACK rows=%d width=%d banks=%d tokens=%d cached=%d ms=%.3f enc=%d\n", rows, width, bank_count, tokens, cached_weights ? 1 : 0, repack_seconds * 1e3, int(staged.encoding));
        }
        started = std::chrono::steady_clock::now();
        std::string saved_label;
        if (op_sync().profile) { saved_label = op_sync().label; op_sync().label += "/r" + std::to_string(rows) + "w" + std::to_string(width) + "t" + std::to_string(tokens); }
        struct LabelRestore { std::string& target; const std::string& value; bool on; ~LabelRestore() { if (on) target = value; } } label_restore{op_sync().label, saved_label, op_sync().profile};
        if (staged.encoding != shifter_native::ops::PackedRowEncoding::SQ8 && (staged.gathered || staged.view.interleaved))   // tiles of dense_tiles
            settle(ops::project_dense_a8_esimd(queue, staged.view, first, rows, dense_vnni ? dense_vnni : xmx_scratch->get(), input, output, ready));
        else settle(ops::project_prepacked_protected_a8_xmx(queue, staged.view, staged.encoding, first, rows,
            cached_weights ? cached_weights : dense_vnni ? dense_vnni : xmx_scratch->get(), input, output, ready,
            nullptr, tile_banks, source_banks, cached_weights != nullptr));
        if (prefill_timing)
            prefill_timing->prefill_a8_xmx_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    // `device_only`: the host never reads the result, so large outputs come from the cached device pool.
    Buffer<Bf16> linear(const Bf16* input, const Bank& bank, int tokens, bool round_rotation = false, bool device_only = false) {
        auto output = device_only ? gpu_workspace<Bf16>(std::size_t(tokens) * bank.rows) : allocate<Bf16>(std::size_t(tokens) * bank.rows);
        project(input, bank, 0, bank.rows, output.get(), tokens, bank.rows, round_rotation);
        return output;
    }

    Buffer<Bf16> linear(const Bf16* input, const std::string& name, int tokens) {
        return linear(input, desc(name), tokens);
    }

    // Rows of eight or nine bits with one scale: the wide windows take both (SQ9 through the BF16 matrix product).
    static bool device_wide_rows(const Bank& bank) {
        using Encoding = shifter_native::ops::PackedRowEncoding;
        return bank.packed && !bank.host_resident && (bank.encoding == Encoding::SQ8 || bank.encoding == Encoding::SQ9);
    }

    static bool device_sq8(const Bank& bank) {
        using Encoding = shifter_native::ops::PackedRowEncoding;
        return bank.packed && !bank.host_resident && bank.encoding == Encoding::SQ8;
    }

    bool matching_rotation(const Bank& first, std::initializer_list<const Bank*> banks) {
        std::string key = first.name;
        for (const auto* bank : banks) {
            key.push_back('\n');
            key += bank->name;
        }
        const auto cached = matching_rotations.find(key);
        if (cached != matching_rotations.end()) return cached->second;
        const auto signs = optional_field<std::int8_t>(first, "signs");
        const bool matches = std::all_of(banks.begin(), banks.end(), [&](const Bank* bank) {
            if (bank->width != first.width) return false;
            const auto other = optional_field<std::int8_t>(*bank, "signs");
            return bool(signs) == bool(other) &&
                (!signs || std::equal(signs.get(), signs.get() + first.width, other.get()));
        });
        matching_rotations.emplace(std::move(key), matches);
        return matches;
    }

    bool shared_gdn_controls(const Bank& qkv, const Bank& z, const Bank& a,
                             const Bank& b, const Bank& out) {
        if (qkv.width != 2048 || qkv.rows != 8192 || z.width != qkv.width || z.rows != 4096 ||
            out.width != z.rows || out.rows != qkv.width || a.width != qkv.width || b.width != qkv.width ||
            a.rows != 32 || b.rows != a.rows || !device_wide_rows(a) || !device_wide_rows(b) || !device_wide_rows(out) ||
            !qkv.packed || !z.packed || qkv.host_resident || z.host_resident)
            return false;
        return matching_rotation(qkv, {&z, &a, &b});
    }

    const Bf16* gdn_control_weight(const Bank& bank) {
        auto found = gdn_control_weights.find(bank.name);
        if (found == gdn_control_weights.end()) {
            auto staged = packed(bank, 0, bank.rows);
            staged.view.signs = nullptr;
            auto weight = allocate<Bf16>(std::size_t(bank.rows) * bank.width);
            settle(ops::materialize_packed_rows(queue, staged.view, staged.encoding, 0, bank.rows, weight.get()));
            found = gdn_control_weights.emplace(bank.name, std::move(weight)).first;
        }
        return found->second.get();
    }

    std::pair<Buffer<float>, Buffer<float>> gdn_controls(const Bf16* input, const Bank& a, const Bank& b,
                                                         int tokens, const float* shared_prepared = nullptr,
                                                         const Bf16* shared_rotated = nullptr) {
        const auto length = std::size_t(tokens) * a.width;
        auto sign_entry = gdn_control_signs.find(a.name);
        if (sign_entry == gdn_control_signs.end())
            sign_entry = gdn_control_signs.emplace(a.name, optional_field<std::int8_t>(a, "signs")).first;
        const auto& signs = sign_entry->second;
        auto rotated = allocate<Bf16>(signs && !shared_rotated ? length : 0);
        if (signs && !shared_rotated) {
            if (shared_prepared) {
                auto* output = rotated.get();
                settle(queue.parallel_for(sycl::range<1>{length}, [=](sycl::id<1> i) {
                    output[i] = bf16_bits(shared_prepared[i]);
                }));
            } else {
                settle(ops::prepare_packed_a16_bf16(queue, input, signs.get(), tokens, a.width, rotated.get()));
            }
        }

        const auto* a_weights = gdn_control_weight(a);
        const auto* b_weights = gdn_control_weight(b);
        auto a_result = allocate<float>(std::size_t(tokens) * a.rows);
        auto b_result = allocate<float>(std::size_t(tokens) * b.rows);
        const auto* control_input = signs ? (shared_rotated ? shared_rotated : rotated.get()) : input;
        static const bool esimd_controls = std::getenv("SHIFTER_B70_NO_ESIMD_CONTROLS") == nullptr;
        if (esimd_controls && tokens >= 128 && a.rows == b.rows && a.width == b.width &&
            ops::project_bf16_pair_esimd_supported(tokens, a.width, a.rows)) {
            // Both matrices in one split-K ESIMD kernel (the activations are read once): the two joint-matrix launches
            // left most of the machine idle because 32 weight rows give very few tiles.
            auto& vnni = control_pair_vnni[a.name];
            if (!vnni) {
                const auto count = std::size_t(a.rows) * a.width;
                auto joined = allocate_device<Bf16>(2 * count);
                settle(queue.memcpy(joined.get(), a_weights, count * sizeof(Bf16)));
                settle(queue.memcpy(joined.get() + count, b_weights, count * sizeof(Bf16)));
                vnni = allocate_device<std::uint32_t>(count);
                settle(ops::repack_bf16_vnni(queue, joined.get(), 2 * a.rows, a.width, vnni.get()));
            }
            settle(ops::project_bf16_pair_esimd(queue, control_input, vnni.get(), tokens, a.width, a.rows,
                                                a_result.get(), b_result.get()));
            return {std::move(a_result), std::move(b_result)};
        }
        settle(ops::project_bf16_control_pair(queue, control_input, a_weights, b_weights,
                                       tokens, a.width, a.rows, a_result.get(), b_result.get()));
        return {std::move(a_result), std::move(b_result)};
    }

    // The rows of a bank of plain BF16 or SQ9 rows as one contiguous device range of the weights' owner (null: not of that form).
    struct WideRows { const void* rows = nullptr; const Bf16* scales = nullptr; const std::int8_t* signs = nullptr; int bits = 0; };
    WideRows wide_rows(const Bank& bank) {
        using RowEncoding = shifter_native::ops::PackedRowEncoding;
        if (bank.host_resident || !external) return {};
        if (bank.packed) {
            if (bank.encoding != RowEncoding::SQ9) return {};
            const auto* resident = resident_packed(bank);
            if (!resident || resident->view.tiled || (resident->gathered && resident->gather.count != 1)) return {};
            return {resident->view.codes, resident->view.scales, resident->view.signs, 9};
        }
        const auto& field = bank.fields.at("weight");
        if (field.dtype != DType::BF16 || field.segments.size() != 1 || field.block[0] || field.transform != Field::Transform::None ||
            !field.values.empty() || field.bytes != std::size_t(bank.rows) * bank.width * sizeof(Bf16)) return {};
        return {external->device_range(field.segments[0][0], field.bytes), nullptr, nullptr, 16};
    }

    // The mixer for SQ9 and plain BF16 banks: BF16 activations, the row scales and the activation in the down product's epilogue. The operand
    // tiles are built per call in transient scratch; the rows stay the only copy of the weights.
    std::optional<std::pair<Buffer<Bf16>, Buffer<Bf16>>> mix_prefill_bf16(Bf16* residual, const std::string& base, int tokens,
            const Bf16* inject_value, const Bf16* inject_gates, const float* gain) {
        const auto& down_bank = desc(base + "input_mix_weight_down.weight");
        const auto& inject_bank = desc(base + "block_inject_weight.weight");
        const auto& up_bank = desc(base + "input_mix_weight_up.weight");
        if (inject_bank.width != 8192 || down_bank.width != 8192 || inject_bank.rows != 4 || down_bank.rows != 256 || up_bank.width != 256 || up_bank.rows != 8192) return std::nullopt;
        const auto down = wide_rows(down_bank), inject = wide_rows(inject_bank), up = wide_rows(up_bank);
        if (!down.rows || !inject.rows || !up.rows || down.bits != inject.bits || down.bits != up.bits || up.signs ||
            (down.bits == 9 && (!down.signs || !matching_rotation(down_bank, {&inject_bank})))) return std::nullopt;
        const int padded = (tokens + 31) / 32 * 32;
        auto inject_codes = allocate_device<Bf16>(down.bits == 9 ? 4 * 8192 : 0);
        if (down.bits == 9) {       // four rows of codes, exact in BF16
            const auto* from = static_cast<const std::uint32_t*>(inject.rows);
            auto* to = inject_codes.get();
            settle(queue.parallel_for(sycl::range<1>{4 * 8192}, [=](sycl::id<1> i) {
                const std::size_t bit = 9 * i[0], at = bit >> 5, shift = bit & 31;      // rows of 2,304 dwords follow each other
                const std::uint32_t field = shift > 23 ? (from[at] >> shift) | (from[at + 1] << (32 - shift)) : from[at] >> shift;
                to[i] = bf16_bits(float(std::int32_t(field << 23) >> 23));
            }));
        }
        auto activations = gpu_workspace<Bf16>(std::size_t(padded) * 8192);
        auto inverse_rms = allocate_device<float>(std::size_t(padded) * 4);
        auto low_rank = allocate_device<Bf16>(std::size_t(padded) * 256);
        auto gates = allocate<Bf16>(std::size_t(tokens) * 4);
        auto mixed = gpu_workspace<Bf16>(std::size_t(tokens) * g.width);
        auto tiles = gpu_workspace<Bf16>(std::size_t(8192) * 256);
        MixerPrefillPrepare prepare{};
        prepare.residual = residual; prepare.inject_value = inject_value; prepare.inject_gates = inject_gates;
        prepare.gain = gain; prepare.epsilon = g.eps; prepare.signs = down.signs; prepare.inject_scales = inject.scales;
        prepare.inject_values = down.bits == 9 ? inject_codes.get() : static_cast<const Bf16*>(inject.rows);
        prepare.activations = activations.get(); prepare.inverse_out = inverse_rms.get(); prepare.inject_out = gates.get();
        settle(mixer_prefill_prepare_esimd(queue, prepare, tokens));
        ops::DenseRowSegments rows;
        rows.count = 1; rows.source[0] = static_cast<const std::uint8_t*>(down.rows); rows.begin[1] = 256;
        settle(down.bits == 9 ? ops::repack_dense_rows(queue, shifter_native::ops::PackedRowEncoding::SQ9, 8192, 0, 256, rows, tiles.get())
                              : ops::repack_bf16_rows(queue, 8192, 256, rows, tiles.get()));
        settle(ops::project_bf16_quarter_silu(queue, activations.get(), reinterpret_cast<const std::uint32_t*>(tiles.get()), tokens, 8192, 256,
                                              low_rank.get(), down.scales));
        MixerPrefillUp mix{};
        mix.low_rank = low_rank.get(); mix.packed = tiles.get(); mix.scales = up.scales; mix.residual = residual;
        mix.inverse = inverse_rms.get(); mix.gain = gain; mix.output = mixed.get(); mix.width = 256; mix.channels = 2048;
        settle(mixer_prefill_pack_up_rows(queue, up.rows, up.bits, 2048, 256, tiles.get()));
        settle(mixer_prefill_up_mix(queue, mix, tokens, padded));
        return std::pair<Buffer<Bf16>, Buffer<Bf16>>{std::move(mixed), std::move(gates)};
    }

    // Prefill mixer in four kernels (see mixer_prefill.h). Returns nullopt when the banks do not have the expected form.
    std::optional<std::pair<Buffer<Bf16>, Buffer<Bf16>>> mix_prefill_fused(Bf16* residual, const std::string& base, int tokens,
            const Bf16* inject_value, const Bf16* inject_gates, const float* gain, Bf16* normalized) {
        const auto& down_bank = desc(base + "input_mix_weight_down.weight");
        const auto& inject_bank = desc(base + "block_inject_weight.weight");
        const auto& up_bank = desc(base + "input_mix_weight_up.weight");
        if (!inject_bank.packed || !down_bank.packed || !up_bank.packed || inject_bank.host_resident ||
            down_bank.host_resident || up_bank.host_resident || inject_bank.width != 8192 || down_bank.width != 8192 ||
            inject_bank.rows != 4 || down_bank.rows != 256 || up_bank.width != 256 || up_bank.rows != 8192 ||
            up_bank.fields.contains("signs") || !matching_rotation(down_bank, {&inject_bank}))
            return std::nullopt;
        const auto* resident_inject = resident_packed(inject_bank);
        const auto* resident_down = resident_packed(down_bank);
        const auto* resident_up = resident_packed(up_bank);
        using RowEncoding = shifter_native::ops::PackedRowEncoding;
        if (!resident_inject || !resident_down || !resident_up || resident_inject->encoding != RowEncoding::SQ8 ||
            resident_down->encoding != RowEncoding::SQ8 || resident_up->encoding != RowEncoding::SQ8 ||
            !resident_down->view.signs || resident_up->view.signs || resident_up->view.tiled || resident_down->view.tiled ||
            resident_inject->view.tiled)
            return std::nullopt;
        // D70: under a device grant (a capped card) both operands are built per call in transient scratch (2 MiB + 4 MiB) and never
        // kept. On a full card they are built once and kept (0.47 GiB for 80 mixers): built per call they cost 3-4.5% of a prompt,
        // and reading the int8 rows in place would convert to BF16 inside the matrix loop. SHIFTER_B70_MIXER_PER_CALL=1 forces the build.
        static const bool per_call = std::getenv("SHIFTER_B70_MIXER_PER_CALL") != nullptr;
        const bool mixer_cache = keep_lazy && !per_call;
        auto down_tiles = allocate<std::int8_t>(0);
        auto up_tiles = allocate<std::int8_t>(0);
        const std::uint16_t* up_packed = nullptr;
        const std::int8_t* down_vnni = nullptr;
        if (rows_dense && !mixer_cache && resident_down->encoding == shifter_native::ops::PackedRowEncoding::SQ8 && !resident_down->view.tiled &&
            resident_down->view.width % 256 == 0) {
            down_tiles = gpu_workspace<std::int8_t>(std::size_t(256) * resident_down->view.width);
            settle(dense_tiles(*resident_down, 0, 256, down_tiles.get()));
            down_vnni = down_tiles.get();
            up_tiles = gpu_workspace<std::int8_t>(std::size_t(8192) * 256 * sizeof(Bf16));
            settle(mixer_prefill_pack_up(queue, reinterpret_cast<const std::int8_t*>(resident_up->view.codes), 2048, 256,
                                         reinterpret_cast<std::uint16_t*>(up_tiles.get())));
            up_packed = reinterpret_cast<const std::uint16_t*>(up_tiles.get());
        }
        if (!down_vnni) down_vnni = dense_vnni_cache(*resident_down, 256);
        if (!down_vnni) return std::nullopt;
        if (!up_packed && !resident_up->vnni_mix) {
            const auto bytes = std::size_t(8192) * 256 * sizeof(Bf16);   // BF16 copy with the stream-interleaved row order
            if (bytes > resident_remaining) return std::nullopt;
            resident_up->vnni_mix = allocate_device<std::int8_t>(bytes);
            if (jit_dense) { jit_dense_live.push_back({resident_up, 0}); jit_dense_built += bytes; }   // (counted once: no bytes in the entry)
            settle(mixer_prefill_pack_up(queue, reinterpret_cast<const std::int8_t*>(resident_up->view.codes), 2048, 256,
                                         reinterpret_cast<std::uint16_t*>(resident_up->vnni_mix.get())));
            resident_remaining -= bytes;
        }
        constexpr int slots = ops::protected_a8_correction_slots;
        const int padded = (tokens + 31) / 32 * 32;
        const auto make_workspace = [&](int width, auto& owners) {
            auto codes = allocate_device<std::int8_t>(std::size_t(padded) * width);
            auto scales = allocate_device<float>(padded);
            auto counts = allocate_device<int>(padded);
            auto columns = allocate_device<int>(std::size_t(padded) * slots);
            auto values = allocate_device<float>(std::size_t(padded) * slots);
            const ops::ProtectedA8Workspace workspace{codes.get(), scales.get(), counts.get(), columns.get(), values.get(), nullptr};
            owners.push_back(std::move(codes)); owners.push_back(std::move(scales)); owners.push_back(std::move(counts));
            owners.push_back(std::move(columns)); owners.push_back(std::move(values));
            return workspace;
        };
        // Keep the workspaces alive until the device is done with them (the buffers release into the pool/epoch).
        struct Owners {
            std::vector<Buffer<std::int8_t>> bytes; std::vector<Buffer<float>> floats; std::vector<Buffer<int>> ints;
            void push_back(Buffer<std::int8_t>&& b) { bytes.push_back(std::move(b)); }
            void push_back(Buffer<float>&& b) { floats.push_back(std::move(b)); }
            void push_back(Buffer<int>&& b) { ints.push_back(std::move(b)); }
        } owners;
        const auto first = make_workspace(8192, owners);
        auto low_rank = allocate_device<Bf16>(std::size_t(padded) * 256);
        auto partials = allocate_device<std::int32_t>(std::size_t(mixer_prefill_splits) * padded * 256);
        auto inject = allocate<Bf16>(std::size_t(tokens) * 4);
        auto mixed = gpu_workspace<Bf16>(std::size_t(tokens) * g.width);
        MixerPrefillPrepare prepare{};
        prepare.residual = residual; prepare.inject_value = inject_value; prepare.inject_gates = inject_gates;
        prepare.gain = gain; prepare.epsilon = g.eps; prepare.signs = resident_down->view.signs;
        prepare.inject_codes = reinterpret_cast<const std::int8_t*>(resident_inject->view.codes);
        prepare.inject_scales = resident_inject->view.scales;
        auto inverse_rms = allocate_device<float>(std::size_t(padded) * 4);
        prepare.normalized = nullptr; prepare.inverse_out = inverse_rms.get(); prepare.inject_out = inject.get(); prepare.quantized = first;
        settle(mixer_prefill_prepare(queue, prepare, tokens));
        {
            static const bool outlier_probe = std::getenv("SHIFTER_B70_MIXER_OUTLIERS") != nullptr;
            if (outlier_probe) {
                queue.wait();
                std::vector<int> counts(tokens);
                queue.memcpy(counts.data(), first.correction_counts, std::size_t(tokens) * sizeof(int)).wait();
                long rows = 0, total = 0;
                for (int c : counts) { rows += c > 0; total += c; }
                std::fprintf(stderr, "MIXOUT tokens %d rows_with_outliers %ld outliers %ld\n", tokens, rows, total);
            }
        }
        const int down_splits = mixer_prefill_splits_for(padded);
        settle(mixer_prefill_down(queue, first.codes, down_vnni, padded, 8192, 256, partials.get(), {}, down_splits));
        MixerPrefillActivate activate{};
        activate.splits = down_splits;
        activate.partials = partials.get(); activate.input = first.operands(tokens);
        activate.down_codes = reinterpret_cast<const std::int8_t*>(resident_down->view.codes);
        activate.down_scales = resident_down->view.scales; activate.rank = 256; activate.width = 8192;
        activate.tokens_padded = padded; activate.low_rank = low_rank.get();
        settle(mixer_prefill_activate(queue, activate, tokens));
        MixerPrefillUp up{};
        up.low_rank = low_rank.get();
        up.packed = up_packed ? up_packed : reinterpret_cast<const std::uint16_t*>(resident_up->vnni_mix.get());
        up.scales = resident_up->view.scales;
        up.residual = residual; up.inverse = inverse_rms.get(); up.gain = gain;
        up.output = mixed.get(); up.width = 256; up.channels = 2048;
        settle(mixer_prefill_up_mix(queue, up, tokens, padded));
        return std::pair<Buffer<Bf16>, Buffer<Bf16>>{std::move(mixed), std::move(inject)};
    }

    std::pair<Buffer<Bf16>, Buffer<Bf16>> mix(const Bf16* residual, const std::string& base, bool injection, int tokens,
        Bf16* inject_residual = nullptr, const Bf16* inject_value = nullptr, const Bf16* inject_gates = nullptr,
        bool reference_only = false) {
        auto started = std::chrono::steady_clock::now();
        const auto norm_name = base + "hc_norm.weight";
        auto found = device_norm_weights.find(norm_name);
        if (found == device_norm_weights.end()) {
            const auto& bank = desc(norm_name);
            const auto size = bank.fields.at("weight").bytes;
            if (!bank.host_resident && size <= resident_remaining) {
                auto host = raw<float>(norm_name, DType::FP32);
                auto device = resident_copy(host, size / sizeof(float));
                found = device_norm_weights.emplace(norm_name, std::move(device)).first;
                resident_remaining -= size;
            }
        }
        auto host_gain = found == device_norm_weights.end() ? raw<float>(norm_name, DType::FP32) : allocate<float>(0);
        const auto* gain = found == device_norm_weights.end() ? host_gain.get() : found->second.get();
        auto normalized = gpu_workspace<Bf16>(std::size_t(tokens) * g.full_width());
        static const bool no_fused_mixer_prefill = std::getenv("SHIFTER_B70_NO_FUSED_MIXER_PREFILL") != nullptr;
        static const bool check_fused_mixer = std::getenv("SHIFTER_B70_MIXER_CHECK") != nullptr;
        if (!no_fused_mixer_prefill && !reference_only && injection && use_a8_projections && tokens >= wide_floor() && mixer_subgroup_supported &&
            g.streams == 4 && g.width == 2048 && g.rank == 256 && g.full_width() == 8192 && (inject_residual || residual)) {
            Bf16* stream_rows = inject_residual ? inject_residual : const_cast<Bf16*>(residual);
            if (!check_fused_mixer) {
                if (auto fused = mix_prefill_fused(stream_rows, base, tokens, inject_residual ? inject_value : nullptr,
                                                   inject_residual ? inject_gates : nullptr, gain, normalized.get()))
                    return std::move(*fused);
                if (auto fused = mix_prefill_bf16(stream_rows, base, tokens, inject_residual ? inject_value : nullptr,
                                                  inject_residual ? inject_gates : nullptr, gain))
                    return std::move(*fused);
            } else {
                // Debug: run both paths on the same input and compare (the fused path updates the residual in place).
                const auto count = std::size_t(tokens) * g.full_width();
                auto backup = allocate_device<Bf16>(count);
                queue.memcpy(backup.get(), stream_rows, count * sizeof(Bf16));
                auto fused_normalized = allocate_device<Bf16>(count);
                auto fused = mix_prefill_fused(stream_rows, base, tokens, inject_residual ? inject_value : nullptr,
                                               inject_residual ? inject_gates : nullptr, gain, fused_normalized.get());
                if (fused) {
                    auto fused_residual = allocate_device<Bf16>(count);
                    queue.memcpy(fused_residual.get(), stream_rows, count * sizeof(Bf16));
                    queue.memcpy(stream_rows, backup.get(), count * sizeof(Bf16));
                    auto reference = mix(residual, base, injection, tokens, inject_residual, inject_value, inject_gates, true);
                    sync_queue();
                    const auto compare = [&](const char* what, const Bf16* a, const Bf16* b, std::size_t n, bool device_a) {
                        std::vector<Bf16> ha(n), hb(n);
                        queue.memcpy(ha.data(), a, n * sizeof(Bf16)); queue.memcpy(hb.data(), b, n * sizeof(Bf16)); queue.wait();
                        (void)device_a;
                        std::size_t different = 0; double worst = 0, scale = 0;
                        for (std::size_t i = 0; i < n; ++i) {
                            const double x = bf16_value(ha[i]), y = bf16_value(hb[i]);
                            if (ha[i] != hb[i]) ++different;
                            worst = std::max(worst, std::fabs(x - y)); scale = std::max(scale, std::fabs(y));
                        }
                        std::fprintf(stderr, "MIXER_CHECK %s: %zu of %zu differ, max abs diff %.5g (max |ref| %.5g)\n", what, different, n, worst, scale);
                    };
                    compare("residual", fused_residual.get(), stream_rows, count, true);
                    compare("output", fused->first.get(), reference.first.get(), std::size_t(tokens) * g.width, false);
                    compare("inject", fused->second.get(), reference.second.get(), std::size_t(tokens) * 4, false);
                    return reference;
                }
            }
        }
        // One persistent kernel for the whole decode mixer (normalize/rotate, controls, up projection).
        if (injection && tokens <= 4 && mixer_subgroup_supported && g.streams == 4 && g.width % 512 == 0 && g.width <= 4096 &&
            g.rank == 256 && (!use_a8_projections || tokens < matrix_floor()) && use_fused_mixer && (inject_residual || residual)) {
            const auto& fdown = desc(base + "input_mix_weight_down.weight");
            const auto& finject = desc(base + "block_inject_weight.weight");
            const auto& fup = desc(base + "input_mix_weight_up.weight");
            if (finject.packed && fdown.packed && finject.width == g.full_width() && fdown.width == g.full_width() &&
                finject.rows == g.streams && fdown.rows == g.rank && !finject.host_resident && !fdown.host_resident &&
                device_sq8(finject) && device_sq8(fdown) && g.full_width() % 256 == 0 &&
                matching_rotation(fdown, {&finject}) && device_sq8(fup) && fup.width == 256 && fup.rows == g.full_width() &&
                !fup.fields.contains("signs") && !fup.host_resident) {
                const auto* rdown = resident_packed(fdown);
                const auto* rinject = resident_packed(finject);
                const auto* rup = resident_packed(fup);
                if (rdown && rinject && rup && rdown->view.signs && !rup->view.signs) {
                    if (!grid_counters) {
                        grid_counters = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(32, queue), Release<std::uint32_t>{&queue});
                        if (!grid_counters) throw_bad_alloc(__LINE__);
                        queue.memset(grid_counters.get(), 0, 32 * sizeof(std::uint32_t)).wait_and_throw();
                    }
                    auto rotated_scratch = allocate<float>(std::size_t(tokens) * g.full_width());
                    auto inject_out = allocate<Bf16>(std::size_t(tokens) * g.streams);
                    auto low_rank = allocate<Bf16>(std::size_t(tokens) * g.rank);
                    auto mixed = allocate<Bf16>(std::size_t(tokens) * g.width);
                    settle(mix_decode_fused(queue, streams(tokens), inject_residual ? inject_residual : const_cast<Bf16*>(residual),
                        inject_residual ? inject_value : nullptr, inject_residual ? inject_gates : nullptr, gain, g.eps,
                        rinject->view, rdown->view, rup->view, g.rank, normalized.get(), rotated_scratch.get(),
                        inject_out.get(), low_rank.get(), mixed.get(), grid_counters.get()));
                    return {std::move(mixed), std::move(inject_out)};
                }
            }
        }
        // Joined normalize + signed H512 rotation for the small-token A16 mixer-control path.
        auto fused_rotated = allocate<Bf16>(0);
        if (injection && tokens <= 4 && mixer_subgroup_supported && g.streams == 4 && g.width == 2048 && g.rank % 2 == 0 &&
            g.full_width() == 8192 && (!use_a8_projections || tokens < matrix_floor()) && !ablating("nofusednorm") &&
            (inject_residual || residual)) {
            const auto& fdown = desc(base + "input_mix_weight_down.weight");
            const auto& finject = desc(base + "block_inject_weight.weight");
            if (finject.packed && fdown.packed && finject.width == g.full_width() && fdown.width == g.full_width() &&
                finject.rows == g.streams && fdown.rows == g.rank && !finject.host_resident && !fdown.host_resident &&
                device_sq8(finject) && device_sq8(fdown) && g.full_width() % 256 == 0 &&
                matching_rotation(fdown, {&finject})) {
                const auto* resident_down_f = resident_packed(fdown);
                if (resident_down_f && resident_down_f->view.signs && inject_residual == nullptr) {
                    // plain normalize flavour needs a mutable residual pointer only for the inject flavour
                }
                if (resident_down_f && resident_down_f->view.signs && resident_packed(finject)) {
                    fused_rotated = allocate<Bf16>(std::size_t(tokens) * g.full_width());
                    settle(normalize_rotate_streams(queue, streams(tokens), inject_residual ? inject_residual : const_cast<Bf16*>(residual),
                        inject_residual ? inject_value : nullptr, inject_residual ? inject_gates : nullptr, gain, g.eps,
                        resident_down_f->view.signs, normalized.get(), fused_rotated.get(), {}, pf_take(0)));
                }
            }
        }
        if (fused_rotated) {}
        else if (inject_residual)
            settle(inject_and_normalize_streams(queue, streams(tokens), inject_residual, inject_value, inject_gates,
                                         gain, g.eps, normalized.get()));
        else settle(normalize_streams(queue, streams(tokens), residual, gain, g.eps, normalized.get()));
        if (active_timing)
            active_timing->decode_norm_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (prefill_timing)
            prefill_timing->prefill_norm_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        started = std::chrono::steady_clock::now();
        const auto& down_bank = desc(base + "input_mix_weight_down.weight");
        auto inject = allocate<Bf16>(0), down = allocate<Bf16>(0);
        bool down_activated = false;
        if (injection) {
            const auto& inject_bank = desc(base + "block_inject_weight.weight");
            const bool a16_pair = (!use_a8_projections || tokens < matrix_floor()) && inject_bank.packed && down_bank.packed &&
                inject_bank.width == g.full_width() && down_bank.width == g.full_width() &&
                inject_bank.rows == g.streams && down_bank.rows == g.rank &&
                !inject_bank.host_resident && !down_bank.host_resident;
            const bool a8_pair = use_a8_projections && tokens >= matrix_floor() && inject_bank.packed && down_bank.packed &&
                inject_bank.width == g.full_width() && down_bank.width == g.full_width() &&
                inject_bank.rows == g.streams && down_bank.rows == g.rank &&
                g.full_width() % 512 == 0 && g.rank % 128 == 0 && g.rank < 65536 &&
                !inject_bank.host_resident && !down_bank.host_resident;
            const auto* resident_inject = a16_pair || a8_pair ? resident_packed(inject_bank) : nullptr;
            const auto* resident_down = a16_pair || a8_pair ? resident_packed(down_bank) : nullptr;
            if (a8_pair && resident_inject && resident_down && matching_rotation(down_bank, {&inject_bank})) {
                constexpr int slots = ops::protected_a8_correction_slots;
                const auto length = std::size_t(tokens) * g.full_width();
                inject = allocate<Bf16>(std::size_t(tokens) * g.streams);
                down = allocate<Bf16>(std::size_t(tokens) * g.rank);
                auto prepared = gpu_workspace<float>(length);
                auto rotated = gpu_workspace<Bf16>(length);
                auto codes = gpu_workspace<std::int8_t>(length);
                auto scales = allocate<float>(tokens), values = allocate<float>(std::size_t(tokens) * slots);
                auto counts = allocate<int>(tokens), columns = allocate<int>(std::size_t(tokens) * slots);
                const ops::ProtectedA8Workspace workspace{codes.get(), scales.get(), counts.get(),
                    columns.get(), values.get(), nullptr};
                const auto prepare_start = std::chrono::steady_clock::now();
                settle(ops::prepare_packed_a16(queue, normalized.get(), resident_down->view.signs, tokens,
                                        g.full_width(), prepared.get()));
                const auto rotation_done = std::chrono::steady_clock::now();
                auto* rotated_values = rotated.get();
                const auto* prepared_values = prepared.get();
                auto rounded = queue.parallel_for(sycl::range<1>{length}, [=](sycl::id<1> i) {
                    rotated_values[i] = bf16_bits(prepared_values[i]);
                });
                settle(ops::project_packed_a16(queue, resident_inject->view, resident_inject->encoding,
                    prepared.get(), 0, g.streams, tokens, inject.get()));
                settle(rounded);
                const auto quantize_start = std::chrono::steady_clock::now();
                settle(ops::prepare_protected_a8(queue, rotated.get(), nullptr, nullptr, tokens,
                                         g.full_width(), workspace));
                if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                    std::chrono::duration<double>(rotation_done - prepare_start).count() +
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - quantize_start).count();
                if (nine_bits(*resident_down)) project_nine_bits(*resident_down, 0, g.rank, rotated.get(), tokens, down.get());
                else project_prepared_a8(*resident_down, 0, g.rank, workspace.operands(tokens),
                                         down.get(), 1, nullptr, nullptr, nullptr);
            } else if (a16_pair && resident_inject && resident_down && matching_rotation(down_bank, {&inject_bank})) {
                inject = allocate<Bf16>(std::size_t(tokens) * g.streams);
                down = allocate<Bf16>(std::size_t(tokens) * g.rank);
                const bool bf16_controls = tokens <= 4 && mixer_subgroup_supported && device_sq8(inject_bank) &&
                    device_sq8(down_bank) && g.full_width() == 8192 && g.streams % 2 == 0 && g.rank % 2 == 0 &&
                    resident_down->view.signs && !ablating("f32controls");
                if (bf16_controls) {
                    auto rotated_bf16 = std::move(fused_rotated);
                    if (!rotated_bf16) {
                        rotated_bf16 = allocate<Bf16>(std::size_t(tokens) * g.full_width());
                        settle(ops::prepare_packed_a16_bf16(queue, normalized.get(), resident_down->view.signs, tokens,
                                                g.full_width(), rotated_bf16.get()));
                    }
                    if (ablating("DUPCTL")) settle(project_sq8_mix_controls_bf16(queue, resident_inject->view, resident_down->view,
                        rotated_bf16.get(), tokens, g.streams, g.rank, g.streams, inject.get(), down.get()));
                    if (!ablating("mixctl")) settle(project_sq8_mix_controls_bf16(queue, resident_inject->view, resident_down->view,
                        rotated_bf16.get(), tokens, g.streams, g.rank, g.streams, inject.get(), down.get(), {}, pf_take(1)));
                    down_activated = true;
                } else {
                auto prepared = allocate<float>(std::size_t(tokens) * g.full_width());
                settle(ops::prepare_packed_a16(queue, normalized.get(), resident_down->view.signs, tokens,
                                        g.full_width(), prepared.get()));
                if (tokens <= 4 && mixer_subgroup_supported && device_sq8(inject_bank) && device_sq8(down_bank) &&
                    g.full_width() % 256 == 0) {
                    if (ablating("DUPCTL")) settle(project_sq8_mix_controls(queue, resident_inject->view, resident_down->view,
                        prepared.get(), tokens, g.streams, g.rank, g.streams, inject.get(), down.get()));
                    if (!ablating("mixctl")) settle(project_sq8_mix_controls(queue, resident_inject->view, resident_down->view,
                        prepared.get(), tokens, g.streams, g.rank, g.streams, inject.get(), down.get()));
                    down_activated = true;
                } else {
                    auto inject_ready = ops::project_packed_a16(queue, resident_inject->view, resident_inject->encoding,
                        prepared.get(), 0, g.streams, tokens, inject.get());
                    auto down_ready = ops::project_packed_a16(queue, resident_down->view, resident_down->encoding,
                        prepared.get(), 0, g.rank, tokens, down.get());
                    settle(inject_ready);
                    settle(down_ready);
                }
                }
            } else {
                inject = linear(normalized.get(), inject_bank, tokens);
                down = linear(normalized.get(), down_bank, tokens);
            }
        } else {
            down = linear(normalized.get(), down_bank, tokens);
        }
        if (!down_activated)
            settle(activate_hc_down(queue, down.get(), std::size_t(tokens) * g.rank, g.streams));
        if (active_timing)
            active_timing->decode_hc_down_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (prefill_timing)
            prefill_timing->prefill_hc_down_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        started = std::chrono::steady_clock::now();
        auto output = gpu_workspace<Bf16>(std::size_t(tokens) * g.width);
        const auto& up_bank = desc(base + "input_mix_weight_up.weight");
        if (use_a8_projections && tokens >= matrix_floor() && device_sq8(up_bank) && up_bank.width == 256 &&
            up_bank.rows == g.full_width() && up_bank.rows % 16 == 0 && !up_bank.fields.contains("signs")) {
            auto up = gpu_workspace<Bf16>(std::size_t(tokens) * g.full_width());
            project_a8(down.get(), up_bank, tokens, up.get());
            settle(mix_streams(queue, streams(tokens), normalized.get(), up.get(), output.get()));
        } else if (mixer_subgroup_supported && device_sq8(up_bank) && up_bank.width == 256 &&
            up_bank.rows == g.full_width() && !up_bank.fields.contains("signs")) {
            const auto* resident = resident_packed(up_bank);
            std::optional<Packed> staged;
            if (!resident) staged.emplace(packed(up_bank, 0, up_bank.rows));
            if (!ablating("mixup")) settle(mix_sq8_up(queue, streams(tokens), normalized.get(), down.get(),
                       resident ? resident->view : staged->view, output.get(), {}, pf_take(2)));
        } else {
            auto up = linear(down.get(), up_bank, tokens, false, true);
            settle(mix_streams(queue, streams(tokens), normalized.get(), up.get(), output.get()));
        }
        if (active_timing)
            active_timing->decode_hc_up_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (prefill_timing)
            prefill_timing->prefill_hc_up_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return {std::move(output), std::move(inject)};
    }

    // The weights the layer's first dense projection will stream, queued for the mixer kernels that run before it.
    void plan_prefetch(const std::string& base, bool linear_attention, int tokens) {
        pf_stream.clear();
        if (!pf_enabled || tokens > planar_max_tokens || tokens < 1) return;
        if (linear_attention) {
            const auto& qkv_bank = desc(base + "linear_attn.in_proj_qkv.weight");
            const auto& z_bank = desc(base + "linear_attn.in_proj_z.weight");
            const auto* qkv = resident_packed(qkv_bank);
            const auto* z = resident_packed(z_bank);
            if (!qkv || !z || !qkv->has_planar || !z->has_planar) return;
            const auto nibbles = [&](const Packed* p, const Bank& b) { pf_stream.add(p->planar.nibbles, ops::planar_nibble_bytes(b.rows)); };
            const auto high = [&](const Packed* p, const Bank& b) { pf_stream.add(p->planar.high, ops::planar_high_bytes(b.rows, p->planar.bits)); };
            const auto groups = [&](const Packed* p, const Bank& b) { pf_stream.add(p->planar.groups, std::size_t(b.rows) * (ops::planar_width / 16)); };
            nibbles(qkv, qkv_bank); nibbles(z, z_bank); high(qkv, qkv_bank); high(z, z_bank); groups(qkv, qkv_bank); groups(z, z_bank);
        }
    }

    Buffer<Bf16> gdn(const Bf16* input, const std::string& base, LayerState& state, int tokens,
                     LayerPrefixes* prefixes = nullptr) {
        const auto gdn_start = std::chrono::steady_clock::now();
        const auto& qkv_bank = desc(base + "in_proj_qkv.weight");
        const auto& z_bank = desc(base + "in_proj_z.weight");
        const auto& a_bank = desc(base + "in_proj_a.weight");
        const auto& b_bank = desc(base + "in_proj_b.weight");
        const auto& out_bank = desc(base + "out_proj.weight");
        const bool shared = shared_gdn_controls(qkv_bank, z_bank, a_bank, b_bank, out_bank);
        const bool joined_sq8 = shared && device_sq8(qkv_bank) && device_sq8(z_bank);
        const bool a16_pair = shared && (!use_a8_projections || tokens < matrix_floor());
        const bool a8_pair = shared && use_a8_projections && tokens >= matrix_floor();
        const auto* resident_qkv = a16_pair || a8_pair ? resident_packed(qkv_bank) : nullptr;
        const auto* resident_z = a16_pair || a8_pair ? resident_packed(z_bank) : nullptr;
        auto prepared = allocate<float>(0);
        auto a8_codes = allocate<std::int8_t>(0);
        auto a8_scales = allocate<float>(0), a8_values = allocate<float>(0);
        auto a8_counts = allocate<int>(0), a8_columns = allocate<int>(0);
        auto a8_rotation = allocate<Bf16>(0);
        auto qkv = allocate<Bf16>(0), z = allocate<Bf16>(0);
        auto a = allocate<Bf16>(0), b = allocate<Bf16>(0);
        auto a_fp32 = allocate<float>(0), b_fp32 = allocate<float>(0);
        bool controls_done = false;
        bool chain_inputs = false;
        bool planar_chain = false;
        const Bf16* chained_a_weights = nullptr;
        const Bf16* chained_b_weights = nullptr;
        // The gate projection is only read by the output preparation after the recurrence. The recurrence kernel keeps one thread per
        // matrix-unit lane busy and leaves the rest of the machine idle, so on prefill windows the GDN kernels run on an out-of-order
        // queue (forked from and joined to the in-order queue) and the gate projection is submitted right behind the recurrence kernel.
        // Kernels of one queue overlap only when nothing orders them; a second in-order queue is a second hardware context and
        // does not overlap at all. SHIFTER_B70_GDN_OOO: 0 off, 1 gate projection behind the recurrence, 2 gate projection first,
        // 3 GDN kernels on the out-of-order queue with the gate projection inline (overhead probe).
        static const int ooo_mode = [] { const char* v = std::getenv("SHIFTER_B70_GDN_OOO"); return v ? std::atoi(v) : 0; }();
        bool z_deferred = false;
        std::optional<ops::ProtectedA8Workspace> z_workspace;
        const auto run_z_projection = [&](const Packed& resident, const ops::ProtectedA8Workspace& ws) {
            static const bool skip_z = std::getenv("SHIFTER_B70_TIMING_SKIP_Z") != nullptr;   // timing experiment only: z is left unwritten
            if (skip_z) return;
            project_window(resident, z_bank.rows, ws, tokens, z.get());
        };
        if (a8_pair && resident_qkv && resident_z) {
            constexpr int slots = ops::protected_a8_correction_slots;
            const auto length = std::size_t(tokens) * qkv_bank.width;
            a8_codes = gpu_workspace<std::int8_t>(length);
            a8_scales = allocate<float>(tokens);
            a8_counts = allocate<int>(tokens);
            a8_columns = allocate<int>(std::size_t(tokens) * slots);
            a8_values = allocate<float>(std::size_t(tokens) * slots);
            a8_rotation = gpu_workspace<Bf16>(resident_qkv->view.signs ? length : 0);
            const ops::ProtectedA8Workspace workspace{a8_codes.get(), a8_scales.get(), a8_counts.get(),
                a8_columns.get(), a8_values.get(), a8_rotation.get(), true};   // the controls read the rotated activations
            const auto started = std::chrono::steady_clock::now();
            if (nine_bits(*resident_qkv) && nine_bits(*resident_z))      // nothing reads the codes
                settle(ops::prepare_bf16_rows(queue, input, resident_qkv->view.signs, tokens, qkv_bank.width, a8_rotation.get()));
            else settle(ops::prepare_protected_a8(queue, input, nullptr, resident_qkv->view.signs, tokens,
                                     qkv_bank.width, workspace));
            if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            qkv = gpu_workspace<Bf16>(std::size_t(tokens) * qkv_bank.rows);
            z = gpu_workspace<Bf16>(std::size_t(tokens) * z_bank.rows);
            project_window(*resident_qkv, qkv_bank.rows, workspace, tokens, qkv.get());
            z_workspace = workspace;
            if ((ooo_mode == 1 || ooo_mode == 2) && tokens >= 128 && !prefixes &&
                ops::gated_delta_chunked_supported(queue, tokens, g.qk_heads, g.v_heads, g.gdn_dim, g.gdn_value_dim) &&
                !ops::gated_delta_decode_supported(queue, tokens, g.qk_heads, g.v_heads, g.gdn_dim, g.gdn_value_dim)) {
                z_deferred = true;
            } else {
                run_z_projection(*resident_z, workspace);
            }
        } else if (a16_pair && resident_qkv && resident_z) {
            if (resident_qkv->gathered || resident_z->gathered) throw std::logic_error("A gathered GDN projection needs the A8 path");
            prepared = gpu_workspace<float>(std::size_t(tokens) * qkv_bank.width);
            qkv = gpu_workspace<Bf16>(std::size_t(tokens) * qkv_bank.rows);
            z = gpu_workspace<Bf16>(std::size_t(tokens) * z_bank.rows);
            using Encoding = shifter_native::ops::PackedRowEncoding;
            const auto encoding = resident_qkv->encoding;
            const bool paired_encoding = encoding == resident_z->encoding &&
                (encoding == Encoding::SQ4 || encoding == Encoding::SQ5 || encoding == Encoding::SQ6 || encoding == Encoding::SQ8);
            planar_chain = tokens <= planar_max_tokens && resident_qkv->has_planar && resident_z->has_planar &&
                resident_qkv->planar.bits == resident_z->planar.bits && resident_qkv->view.signs && mixer_subgroup_supported &&
                qkv_bank.width == 2048 && a_bank.rows == b_bank.rows;
            const bool pair = planar_chain || (paired_encoding && tokens <= 4 && mixer_subgroup_supported && qkv_bank.width % 256 == 0);
            const bool combine_controls = pair && qkv_bank.width == 2048 && a_bank.rows == b_bank.rows;
            if (combine_controls) {
                chained_a_weights = gdn_control_weight(a_bank);
                chained_b_weights = gdn_control_weight(b_bank);
                a_fp32 = allocate<float>(std::size_t(tokens) * a_bank.rows);
                b_fp32 = allocate<float>(std::size_t(tokens) * b_bank.rows);
                controls_done = true;
                chain_inputs = true;
            } else {
                settle(ops::prepare_packed_a16(queue, input, resident_qkv->view.signs, tokens,
                                        qkv_bank.width, prepared.get()));
                if (joined_sq8 && resident_qkv->view.signs) {
                    auto* values = prepared.get();
                    const auto length = std::size_t(tokens) * qkv_bank.width;
                    settle(queue.parallel_for(sycl::range<1>{length}, [=](sycl::id<1> i) {
                        values[i] = bf16_value(bf16_bits(values[i]));
                    }));
                }
                if (pair) {
                    settle(ops::project_packed_pair_a16(queue, resident_qkv->view, resident_z->view, encoding, prepared.get(), tokens,
                        qkv_bank.rows, z_bank.rows, qkv.get(), z.get()));
                } else {
                    auto qkv_ready = ops::project_packed_a16(queue, resident_qkv->view, resident_qkv->encoding,
                        prepared.get(), 0, qkv_bank.rows, tokens, qkv.get());
                    auto z_ready = ops::project_packed_a16(queue, resident_z->view, resident_z->encoding,
                        prepared.get(), 0, z_bank.rows, tokens, z.get());
                    settle(qkv_ready);
                    settle(z_ready);
                }
            }
        } else {
            qkv = linear(input, qkv_bank, tokens, joined_sq8, true);
            z = linear(input, z_bank, tokens, joined_sq8, true);
        }
        if (shared && !controls_done) {
            auto [a_control, b_control] = [&] {
                return gdn_controls(input, a_bank, b_bank, tokens,
                                                           prepared.get(), a8_rotation.get());
            }();
            a_fp32 = std::move(a_control);
            b_fp32 = std::move(b_control);
        } else if (!shared) {
            a = linear(input, a_bank, tokens);
            b = linear(input, b_bank, tokens);
        }
        const auto a_log_name = base + "A_log", bias_name = base + "dt_bias";
        const auto* device_a_log = resident_f32(a_log_name);
        const auto* device_bias = resident_f32(bias_name);
        auto a_log = device_a_log ? allocate<float>(0) : raw<float>(a_log_name, DType::FP32);
        auto bias = device_bias ? allocate<float>(0) : raw<float>(bias_name, DType::FP32);
        const auto& norm_bank = desc(base + "norm.weight");
        const auto* device_gain = resident_bf16(norm_bank);
        auto gain = device_gain ? allocate<Bf16>(0) : raw_bf16(norm_bank);
        const int channels = g.gdn_channels();
        const auto convolution_name = base + "conv1d.weight";
        auto cached_conv = gdn_convolution_weights.find(convolution_name);
        auto conv = allocate<Bf16>(0);
        if (cached_conv == gdn_convolution_weights.end()) {
            const auto& convolution_bank = desc(convolution_name);
            const auto original = raw_bf16(convolution_bank);
            conv = host_input<Bf16>(4 * channels);
            for (int channel = 0; channel < channels; ++channel)
                for (int tap = 0; tap < 4; ++tap)
                    conv[tap * channels + channel] = original[channel * 4 + tap];
            const auto bytes = std::size_t(4 * channels) * sizeof(Bf16);
            if (!convolution_bank.host_resident && bytes <= resident_remaining) {
                auto device = resident_copy(conv, std::size_t(4) * channels);
                cached_conv = gdn_convolution_weights.emplace(convolution_name, std::move(device)).first;
                resident_remaining -= bytes;
            }
        }
        const auto* convolution = cached_conv == gdn_convolution_weights.end() ? conv.get() : cached_conv->second.get();
        const int vwidth = g.v_heads * g.gdn_value_dim, qwidth = g.qk_heads * g.gdn_dim;
        if (!state.conv_history) state.conv_history = zero_state<Bf16>(3 * channels, export_in_memory);
        if (!state.recurrence) {
            // Host-written shared memory only for short prompts of the standalone runner: see zero_state.
            state.recurrence = zero_state<float>(std::size_t(vwidth) * g.gdn_dim, capacity >= 128 || export_in_memory);
        }
        const bool fused_core = !ablating("nofusedgdn") && ops::gated_delta_decode_supported(queue, tokens, g.qk_heads, g.v_heads, g.gdn_dim, g.gdn_value_dim);
        if (prefixes && !prefixes->convolution) {
            prefixes->convolution = allocate_device<Bf16>(std::size_t(tokens) * 3 * channels);
            if (fused_core) {
                prefixes->compact = true;
                prefixes->next = allocate_device<float>(std::size_t(vwidth) * g.gdn_dim);
                prefixes->delta = allocate_device<float>(std::size_t(tokens) * vwidth);
                prefixes->alpha = allocate_device<float>(std::size_t(tokens) * g.v_heads);
                prefixes->key = allocate_device<float>(std::size_t(tokens) * qwidth);
            } else prefixes->recurrence = allocate_device<float>(std::size_t(tokens) * vwidth * g.gdn_dim);
        }
        const bool compact_prefix = prefixes && prefixes->compact && fused_core;
        auto q = gpu_workspace<Bf16>(std::size_t(tokens) * qwidth), k = gpu_workspace<Bf16>(std::size_t(tokens) * qwidth), v = gpu_workspace<Bf16>(std::size_t(tokens) * vwidth);
        auto decay = gpu_workspace<float>(std::size_t(tokens) * g.v_heads), beta = gpu_workspace<float>(std::size_t(tokens) * g.v_heads);
        auto readout = gpu_workspace<Bf16>(std::size_t(tokens) * vwidth), gated = gpu_workspace<Bf16>(std::size_t(tokens) * vwidth);
        const bool chunked_gdn = !prefixes && ops::gated_delta_chunked_supported(queue, tokens, g.qk_heads, g.v_heads, g.gdn_dim, g.gdn_value_dim);
        const auto chunkbytes=chunked_gdn ? ops::gated_delta_chunked_scratch_bytes(tokens,g.qk_heads,g.v_heads):0;
        auto chunk_scratch = gpu_workspace<uint8_t>(chunkbytes);
        auto normalized_q = gpu_workspace<float>(chunked_gdn ? 0 : std::size_t(tokens) * qwidth);
        auto normalized_k = gpu_workspace<float>(chunked_gdn ? 0 : std::size_t(tokens) * qwidth);
        const auto* resident_out = shared && !use_a8_projections && tokens <= 4 ? resident_packed(out_bank) : nullptr;
        // Prefill windows on the A8 path: the output normalization and gate run inside the preparation of the output
        // projection's activations (one kernel instead of two, and the gated rows never reach memory).
        const Packed* fused_out = nullptr;
        if (!prefixes && tokens >= wide_floor() && use_a8_projections && out_bank.packed && !out_bank.host_resident &&
            out_bank.rows % 128 == 0 && out_bank.width == 4096 && g.gdn_value_dim == 128 &&
            out_bank.width == g.v_heads * g.gdn_value_dim) {
            fused_out = resident_packed(out_bank);
            if (fused_out && !(fused_out->view.signs &&
                               ops::prepare_protected_a8_gated_supported(queue, tokens, out_bank.width, fused_out->view.signs)))
                fused_out = nullptr;
        }
        // Plain BF16 output rows: the same kernel writes the normalized and gated rows, unrotated.
        const bool plain_out = !prefixes && !fused_out && tokens >= wide_floor() && !out_bank.packed && wide_rows(out_bank).rows &&
            out_bank.width == 4096 && g.gdn_value_dim == 128 && out_bank.width == g.v_heads * g.gdn_value_dim;
        const bool output_gates = fused_out || plain_out;
        auto out_prepared = allocate<float>(resident_out ? std::size_t(tokens) * out_bank.width : 0);
        auto chained_output = allocate<Bf16>(resident_out ? std::size_t(tokens) * out_bank.rows : 0);
        PendingQueueGuard pending{queue};
        const auto window_start = std::chrono::steady_clock::now();
        if (active_timing && !chain_inputs) active_timing->decode_gdn_inputs_seconds += std::chrono::duration<double>(window_start - gdn_start).count();
        if (prefill_timing && !chain_inputs) prefill_timing->prefill_gdn_inputs_seconds += std::chrono::duration<double>(window_start - gdn_start).count();
        pending.pending = true;
        std::optional<sycl::event> inputs_done;
        std::pair<Buffer<std::int8_t>, Buffer<float>> pending_pair_buffers{allocate<std::int8_t>(0), allocate<float>(0)};
        mark("g.start");
        const bool quantized_pair = chain_inputs && use_fast_experts && std::getenv("SHIFTER_B70_A8_GDN") != nullptr && resident_qkv->encoding == ::shifter_native::ops::PackedRowEncoding::SQ8 &&
            resident_z->encoding == ::shifter_native::ops::PackedRowEncoding::SQ8 && resident_qkv->view.signs && qkv_bank.width % 512 == 0;
        if (quantized_pair) {
            auto pair_codes = allocate<std::int8_t>(std::size_t(tokens) * qkv_bank.width);
            auto pair_scales = allocate<float>(std::size_t(tokens) * qkv_bank.width / ::shifter_native::ops::sycl_backend::a8_block);
            auto quantized = ::shifter_native::ops::sycl_backend::quantize_a8_blocks(queue, input, resident_qkv->view.signs, tokens,
                qkv_bank.width, pair_codes.get(), pair_scales.get(), {}, prepared.get());
            settle(quantized);
            inputs_done = ::shifter_native::ops::sycl_backend::project_sq8_pair_a8(queue, resident_qkv->view, resident_z->view,
                {pair_codes.get(), pair_scales.get()}, tokens, qkv_bank.rows, z_bank.rows, qkv.get(), z.get(), quantized,
                chained_a_weights, chained_b_weights, a_bank.rows, prepared.get(), a_fp32.get(), b_fp32.get());
            if (op_sync().profile) settle(*inputs_done);
            pending_pair_buffers = std::make_pair(std::move(pair_codes), std::move(pair_scales));
        } else if (chain_inputs && planar_chain) {
            // Native low-bit rows streamed in planar form (dp4a on per-token int8 activations); the small a / b
            // controls share the launch and keep reading the rotated FP32 activations. Windows of up to eight
            // tokens run as chunks of four.
            auto pair_codes = allocate<std::int8_t>(std::size_t(tokens) * qkv_bank.width);
            auto pair_scales = allocate<float>(tokens);
            for (int begin = 0; begin < tokens; begin += 4) {
                const int chunk = std::min(4, tokens - begin);
                const auto offset = std::size_t(begin) * qkv_bank.width;
                auto prepared_ready = ops::prepare_quantize_a8(queue, input + offset, resident_qkv->view.signs, chunk,
                    qkv_bank.width, prepared.get() + offset, pair_codes.get() + offset, pair_scales.get() + begin);
                inputs_done = ops::project_planar_pair_a8(queue, resident_qkv->planar, resident_z->planar,
                    pair_codes.get() + offset, pair_scales.get() + begin, chunk, qkv_bank.rows, z_bank.rows,
                    qkv.get() + std::size_t(begin) * qkv_bank.rows, z.get() + std::size_t(begin) * z_bank.rows, prepared_ready,
                    ops::PlanarControls{chained_a_weights, chained_b_weights, a_bank.rows, prepared.get() + offset,
                                        a_fp32.get() + std::size_t(begin) * a_bank.rows,
                                        b_fp32.get() + std::size_t(begin) * a_bank.rows});
                if (op_sync().profile) {
                    settle(prepared_ready);
                    settle(*inputs_done);
                }
            }
            pending_pair_buffers = std::make_pair(std::move(pair_codes), std::move(pair_scales));
        } else if (chain_inputs) {
            auto prepared_ready = ops::prepare_packed_a16(queue, input, resident_qkv->view.signs, tokens,
                                                         qkv_bank.width, prepared.get(), {},
                                                         joined_sq8 && resident_qkv->view.signs);
            if (ablating("DUPPAIR"))
                (void)ops::project_packed_pair_a16(queue, resident_qkv->view, resident_z->view,
                    resident_qkv->encoding, prepared.get(), tokens, qkv_bank.rows, z_bank.rows,
                    qkv.get(), z.get(), prepared_ready, chained_a_weights, chained_b_weights,
                    a_bank.rows, a_fp32.get(), b_fp32.get());
            inputs_done = ops::project_packed_pair_a16(queue, resident_qkv->view, resident_z->view,
                resident_qkv->encoding, prepared.get(), tokens, qkv_bank.rows, z_bank.rows,
                qkv.get(), z.get(), prepared_ready, chained_a_weights, chained_b_weights,
                a_bank.rows, a_fp32.get(), b_fp32.get());
            if (op_sync().profile) {
                settle(prepared_ready);
                settle(*inputs_done);
            }
        }
        if (ablating("DUPGDN")) {
            auto dup_done = gdn_window(queue, {qkv.get(), z.get(), a.get(), b.get(), tokens, g.qk_heads, g.v_heads,
                           g.gdn_dim, g.gdn_value_dim, a_fp32.get(), b_fp32.get()},
                   {convolution, device_a_log ? device_a_log : a_log.get(),
                    device_bias ? device_bias : bias.get(), device_gain ? device_gain : gain.get()},
                   {state.conv_history.get(), state.recurrence.get()},
                   {q.get(), k.get(), v.get(), decay.get(), beta.get(), readout.get(), normalized_q.get(), normalized_k.get(),
                    prefixes ? prefixes->convolution.get() : nullptr, prefixes && !prefixes->compact ? prefixes->recurrence.get() : nullptr,
                    fused_core},
                   g.eps, gated.get(), inputs_done);
            (void)dup_done;
        }
        mark("g.inputs");
        // Diagnostic: SHIFTER_B70_DUMP_GDN=<layer>:<call> with SHIFTER_B70_DUMP_GDN_DIR dumps the recurrence operands (temporary).
        static const char* dump_spec = std::getenv("SHIFTER_B70_DUMP_GDN");
        static int dump_calls = 0;
        bool dump_now = false;
        std::vector<float> dump_state_in;
        if (dump_spec && tokens >= 128) {
            int want_layer = -1, want_call = 0;
            std::sscanf(dump_spec, "%d:%d", &want_layer, &want_call);
            int layer_index = -1;
            if (const auto at = base.find("layers."); at != std::string::npos) layer_index = std::atoi(base.c_str() + at + 7);
            if (layer_index == want_layer && dump_calls++ == want_call) {
                dump_now = true;
                queue.wait_and_throw();
                dump_state_in.resize(std::size_t(vwidth) * g.gdn_dim);
                queue.memcpy(dump_state_in.data(), state.recurrence.get(), dump_state_in.size() * sizeof(float)).wait();
            }
        }
        if (z_deferred && !(chunked_gdn && !fused_core && output_gates)) {   // the output preparation is not fused: z is needed inside the window
            run_z_projection(*resident_z, *z_workspace);
            z_deferred = false;
        }
        const bool on_ooo = (ooo_mode >= 1) && tokens >= 128 && chunked_gdn && !fused_core && output_gates && !prefixes;
        GdnWorkspace gdn_work{q.get(), k.get(), v.get(), decay.get(), beta.get(), readout.get(), normalized_q.get(), normalized_k.get(),
                    prefixes ? prefixes->convolution.get() : nullptr, prefixes && !prefixes->compact ? prefixes->recurrence.get() : nullptr,
                    fused_core, compact_prefix ? prefixes->next.get() : nullptr, compact_prefix ? prefixes->delta.get() : nullptr,
                    compact_prefix ? prefixes->alpha.get() : nullptr, compact_prefix ? prefixes->key.get() : nullptr,
                    chunked_gdn && !fused_core ? chunk_scratch.get() : nullptr, output_gates};
        sycl::event gdn_done;
        if (!on_ooo) {
            gdn_done = gdn_window(queue, {qkv.get(), z.get(), a.get(), b.get(), tokens, g.qk_heads, g.v_heads,
                           g.gdn_dim, g.gdn_value_dim, a_fp32.get(), b_fp32.get()},
                   {convolution, device_a_log ? device_a_log : a_log.get(),
                    device_bias ? device_bias : bias.get(), device_gain ? device_gain : gain.get()},
                   {state.conv_history.get(), state.recurrence.get()},
                   gdn_work, g.eps, gated.get(), inputs_done);
        } else {
            static const bool trace_z = std::getenv("SHIFTER_B70_GDN_Z_TRACE") != nullptr;
            static int traced = 0;
            std::vector<sycl::event> captured;
            auto& skip = ops::submission().skip_dependencies;
            const bool saved_skip = skip;
            sycl::queue& ooo = gdn_ooo_queue();
            // Fork and join with ordinary kernel events (a barrier between the queues keeps the adapter from overlapping later kernels).
            const sycl::event ooo_fork = queue.single_task([] {});
            skip = false;
            const auto run_z_on_ooo = [&] {
                static const char* probe = std::getenv("SHIFTER_B70_GDN_OOO_PROBE");   // diagnostic: an independent copy kernel instead of z
                if (probe) {
                    auto& [sink, sink_words] = gdn_probe_sink;
                    const std::size_t words = std::size_t(tokens) * qkv_bank.rows / 2;   // the qkv rows, as 32-bit words
                    if (sink_words < words) { if (sink) tracked_free(sink, queue); sink = tracked_malloc_device<std::uint32_t>(words, queue); sink_words = words; }
                    const std::uint32_t* source = reinterpret_cast<const std::uint32_t*>(qkv.get());
                    std::uint32_t* target = sink;
                    sycl::event event;
                    if (std::atoi(probe) == 2) event = ops::probe_copy_esimd(ooo, source, target, words, ooo_fork);
                    else event = ooo.submit([&](sycl::handler& h) {
                        h.depends_on(ooo_fork);
                        h.parallel_for(sycl::range<1>{words / 4}, [=](sycl::id<1> i) {
                            const auto v = reinterpret_cast<const sycl::uint4*>(source)[i[0]];
                            reinterpret_cast<sycl::uint4*>(target)[i[0]] = v + sycl::uint4(1u, 1u, 1u, 1u);
                        });
                    });
                    if (op_sync().capture) op_sync().capture->push_back(event);
                    return;
                }
                sycl::queue before = queue;
                queue = ooo;
                const sycl::event* previous_ambient = ops::submission().ambient;
                ops::submission().ambient = &ooo_fork;
                try { run_z_projection(*resident_z, *z_workspace); } catch (...) { ops::submission().ambient = previous_ambient; queue = before; throw; }
                ops::submission().ambient = previous_ambient;
                queue = before;
            };
            if (trace_z) op_sync().capture = &captured;
            if (z_deferred && ooo_mode == 2) run_z_on_ooo();
            const std::function<void()> after_core = (z_deferred && ooo_mode == 1) ? std::function<void()>(run_z_on_ooo) : std::function<void()>();
            try {
                gdn_done = gdn_window(ooo, {qkv.get(), z.get(), a.get(), b.get(), tokens, g.qk_heads, g.v_heads,
                               g.gdn_dim, g.gdn_value_dim, a_fp32.get(), b_fp32.get()},
                       {convolution, device_a_log ? device_a_log : a_log.get(),
                        device_bias ? device_bias : bias.get(), device_gain ? device_gain : gain.get()},
                       {state.conv_history.get(), state.recurrence.get()},
                       gdn_work, g.eps, gated.get(), std::optional<sycl::event>(ooo_fork), after_core);
            } catch (...) { skip = saved_skip; op_sync().capture = nullptr; throw; }
            skip = saved_skip;
            op_sync().capture = nullptr;
            const sycl::event join = ooo.ext_oneapi_submit_barrier();
            queue.submit([&](sycl::handler& h) { h.depends_on(join); h.single_task([] {}); });
            if (trace_z) {
                queue.wait();
                if (traced++ >= 60 && traced < 66) {
                    const auto start = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_start>()); };
                    const auto end = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_end>()); };
                    const double t0 = start(ops::submission().stage_events[0]);
                    std::fprintf(stderr, "ZTRACE tokens %d: S1 %.1f-%.1f S2 %.1f-%.1f S3 %.1f-%.1f us |", tokens,
                        (start(ops::submission().stage_events[0]) - t0) / 1e3, (end(ops::submission().stage_events[0]) - t0) / 1e3,
                        (start(ops::submission().stage_events[2]) - t0) / 1e3, (end(ops::submission().stage_events[2]) - t0) / 1e3,
                        (start(ops::submission().stage_events[3]) - t0) / 1e3, (end(ops::submission().stage_events[3]) - t0) / 1e3);
                    for (const auto& e : captured) std::fprintf(stderr, " Z %.1f-%.1f", (start(e) - t0) / 1e3, (end(e) - t0) / 1e3);
                    std::fprintf(stderr, "\n");
                }
            }
        }
        mark("g.core");
        if (op_sync().profile) settle(gdn_done);
        if (dump_now) {
            gdn_done.wait();
            queue.wait_and_throw();
            const std::string dir = std::getenv("SHIFTER_B70_DUMP_GDN_DIR") ? std::getenv("SHIFTER_B70_DUMP_GDN_DIR") : ".";
            const auto save = [&](const char* name, const void* device, std::size_t bytes) {
                std::vector<char> host(bytes);
                queue.memcpy(host.data(), device, bytes).wait();
                std::FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
                std::fwrite(host.data(), 1, bytes, f);
                std::fclose(f);
            };
            { std::FILE* f = std::fopen((dir + "/state_in.f32").c_str(), "wb"); std::fwrite(dump_state_in.data(), sizeof(float), dump_state_in.size(), f); std::fclose(f); }
            save("state_out.f32", state.recurrence.get(), std::size_t(vwidth) * g.gdn_dim * sizeof(float));
            save("q.bf16", q.get(), std::size_t(tokens) * qwidth * sizeof(Bf16));
            save("k.bf16", k.get(), std::size_t(tokens) * qwidth * sizeof(Bf16));
            save("nq.f32", normalized_q.get(), std::size_t(tokens) * qwidth * sizeof(float));
            save("nk.f32", normalized_k.get(), std::size_t(tokens) * qwidth * sizeof(float));
            save("v.bf16", v.get(), std::size_t(tokens) * vwidth * sizeof(Bf16));
            save("decay.f32", decay.get(), std::size_t(tokens) * g.v_heads * sizeof(float));
            save("beta.f32", beta.get(), std::size_t(tokens) * g.v_heads * sizeof(float));
            save("readout.bf16", readout.get(), std::size_t(tokens) * vwidth * sizeof(Bf16));
            std::FILE* f = std::fopen((dir + "/meta.txt").c_str(), "w");
            std::fprintf(f, "tokens %d qk_heads %d v_heads %d key %d value %d\n", tokens, g.qk_heads, g.v_heads, g.gdn_dim, g.gdn_value_dim);
            std::fclose(f);
            std::fprintf(stderr, "dumped GDN operands to %s\n", dir.c_str());
        }
        if (resident_out && tokens <= 4 && fixed_sq8_rows(resident_out, out_bank.width, out_bank.rows, tokens)) {
            auto planes = gpu_workspace<std::uint8_t>(ops::fixed_activation_plane_bytes(tokens, out_bank.width));
            auto activation_scales = allocate<float>(tokens);
            auto prepared_ready = ops::prepare_fixed_activation(queue, gated.get(), resident_out->view.signs, tokens,
                out_bank.width, planes.get(), activation_scales.get(), gdn_done);
            settle(ops::project_sq8_fixed(queue, fixed_rows(*resident_out, out_bank.rows, chained_output.get(), out_bank.rows),
                planes.get(), activation_scales.get(), tokens, out_bank.width, prepared_ready));
            mark("g.out");
            pending.pending = false;
            if (active_timing) active_timing->decode_gdn_chained_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - window_start).count();
            return chained_output;
        }
        if (resident_out) {
            auto prepared_ready = ops::prepare_packed_a16(queue, gated.get(), resident_out->view.signs,
                tokens, out_bank.width, out_prepared.get(), gdn_done, bool(resident_out->view.signs));
            settle(ops::project_packed_a16(queue, resident_out->view, resident_out->encoding,
                out_prepared.get(), 0, out_bank.rows, tokens, chained_output.get(), prepared_ready));
            mark("g.out");
            pending.pending = false;
            if (active_timing) active_timing->decode_gdn_chained_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - window_start).count();
            return chained_output;
        }
        settle(gdn_done);
        pending.pending = false;
        const auto output_start = std::chrono::steady_clock::now();
        if (active_timing) {
            auto& segment = chain_inputs ? active_timing->decode_gdn_chained_seconds : active_timing->decode_gdn_window_seconds;
            segment += std::chrono::duration<double>(output_start - window_start).count();
        }
        if (prefill_timing) {
            auto& segment = chain_inputs ? prefill_timing->prefill_gdn_chained_seconds : prefill_timing->prefill_gdn_window_seconds;
            segment += std::chrono::duration<double>(output_start - window_start).count();
        }
        auto output = allocate<Bf16>(0);
        if (fused_out) {
            output = gpu_workspace<Bf16>(std::size_t(tokens) * out_bank.rows);
            const ops::GatedGroupNorm group_norm{z.get(), device_gain ? device_gain : gain.get(), g.eps};
            project_a8_rows(readout.get(), *fused_out, 0, out_bank.rows, tokens, output.get(), 1, nullptr, nullptr, nullptr, &group_norm);
        } else if (plain_out) {
            output = gpu_workspace<Bf16>(std::size_t(tokens) * out_bank.rows);
            const ops::GatedGroupNorm group_norm{z.get(), device_gain ? device_gain : gain.get(), g.eps};
            settle(ops::prepare_bf16_rows(queue, readout.get(), nullptr, tokens, out_bank.width, gated.get(), &group_norm));
            project(gated.get(), out_bank, 0, out_bank.rows, output.get(), tokens, out_bank.rows);
        } else output = linear(gated.get(), out_bank, tokens, shared, true);
        mark("g.out");
        const auto output_done = std::chrono::steady_clock::now();
        if (active_timing) active_timing->decode_gdn_output_seconds += std::chrono::duration<double>(output_done - output_start).count();
        if (prefill_timing) prefill_timing->prefill_gdn_output_seconds += std::chrono::duration<double>(output_done - output_start).count();
        return output;
    }

    Buffer<Bf16> attention(const Bf16* input, const std::string& base, LayerState& state,
                           int first, int tokens, std::vector<std::vector<int>>& shortlist,
                           LayerPrefixes* prefixes = nullptr) {
        const auto attention_start = std::chrono::steady_clock::now();
        const auto& q = desc(base + "q_proj.weight");
        const auto& k = desc(base + "k_proj.weight");
        const auto& v = desc(base + "v_proj.weight");
        const auto& out = desc(base + "o_proj.weight");
        const int qwidth = g.attn_heads * g.attn_dim, kvwidth = g.kv_heads * g.attn_dim;
        // The shared channel projection in CUDA/HIP rounds the H512 activation to BF16.
        const bool shared = q.width == 2048 && q.rows == 8192 && k.width == q.width && v.width == q.width &&
            k.rows == 512 && v.rows == k.rows && out.width == qwidth && out.rows == q.width &&
            device_wide_rows(q) && device_wide_rows(k) && device_wide_rows(v) && device_wide_rows(out) && matching_rotation(q, {&k, &v});
        const bool a16_shared = shared && (!use_a8_projections || tokens < matrix_floor());
        const bool a8_shared = shared && use_a8_projections && tokens >= matrix_floor();
        const auto* resident_q = a16_shared || a8_shared ? resident_packed(q) : nullptr;
        const auto* resident_k = a16_shared || a8_shared ? resident_packed(k) : nullptr;
        const auto* resident_v = a16_shared || a8_shared ? resident_packed(v) : nullptr;
        auto qg = allocate<Bf16>(0), key = allocate<Bf16>(0), value = allocate<Bf16>(0);
        // The row preparation kernel is the only reader of the projected query/gate rows, so they can live in pooled device
        // memory; the CPU preparation path (large windows without GPU preparation) reads them on the host.
        const bool gpu_prepare = tokens < 128 || use_gpu_attention_prepare || resident_bf16(desc(base + "q_norm.weight")) ||
                                 resident_bf16(desc(base + "k_norm.weight"));
        if (a8_shared && resident_q && resident_k && resident_v) {
            constexpr int slots = ops::protected_a8_correction_slots;
            const auto length = std::size_t(tokens) * q.width;
            auto codes = gpu_workspace<std::int8_t>(length);
            auto scales = allocate<float>(tokens), values = allocate<float>(std::size_t(tokens) * slots);
            auto counts = allocate<int>(tokens), columns = allocate<int>(std::size_t(tokens) * slots);
            auto rotation = gpu_workspace<Bf16>(resident_q->view.signs ? length : 0);
            const ops::ProtectedA8Workspace workspace{codes.get(), scales.get(), counts.get(),
                columns.get(), values.get(), rotation.get(), nine_bits(*resident_q) || nine_bits(*resident_k) || nine_bits(*resident_v)};
            const auto started = std::chrono::steady_clock::now();
            if (nine_bits(*resident_q) && nine_bits(*resident_k) && nine_bits(*resident_v))
                settle(ops::prepare_bf16_rows(queue, input, resident_q->view.signs, tokens, q.width, rotation.get()));
            else settle(ops::prepare_protected_a8(queue, input, nullptr, resident_q->view.signs, tokens,
                                     q.width, workspace));
            if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            qg = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * q.rows) : allocate<Bf16>(std::size_t(tokens) * q.rows);
            key = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * k.rows) : allocate<Bf16>(std::size_t(tokens) * k.rows);
            value = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * v.rows) : allocate<Bf16>(std::size_t(tokens) * v.rows);
            project_window(*resident_q, q.rows, workspace, tokens, qg.get());
            project_window(*resident_k, k.rows, workspace, tokens, key.get());
            project_window(*resident_v, v.rows, workspace, tokens, value.get());
        } else if (a16_shared && resident_q && resident_k && resident_v && tokens <= 4 &&
                   fixed_sq8_rows(resident_q, q.width, q.rows, tokens) && fixed_sq8_rows(resident_k, k.width, k.rows, tokens) &&
                   fixed_sq8_rows(resident_v, v.width, v.rows, tokens)) {
            qg = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * q.rows) : allocate<Bf16>(std::size_t(tokens) * q.rows);
            key = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * k.rows) : allocate<Bf16>(std::size_t(tokens) * k.rows);
            value = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * v.rows) : allocate<Bf16>(std::size_t(tokens) * v.rows);
            auto planes = gpu_workspace<std::uint8_t>(ops::fixed_activation_plane_bytes(tokens, q.width));
            auto activation_scales = allocate<float>(tokens);
            PendingQueueGuard pending{queue, true};
            auto prepared_ready = ops::prepare_fixed_activation(queue, input, resident_q->view.signs, tokens, q.width,
                                                                planes.get(), activation_scales.get());
            // Query, key and value rows stream in one launch: the 512-row key and value matrices are latency bound on their own.
            settle(ops::project_sq8_fixed(queue, fixed_rows(*resident_q, q.rows, qg.get(), q.rows),
                                          fixed_rows(*resident_k, k.rows, key.get(), k.rows),
                                          fixed_rows(*resident_v, v.rows, value.get(), v.rows),
                                          planes.get(), activation_scales.get(), tokens, q.width, prepared_ready));
            pending.pending = false;
        } else if (a16_shared && resident_q && resident_k && resident_v) {
            const auto length = std::size_t(tokens) * q.width;
            auto prepared = gpu_workspace<float>(length);
            qg = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * q.rows) : allocate<Bf16>(std::size_t(tokens) * q.rows);
            key = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * k.rows) : allocate<Bf16>(std::size_t(tokens) * k.rows);
            value = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * v.rows) : allocate<Bf16>(std::size_t(tokens) * v.rows);
            PendingQueueGuard pending{queue, true};
            auto prepared_ready = ops::prepare_packed_a16(queue, input, resident_q->view.signs, tokens, q.width, prepared.get());
            if (resident_q->view.signs) {
                auto* values = prepared.get();
                prepared_ready = queue.submit([&](sycl::handler& h) {
                    shifter_native::ops::sycl_backend::depends(h, prepared_ready);
                    h.parallel_for(sycl::range<1>{length}, [=](sycl::id<1> i) {
                        values[i] = bf16_value(bf16_bits(values[i]));
                    });
                });
            }
            auto q_ready = ops::project_packed_a16(queue, resident_q->view, resident_q->encoding,
                prepared.get(), 0, q.rows, tokens, qg.get(), prepared_ready);
            auto k_ready = ops::project_packed_a16(queue, resident_k->view, resident_k->encoding,
                prepared.get(), 0, k.rows, tokens, key.get(), prepared_ready);
            auto v_ready = ops::project_packed_a16(queue, resident_v->view, resident_v->encoding,
                prepared.get(), 0, v.rows, tokens, value.get(), prepared_ready);
            settle(q_ready);
            settle(k_ready);
            settle(v_ready);
            pending.pending = false;
        } else {
            qg = linear(input, q, tokens, shared);
            key = linear(input, k, tokens, shared);
            value = linear(input, v, tokens, shared);
        }
        mark("a.inputs");
        const auto prepare_start = std::chrono::steady_clock::now();
        if (active_timing) active_timing->decode_full_inputs_seconds += std::chrono::duration<double>(prepare_start - attention_start).count();
        if (prefill_timing) prefill_timing->prefill_full_inputs_seconds += std::chrono::duration<double>(prepare_start - attention_start).count();
        auto query = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * qwidth) : allocate<Bf16>(std::size_t(tokens) * qwidth);
        auto gate = gpu_prepare ? gpu_workspace<Bf16>(std::size_t(tokens) * qwidth) : allocate<Bf16>(std::size_t(tokens) * qwidth);
        const auto& q_gain_bank = desc(base + "q_norm.weight");
        const auto& k_gain_bank = desc(base + "k_norm.weight");
        const auto* q_gain_device = resident_bf16(q_gain_bank);
        const auto* k_gain_device = resident_bf16(k_gain_bank);
        const auto q_gain_host = q_gain_device ? allocate<Bf16>(0) : raw_bf16(q_gain_bank);
        const auto k_gain_host = k_gain_device ? allocate<Bf16>(0) : raw_bf16(k_gain_bank);
        struct GainRef { const Bf16* device; const Bf16* host; const Bf16* get() const { return device ? device : host; } };
        const GainRef q_gain{q_gain_device, q_gain_host.get()}, k_gain{k_gain_device, k_gain_host.get()};
        const bool gpu_rows = tokens < 128 || use_gpu_attention_prepare || q_gain_device || k_gain_device;
        const bool chunk_table = gpu_rows && tokens >= 128 && g.rotary > 0;
        for (int row = 0; row < tokens && !chunk_table; ++row) {
            const int position = first + row;
            if (position && g.rotary > 0 && attention_rotary_factors.size() < 65536) {
                auto [entry, inserted] = attention_rotary_factors.try_emplace(position);
                if (inserted) {
                    entry->second.resize(std::size_t(g.rotary / 2) * 2);
                    rotary_factors(position, 1, entry->second.data());
                }
            }
        }
        const auto& cached_factors = std::as_const(attention_rotary_factors);
        // The host path below reads the gains on the CPU, so device-resident gains need the GPU preparation kernel.
        bool gate_in_place = false;
        if (gpu_rows) {
            auto factors = allocate_pinned<float>(chunk_table ? 0 : std::size_t(tokens) * g.rotary);
            if (chunk_table && (!rotary_chunk.factors || rotary_chunk.first != first || rotary_chunk.tokens != tokens)) {
                auto table = allocate_pinned<float>(std::size_t(tokens) * g.rotary);
                rotary_factors(first, tokens, table.get());
                rotary_chunk.first = first; rotary_chunk.tokens = tokens;
                rotary_chunk.factors = std::move(table);
            }
            const float* factor_table = chunk_table ? rotary_chunk.factors.get() : factors.get();
            for (int row = 0; row < tokens && !chunk_table; ++row) {
                const int position = first + row;
                if (!position) continue;
                const auto found = cached_factors.find(position);
                if (found != cached_factors.end())
                    std::copy(found->second.begin(), found->second.end(), factors.get() + std::size_t(row) * g.rotary);
                else rotary_factors(position, 1, factors.get() + std::size_t(row) * g.rotary);
            }
            // Prefill windows read the gate half of the projection in place (the fast attention kernels take a row pitch); the
            // other attention paths get a dense copy on demand (ensure_dense_gate below).
            gate_in_place = tokens >= 128 && use_protected_kv && std::getenv("SHIFTER_B70_NO_GATE_ALIAS") == nullptr;
            settle(prepare_attention_rows(queue, qg.get(), key.get(), q_gain.get(), k_gain.get(), factor_table,
                tokens, first, g.attn_heads, g.kv_heads, g.attn_dim, g.rotary, g.eps, query.get(), gate_in_place ? nullptr : gate.get()));
        } else {
        if (!media.positions.empty()) throw std::logic_error("a prompt with images needs the attention preparation on the GPU");
        sync_queue();
        const auto normalize_rows = [&](int begin, int end) {
          for (int row = begin; row < end; ++row) {
            const int position = first + row;
            std::span<const float> factors;
            if (const auto found = cached_factors.find(position); found != cached_factors.end())
                factors = found->second;
            for (int head = 0; head < g.attn_heads; ++head) {
                const auto offset = std::size_t(row) * qwidth + head * g.attn_dim;
                std::copy_n(qg.get() + 2 * offset, g.attn_dim, query.get() + offset);
                std::copy_n(qg.get() + 2 * offset + g.attn_dim, g.attn_dim, gate.get() + offset);
            }
            normalize_attention_rotary(query.get() + std::size_t(row) * qwidth, q_gain.get(),
                                       g.attn_heads, g.attn_dim, g.rotary, position, g.theta, g.eps, factors);
            normalize_attention_rotary(key.get() + std::size_t(row) * kvwidth, k_gain.get(),
                                       g.kv_heads, g.attn_dim, g.rotary, position, g.theta, g.eps, factors);
          }
        };
        if (tokens >= 128) {
            constexpr int workers = 4;
            std::array<std::jthread, workers - 1> threads;
            for (int i = 1; i < workers; ++i)
                threads[i - 1] = std::jthread(normalize_rows, tokens * i / workers, tokens * (i + 1) / workers);
            normalize_rows(0, tokens / workers);
            for (auto& thread : threads) thread.join();
        } else normalize_rows(0, tokens);
        }
        mark("a.prepare");
        if (!use_protected_kv) {
            if (!state.key) state.key = allocate<Bf16>(std::size_t(capacity) * kvwidth);
            if (!state.value) state.value = allocate<Bf16>(std::size_t(capacity) * kvwidth);
        }
        int stride = 0;
        auto selected = allocate<int>(0);
        bool device_shortlist = false;
        bool shortlist_blocks = false;   // the rows list block numbers (stride in entries of blocks), see qsa_chunk_on_device
        if (export_dir || capacity / g.compression > g.selection_budget / g.compression) {
            // Prefill windows of any size (including the short tail of a prompt) run the whole index on the device; the host index
            // costs ~25 ms per token at 260K context. Decode and verification windows keep the host index.
            if (use_gpu_qsa_index && (tokens >= 128 || prefill_timing) && !prefixes && !shortlist_observed &&
                qsa_gpu_supported(qsa_geometry())) {
                // Prefill chunks run the whole index (block pooling, scores, top-k) on the device.
                // The sparse XMX kernel reads the compact block-number rows (the other consumers need positions).
                static const bool no_block_rows = std::getenv("SHIFTER_B70_NO_BLOCK_SHORTLIST") != nullptr;
                bool* blocks_request = nullptr;
                if (!no_block_rows && use_protected_kv && !ablating("attend") && !ablating("refattn") &&
                    attend_sparse_xmx_blocks_supported(queue, tokens, g.attn_heads, g.kv_heads, g.attn_dim,
                                                       qsa_selected_stride_blocks(qsa_geometry())))
                    blocks_request = &shortlist_blocks;
                selected = qsa_chunk_on_device(state, base, input, tokens, first, stride, blocks_request);
                device_shortlist = true;
            } else {
                if (!media.positions.empty()) throw std::logic_error("a prompt with images needs the sparse index on the GPU");
                mirror_index(state);
                if (!state.index)
                    state.index.emplace(g.index_dim, g.index_heads, g.compression,
                                        g.selection_budget, g.rotary, g.theta, g.eps);
                auto projected = linear(input, base + "indexer.index_qk_proj.weight", tokens);
                auto q_index_gain = raw_bf16(desc(base + "indexer.q_layernorm.weight"));
                auto k_index_gain = raw_bf16(desc(base + "indexer.k_layernorm.weight"));
                const auto index_stride = std::size_t(g.index_dim) * (g.index_heads + 1);
                sync_queue();
                for (int row = 0; row < tokens; ++row)
                {
                    shortlist[row] = state.index->advance(
                        {projected.get() + row * index_stride, index_stride},
                        {k_index_gain.get(), std::size_t(g.index_dim)}, {q_index_gain.get(), std::size_t(g.index_dim)});
                    if (prefixes) prefixes->index.push_back(*state.index);
                }
                state.index_position = -1;  // a device copy, if any, is behind the host index now
            }
        }
        if (!device_shortlist) {
            for (const auto& row : shortlist) stride = std::max(stride, int(row.size()));
            if (stride)
                for (int row = 0; row < tokens && shortlist[row].empty(); ++row)
                    stride = std::max(stride, first + row + 1);
            selected = host_input<int>(std::size_t(tokens) * stride);
            if (stride) {
                std::fill_n(selected.get(), std::size_t(tokens) * stride, -1);
                for (int row = 0; row < tokens; ++row) {
                    auto* dst = selected.get() + std::size_t(row) * stride;
                    if (shortlist[row].empty()) {
                        std::iota(dst, dst + first + row + 1, 0);
                    } else {
                        std::copy(shortlist[row].begin(), shortlist[row].end(), dst);
                    }
                }
            }
        }
        auto output = gpu_workspace<Bf16>(std::size_t(tokens) * qwidth);
        const auto attend_start = std::chrono::steady_clock::now();
        if (active_timing) active_timing->decode_full_prepare_seconds += std::chrono::duration<double>(attend_start - prepare_start).count();
        if (prefill_timing) prefill_timing->prefill_full_prepare_seconds += std::chrono::duration<double>(attend_start - prepare_start).count();
        AttentionWindow attention_input{query.get(), key.get(), value.get(), gate.get(), selected.get(),
                                        tokens, first, stride, g.attn_heads, g.kv_heads, g.attn_dim};
        attention_input.selected_blocks = shortlist_blocks;
        // The fast prefill kernels read the gate in place from the interleaved query/gate projection; every other consumer gets
        // the dense copy that the row preparation skipped.
        AttentionWindow fast_input = attention_input;
        if (gate_in_place) { fast_input.gate = qg.get() + g.attn_dim; fast_input.gate_pitch = 2 * g.attn_dim; }
        bool gate_dense = !gate_in_place;
        const auto ensure_dense_gate = [&] {
            if (gate_dense) return;
            settle(copy_attention_gate(queue, qg.get(), gate.get(), tokens, g.attn_heads, g.attn_dim));
            gate_dense = true;
        };
        if (use_protected_kv && use_matrix_attention && first == 0 &&
            tokens >= 128 && tokens <= 2048 && tokens % 16 == 0 && stride == 0 && g.attn_dim == 256 && mixer_subgroup_supported) {
            ensure_dense_gate();
            PendingQueueGuard pending{queue, true};
            auto encoded = ops::append_protected_vector_kv(queue, key.get(), value.get(), tokens,
                                                                 g.kv_heads, first, protected_cache(state));
            settle(b70_xmx_probe::run(queue, attention_input, {key.get(), value.get(), tokens}, output.get(), {}, 0x1p-4f));
            settle(encoded);
            pending.pending = false;
        } else if (use_protected_kv && first == 0 && !active_prefixes && stride == 0 && xmx_fresh_attention &&
                   attend_fresh_xmx_supported(queue, tokens, g.attn_heads, g.kv_heads, g.attn_dim)) {
            // Prefill window of a fresh sequence: flash-style causal attention on the matrix units over the unquantized
            // K/V of the window (the protected cache is still populated for later windows and decode).
            PendingQueueGuard pending{queue, true};
            auto encoded = ops::append_protected_vector_kv(queue, key.get(), value.get(), tokens,
                                                            g.kv_heads, first, protected_cache(state));
            auto scratch = gpu_workspace<Bf16>(attend_fresh_scratch_elements(tokens));
            settle(attend_fresh_xmx(queue, query.get(), key.get(), value.get(), fast_input.gate, tokens, scratch.get(), output.get(), {},
                                    fast_input.gate_pitch ? fast_input.gate_pitch : g.attn_dim));
            settle(encoded);
            pending.pending = false;
        } else if (protected_fresh_prefill(use_protected_kv, allow_fresh_prefill, bool(active_prefixes),
                                    first, tokens, stride != 0, shared)) {
            // Match the HIP fresh-prefill policy: populate the protected cache,
            // but attend to the unquantized K/V of this initial dense window.
            ensure_dense_gate();
            auto fresh_key = allocate_device<Bf16>(std::size_t(tokens) * kvwidth);
            auto fresh_value = allocate_device<Bf16>(std::size_t(tokens) * kvwidth);
            PendingQueueGuard pending{queue, true};
            auto encoded = ops::append_protected_vector_kv(queue, key.get(), value.get(), tokens,
                                                            g.kv_heads, first, protected_cache(state));
            auto attended = attend_window(queue, attention_input,
                {fresh_key.get(), fresh_value.get(), tokens}, output.get());
            settle(attended);
            settle(encoded);
            pending.pending = false;
        } else if (use_protected_kv) {
            const auto rows = std::size_t(tokens) * g.attn_heads;
            auto codes = rows <= 64 ? allocate<std::int8_t>(rows * g.attn_dim)
                                    : allocate_device<std::int8_t>(rows * g.attn_dim);
            auto scales = rows <= 64 ? allocate<float>(rows) : allocate_device<float>(rows);
            auto residuals = rows <= 64 ? allocate<float>(rows) : allocate_device<float>(rows);
            auto peaks = rows <= 64 ? allocate<int>(rows) : allocate_device<int>(rows);
            PendingQueueGuard pending{queue, true};
            if (ablating("attend")) {
            } else if (device_shortlist && stride != 0 && !ablating("refattn") && attend_sparse_xmx_supported(queue, attention_input)) {
                settle(attend_sparse_xmx(queue, fast_input, protected_cache(state),
                    {codes.get(), scales.get(), peaks.get(), residuals.get()}, output.get()));
            } else {
                ensure_dense_gate();
                settle(attend_protected_window(queue, attention_input, protected_cache(state),
                    {codes.get(), scales.get(), peaks.get(), residuals.get()}, output.get(), {}, ablating("refattn")));
            }
            pending.pending = false;
        } else {
            ensure_dense_gate();
            settle(attend_window(queue, attention_input, {state.key.get(), state.value.get(), capacity}, output.get()));
        }
        mark("a.attend");
        const auto output_start = std::chrono::steady_clock::now();
        if (active_timing) active_timing->decode_full_attend_seconds += std::chrono::duration<double>(output_start - attend_start).count();
        if (prefill_timing) prefill_timing->prefill_full_attend_seconds += std::chrono::duration<double>(output_start - attend_start).count();
        auto projected = [&] {
            return linear(output.get(), out, tokens, shared, true);
        }();
        const auto output_done = std::chrono::steady_clock::now();
        if (active_timing) active_timing->decode_full_output_seconds += std::chrono::duration<double>(output_done - output_start).count();
        if (prefill_timing) prefill_timing->prefill_full_output_seconds += std::chrono::duration<double>(output_done - output_start).count();
        return projected;
    }

    void cache_attention(const Bf16* input, const std::string& base, LayerState& state, int first, int tokens) {
        if (!input || first < 0 || tokens <= 0 || tokens > capacity || first > capacity - tokens)
            throw std::invalid_argument("Invalid Qwen4 attention cache window");
        const auto& q = desc(base + "q_proj.weight");
        const auto& k = desc(base + "k_proj.weight");
        const auto& v = desc(base + "v_proj.weight");
        const auto& out = desc(base + "o_proj.weight");
        const int qwidth = g.attn_heads * g.attn_dim, kvwidth = g.kv_heads * g.attn_dim;
        const bool shared = q.width == 2048 && q.rows == 8192 && k.width == q.width && v.width == q.width &&
            k.rows == 512 && v.rows == k.rows && out.width == qwidth && out.rows == q.width &&
            device_wide_rows(q) && device_wide_rows(k) && device_wide_rows(v) && device_wide_rows(out) && matching_rotation(q, {&k, &v});
        auto key = linear(input, k, tokens, shared);
        auto value = linear(input, v, tokens, shared);
        auto k_gain = raw_bf16(desc(base + "k_norm.weight"));
        for (int row = 0; row < tokens; ++row)
            normalize_attention_rotary(key.get() + std::size_t(row) * kvwidth, k_gain.get(),
                                       g.kv_heads, g.attn_dim, g.rotary, first + row, g.theta, g.eps);
        if (!use_protected_kv) {
            if (!state.key) state.key = allocate<Bf16>(std::size_t(capacity) * kvwidth);
            if (!state.value) state.value = allocate<Bf16>(std::size_t(capacity) * kvwidth);
        }
        if (capacity / g.compression > g.selection_budget / g.compression) {
            mirror_index(state);
            if (!state.index)
                state.index.emplace(g.index_dim, g.index_heads, g.compression,
                                    g.selection_budget, g.rotary, g.theta, g.eps);
            auto projected = linear(input, base + "indexer.index_qk_proj.weight", tokens);
            auto q_index_gain = raw_bf16(desc(base + "indexer.q_layernorm.weight"));
            auto k_index_gain = raw_bf16(desc(base + "indexer.k_layernorm.weight"));
            const auto stride = std::size_t(g.index_dim) * (g.index_heads + 1);
            sync_queue();
            for (int row = 0; row < tokens; ++row)
                state.index->advance({projected.get() + row * stride, stride},
                    {k_index_gain.get(), std::size_t(g.index_dim)}, {q_index_gain.get(), std::size_t(g.index_dim)});
            state.index_position = -1;
        }
        if (use_protected_kv) {
            settle(ops::append_protected_vector_kv(queue, key.get(), value.get(), tokens, g.kv_heads, first,
                                            protected_cache(state)));
        } else {
            const auto offset = std::size_t(first) * kvwidth, count = std::size_t(tokens) * kvwidth;
            auto key_done = queue.copy(key.get(), state.key.get() + offset, count);
            auto value_done = queue.copy(value.get(), state.value.get() + offset, count);
            settle(key_done);
            settle(value_done);
        }
    }

    const int* active_route_info = nullptr;  // set by experts() while its routed projections are submitted

    void project_experts(const Bf16* input, const std::string& name, std::span<const int> experts,
                         const int* path_slots, const int* expert_ids, int paths, int rows_per_expert, Bf16* output,
                         bool broadcast = false, int input_repeat = 1, const ops::ProtectedA8Input* reused_a8 = nullptr,
                         bool fused_swiglu = false, const float* reused_a16 = nullptr,
                         const sycl::event& reused_a16_ready = {}) {
        const auto& bank = desc(name);
        if (use_a8_projections && paths > g.paths && bank.width % 512 == 0 && rows_per_expert % 16 == 0) {
            require_row_major(bank);
            const auto staging_start = std::chrono::steady_clock::now();
            if (const auto* resident = resident_packed(bank)) {
                const std::int8_t* prepared = nullptr;
                const auto bytes = std::size_t(bank.rows) * bank.width;
                auto found = prepacked_experts.find(bank.name);
                if (found == prepacked_experts.end() && allow_prepacked_experts && bytes <= resident_remaining &&
                    bank.rows % rows_per_expert == 0 && bytes <= std::size_t(std::numeric_limits<int>::max())) {
                    Buffer<std::int8_t> data(tracked_malloc_device<std::int8_t>(bytes, queue), Release<std::int8_t>{&queue});
                    if (!data) throw_bad_alloc(__LINE__);
                    settle(ops::repack_protected_a8_xmx(queue, resident->view, resident->encoding, 0,
                        rows_per_expert, data.get(), {}, bank.rows / rows_per_expert));
                    found = prepacked_experts.emplace(bank.name, std::move(data)).first;
                    resident_remaining -= bytes;
                }
                if (found != prepacked_experts.end()) prepared = found->second.get();
                if (prefill_timing) prefill_timing->prefill_expert_staging_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - staging_start).count();
                const auto project_start = std::chrono::steady_clock::now();
                project_grouped_experts_a8(input, *resident, experts, path_slots, paths, rows_per_expert, output, true, prepared, input_repeat, reused_a8);
                if (prefill_timing) prefill_timing->prefill_expert_project_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - project_start).count();
                return;
            }
            auto staged = packed(bank, 0, rows_per_expert, experts);
            if (prefill_timing) prefill_timing->prefill_expert_staging_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - staging_start).count();
            const auto project_start = std::chrono::steady_clock::now();
            project_grouped_experts_a8(input, staged, experts, path_slots, paths, rows_per_expert, output, false, nullptr, input_repeat, reused_a8);
            if (prefill_timing) prefill_timing->prefill_expert_project_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - project_start).count();
            return;
        }
        const auto* resident = resident_packed(bank);
        if (use_lane_decode && use_fast_experts && !use_a8_projections && resident && paths % 8 == 0 && !ablating("nolanes") && !lane_store &&
            ops::expert_lanes_decode_supported(resident->encoding, bank.width, rows_per_expert, paths) &&
            (fused_swiglu ? ((broadcast && paths == 8 && input_repeat == 1) || (!broadcast && input_repeat == 8 && !reused_a8))
                          : (!broadcast && input_repeat == 1))) {
            if (const auto* lanes = moe_lanes(bank, *resident, rows_per_expert)) {
                const int input_rows = fused_swiglu ? paths / 8 : paths;
                auto codes = allocate<std::int8_t>(std::size_t(input_rows) * bank.width);
                auto scales = allocate<float>(std::size_t(input_rows) * (bank.width / ops::a8_block));
                PendingQueueGuard lane_pending{queue, true};
                const auto quantized = ops::quantize_a8_blocks(queue, input, resident->view.signs, input_rows,
                                                               bank.width, codes.get(), scales.get());
                if (op_sync().profile) settle(quantized);
                if (fused_swiglu)
                    settle(ops::expert_gate_up_lanes(queue, lanes->packed.get(), lanes->table.get(), resident->view.scales,
                                                     {codes.get(), scales.get()}, input_rows, expert_ids, paths, output, quantized));
                else
                    settle(ops::expert_down_lanes(queue, resident->encoding, lanes->packed.get(), lanes->table.get(),
                                                  resident->view.scales, {codes.get(), scales.get()}, expert_ids, paths, output, quantized));
                lane_pending.pending = false;
                return;
            }
        }
        if (resident) require_row_major(bank);   // everything below reads the row-major codes
        if (use_fast_experts && fused_swiglu && !use_a8_projections && resident &&
            ops::expert_gate_up_siq300_supported(resident->view, resident->encoding, rows_per_expert, paths, queue)) {
            const int input_rows = broadcast ? 1 : paths / input_repeat;
            auto codes = allocate<std::int8_t>(std::size_t(input_rows) * bank.width);
            auto scales = allocate<float>(std::size_t(input_rows) * (bank.width / ops::a8_block));
            PendingQueueGuard fast_pending{queue, true};
            const auto quantized = ops::quantize_a8_blocks(queue, input, resident->view.signs, input_rows,
                                                           bank.width, codes.get(), scales.get());
            if (op_sync().profile) settle(quantized);
            if (ablating("NOOP")) {  // pipeline cost of a trivial kernel: N empty one-item kernels per call
                static const int noops = std::getenv("SHIFTER_B70_NOOPS") ? std::atoi(std::getenv("SHIFTER_B70_NOOPS")) : 1;
                for (int i = 0; i < noops; ++i) settle(queue.single_task([] {}));
            }
            if (ablating("DUPGU")) settle(ops::expert_gate_up_siq300(queue, resident->view, {codes.get(), scales.get()}, expert_ids, paths,
                                       rows_per_expert, input_repeat, broadcast, output, quantized));
            if (!ablating("gateup"))
            settle(ops::expert_gate_up_siq300(queue, resident->view, {codes.get(), scales.get()}, expert_ids, paths,
                                       rows_per_expert, input_repeat, broadcast, output, quantized, active_route_info));
            fast_pending.pending = false;
            return;
        }
        if (use_fast_experts && !fused_swiglu && !use_a8_projections && resident && !broadcast && input_repeat == 1 &&
            ops::expert_down_supported(resident->view, resident->encoding, rows_per_expert, paths, queue)) {
            auto codes = allocate<std::int8_t>(std::size_t(paths) * bank.width);
            auto scales = allocate<float>(std::size_t(paths) * (bank.width / ops::a8_block));
            const auto quantized = ops::quantize_a8_blocks(queue, input, resident->view.signs, paths,
                                                           bank.width, codes.get(), scales.get());
            if (op_sync().profile) settle(quantized);
            if (ablating("DUPDN")) settle(ops::expert_down(queue, resident->view, resident->encoding, {codes.get(), scales.get()},
                                    expert_ids, paths, rows_per_expert, output, quantized));
            if (!ablating("down"))
            settle(ops::expert_down(queue, resident->view, resident->encoding, {codes.get(), scales.get()},
                                    expert_ids, paths, rows_per_expert, output, quantized, active_route_info));
            if (std::getenv("SHIFTER_B70_CHECK_FAST")) {
                auto reference = allocate<Bf16>(std::size_t(paths) * rows_per_expert);
                use_fast_experts = false;
                project_experts(input, name, experts, path_slots, expert_ids, paths, rows_per_expert, reference.get(),
                                broadcast, input_repeat, reused_a8, fused_swiglu, reused_a16, reused_a16_ready);
                use_fast_experts = true;
                queue.wait_and_throw();
                double err = 0, ref2 = 0, worst = 0;
                const std::size_t count = std::size_t(paths) * rows_per_expert;
                for (std::size_t i = 0; i < count; ++i) {
                    const double a = bf16_value(output[i]), b = bf16_value(reference[i]);
                    err += (a - b) * (a - b); ref2 += b * b; worst = std::max(worst, std::abs(a - b));
                }
                std::fprintf(stderr, "check down %s paths=%d rel_rms=%.4g worst=%.4g ref_rms=%.4g\n", name.c_str(), paths,
                             std::sqrt(err / std::max(ref2, 1e-30)), worst, std::sqrt(ref2 / count));
            }
            return;
        }
        std::optional<Packed> staged;
        if (!resident) staged.emplace(packed(bank, 0, rows_per_expert, experts));
        const auto& weights = resident ? *resident : *staged;
        const int* routes = resident ? expert_ids : path_slots;
        if (input_repeat <= 0 || paths % input_repeat || (broadcast && input_repeat != 1))
            throw std::invalid_argument("Invalid expert activation sharing");
        const int input_rows = broadcast ? 1 : paths / input_repeat;
        auto activation = allocate<float>(reused_a16 ? 0 : std::size_t(input_rows) * bank.width);
        const auto* prepared = reused_a16 ? reused_a16 : activation.get();
        PendingQueueGuard activation_pending{queue, true};
        const auto prepared_ready = reused_a16 ? reused_a16_ready :
            ops::prepare_packed_a16(queue, input, weights.view.signs, input_rows, bank.width, activation.get());
        const int path_tile = std::max(input_repeat, (4096 / input_repeat) * input_repeat);
        const int output_rows = fused_swiglu ? rows_per_expert / 2 : rows_per_expert;
        for (int first = 0; first < paths; first += path_tile) {
            const int count = std::min(path_tile, paths - first);
            settle(ops::project_packed_a16(queue, weights.view, weights.encoding,
                prepared + std::size_t(broadcast ? 0 : first / input_repeat) * bank.width, 0, rows_per_expert,
                count, output + std::size_t(first) * output_rows, prepared_ready, routes + first,
                rows_per_expert, broadcast, 0, input_repeat, fused_swiglu));
        }
        activation_pending.pending = false;
    }

    // Routed experts of a prefill window run as one device-side pipeline (see moe_prefill.h): the router's
    // assignments are sorted into 32-row expert tiles, the A8 rows are gathered into that order and the SIQ
    // weights are decoded in SLM while the matrix engine multiplies them. No host synchronisation is needed.
    bool use_fused_moe_prefill = std::getenv("SHIFTER_B70_NO_FUSED_MOE") == nullptr;
    std::map<std::string, Buffer<std::uint32_t>> moe_tables;
    // Lane-layout copies of the expert banks for the ESIMD GEMM (see moe_prefill_esimd.cpp), built on first use.
    // D67: with the lane store (set_lane_store) `packed` / `scales` borrow the resident gate (or down) bank itself and `up_packed` /
    // `up_scales` the resident up bank: the routed GEMMs read the experts' only copy, nothing is repacked per prompt.
    // D72: `sources` (device, [expert * parts + part]) says where each expert's lane blocks and scales are; the GEMMs then need no
    // contiguous bank, so resident slots and staged misses are read in place.
    struct MoeLanes { Buffer<std::uint32_t> packed, table; const std::uint16_t* scales = nullptr; const std::uint32_t* up_packed = nullptr;
                      const std::uint16_t* up_scales = nullptr; const ops::LaneSource* sources = nullptr; int parts = 1; };
    // SHIFTER_B70_LANE_FORMULA=1: address the experts as one contiguous bank (the layout of D67), for A/B runs.
    static const ops::LaneSource* lane_sources(const MoeLanes* lanes) {
        static const bool formula = std::getenv("SHIFTER_B70_LANE_FORMULA") != nullptr;
        return formula || !lanes ? nullptr : lanes->sources;
    }
    // A per-layer repack also gathers the bank's scales; the GEMMs read them through the view.
    static ops::PackedRowView lane_view(ops::PackedRowView view, const MoeLanes* lanes) {
        if (lanes && lanes->scales) view.scales = lanes->scales;
        return view;
    }
    std::map<std::string, MoeLanes> moe_lane_banks;
    static constexpr int lanes_only_capacity = 65536;
    bool lanes_only_default = false;   // set by the timing and scoring entry points that prefill with A8 projections
    std::set<std::string> row_major_released;   // expert banks that only keep their lane layout resident
    void require_row_major(const Bank& bank) const {
        if (row_major_released.count(bank.name))
            throw std::runtime_error("expert bank " + bank.name + " only has its lane layout resident (SHIFTER_B70_LANES_ONLY or a long context); "
                                     "this window needs the legacy row-major kernels (set SHIFTER_B70_KEEP_ROW_MAJOR=1 to keep both copies)");
    }
    bool use_moe_lanes = std::getenv("SHIFTER_B70_NO_MOE_LANES") == nullptr;
    const char* moe_lane_banks_env = std::getenv("SHIFTER_B70_MOE_LANE_BANKS");   // debugging: "gate" or "down" only
    const bool moe_lanes_verify = std::getenv("SHIFTER_B70_LANES_VERIFY") != nullptr;

    bool fused_moe_possible(const std::string& base, int tokens) {
        // Every A8 window can use the lane pipeline: the legacy per-expert staging path of short windows needs the row-major
        // bank (and a prepacked copy per layer), which does not fit next to the lane copies and is gone with LANES_ONLY.
        static const int fused_min_tokens = std::getenv("SHIFTER_B70_FUSED_MOE_MIN") ? std::atoi(std::getenv("SHIFTER_B70_FUSED_MOE_MIN")) : 1;
        if (!use_fused_moe_prefill || !use_a8_projections || tokens < fused_min_tokens || !mixer_subgroup_supported) return false;
        const auto& gate_bank = desc(base + "experts.gate_up_proj");
        const auto& down_bank = desc(base + "experts.down_proj");
        const int mid = g.intermediate;
        if (!gate_bank.packed || !down_bank.packed || mid != 512 || gate_bank.width != g.width || down_bank.width != mid ||
            gate_bank.rows != g.experts * 2 * mid || down_bank.rows != g.experts * g.width || gate_bank.host_resident ||
            down_bank.host_resident)
            return false;
        // The A8 fallback can read a single resident bank in row-major form.
        // Reserve room for both banks before selecting the paired lane path.
        const auto down_bytes = resident_weights.contains(down_bank.name)
            ? std::optional<std::size_t>{0} : resident_bank_bytes(down_bank, resident_remaining);
        if (!down_bytes) return false;
        const auto* gate = resident_packed(gate_bank, *down_bytes);
        if (!gate) return false;
        const auto* down = resident_packed(down_bank);
        if (gate && down && down->encoding == shifter_native::ops::PackedRowEncoding::SQ4 &&
            std::getenv("SHIFTER_B70_SQ3_PREFILL") && use_moe_lanes &&
            ops::moe_gemm_lanes_supported(gate->view, gate->encoding, 2 * mid) &&
            ops::moe_gemm_lanes_supported(down->view, down->encoding, g.width)) {
            if (!moe_lanes(gate_bank, *gate, 2 * mid) || !moe_lanes(down_bank, *down, g.width))
                throw std::runtime_error("SQ3 lane allocation failed");
            return true;
        }
        // The engine's lane store serves every format of the lane GEMMs; the other modes also have the older GEMM of some formats.
        const auto ready = [&](const Packed* bank, int rows) {
            return bank && ((external && use_moe_lanes && ops::moe_gemm_lanes_supported(bank->view, bank->encoding, rows)) ||
                            ops::moe_gemm_supported(bank->view, bank->encoding, rows, queue));
        };
        return ready(gate, 2 * mid) && ready(down, g.width);
    }

    const std::uint32_t* moe_table(const Bank& bank, const Packed& weights) {
        auto found = moe_tables.find(bank.name);
        if (found == moe_tables.end()) {
            Buffer<std::uint32_t> table(tracked_malloc_device<std::uint32_t>(ops::moe_table_words(weights.encoding), queue),
                                        Release<std::uint32_t>{&queue});
            if (!table) throw_bad_alloc(__LINE__);
            settle(ops::moe_build_table(queue, weights.view, weights.encoding, table.get()));
            if (std::getenv("SHIFTER_B70_BOOK_STATS")) {
                const int enc = int(weights.encoding);
                const int n1 = enc == 12 ? 1024 : enc == 14 ? 4096 : 512, n2 = enc == 17 ? 1024 : 0;
                std::vector<std::int8_t> b1(n1), b2(n2 ? n2 : 1);
                queue.memcpy(b1.data(), weights.view.first_book, n1).wait();
                if (n2) queue.memcpy(b2.data(), weights.view.second_book, n2).wait();
                int lo = 127, hi = -128, zeros = 0, negatives = 0, lo2 = 127, hi2 = -128, neg2 = 0, zero2 = 0;
                for (auto v : b1) { lo = std::min<int>(lo, v); hi = std::max<int>(hi, v); zeros += v == 0; negatives += v < 0; }
                for (int i = 0; i < n2; ++i) { lo2 = std::min<int>(lo2, b2[i]); hi2 = std::max<int>(hi2, b2[i]); neg2 += b2[i] < 0; zero2 += b2[i] == 0; }
                std::fprintf(stderr, "book stats %s enc %d: first [%d,%d] zeros %d/%d neg %d; second [%d,%d] zeros %d/%d neg %d\n", bank.name.c_str(), enc, lo, hi, zeros, n1, negatives, lo2, hi2, zero2, n2, neg2);
            }
            found = moe_tables.emplace(bank.name, std::move(table)).first;
        }
        return found->second.get();
    }

    // D50 prototype: SHIFTER_B70_JIT_MISSES=M rebuilds each layer's lane bank from its row-major bank just before
    // use, and copies M experts per bank from pinned host memory one layer ahead on a second queue, as the
    // in-process path will for RAM misses. The copied bytes land in a scratch bank so the output stays exact.
    struct JitLanes {
        MoeLanes lanes{Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{nullptr}), Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{nullptr})};
        std::int64_t words{};
        std::string owner;
        void* host{};
        void* bank[2]{};
        std::size_t bytes{};
        int next{};
    };
    int jit_misses = std::getenv("SHIFTER_B70_JIT_MISSES") ? std::atoi(std::getenv("SHIFTER_B70_JIT_MISSES")) : -1;
    std::map<std::string, Buffer<std::uint32_t>> jit_tables;
    std::array<JitLanes, 2> jit_kind;
    std::optional<sycl::queue> jit_copy;
    // SHIFTER_B70_EXTERNAL_TRACE=1: marker kernels and profiled events (perturbs the timing); =2: host-side marks only.
    const int external_trace_level = std::getenv("SHIFTER_B70_EXTERNAL_TRACE") ? std::atoi(std::getenv("SHIFTER_B70_EXTERNAL_TRACE")) : 0;
    // 3: main-queue markers only (barrier wait, repack end) - no kernels or profiling on the copy queue.
    const bool external_trace = external_trace_level == 1, main_trace = external_trace_level == 1 || external_trace_level == 3,
               host_trace = external_trace_level == 2;
    static double event_done(const sycl::event& event) {
        return event.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete ? 1.0 : 0.0;
    }
    void ensure_copy_queue() {
        if (jit_copy) return;
        sycl::property_list properties{sycl::property::queue::in_order{}};
        if (external_trace) properties = sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
        jit_copy.emplace(queue.get_context(), queue.get_device(), properties);
    }
    std::map<std::string, sycl::event> jit_uploads;
    double jit_wait_seconds = 0;
    // SHIFTER_B70_JIT_RAW=1: the banks stay in checkpoint layout (as the store holds them) and each layer's lane bank
    // is repacked from a per-expert source table. The first SHIFTER_B70_JIT_USE_MISSES experts of a bank are read from the
    // miss bank its upload filled (real bytes from pinned host memory); the rest of the M uploaded experts are filler.
    bool jit_raw = std::getenv("SHIFTER_B70_JIT_RAW") != nullptr;
    const int jit_use = std::getenv("SHIFTER_B70_JIT_USE_MISSES") ? std::atoi(std::getenv("SHIFTER_B70_JIT_USE_MISSES")) : 0;
    struct RawBank {
        struct Part { std::uint8_t* codes; std::uint8_t* scales; };
        std::vector<Part> parts;
        std::size_t stride{}, codes_bytes{}, scales_bytes{};   // per part and expert
        int rows_per_part{};
        void* host{};                                          // the first jit_use experts of every part: codes, then scales
        Buffer<ops::LaneSource> sources{nullptr, Release<ops::LaneSource>{nullptr}};
        int parity{};
    };
    std::map<std::string, RawBank> jit_raw_banks;
    void* jit_filler{};
    std::size_t jit_filler_bytes{};
    std::array<sycl::event, 2> jit_repacked[2];
    std::pair<std::uint32_t*, std::size_t> gdn_probe_sink{};   // SHIFTER_B70_GDN_OOO_PROBE
    std::size_t jit_scale_rows[2] = {};
    Buffer<std::uint16_t> jit_scales[2]{Buffer<std::uint16_t>(nullptr, Release<std::uint16_t>{nullptr}), Buffer<std::uint16_t>(nullptr, Release<std::uint16_t>{nullptr})};

    static int jit_layer_of(const std::string& name) {
        const auto at = name.find("layers.") + 7;
        return std::stoi(name.substr(at, name.find('.', at) - at));
    }

    RawBank& jit_raw_bank(const Bank& bank) {
        auto found = jit_raw_banks.find(bank.name);
        if (found != jit_raw_banks.end()) return found->second;
        RawBank raw;
        const auto& codes = bank.fields.at(bank.fields.contains("q") ? "q" : "fields");
        const auto& scales = bank.fields.at("co");
        if (codes.segments.size() != scales.segments.size()) throw std::runtime_error("raw expert bank parts disagree");
        const int parts = int(codes.segments.size());
        raw.stride = codes.segments[0][2];
        raw.rows_per_part = int(codes.segments[0][1] / g.experts);
        raw.codes_bytes = std::size_t(raw.rows_per_part) * raw.stride;
        raw.scales_bytes = std::size_t(raw.rows_per_part) * 2;
        raw.parity = jit_layer_of(bank.name) & 1;
        constexpr std::size_t chunk = 64ull << 20;
        auto* staging = static_cast<std::byte*>(tracked_malloc_host(chunk, queue));
        if (!staging) throw_bad_alloc(__LINE__);
        const auto load = [&](std::size_t offset, std::size_t bytes) {
            auto* device = static_cast<std::uint8_t*>(tracked_malloc_device(bytes, queue));
            if (!device) throw_bad_alloc(__LINE__);
            for (std::size_t done = 0; done < bytes; done += chunk) {
                const auto n = std::min(chunk, bytes - done);
                file.read_exact(offset + done, std::span(staging, n));
                queue.memcpy(device + done, staging, n).wait();
            }
            return device;
        };
        for (int k = 0; k < parts; ++k) {
            if (codes.segments[k][2] != raw.stride || scales.segments[k][2] != 2) throw std::runtime_error("unexpected raw expert part");
            raw.parts.push_back({load(codes.segments[k][0], raw.codes_bytes * g.experts), load(scales.segments[k][0], raw.scales_bytes * g.experts)});
        }
        tracked_free(staging, queue);
        const std::size_t use = std::size_t(std::max(0, jit_use));
        if (use) {
            raw.host = tracked_malloc_host(use * parts * (raw.codes_bytes + raw.scales_bytes), queue);
            auto* at = static_cast<std::uint8_t*>(raw.host);
            for (int k = 0; k < parts; ++k) { queue.memcpy(at, raw.parts[k].codes, use * raw.codes_bytes).wait(); at += use * raw.codes_bytes; }
            for (int k = 0; k < parts; ++k) { queue.memcpy(at, raw.parts[k].scales, use * raw.scales_bytes).wait(); at += use * raw.scales_bytes; }
        }
        return jit_raw_banks.emplace(bank.name, std::move(raw)).first->second;
    }

    // The miss bank of one kind and parity: per part the codes of jit_misses experts, then per part their scales.
    void* jit_miss_bank(int kind, int parity) { return jit_kind[kind].bank[parity]; }

    void jit_raw_issue(const std::string& name, int kind) {
        if (jit_misses <= 0 || jit_uploads.contains(name) || !banks.contains(name)) return;
        auto& raw = jit_raw_bank(desc(name));
        auto& j = jit_kind[kind];
        const int parts = int(raw.parts.size());
        const std::size_t misses = std::size_t(jit_misses), use = std::min<std::size_t>(misses, std::max(0, jit_use));
        // Size the bank once for the largest layer of this kind: the source tables keep its addresses.
        std::size_t need = 0;
        for (int layer = 0;; ++layer) {
            const auto other = jit_layer_name(name, layer - jit_layer_of(name));
            if (!banks.contains(other)) break;
            const auto& bank = desc(other);
            const auto& codes = bank.fields.at(bank.fields.contains("q") ? "q" : "fields");
            const auto rows = codes.segments[0][1] / g.experts;
            need = std::max(need, misses * codes.segments.size() * rows * (codes.segments[0][2] + 2));
        }
        if (!j.bank[0]) {
            queue.wait();
            if (jit_copy) jit_copy->wait();
            for (auto& b : j.bank) { if (b) tracked_free(b, queue); b = tracked_malloc_device(need, queue); if (!b) throw_bad_alloc(__LINE__); }
            j.bytes = need;
            if (!jit_copy) jit_copy.emplace(queue.get_context(), queue.get_device(), sycl::property::queue::in_order{});
        }
        const std::size_t filler = misses * std::max(raw.codes_bytes, raw.scales_bytes);
        if (jit_filler_bytes < filler) {
            if (jit_filler) tracked_free(jit_filler, queue);
            jit_filler = tracked_malloc_host(filler, queue);
            std::memset(jit_filler, 0x5a, filler);
            jit_filler_bytes = filler;
        }
        auto* bank = static_cast<std::uint8_t*>(j.bank[raw.parity]);
        const auto* host = static_cast<const std::uint8_t*>(raw.host);
        const auto after = jit_repacked[kind][raw.parity];
        sycl::event last;
        const auto copy = [&](std::uint8_t* to, const void* from, std::size_t bytes) {
            if (!bytes) return;
            last = jit_copy->submit([&](sycl::handler& h) { h.depends_on(after); h.memcpy(to, from, bytes); });
        };
        for (int k = 0; k < parts; ++k) {
            copy(bank, host + k * use * raw.codes_bytes, use * raw.codes_bytes);
            copy(bank + use * raw.codes_bytes, jit_filler, (misses - use) * raw.codes_bytes);
            bank += misses * raw.codes_bytes;
        }
        for (int k = 0; k < parts; ++k) {
            copy(bank, host + parts * use * raw.codes_bytes + k * use * raw.scales_bytes, use * raw.scales_bytes);
            copy(bank + use * raw.scales_bytes, jit_filler, (misses - use) * raw.scales_bytes);
            bank += misses * raw.scales_bytes;
        }
        jit_uploads[name] = last;
    }

    const MoeLanes* jit_raw_lanes(const Bank& bank, const Packed& weights, int rows_per_expert) {
        const int kind = bank.name.find("gate_up") != std::string::npos ? 0 : 1;
        auto& j = jit_kind[kind];
        if (j.owner == bank.name) return &j.lanes;
        auto& raw = jit_raw_bank(bank);
        const int parts = int(raw.parts.size());
        // The checkpoint-layout copy replaces the resident row-major codes.
        if (weights.codes) {
            const_cast<Packed&>(weights).codes.reset();
            const_cast<Packed&>(weights).groups.reset();
            row_major_released.insert(bank.name);
        }
        const auto words = ops::moe_lane_packed_words(weights.encoding, bank.width, bank.rows);
        if (words > j.words) {
            j.lanes.packed = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(std::size_t(words), queue), Release<std::uint32_t>{&queue});
            if (!j.lanes.packed) throw_bad_alloc(__LINE__);
            j.words = words;
        }
        if (!jit_scales[kind] || true) {
            if (jit_scale_rows[kind] < std::size_t(bank.rows)) {
                jit_scales[kind] = Buffer<std::uint16_t>(tracked_malloc_device<std::uint16_t>(bank.rows, queue), Release<std::uint16_t>{&queue});
                jit_scale_rows[kind] = bank.rows;
            }
        }
        auto& table = jit_tables[bank.name];
        if (!table) {
            table = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(ops::moe_lane_table_words(weights.encoding), queue), Release<std::uint32_t>{&queue});
            settle(ops::moe_build_lane_table(queue, weights.view, weights.encoding, table.get()));
        }
        Release<std::uint32_t> borrowed{&queue};
        borrowed.borrowed = true;
        j.lanes.table = Buffer<std::uint32_t>(table.get(), borrowed);
        j.lanes.scales = jit_scales[kind].get();
        if (jit_misses > 0) {
            jit_raw_issue(bank.name, kind);
            const auto pending = jit_uploads.find(bank.name);
            queue.ext_oneapi_submit_barrier({pending->second});
            jit_uploads.erase(pending);
        }
        if (!raw.sources) {
            // Missed experts read the miss bank of this layer's parity; the rest read the resident checkpoint copy.
            if (jit_misses > 0 && !j.bank[raw.parity]) throw std::logic_error("miss bank not allocated");
            const std::size_t misses = std::size_t(std::max(0, jit_misses)), use = std::min<std::size_t>(misses, std::max(0, jit_use));
            std::vector<ops::LaneSource> table_host(std::size_t(g.experts) * parts);
            auto* miss = static_cast<std::uint8_t*>(jit_misses > 0 ? j.bank[raw.parity] : nullptr);
            for (int e = 0; e < g.experts; ++e)
                for (int k = 0; k < parts; ++k) {
                    auto& entry = table_host[std::size_t(e) * parts + k];
                    if (std::size_t(e) < use) {
                        entry.codes = std::uint64_t(miss + k * misses * raw.codes_bytes + e * raw.codes_bytes);
                        entry.scales = std::uint64_t(miss + parts * misses * raw.codes_bytes + k * misses * raw.scales_bytes + e * raw.scales_bytes);
                    } else {
                        entry.codes = std::uint64_t(raw.parts[k].codes + std::size_t(e) * raw.codes_bytes);
                        entry.scales = std::uint64_t(raw.parts[k].scales + std::size_t(e) * raw.scales_bytes);
                    }
                }
            raw.sources = Buffer<ops::LaneSource>(tracked_malloc_device<ops::LaneSource>(table_host.size(), queue), Release<ops::LaneSource>{&queue});
            queue.memcpy(raw.sources.get(), table_host.data(), table_host.size() * sizeof(ops::LaneSource)).wait();
        }
        if (jit_misses > 0) jit_raw_issue(jit_layer_name(bank.name, 1), kind);
        jit_repacked[kind][raw.parity] = ops::moe_repack_lanes_sources(queue, weights.encoding, bank.width, g.experts, rows_per_expert, parts,
            raw.stride, raw.sources.get(), weights.view.first_book, j.lanes.packed.get(), jit_scales[kind].get());
        settle(jit_repacked[kind][raw.parity]);
        j.owner = bank.name;
        return &j.lanes;
    }

    static std::string jit_layer_name(const std::string& name, int delta) {
        const auto at = name.find("layers.");
        if (at == std::string::npos) return {};
        const auto first = at + 7, end = name.find('.', first);
        const int layer = std::stoi(name.substr(first, end - first)) + delta;
        return name.substr(0, first) + std::to_string(layer) + name.substr(end);
    }

    void jit_issue(const std::string& name, int kind) {
        if (jit_misses <= 0 || jit_uploads.contains(name) || !banks.contains(name)) return;
        auto& j = jit_kind[kind];
        if (!j.host) {
            const auto& bank = desc(name);
            std::size_t per_expert = 0;
            for (const char* key : {"q", "fields", "r"})
                if (const auto it = bank.fields.find(key); it != bank.fields.end()) per_expert += it->second.bytes / g.experts;
            j.bytes = per_expert * std::size_t(jit_misses);
            j.host = tracked_malloc_host(j.bytes, queue);
            std::memset(j.host, 0x5a, j.bytes);
            for (auto& b : j.bank) b = tracked_malloc_device(j.bytes, queue);
            if (!jit_copy) jit_copy.emplace(queue.get_context(), queue.get_device(), sycl::property::queue::in_order{});
        }
        j.next ^= 1;
        jit_uploads[name] = jit_copy->memcpy(j.bank[j.next], j.host, j.bytes);
    }

    const MoeLanes* jit_lanes(const Bank& bank, const Packed& weights) {
        const int kind = bank.name.find("gate_up") != std::string::npos ? 0 : 1;
        auto& j = jit_kind[kind];
        if (j.owner == bank.name) return &j.lanes;
        const auto words = ops::moe_lane_packed_words(weights.encoding, bank.width, bank.rows);
        if (words > j.words) {
            j.lanes.packed = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(std::size_t(words), queue), Release<std::uint32_t>{&queue});
            if (!j.lanes.packed) throw_bad_alloc(__LINE__);
            j.words = words;
        }
        auto& table = jit_tables[bank.name];
        if (!table) {
            table = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(ops::moe_lane_table_words(weights.encoding), queue), Release<std::uint32_t>{&queue});
            settle(ops::moe_build_lane_table(queue, weights.view, weights.encoding, table.get()));
        }
        Release<std::uint32_t> borrowed{&queue};
        borrowed.borrowed = true;
        j.lanes.table = Buffer<std::uint32_t>(table.get(), borrowed);
        if (jit_misses > 0) {
            jit_issue(bank.name, kind);
            const auto pending = jit_uploads.find(bank.name);
            if (std::getenv("SHIFTER_B70_JIT_WAIT_TIMING")) {
                const auto start = std::chrono::steady_clock::now();
                pending->second.wait();
                jit_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            } else {
                queue.ext_oneapi_submit_barrier({pending->second});
            }
            jit_uploads.erase(pending);
            jit_issue(jit_layer_name(bank.name, 1), kind);
        }
        settle(ops::moe_repack_lanes(queue, weights.view, weights.encoding, bank.rows, j.lanes.packed.get()));
        j.owner = bank.name;
        if (kind == 1 && jit_misses > 0 && bank.name == jit_layer_name(bank.name, 0) && !banks.contains(jit_layer_name(bank.name, 1)) &&
            std::getenv("SHIFTER_B70_JIT_WAIT_TIMING")) {
            std::fprintf(stderr, "jit upload waits %.3f s\n", jit_wait_seconds);
            jit_wait_seconds = 0;
        }
        return &j.lanes;
    }

    // ---- D50: routed experts from an external owner (the Intel engine's store) -------------------------------
    // Every prompt asks the owner where each expert part is. Device sources are read in place. Host sources (RAM blocks)
    // and file-only experts are copied into a miss bank one layer ahead on the copy queue, one span per expert when its
    // parts sit together in one block. Both expert banks of a layer share that upload.
public:
    std::shared_ptr<ExternalWeights> external;
    std::uint64_t external_copied_bytes = 0, external_miss_bytes = 0, external_file_bytes = 0;
private:
    struct ExternalPart { std::uint64_t codes_offset, scales_offset, codes_bytes, scales_bytes; };
    struct ExternalLayer {
        std::array<std::vector<ops::LaneSource>, 2> host;
        std::array<Buffer<ops::LaneSource>, 2> table{Buffer<ops::LaneSource>(nullptr, Release<ops::LaneSource>{nullptr}),
                                                     Buffer<ops::LaneSource>(nullptr, Release<ops::LaneSource>{nullptr})};
        std::array<ops::LaneSource*, 2> pinned{};   // the tables' pinned mirror: a copy from pageable memory blocks the host
        // D72 A3 (lane slot layer): the entries ([expert * parts + part]) to convert (staged misses, row-major device copies), their
        // offsets in the kind's lane miss bank, and the table of their row-major sources the conversion reads
        std::array<std::vector<std::size_t>, 2> convert;
        std::array<std::vector<std::uint64_t>, 2> convert_at;
        std::array<std::uint64_t, 2> convert_bytes{}, convert_rows{};
        std::array<std::vector<ops::LaneSource>, 2> convert_host;
        std::array<Buffer<ops::LaneSource>, 2> convert_table{Buffer<ops::LaneSource>(nullptr, Release<ops::LaneSource>{nullptr}),
                                                             Buffer<ops::LaneSource>(nullptr, Release<ops::LaneSource>{nullptr})};
        std::array<ops::LaneSource*, 2> convert_pinned{};
        sycl::event uploaded;
        bool issued = false, waited = false;
    };
    std::vector<ExternalLayer> external_layers;
    // D67 lane store: where the layer's resident expert banks are ([kind: gate_up, down][part]: codes and scales of expert 0, device)
    struct LaneStoreLayer { std::uint64_t codes[2][2]{}, scales[2][2]{}; bool ready = false; };
    bool lane_store = false;
    std::vector<LaneStoreLayer> lane_store_layers;
    std::vector<std::array<Buffer<ops::LaneSource>, 2>> lane_store_tables;   // D72: per layer and kind, [expert * parts + part]
    const LaneStoreLayer& lane_store_layer(int layer) {
        auto& entry = lane_store_layers.at(layer);
        if (entry.ready) return entry;
        const auto base = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        const std::array<const Bank*, 2> kinds{&desc(base + "gate_up_proj"), &desc(base + "down_proj")};
        for (int k = 0; k < 2; ++k) {
            const auto parts = external_parts(*kinds[k]);
            for (std::size_t q = 0; q < parts.size() && q < 2; ++q) {
                const auto& part = parts[q];
                // every expert of the part is in the device store, one after the other
                const auto first = expert_source(layer, part.codes_offset, part.codes_bytes, 0);
                const auto last = expert_source(layer, part.codes_offset, part.codes_bytes, g.experts - 1);
                const auto sfirst = expert_source(layer, part.scales_offset, part.scales_bytes, 0);
                const auto slast = expert_source(layer, part.scales_offset, part.scales_bytes, g.experts - 1);
                if (!first.device || !sfirst.device || last.device != first.device + std::uint64_t(g.experts - 1) * part.codes_bytes ||
                    slast.device != sfirst.device + std::uint64_t(g.experts - 1) * part.scales_bytes)
                    throw std::runtime_error("lane store: the experts of layer " + std::to_string(layer) + " are not resident one after the other");
                entry.codes[k][q] = first.device;
                entry.scales[k][q] = sfirst.device;
            }
            // D72: the per-expert table of the kind (every expert one after the other here; a capped card's slots are not)
            const int count = int(std::min<std::size_t>(parts.size(), 2));
            std::vector<ops::LaneSource> host(std::size_t(g.experts) * count);
            for (int e = 0; e < g.experts; ++e)
                for (int q = 0; q < count; ++q)
                    host[std::size_t(e) * count + q] = {entry.codes[k][q] + std::uint64_t(e) * parts[q].codes_bytes,
                                                        entry.scales[k][q] + std::uint64_t(e) * parts[q].scales_bytes};
            auto table = Buffer<ops::LaneSource>(tracked_malloc_device<ops::LaneSource>(host.size(), queue), Release<ops::LaneSource>{&queue});
            if (!table) throw_bad_alloc(__LINE__);
            queue.memcpy(table.get(), host.data(), host.size() * sizeof(ops::LaneSource)).wait();
            lane_store_tables.at(layer)[k] = std::move(table);
        }
        entry.ready = true;
        return entry;
    }
    ops::LaneSource* external_tables = nullptr;       // pinned host memory for every layer's tables of the prompt
    std::size_t external_tables_capacity = 0;
    // The weight copies of the layers ahead land in rotating banks: a layer's copy may start once the repack that read its bank
    // (`banks` layers earlier) has finished, so more banks let the copy chain run further ahead of the compute and absorb the
    // layers whose copies or compute are longer than average. Measured at 8,192 tokens (16 GiB / 8 GiB replay): 2 banks 8,329
    // tok/s, 3 banks 8,390, 4 banks 8,561 (a bank is the largest layer's misses, about 260 MB, kept between prompts).
    static int external_bank_count() {
        static const int count = [] { const char* v = std::getenv("SHIFTER_B70_BANKS"); return std::clamp(v ? std::atoi(v) : 4, 2, 8); }();
        return count;
    }
    std::vector<void*> external_bank;
    std::size_t external_bank_bytes = 0;
    std::vector<sycl::event> external_repacked;
    void* external_staging = nullptr;
    std::size_t external_staging_bytes = 0;
    // D72 A3: the kinds' converted misses of the current layer (lane layout) and their scales; the compute queue orders the reuse
    std::array<MoeLanes, 2> slot_lanes{MoeLanes{Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{nullptr}), Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{nullptr})},
                                       MoeLanes{Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{nullptr}), Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{nullptr})}};
    std::array<std::string, 2> slot_owner;
    std::array<void*, 2> lane_miss_bank{};
    std::array<std::uint16_t*, 2> lane_miss_scales{};
    std::array<std::uint64_t, 2> lane_miss_bytes{}, lane_miss_scale_rows{}, convert_rows_need{};

    // Rows of one part of one expert (gate or up of gate_up, or the whole down).
    std::uint64_t part_rows(const Bank& bank) {
        return std::uint64_t(bank.fields.at(bank.fields.contains("q") ? "q" : "fields").segments[0][1]) / g.experts;
    }
    std::vector<ExternalPart> external_parts(const Bank& bank) {
        const auto& codes = bank.fields.at(bank.fields.contains("q") ? "q" : "fields");
        const auto& scales = bank.fields.at("co");
        if (codes.segments.size() != scales.segments.size()) throw std::runtime_error("external expert parts disagree");
        std::vector<ExternalPart> parts;
        for (std::size_t k = 0; k < codes.segments.size(); ++k) {
            const auto rows = codes.segments[k][1] / g.experts;
            parts.push_back({codes.segments[k][0], scales.segments[k][0], rows * codes.segments[k][2], rows * 2});
        }
        return parts;
    }

    struct ExternalCopy { std::uint64_t host, bytes, file; std::size_t at; };
    struct ExternalPointer { int kind; std::size_t entry; bool scales; std::size_t copy; std::uint64_t offset; };
    struct ExternalPlan { std::vector<ExternalCopy> copies; std::vector<ExternalPointer> relocations; std::size_t bytes = 0; };

    // Plan every layer before the prompt, so the miss banks are sized once and never move under a queued repack.
    void external_begin_prompt() {
        external_layers.clear();
        slot_owner = {};   // the per-expert tables are the prompt's
        if (lane_store) {            // D67: every expert is resident in the lane layout; nothing is planned, copied or repacked
            for (int layer = first_layer; layer < stop_layer; ++layer) lane_store_layer(layer);   // the tables, once
            return;
        }
        external_layers.resize(g.layers.size());
        external_plans.assign(g.layers.size(), {});
        convert_rows_need = {};
        std::size_t need = 0;
        for (int layer = first_layer; layer < stop_layer; ++layer) {
            external_plans[layer] = external_plan(layer);
            need = std::max(need, external_plans[layer].bytes);
        }
        std::size_t entries = 0;
        std::array<std::uint64_t, 2> convert_need{};
        for (const auto& state : external_layers) {
            entries += state.host[0].size() + state.host[1].size() + state.convert_host[0].size() + state.convert_host[1].size();
            for (int k = 0; k < 2; ++k) convert_need[k] = std::max(convert_need[k], state.convert_bytes[k]);
        }
        for (int k = 0; k < 2; ++k) {
            const auto rows = std::max<std::uint64_t>(std::max<std::uint64_t>(convert_rows_need[k], 1), 1);
            if (convert_need[k] > lane_miss_bytes[k] || !lane_miss_bank[k] || rows > lane_miss_scale_rows[k]) {
                queue.wait();
                if (lane_miss_bank[k]) tracked_free(lane_miss_bank[k], queue);
                if (lane_miss_scales[k]) tracked_free(lane_miss_scales[k], queue);
                lane_miss_bytes[k] = std::max<std::uint64_t>({convert_need[k], lane_miss_bytes[k], 1u << 20});
                lane_miss_scale_rows[k] = std::max(rows, lane_miss_scale_rows[k]);
                lane_miss_bank[k] = tracked_malloc_device(lane_miss_bytes[k], queue);
                lane_miss_scales[k] = tracked_malloc_device<std::uint16_t>(lane_miss_scale_rows[k], queue);
                if (!lane_miss_bank[k] || !lane_miss_scales[k]) throw_bad_alloc(__LINE__);
            }
        }
        if (entries > external_tables_capacity) {
            queue.wait();
            if (jit_copy) jit_copy->wait();
            if (external_tables) tracked_free(external_tables, queue);
            external_tables = static_cast<ops::LaneSource*>(tracked_malloc_host(entries * sizeof(ops::LaneSource), queue));
            if (!external_tables) throw_bad_alloc(__LINE__);
            external_tables_capacity = entries;
        }
        entries = 0;
        for (auto& state : external_layers)
            for (int k = 0; k < 2; ++k) {
                state.pinned[k] = external_tables + entries; entries += state.host[k].size();
                state.convert_pinned[k] = external_tables + entries; entries += state.convert_host[k].size();
            }
        if (need > external_bank_bytes || int(external_bank.size()) != external_bank_count()) {
            queue.wait();
            if (jit_copy) jit_copy->wait();
            for (auto* bank : external_bank) if (bank) tracked_free(bank, queue);
            external_bank.assign(external_bank_count(), nullptr);
            external_repacked.assign(external_bank_count(), sycl::event{});
            // A prompt without a miss (every expert resident) needs no bank; a token one keeps the buffers valid (a zero-byte
            // allocation returns null, which is what a failed one returns).
            const std::size_t bank_bytes = std::max({need, external_bank_bytes, std::size_t(1) << 20});
            for (auto& bank : external_bank) { bank = tracked_malloc_device(bank_bytes, queue); if (!bank) throw_bad_alloc(__LINE__); }
            external_bank_bytes = bank_bytes;
        }
        // The first two layers' copies start now, ahead of the host-side embedding and the first layers' compute: the copy chain
        // is the long pole of a prompt with misses, and nothing else needs the banks yet.
        if (ScratchPool::poison) {   // see ScratchPool: nothing may read a bank before its copy landed
            ensure_copy_queue();
            for (auto* bank : external_bank) jit_copy->memset(bank, 0xA5, external_bank_bytes);
        }
        for (int bank = 0; bank < external_bank_count(); ++bank) external_issue(first_layer + bank);   // every bank is free
    }
    std::vector<ExternalPlan> external_plans;
    std::chrono::steady_clock::time_point trace_origin = std::chrono::steady_clock::now();
    std::vector<std::array<double, 3>> host_marks;   // layer, kind, ms since the prompt began
    void host_mark(int layer, int kind) {
        if (host_trace) host_marks.push_back({double(layer), double(kind),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trace_origin).count()});
    }
    // Trace points in the compute clock domain (SHIFTER_B70_EXTERNAL_TRACE): tiny kernels bracket the copy batches and the barrier.
    // kinds: 10 copy gate opened, 11 copy batch done, 12 main queue arrives at the barrier, 13 barrier released,
    //        14 gate_up repack, 15 down repack
    struct TracePoint { int layer, kind; sycl::event event; };
    std::vector<TracePoint> trace_points;
    void trace_point(int layer, int kind, sycl::event event) {
        if (kind >= 12 ? main_trace : external_trace) trace_points.push_back({layer, kind, std::move(event)});
    }
    double external_issue_seconds = 0;
public:
    double issue_seconds() const { return external_issue_seconds; }
    std::vector<std::array<double, 3>> take_host_marks() { auto marks = std::move(host_marks); host_marks.clear(); return marks; }
    // After the queue drained: layer, kind, start, end (us on the device clock).
    std::vector<std::array<double, 4>> take_trace() {
        std::vector<std::array<double, 4>> rows;
        for (auto& point : trace_points)
            rows.push_back({double(point.layer), double(point.kind),
                            double(point.event.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3,
                            double(point.event.get_profiling_info<sycl::info::event_profiling::command_end>()) / 1e3});
        trace_points.clear();
        return rows;
    }
    void reset_issue_seconds() { external_issue_seconds = 0; }
private:

    // Where one expert's part is for the prefill: inside an imported slab when the store keeps it resident there (no copy),
    // else the store's slot or RAM block.
    ExternalWeights::Source expert_source(int layer, std::uint64_t part_offset, std::uint64_t bytes, int expert) const {
        if (const auto* device = external->device_range(part_offset + std::uint64_t(expert) * bytes, bytes))
            return {std::uint64_t(device), 0};
        return external->expert_source(layer, part_offset, expert);
    }

    ExternalPlan external_plan(int layer) {
        auto& state = external_layers[layer];
        const auto base = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        const std::array<const Bank*, 2> kinds{&desc(base + "gate_up_proj"), &desc(base + "down_proj")};
        const std::array<std::vector<ExternalPart>, 2> parts{external_parts(*kinds[0]), external_parts(*kinds[1])};
        ExternalPlan plan;
        std::size_t cursor = 0;
        for (int k = 0; k < 2; ++k) state.host[k].assign(std::size_t(g.experts) * parts[k].size(), {});
        struct Item { int kind; std::size_t entry; bool scales; std::uint64_t file_offset, bytes; ExternalWeights::Source source; };
        std::vector<Item> items;
        for (int e = 0; e < g.experts; ++e) {
            items.clear();
            for (int k = 0; k < 2; ++k)
                for (std::size_t q = 0; q < parts[k].size(); ++q) {
                    const auto& part = parts[k][q];
                    const auto entry = std::size_t(e) * parts[k].size() + q;
                    items.push_back({k, entry, false, part.codes_offset + std::uint64_t(e) * part.codes_bytes, part.codes_bytes,
                                     expert_source(layer, part.codes_offset, part.codes_bytes, e)});
                    items.push_back({k, entry, true, part.scales_offset + std::uint64_t(e) * part.scales_bytes, part.scales_bytes,
                                     expert_source(layer, part.scales_offset, part.scales_bytes, e)});
                }
            std::uint64_t low = ~0ull, high = 0, sum = 0;
            for (const auto& item : items) {
                if (item.source.device) {
                    auto& entry = state.host[item.kind][item.entry];
                    (item.scales ? entry.scales : entry.codes) = item.source.device;
                    continue;
                }
                if (item.source.host) { low = std::min(low, item.source.host); high = std::max(high, item.source.host + item.bytes); sum += item.bytes; }
            }
            // The parts of one RAM block move as one span when it carries little else.
            const bool span = high > low && high - low <= 2 * sum;
            std::size_t span_copy = 0;
            if (span) {
                cursor = (cursor + 255) / 256 * 256;
                span_copy = plan.copies.size();
                plan.copies.push_back({low, high - low, 0, cursor});
                cursor += high - low;
            }
            for (const auto& item : items) {
                if (item.source.device) continue;
                if (span && item.source.host) {
                    plan.relocations.push_back({item.kind, item.entry, item.scales, span_copy, item.source.host - low});
                    continue;
                }
                cursor = (cursor + 255) / 256 * 256;
                plan.relocations.push_back({item.kind, item.entry, item.scales, plan.copies.size(), 0});
                plan.copies.push_back({item.source.host, item.bytes, item.source.host ? 0 : item.file_offset, cursor});
                cursor += item.bytes;
            }
        }
        plan.bytes = cursor;
        if (lane_slot_layer(layer)) {
            // Slot-resident parts are lanes already; every other part (staged miss, row-major device copy) is converted per prompt.
            for (int k = 0; k < 2; ++k) {
                const auto count = parts[k].size();
                state.convert[k].clear(); state.convert_at[k].clear(); state.convert_bytes[k] = 0;
                for (std::size_t entry = 0; entry < state.host[k].size(); ++entry) {
                    const auto& part = parts[k][entry % count];
                    const int e = int(entry / count);
                    const bool slot = state.host[k][entry].codes &&
                        !external->device_range(part.codes_offset + std::uint64_t(e) * part.codes_bytes, part.codes_bytes);
                    if (slot) continue;
                    state.convert[k].push_back(entry);
                    state.convert_at[k].push_back(state.convert_bytes[k]);
                    state.convert_bytes[k] += part.codes_bytes;
                }
                state.convert_rows[k] = state.convert[k].size() * (part_rows(*kinds[k]) );
                convert_rows_need[k] = std::max(convert_rows_need[k], state.convert_rows[k]);
                state.convert_host[k].assign(state.convert[k].size(), {});
            }
        }
        return plan;
    }

    void external_issue(int layer) {
        if (layer >= std::min(stop_layer, int(external_layers.size())) || external_layers[layer].issued) return;
        auto& state = external_layers[layer];
        state.issued = true;
        const auto& plan = external_plans[layer];
        const int parity = layer % external_bank_count();
        const auto issue_started = std::chrono::steady_clock::now();
        host_mark(layer, 3);
        ensure_copy_queue();
        auto* bank = static_cast<std::uint8_t*>(external_bank[parity]);
        for (const auto& r : plan.relocations) {
            auto& entry = state.host[r.kind][r.entry];
            (r.scales ? entry.scales : entry.codes) = std::uint64_t(bank + plan.copies[r.copy].at + r.offset);
        }
        for (int k = 0; k < 2; ++k) {
            auto* lanes = static_cast<std::uint8_t*>(lane_miss_bank[k]);
            const auto rows = state.convert.size() && state.convert[k].size() ? state.convert_rows[k] / state.convert[k].size() : 0;
            for (std::size_t m = 0; m < state.convert[k].size(); ++m) {
                auto& entry = state.host[k][state.convert[k][m]];
                state.convert_host[k][m] = entry;
                entry.codes = std::uint64_t(lanes + state.convert_at[k][m]);
                entry.scales = std::uint64_t(lane_miss_scales[k] + m * rows);
            }
            const auto n = state.convert_host[k].size();
            if (!n) continue;
            if (!state.convert_table[k]) state.convert_table[k] = Buffer<ops::LaneSource>(tracked_malloc_device<ops::LaneSource>(n, queue), Release<ops::LaneSource>{&queue});
            if (!state.convert_table[k]) throw_bad_alloc(__LINE__);
            std::memcpy(state.convert_pinned[k], state.convert_host[k].data(), n * sizeof(ops::LaneSource));
        }
        std::size_t file_bytes = 0;
        for (const auto& c : plan.copies) if (!c.host) file_bytes += c.bytes;
        if (file_bytes > external_staging_bytes) {
            jit_copy->wait();
            if (external_staging) tracked_free(external_staging, queue);
            external_staging = tracked_malloc_host(file_bytes, queue);
            if (!external_staging) throw std::runtime_error("in-process prefill: no pinned staging for " + std::to_string(file_bytes >> 20) + " MiB of expert file reads (layer " + std::to_string(layer) + ")");
            external_staging_bytes = file_bytes;
        }
        if (file_bytes) jit_copy->wait();   // the staging buffer is reused per layer
        std::size_t staged = 0;
        const auto after = external_repacked[parity];
        if (host_trace && layer >= 2) host_mark(layer, 5 + int(event_done(after)));   // 5: bank still in use, 6: free
        sycl::event last = after;
        if (external_trace) trace_point(layer, 10, jit_copy->submit([&](sycl::handler& h) { h.depends_on(after); h.single_task([] {}); }));
        bool gated = external_trace;   // the trace's head kernel already waits for the bank
        // The source tables travel on the copy queue, ahead of the data. A host-to-device copy on the compute queue goes through
        // the same DMA engine and would sit behind the whole copy batch, stalling every kernel queued after it.
        for (int k = 0; k < 2; ++k) {
            const auto n = state.host[k].size();
            if (!state.table[k]) state.table[k] = Buffer<ops::LaneSource>(tracked_malloc_device<ops::LaneSource>(n, queue), Release<ops::LaneSource>{&queue});
            std::memcpy(state.pinned[k], state.host[k].data(), n * sizeof(ops::LaneSource));
            if (ScratchPool::poison) jit_copy->memset(state.table[k].get(), 0xA5, n * sizeof(ops::LaneSource));
            last = jit_copy->memcpy(state.table[k].get(), state.pinned[k], n * sizeof(ops::LaneSource));
            if (const auto m = state.convert_host[k].size())
                last = jit_copy->memcpy(state.convert_table[k].get(), state.convert_pinned[k], m * sizeof(ops::LaneSource));
        }
        for (const auto& c : plan.copies) {
            const void* from = reinterpret_cast<const void*>(c.host);
            if (!c.host) {
                auto* to = static_cast<std::byte*>(external_staging) + staged;
                file.read_exact(c.file, std::span(to, c.bytes));
                from = to;
                staged += c.bytes;
                external_file_bytes += c.bytes;
            } else {
                external_miss_bytes += c.bytes;
            }
            // The copy queue is in order: waiting once, on the first copy, holds back the rest of the batch.
            const bool gate = !gated;
            gated = true;
            last = jit_copy->submit([&](sycl::handler& h) { if (gate) h.depends_on(after); h.memcpy(bank + c.at, from, c.bytes); });
        }
        if (external_trace) trace_point(layer, 11, jit_copy->single_task([] {}));
        state.uploaded = last;
        external_issue_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - issue_started).count();
        host_mark(layer, 4);
    }

    const MoeLanes* external_lanes(const Bank& bank, const Packed& weights, int rows_per_expert) {
        const int kind = bank.name.find("gate_up") != std::string::npos ? 0 : 1;
        auto& j = jit_kind[kind];
        if (slot_owner[kind] == bank.name) return &slot_lanes[kind];
        if (j.owner == bank.name) return &j.lanes;
        const int layer = jit_layer_of(bank.name);
        if (lane_store) {
            const auto& entry = lane_store_layer(layer);
            auto& table = jit_tables[bank.name];
            if (!table) {
                table = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(ops::moe_lane_table_words(weights.encoding), queue), Release<std::uint32_t>{&queue});
                if (!table) throw_bad_alloc(__LINE__);
                settle(ops::moe_build_lane_table(queue, weights.view, weights.encoding, table.get()));
            }
            Release<std::uint32_t> borrowed{&queue};
            borrowed.borrowed = true;
            j.lanes.table = Buffer<std::uint32_t>(table.get(), borrowed);
            j.lanes.packed = Buffer<std::uint32_t>(reinterpret_cast<std::uint32_t*>(entry.codes[kind][0]), borrowed);
            j.lanes.scales = reinterpret_cast<const std::uint16_t*>(entry.scales[kind][0]);
            j.lanes.up_packed = kind == 0 ? reinterpret_cast<const std::uint32_t*>(entry.codes[0][1]) : nullptr;
            j.lanes.up_scales = kind == 0 ? reinterpret_cast<const std::uint16_t*>(entry.scales[0][1]) : nullptr;
            j.lanes.sources = lane_store_tables.at(layer)[kind].get();
            j.lanes.parts = kind == 0 ? 2 : 1;
            j.owner = bank.name;
            return &j.lanes;
        }
        if (lane_slot_layer(layer)) {
            auto& table = jit_tables[bank.name];
            if (!table) {
                table = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(ops::moe_lane_table_words(weights.encoding), queue), Release<std::uint32_t>{&queue});
                if (!table) throw_bad_alloc(__LINE__);
                settle(ops::moe_build_lane_table(queue, weights.view, weights.encoding, table.get()));
            }
            auto& state = external_layers.at(layer);
            external_issue(layer);
            if (!state.waited) {
                queue.ext_oneapi_submit_barrier({state.uploaded});
                state.waited = true;
                for (int ahead = 1; ahead < external_bank_count(); ++ahead) external_issue(layer + ahead);
            }
            const auto stride = bank.fields.at(bank.fields.contains("q") ? "q" : "fields").segments[0][2];
            const int count = int(state.convert[kind].size());
            sycl::event done = queue.ext_oneapi_submit_barrier();
            if (count)   // the misses (and any row-major device copy) in the lane layout of the slots, one part per "expert"
                done = ops::moe_repack_lanes_sources(queue, weights.encoding, bank.width, count, int(part_rows(bank)), 1, stride,
                    state.convert_table[kind].get(), weights.view.first_book, static_cast<std::uint32_t*>(lane_miss_bank[kind]),
                    lane_miss_scales[kind]);
            // the bank of this layer is free once both kinds' conversions read it (down converts after gate_up, in order)
            external_repacked[layer % external_bank_count()] = done;
            settle(done);
            Release<std::uint32_t> borrowed{&queue};
            borrowed.borrowed = true;
            auto& lanes = slot_lanes[kind];
            lanes.table = Buffer<std::uint32_t>(table.get(), borrowed);
            lanes.packed = Buffer<std::uint32_t>(static_cast<std::uint32_t*>(lane_miss_bank[kind]), borrowed);
            lanes.scales = lane_miss_scales[kind];
            lanes.sources = state.table[kind].get();
            lanes.parts = kind == 0 ? 2 : 1;
            slot_owner[kind] = bank.name;
            return &lanes;
        }
        const auto words = ops::moe_lane_packed_words(weights.encoding, bank.width, bank.rows);
        if (words > j.words) {
            j.lanes.packed = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(std::size_t(words), queue), Release<std::uint32_t>{&queue});
            if (!j.lanes.packed) throw_bad_alloc(__LINE__);
            j.words = words;
        }
        if (jit_scale_rows[kind] < std::size_t(bank.rows)) {
            jit_scales[kind] = Buffer<std::uint16_t>(tracked_malloc_device<std::uint16_t>(bank.rows, queue), Release<std::uint16_t>{&queue});
            jit_scale_rows[kind] = bank.rows;
        }
        auto& table = jit_tables[bank.name];
        if (!table) {
            table = Buffer<std::uint32_t>(tracked_malloc_device<std::uint32_t>(ops::moe_lane_table_words(weights.encoding), queue), Release<std::uint32_t>{&queue});
            settle(ops::moe_build_lane_table(queue, weights.view, weights.encoding, table.get()));
        }
        Release<std::uint32_t> borrowed{&queue};
        borrowed.borrowed = true;
        j.lanes.table = Buffer<std::uint32_t>(table.get(), borrowed);
        j.lanes.scales = jit_scales[kind].get();
        auto& state = external_layers.at(layer);
        external_issue(layer);
        if (!state.waited) {
            if (host_trace) host_mark(layer, 7 + int(event_done(state.uploaded)));   // 7: copy still running, 8: done
            if (main_trace) trace_point(layer, 12, queue.single_task([] {}));
            queue.ext_oneapi_submit_barrier({state.uploaded});
            if (main_trace) trace_point(layer, 13, queue.single_task([] {}));
            state.waited = true;
            for (int ahead = 1; ahead < external_bank_count(); ++ahead) external_issue(layer + ahead);
        }
        const int parts = int(external_parts(bank).size());
        const auto stride = bank.fields.at(bank.fields.contains("q") ? "q" : "fields").segments[0][2];
        external_repacked[layer % external_bank_count()] = ops::moe_repack_lanes_sources(queue, weights.encoding, bank.width, g.experts, rows_per_expert,
            parts, stride, state.table[kind].get(), weights.view.first_book, j.lanes.packed.get(), jit_scales[kind].get());
        trace_point(layer, 14 + kind, external_repacked[layer % external_bank_count()]);
        settle(external_repacked[layer % external_bank_count()]);
        j.owner = bank.name;
        return &j.lanes;
    }

    // The lane-layout copy of a bank (null when unsupported or the device is out of memory).
    const MoeLanes* moe_lanes(const Bank& bank, const Packed& weights, int rows_per_expert) {
        if (external && lane_slot_layer(jit_layer_of(bank.name)) &&
            !(use_moe_lanes && ops::moe_gemm_lanes_supported(weights.view, weights.encoding, rows_per_expert)))
            throw std::logic_error("lane slot layer " + bank.name + " needs the lane GEMMs");
        if ((external || jit_misses >= 0) && use_moe_lanes && ops::moe_gemm_lanes_supported(weights.view, weights.encoding, rows_per_expert))
            return external ? external_lanes(bank, weights, rows_per_expert)
                 : jit_raw ? jit_raw_lanes(bank, weights, rows_per_expert) : jit_lanes(bank, weights);
        using RowEncoding = shifter_native::ops::PackedRowEncoding;      // SQ5 to SQ8 lanes come from the engine's store only
        if (weights.encoding == RowEncoding::SQ5 || weights.encoding == RowEncoding::SQ6 || weights.encoding == RowEncoding::SQ8) return nullptr;
        if ((weights.encoding==shifter_native::ops::PackedRowEncoding::SQ4 ||
             (bank.width==2048 && weights.encoding!=shifter_native::ops::PackedRowEncoding::SIQ300)) &&
            !std::getenv("SHIFTER_B70_SQ3_PREFILL")) return nullptr;
        if (!use_moe_lanes || !ops::moe_gemm_lanes_supported(weights.view, weights.encoding, rows_per_expert)) return nullptr;
        if (moe_lane_banks_env && (bank.name.find("gate_up") != std::string::npos) != (std::string_view(moe_lane_banks_env) == "gate"))
            return nullptr;
        auto found = moe_lane_banks.find(bank.name);
        if (found == moe_lane_banks.end()) {
            MoeLanes lanes{Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{&queue}), Buffer<std::uint32_t>(nullptr, Release<std::uint32_t>{&queue})};
            const auto words = ops::moe_lane_packed_words(weights.encoding, bank.width, bank.rows);
            if (words > 0) {
                lanes.packed.reset(tracked_malloc_device<std::uint32_t>(std::size_t(words), queue));
                lanes.table.reset(tracked_malloc_device<std::uint32_t>(ops::moe_lane_table_words(weights.encoding), queue));
            }
            if (!lanes.packed || !lanes.table) {
                std::fprintf(stderr, "moe lanes: no device memory for %s; using the generic GEMM from now on\n", bank.name.c_str());
                use_moe_lanes = false;
                return nullptr;
            }
            settle(ops::moe_repack_lanes(queue, weights.view, weights.encoding, bank.rows, lanes.packed.get()));
            settle(ops::moe_build_lane_table(queue, weights.view, weights.encoding, lanes.table.get()));
            // The lane copy serves prefill windows of every size and the decode windows (expert_lanes_decode.h), so the row-major
            // copy only matters to the legacy/reference kernels. Both copies of a 35 GB-class model do not fit next to the KV cache
            // of a long context, so SHIFTER_B70_LANES_ONLY=1 (or a context capacity of lanes_only_capacity tokens and more)
            // releases it; the legacy kernels then refuse to run on this bank (require_row_major).
            static const bool lanes_only_env = std::getenv("SHIFTER_B70_LANES_ONLY") != nullptr;
            if ((lanes_only_env || lanes_only_default || capacity >= lanes_only_capacity) && !std::getenv("SHIFTER_B70_KEEP_ROW_MAJOR")) {
                const_cast<Packed&>(weights).codes.reset();
                row_major_released.insert(bank.name);
            }
            found = moe_lane_banks.emplace(bank.name, std::move(lanes)).first;
        }
        return &found->second;
    }

    // Debugging aid: compares two sorted BF16 projections over the valid rows of a plan and prints the differences.
    void compare_sorted(const char* what, const std::string& base, const std::uint16_t* a, const std::uint16_t* b,
                        const ops::MoeRoutePlan& plan, int columns) {
        auto* counts = tracked_malloc_device<int>(4, queue);
        queue.memset(counts, 0, 4 * sizeof(int));
        const int* paths = plan.sorted_path;
        queue.parallel_for(sycl::range<1>(std::size_t(plan.sorted_rows())), [=](sycl::id<1> id) {
            const std::size_t r = id[0];
            if (paths[r] < 0) return;
            int differ = 0, large = 0;
            for (int c = 0; c < columns; ++c) {
                const auto x = a[r * columns + c], y = b[r * columns + c];
                if (x == y) continue;
                ++differ;
                const float fx = sycl::bit_cast<float>(std::uint32_t(x) << 16), fy = sycl::bit_cast<float>(std::uint32_t(y) << 16);
                if (sycl::fabs(fx - fy) > 0.02f * sycl::fabs(fx) + 1e-6f) ++large;
            }
            using Atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
            if (differ) { Atomic(counts[0]).fetch_add(differ); Atomic(counts[1]).fetch_add(1); }
            if (large) { Atomic(counts[2]).fetch_add(large); Atomic(counts[3]).fetch_add(1); }
        });
        std::array<int, 4> found{};
        queue.memcpy(found.data(), counts, sizeof(found)).wait();
        std::fprintf(stderr, "lanes verify %s %s: %d elements differ in %d rows; %d elements differ by >2%% in %d rows\n", what,
                     base.c_str(), found[0], found[1], found[2], found[3]);
        tracked_free(counts, queue);
    }

    // `routed` receives the sorted down projections [row][width]; `order` maps (token, slot) to its row.
    // With `coefficients` the down projection adds its rows (scaled by the router weights) to an fp32 accumulator instead of
    // storing them: `scattered` then points at it and `routed` stays empty.
    void routed_prefill_fused(const Bf16* input, const std::string& base, int tokens, const int* ids,
                              const ops::ProtectedA8Input* reused_a8, Buffer<Bf16>& routed, Buffer<int>& order,
                              const float* coefficients, float*& scattered) {
        constexpr int slots = ops::protected_a8_correction_slots;
        const auto started = std::chrono::steady_clock::now();
        const auto& gate_bank = desc(base + "experts.gate_up_proj");
        const auto& down_bank = desc(base + "experts.down_proj");
        const auto* gate = resident_packed(gate_bank);
        const auto* down = resident_packed(down_bank);
        const int mid = g.intermediate, gate_rows = 2 * mid, down_rows = g.width, width = g.width;
        if (std::getenv("SHIFTER_B70_MOE_ENC")) std::fprintf(stderr, "moe encodings: gate %d down %d (bank %s)\n", int(gate->encoding), int(down->encoding), gate_bank.name.c_str());
        const int paths = tokens * g.paths;
        const int capacity = ops::moe_tile_capacity(paths, g.experts);
        auto sorted_path = allocate_device<int>(std::size_t(capacity) * ops::moe_tile_tokens);
        auto tile_expert = allocate_device<int>(capacity);
        order = allocate_device<int>(paths);
        const ops::MoeRoutePlan plan{sorted_path.get(), tile_expert.get(), order.get(), capacity, paths};
        settle(ops::moe_route_plan(queue, ids, paths, g.experts, plan));
        const std::size_t rows = std::size_t(plan.sorted_rows());
        if (std::getenv("SHIFTER_B70_EXPERT_COUNTS")) {
            std::vector<int> host_ids(paths), counts(g.experts, 0);
            queue.memcpy(host_ids.data(), ids, paths * sizeof(int)).wait();
            for (int id : host_ids) ++counts[id];
            if (const char* dump = std::getenv("SHIFTER_B70_DUMP_IDS")) {
                static int dumped = 0;
                if (dumped++ == 20) { if (FILE* f = std::fopen(dump, "wb")) { std::fwrite(host_ids.data(), sizeof(int), host_ids.size(), f); std::fclose(f); } }
            }
            long t8 = 0, t32 = 0, t64 = 0, t128 = 0; int zero = 0, mx = 0, le16 = 0;
            for (int c : counts) { t8 += (c + 7) / 8 * 8; t32 += (c + 31) / 32 * 32; t64 += (c + 63) / 64; t128 += (c + 127) / 128; zero += c == 0; mx = std::max(mx, c); le16 += c > 0 && c <= 16; }
            std::fprintf(stderr, "expert counts %s: paths %d zero %d le16 %d max %d  sum(ceil(c/8)*8) %ld  sum(ceil(c/32)*32) %ld  passes64 %ld passes128 %ld\n", base.c_str(), paths, zero, le16, mx, t8, t32, t64, t128);
        }

        auto source_codes = allocate_device<std::int8_t>(reused_a8 ? 0 : std::size_t(tokens) * width);
        auto source_scales = allocate_device<float>(reused_a8 ? 0 : tokens);
        auto source_counts = allocate_device<int>(reused_a8 ? 0 : tokens);
        auto source_columns = allocate_device<int>(reused_a8 ? 0 : std::size_t(tokens) * slots);
        auto source_values = allocate_device<float>(reused_a8 ? 0 : std::size_t(tokens) * slots);
        auto source_rotation = allocate_device<Bf16>(!reused_a8 && gate->view.signs ? std::size_t(tokens) * width : 0);
        const ops::ProtectedA8Workspace source_workspace{source_codes.get(), source_scales.get(), source_counts.get(),
            source_columns.get(), source_values.get(), source_rotation.get()};
        if (!reused_a8) {
            const auto prepare_start = std::chrono::steady_clock::now();
            settle(ops::prepare_protected_a8(queue, input, nullptr, gate->view.signs, tokens, width, source_workspace));
            if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - prepare_start).count();
        }
        const auto source = reused_a8 ? *reused_a8 : source_workspace.operands(tokens);

        auto a_codes = allocate_device<std::int8_t>(rows * width);
        auto a_scales = allocate_device<float>(rows);
        auto a_counts = allocate_device<int>(rows);
        auto a_columns = allocate_device<int>(rows * slots);
        auto a_values = allocate_device<float>(rows * slots);
        const ops::ProtectedA8Workspace sorted_a8{a_codes.get(), a_scales.get(), a_counts.get(), a_columns.get(), a_values.get(), nullptr};
        settle(ops::moe_gather_a8(queue, source, width, g.paths, plan, sorted_a8));

        if (std::getenv("SHIFTER_B70_CORR_STATS")) {
            std::vector<int> c(rows);
            queue.memcpy(c.data(), a_counts.get(), rows * sizeof(int)).wait();
            std::vector<int> ids_host(rows);
            queue.memcpy(ids_host.data(), plan.sorted_path, rows * sizeof(int)).wait();
            long total = 0, nonzero = 0, valid = 0; int mx = 0;
            for (std::size_t i = 0; i < rows; ++i) if (ids_host[i] >= 0) { ++valid; total += c[i]; nonzero += c[i] > 0; mx = std::max(mx, c[i]); }
            std::fprintf(stderr, "corr gate_in %s: valid rows %ld, mean %.3f, nonzero %.1f%%, max %d\n", base.c_str(), valid, double(total) / std::max(1L, valid), 100.0 * nonzero / std::max(1L, valid), mx);
        }
        static const bool no_fused_swiglu = std::getenv("SHIFTER_B70_NO_FUSED_SWIGLU") != nullptr;
        const auto* gate_lanes = moe_lanes(gate_bank, *gate, gate_rows);
        // SIQ300 lanes finish the SwiGLU in the GEMM epilogue and store only `mid` (half the bytes of gate | up).
        const bool fused_swiglu = gate_lanes && !no_fused_swiglu && !moe_lanes_verify &&
            ops::moe_gemm_lanes_swiglu_supported(gate->view, gate->encoding, mid);
        auto gate_up = allocate_device<Bf16>(fused_swiglu ? rows * mid : rows * gate_rows);
        if (fused_swiglu) {
            settle(ops::moe_gemm_lanes_swiglu(queue, lane_view(gate->view, gate_lanes), gate->encoding, gate_lanes->packed.get(), gate_lanes->table.get(), mid,
                                              sorted_a8.operands(int(rows)), plan, gate_up.get(), {}, gate_lanes->up_packed, gate_lanes->up_scales, lane_sources(gate_lanes)));
        } else if (const auto* lanes = gate_lanes) {
            if (lanes->up_packed) throw std::logic_error("the lane store needs the fused gate/up SwiGLU GEMM");
            settle(ops::moe_gemm_lanes(queue, lane_view(gate->view, lanes), gate->encoding, lanes->packed.get(), lanes->table.get(), gate_rows,
                                       sorted_a8.operands(int(rows)), plan, gate_up.get()));
            if (const char* repeat = std::getenv("SHIFTER_B70_LANES_REPEAT"))      // TEMP debug: re-run the GEMM to separate cold from warm timing
                for (int i = 0; i < std::atoi(repeat); ++i) {
                    auto again = ops::moe_gemm_lanes(queue, lane_view(gate->view, lanes), gate->encoding, lanes->packed.get(), lanes->table.get(), gate_rows,
                                                     sorted_a8.operands(int(rows)), plan, gate_up.get());
                    again.wait_and_throw();
                    try {
                        std::fprintf(stderr, "lanes repeat gate %s run %d: %.1f us\n", base.c_str(), i,
                                     double(again.get_profiling_info<sycl::info::event_profiling::command_end>() - again.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
                    } catch (const sycl::exception&) {}
                }
            if (moe_lanes_verify) {
                auto reference = allocate_device<Bf16>(rows * gate_rows);
                settle(ops::moe_gemm(queue, gate->view, gate->encoding, moe_table(gate_bank, *gate), gate_rows,
                                     sorted_a8.operands(int(rows)), plan, reference.get()));
                compare_sorted("gate_up", base, gate_up.get(), reference.get(), plan, gate_rows);
            }
        } else
            settle(ops::moe_gemm(queue, gate->view, gate->encoding, moe_table(gate_bank, *gate), gate_rows,
                                 sorted_a8.operands(int(rows)), plan, gate_up.get()));

        auto d_codes = allocate_device<std::int8_t>(rows * mid);
        auto d_scales = allocate_device<float>(rows);
        auto d_counts = allocate_device<int>(rows);
        auto d_columns = allocate_device<int>(rows * slots);
        auto d_values = allocate_device<float>(rows * slots);
        const ops::ProtectedA8Workspace down_a8{d_codes.get(), d_scales.get(), d_counts.get(), d_columns.get(), d_values.get(), nullptr};
        settle(fused_swiglu ? ops::moe_swiglu_quantize_mid(queue, gate_up.get(), mid, down->view.signs, plan, down_a8)
                                : ops::moe_swiglu_quantize(queue, gate_up.get(), mid, down->view.signs, plan, down_a8));

        if (std::getenv("SHIFTER_B70_CORR_STATS")) {
            std::vector<int> c(rows);
            queue.memcpy(c.data(), d_counts.get(), rows * sizeof(int)).wait();
            std::vector<int> ids_host(rows);
            queue.memcpy(ids_host.data(), plan.sorted_path, rows * sizeof(int)).wait();
            long total = 0, nonzero = 0, valid = 0; int mx = 0;
            for (std::size_t i = 0; i < rows; ++i) if (ids_host[i] >= 0) { ++valid; total += c[i]; nonzero += c[i] > 0; mx = std::max(mx, c[i]); }
            std::fprintf(stderr, "corr down_in %s: valid rows %ld, mean %.3f, nonzero %.1f%%, max %d\n", base.c_str(), valid, double(total) / std::max(1L, valid), 100.0 * nonzero / std::max(1L, valid), mx);
        }
        static const bool no_scatter = std::getenv("SHIFTER_B70_NO_MOE_SCATTER") != nullptr;
        const auto* down_lanes = moe_lanes(down_bank, *down, down_rows);
        if (coefficients && down_lanes && !no_scatter && !moe_lanes_verify && g.paths == 8 && tokens >= 128 &&
            ops::moe_gemm_lanes_scatter_supported(down->view, down->encoding, down_rows)) {
            float* accumulator = moe_scatter_buffer(std::size_t(tokens) * down_rows);
            settle(ops::moe_gemm_lanes_scatter(queue, lane_view(down->view, down_lanes), down->encoding, down_lanes->packed.get(), down_lanes->table.get(),
                                               down_rows, down_a8.operands(int(rows)), plan, coefficients, accumulator, {}, lane_sources(down_lanes), down_lanes->parts));
            scattered = accumulator;
            if (prefill_timing) prefill_timing->prefill_expert_project_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            return;
        }
        routed = allocate_device<Bf16>(rows * down_rows);
        if (const auto* lanes = down_lanes) {
            settle(ops::moe_gemm_lanes(queue, lane_view(down->view, lanes), down->encoding, lanes->packed.get(), lanes->table.get(), down_rows,
                                       down_a8.operands(int(rows)), plan, routed.get(), {}, lane_sources(lanes), lanes->parts));
            if (const char* repeat = std::getenv("SHIFTER_B70_LANES_REPEAT"))      // TEMP debug
                for (int i = 0; i < std::atoi(repeat); ++i) {
                    auto again = ops::moe_gemm_lanes(queue, lane_view(down->view, lanes), down->encoding, lanes->packed.get(), lanes->table.get(), down_rows,
                                                     down_a8.operands(int(rows)), plan, routed.get());
                    again.wait_and_throw();
                    try {
                        std::fprintf(stderr, "lanes repeat down %s run %d: %.1f us\n", base.c_str(), i,
                                     double(again.get_profiling_info<sycl::info::event_profiling::command_end>() - again.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
                    } catch (const sycl::exception&) {}
                }
            if (moe_lanes_verify) {
                auto reference = allocate_device<Bf16>(rows * down_rows);
                settle(ops::moe_gemm(queue, down->view, down->encoding, moe_table(down_bank, *down), down_rows,
                                     down_a8.operands(int(rows)), plan, reference.get()));
                compare_sorted("down", base, routed.get(), reference.get(), plan, down_rows);
            }
        } else
            settle(ops::moe_gemm(queue, down->view, down->encoding, moe_table(down_bank, *down), down_rows,
                                 down_a8.operands(int(rows)), plan, routed.get()));
        if (prefill_timing) prefill_timing->prefill_expert_project_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    void project_grouped_experts_a8(const Bf16* input, const Packed& staged, std::span<const int> experts,
                                    const int* path_slots, int paths, int rows, Bf16* output, bool resident,
                                    const std::int8_t* cached_weights, int input_repeat, const ops::ProtectedA8Input* reused_a8) {
        auto group_start = std::chrono::steady_clock::now();
        const auto expert_count = experts.size();
        std::vector<std::vector<int>> paths_by_expert(expert_count);
        for (int path = 0; path < paths; ++path)
            paths_by_expert[path_slots[path]].push_back(path);
        if (prefill_timing) prefill_timing->prefill_expert_group_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - group_start).count();
        const auto width = std::size_t(staged.view.width);
        constexpr int slots = ops::protected_a8_correction_slots;
        const int source_tokens = paths / input_repeat;
        if (reused_a8 && (reused_a8->tokens != source_tokens || reused_a8->correction_stride != slots))
            throw std::invalid_argument("Invalid shared expert A8 input");
        auto source_codes = allocate_device<std::int8_t>(reused_a8 ? 0 : std::size_t(source_tokens) * width);
        auto source_scales = allocate_device<float>(reused_a8 ? 0 : source_tokens);
        auto source_counts = allocate_device<int>(reused_a8 ? 0 : source_tokens);
        auto source_columns = allocate_device<int>(reused_a8 ? 0 : std::size_t(source_tokens) * slots);
        auto source_values = allocate_device<float>(reused_a8 ? 0 : std::size_t(source_tokens) * slots);
        auto source_rotation = allocate_device<Bf16>(!reused_a8 && staged.view.signs ? std::size_t(source_tokens) * width : 0);
        const ops::ProtectedA8Workspace source_workspace{source_codes.get(), source_scales.get(),
            source_counts.get(), source_columns.get(), source_values.get(), source_rotation.get()};
        if (!reused_a8) {
            auto prepare_start = std::chrono::steady_clock::now();
            settle(ops::prepare_protected_a8(queue, input, nullptr, staged.view.signs, source_tokens,
                                     int(width), source_workspace));
            if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - prepare_start).count();
        }
        const auto source_input = reused_a8 ? *reused_a8 : source_workspace.operands(source_tokens);
        constexpr int tile_tokens = 8;
        constexpr std::size_t staging_bytes = 512u << 20;
        const auto batch_size = std::max(std::size_t{1}, staging_bytes / (width * rows));
        for (std::size_t first = 0; first < expert_count; first += batch_size) {
            group_start = std::chrono::steady_clock::now();
            const auto count = std::min(batch_size, expert_count - first);
            std::vector<int> path_order, tile_experts;
            for (std::size_t slot = 0; slot < count; ++slot) {
                const auto& selected = paths_by_expert[first + slot];
                const auto tiles = (selected.size() + tile_tokens - 1) / tile_tokens;
                path_order.insert(path_order.end(), selected.begin(), selected.end());
                path_order.insert(path_order.end(), tiles * tile_tokens - selected.size(), -1);
                tile_experts.insert(tile_experts.end(), tiles, int(slot));
            }
            const auto token_count = path_order.size();
            auto codes = allocate_device<std::int8_t>(token_count * width);
            auto scales = allocate_device<float>(token_count);
            auto counts = allocate_device<int>(token_count);
            auto columns = allocate_device<int>(token_count * slots);
            auto values = allocate_device<float>(token_count * slots);
            auto projected = allocate_device<Bf16>(token_count * rows);
            auto tile_banks = host_input<int>(tile_experts.size());
            auto ordered_paths = host_input<int>(token_count);
            auto source_banks = host_input<int>(resident ? count : 0);
            if (resident) std::copy_n(experts.data() + first, count, source_banks.get());
            std::copy(tile_experts.begin(), tile_experts.end(), tile_banks.get());
            std::copy(path_order.begin(), path_order.end(), ordered_paths.get());
            if (prefill_timing) prefill_timing->prefill_expert_group_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - group_start).count();
            const auto* order = ordered_paths.get();
            const ops::ProtectedA8Workspace workspace{codes.get(), scales.get(), counts.get(), columns.get(), values.get(), nullptr};
            const auto gather_start = std::chrono::steady_clock::now();
            settle(queue.parallel_for(sycl::range<1>{token_count * width}, [=](sycl::id<1> index) {
                const auto token = index[0] / width;
                const auto col = index[0] % width;
                const int path = order[token];
                const int source = path < 0 ? -1 : path / input_repeat;
                workspace.codes[index] = source < 0 ? 0 : source_input.codes[std::size_t(source) * width + col];
                if (col == 0) {
                    workspace.scales[token] = source < 0 ? 1.0f : source_input.scales[source];
                    workspace.correction_counts[token] = source < 0 ? 0 : source_input.correction_counts[source];
                }
                if (col < slots && source >= 0 && col < std::size_t(source_input.correction_counts[source])) {
                    workspace.correction_columns[token * slots + col] = source_input.correction_columns[std::size_t(source) * slots + col];
                    workspace.correction_values[token * slots + col] = source_input.correction_values[std::size_t(source) * slots + col];
                }
            }));
            if (prefill_timing) prefill_timing->prefill_expert_gather_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - gather_start).count();
            project_prepared_a8(staged, resident ? 0 : int(first) * rows, rows, workspace.operands(int(token_count)),
                                projected.get(), int(count), tile_banks.get(), source_banks.get(), cached_weights);
            const auto* projected_values = projected.get();
            const auto scatter_start = std::chrono::steady_clock::now();
            settle(queue.parallel_for(sycl::range<1>{token_count * rows}, [=](sycl::id<1> index) {
                const auto destination = order[index[0] / rows];
                if (destination >= 0) output[std::size_t(destination) * rows + index[0] % rows] = projected_values[index];
            }));
            if (prefill_timing) prefill_timing->prefill_expert_scatter_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - scatter_start).count();
        }
    }

    std::pair<Buffer<Bf16>, Buffer<int>> experts(const Bf16* input, const std::string& base, int tokens) {
        const auto router_start = std::chrono::steady_clock::now();
        // The shared expert depends only on `input`, so on short windows it runs on a side queue beside the router and routed experts.
        static const bool side_shared_enabled = std::getenv("SHIFTER_B70_NO_SIDE_SHARED") == nullptr;
        const bool side_candidate = side_shared_enabled && op_sync().active && tokens <= 4 && queue.has_property<sycl::property::queue::in_order>();
        sycl::event side_fork;
        if (side_candidate) side_fork = queue.ext_oneapi_submit_barrier();
        const int stride = g.experts + 1;
        const auto total_paths = std::size_t(tokens) * g.paths;
        auto ids = allocate<int>(std::max<std::size_t>(total_paths, 32));   // the lane-layout decode kernels read 32 ids
        auto route_info = allocate<int>(0);
        auto coeff = allocate<float>(total_paths);
        auto shared_coeff = allocate<float>(tokens);
        const auto& router = desc(base + "gate.weight");
        const auto& shared_router = desc(base + "shared_expert_gate.weight");
        const auto* router_weight = router.packed ? nullptr : resident_bf16(router);
        const auto* shared_weight = shared_router.packed ? nullptr : resident_bf16(shared_router);
        static const bool old_router = std::getenv("SHIFTER_B70_OLD_ROUTER") != nullptr;
        if (!old_router && use_a8_projections && tokens >= wide_floor() && mixer_subgroup_supported && router_weight && shared_weight &&
            router.rows == g.experts && shared_router.rows == 1 && router.width == g.width && shared_router.width == g.width &&
            g.width % 16 == 0 && g.paths == 8 && g.experts <= 256) {
            // Router and shared-expert gate as one 16-row-padded bf16 matrix on the matrix units, then a sub-group per token.
            const int padded_rows = (g.experts + 1 + 31) / 32 * 32;
            auto& combined = router_prefill_weights[base];
            if (!combined) {
                combined = allocate_device<Bf16>(std::size_t(padded_rows) * g.width);
                queue.memset(combined.get(), 0, std::size_t(padded_rows) * g.width * sizeof(Bf16));
                queue.memcpy(combined.get(), router_weight, std::size_t(g.experts) * g.width * sizeof(Bf16));
                queue.memcpy(combined.get() + std::size_t(g.experts) * g.width, shared_weight, std::size_t(g.width) * sizeof(Bf16));
            }
            auto logit = gpu_workspace<Bf16>(std::size_t(tokens) * padded_rows);
            static const bool esimd_bf16 = std::getenv("SHIFTER_B70_NO_ESIMD_BF16") == nullptr;
            if (esimd_bf16 && ops::project_bf16_esimd_supported(tokens, g.width, padded_rows, padded_rows)) {
                auto& vnni = router_prefill_vnni[base];
                if (!vnni) {
                    vnni = allocate_device<std::uint32_t>(std::size_t(padded_rows) * g.width / 2);
                    ops::repack_bf16_vnni(queue, combined.get(), padded_rows, g.width, vnni.get());
                }
                settle(ops::project_bf16_esimd(queue, input, vnni.get(), tokens, g.width, padded_rows, padded_rows, logit.get()));
            } else {
                settle(ops::project_bf16(queue, input, combined.get(), tokens, g.width, padded_rows, padded_rows, logit.get()));
            }
            settle(select_routes_subgroup(queue, logit.get(), tokens, padded_rows, g.experts, g.paths,
                          ids.get(), coeff.get(), shared_coeff.get()));
        } else if (use_xmx_router && use_a8_projections && tokens >= 128 && mixer_subgroup_supported && router_weight && shared_weight &&
            router.rows == g.experts && shared_router.rows == 1 && router.width == g.width && shared_router.width == g.width && g.width % 16 == 0) {
            using BF = sycl::ext::oneapi::bfloat16;
            const int padded = (stride + 15) / 16 * 16;
            auto packed = allocate_device<BF>(std::size_t(g.width) * padded);
            auto logit = gpu_workspace<Bf16>(std::size_t(tokens) * stride);
            const auto ready = [&] {
                return project_router_xmx(queue, input, router_weight, shared_weight, tokens, g.width,
                                                       g.experts, packed.get(), logit.get());
            }();
            settle(select_routes(queue, logit.get(), tokens, stride, g.experts, g.paths,
                          ids.get(), coeff.get(), shared_coeff.get(), ready));
        } else if (use_fast_router && tokens <= 4 && mixer_subgroup_supported && router_workgroup_supported && g.experts < 512 && router_weight && shared_weight &&
            router.rows == g.experts && shared_router.rows == 1 && router.width == g.width && shared_router.width == g.width) {
            auto logits = allocate<Bf16>(std::size_t(tokens) * stride);
            PendingQueueGuard pending{queue, true};
            const auto ready = g.width % 128 == 0 && !std::getenv("SHIFTER_B70_SPLIT4_ROUTER")
                ? project_router_rows(queue, input, router_weight, shared_weight, tokens, g.width, g.experts, logits.get())
                : project_router_split4(queue, input, router_weight, shared_weight, tokens, g.width, g.experts, logits.get());
            mark("x.router.gemv");
            if (use_fast_experts && g.paths == 8 && g.experts <= 256 && !std::getenv("SHIFTER_B70_OLD_SELECT")) {
                route_info = allocate<int>(total_paths);
                settle(select_routes_window(queue, logits.get(), tokens, stride, g.experts, g.paths,
                                            ids.get(), coeff.get(), shared_coeff.get(), route_info.get(), ready));
            } else
            settle(select_routes_parallel(queue, logits.get(), tokens, stride, g.experts, g.paths,
                                   ids.get(), coeff.get(), shared_coeff.get(), ready));
            pending.pending = false;
        } else if (router_weight && shared_weight && router.rows == g.experts && shared_router.rows == 1 &&
            router.width == g.width && shared_router.width == g.width && g.experts < 512 && router_workgroup_supported) {
            settle(project_and_select_routes(queue, input, router_weight, shared_weight, tokens, g.width,
                g.experts, g.paths, ids.get(), coeff.get(), shared_coeff.get(), {}, use_fast_router && tokens <= 4 && g.experts <= 340 &&
                queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024));
        } else {
            auto logit = allocate<Bf16>(std::size_t(tokens) * stride);
            project(input, router, 0, g.experts, logit.get(), tokens, stride);
            project(input, shared_router, 0, 1, logit.get() + g.experts, tokens, stride);
            settle(select_routes(queue, logit.get(), tokens, stride, g.experts, g.paths,
                          ids.get(), coeff.get(), shared_coeff.get()));
        }
        mark("x.router");
        if (std::getenv("SHIFTER_B70_EXPERT_STATS") && tokens >= 2 && tokens <= 4) {
            queue.wait_and_throw();
            static long calls[5] = {}, unique[5] = {};
            std::set<int> seen;
            for (std::size_t i = 0; i < total_paths; ++i) seen.insert(ids[i]);
            ++calls[tokens]; unique[tokens] += long(seen.size());
            if (calls[tokens] % 400 == 0) std::fprintf(stderr, "expert stats tokens=%d paths=%zu mean unique %.2f (n=%ld)\n", tokens, total_paths, double(unique[tokens]) / calls[tokens], calls[tokens]);
        }
        if (active_timing)
            active_timing->decode_router_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - router_start).count();
        if (prefill_timing)
            prefill_timing->prefill_router_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - router_start).count();
        const auto gather_start = std::chrono::steady_clock::now();

        // Stage each selected expert once and keep the original logical path order.
        std::vector<int> unique_experts, expert_slots(g.experts, -1);
        auto path_slots = allocate<int>(total_paths);
        const auto width = std::size_t(g.width), mid = std::size_t(g.intermediate);
        const bool direct_routes = !use_a8_projections &&
            resident_packed(desc(base + "experts.gate_up_proj")) &&
            resident_packed(desc(base + "experts.down_proj"));
        const bool reuse_a8_input = use_a8_projections && tokens > 1 && g.width % 512 == 0 && (2 * g.intermediate) % 16 == 0;
        const bool reuse_a16_input = direct_routes && tokens > 1;
        const bool reuse_input = reuse_a8_input || reuse_a16_input;
        const auto& gate_bank = desc(base + "shared_expert.gate_proj.weight");
        const auto& up_bank = desc(base + "shared_expert.up_proj.weight");
        const auto& routed_bank = desc(base + "experts.gate_up_proj");
        const bool a16_shared = (!use_a8_projections || tokens < matrix_floor()) && gate_bank.packed && up_bank.packed &&
            gate_bank.width == g.width && up_bank.width == g.width && gate_bank.rows == g.shared &&
            up_bank.rows == g.shared && !gate_bank.host_resident && !up_bank.host_resident;
        const bool a8_shared = use_a8_projections && tokens >= matrix_floor() && gate_bank.packed && up_bank.packed &&
            gate_bank.width == g.width && up_bank.width == g.width && gate_bank.rows == g.shared &&
            up_bank.rows == g.shared && g.width % 512 == 0 && g.shared % 128 == 0 && g.shared < 65536 &&
            !gate_bank.host_resident && !up_bank.host_resident;
        const auto* resident_gate = a16_shared || a8_shared ? resident_packed(gate_bank) : nullptr;
        const auto* resident_up = a16_shared || a8_shared ? resident_packed(up_bank) : nullptr;
        auto shared_codes = allocate<std::int8_t>(0);
        auto shared_scales = allocate<float>(0), shared_values = allocate<float>(0);
        auto shared_counts = allocate<int>(0), shared_columns = allocate<int>(0);
        auto shared_rotation = allocate<Bf16>(0);
        std::optional<ops::ProtectedA8Input> shared_a8;
        if (reuse_a8_input && a8_shared && resident_gate && resident_up && matching_rotation(gate_bank, {&up_bank, &routed_bank})) {
            constexpr int slots = ops::protected_a8_correction_slots;
            const auto length = std::size_t(tokens) * g.width;
            shared_codes = allocate<std::int8_t>(length);
            shared_scales = allocate<float>(tokens);
            shared_counts = allocate<int>(tokens);
            shared_columns = allocate<int>(std::size_t(tokens) * slots);
            shared_values = allocate<float>(std::size_t(tokens) * slots);
            shared_rotation = gpu_workspace<Bf16>(resident_gate->view.signs ? length : 0);
            const ops::ProtectedA8Workspace workspace{shared_codes.get(), shared_scales.get(), shared_counts.get(),
                shared_columns.get(), shared_values.get(), shared_rotation.get(), nine_bits(*resident_gate) || nine_bits(*resident_up)};
            const auto started = std::chrono::steady_clock::now();
            settle(ops::prepare_protected_a8(queue, input, nullptr, resident_gate->view.signs, tokens,
                                     g.width, workspace));
            if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            shared_a8 = workspace.operands(tokens);
        }
        auto inputs = gpu_workspace<Bf16>(tokens == 1 || reuse_input ? 0 : total_paths * width);
        const bool fused_moe = fused_moe_possible(base, tokens);
        if (!direct_routes && !fused_moe) {
            sync_queue();
            std::vector<int> routed_ids(total_paths);
            queue.memcpy(routed_ids.data(), ids.get(), total_paths * sizeof(int)).wait_and_throw();
            path_slots = host_input<int>(total_paths);
            for (std::size_t path = 0; path < total_paths; ++path) {
                const auto id = routed_ids[path];
                if (expert_slots[id] < 0) {
                    expert_slots[id] = int(unique_experts.size());
                    unique_experts.push_back(id);
                }
                path_slots[path] = expert_slots[id];
            }
        }
        if (tokens != 1 && !reuse_input) {
            auto* gathered = inputs.get();
            const int paths_per_token = g.paths;
            settle(queue.parallel_for(sycl::range<1>{total_paths * width}, [=](sycl::id<1> index) {
                const auto path = index[0] / width;
                gathered[index] = input[(path / paths_per_token) * width + index[0] % width];
            }));
        }

        // Submit the independent shared expert before the routed projections, so the
        // device may overlap them and the host need not wait between shared kernels.
        using SharedEncoding = shifter_native::ops::PackedRowEncoding;
        const auto& down_bank = desc(base + "shared_expert.down_proj.weight");
        const auto* resident_shared_down = !use_a8_projections && tokens <= 4 && a16_shared ? resident_packed(down_bank) : nullptr;
        const auto encoding = resident_gate ? resident_gate->encoding : SharedEncoding::SQ8;
        const bool overlap_shared = !queue.has_property<sycl::property::queue::in_order>() && tokens <= 4 &&
            resident_gate && resident_up && resident_shared_down && a16_shared && mixer_subgroup_supported &&
            gate_bank.encoding == up_bank.encoding &&
            (encoding == SharedEncoding::SQ4 || encoding == SharedEncoding::SQ5 || encoding == SharedEncoding::SQ6 || encoding == SharedEncoding::SQ8) &&
            g.width % 256 == 0 && matching_rotation(gate_bank, {&up_bank});
        auto shared = allocate<Bf16>(overlap_shared ? std::size_t(tokens) * width : 0);
        auto overlap_a = allocate<Bf16>(overlap_shared ? std::size_t(tokens) * g.shared : 0);
        auto overlap_b = allocate<Bf16>(overlap_shared ? std::size_t(tokens) * g.shared : 0);
        auto overlap_active = allocate<Bf16>(overlap_shared ? std::size_t(tokens) * g.shared : 0);
        auto overlap_prepared = allocate<float>(overlap_shared ? std::size_t(tokens) * g.width : 0);
        auto overlap_down_prepared = allocate<float>(overlap_shared ? std::size_t(tokens) * down_bank.width : 0);
        PendingQueueGuard shared_pending{queue};
        sycl::event shared_done, shared_input_ready;
        if (overlap_shared) {
            shared_pending.pending = true;
            auto prepared = ops::prepare_packed_a16(queue, input, resident_gate->view.signs, tokens, g.width, overlap_prepared.get());
            shared_input_ready = prepared;
            auto pair = ops::project_packed_pair_a16(queue, resident_gate->view, resident_up->view, encoding,
                overlap_prepared.get(), tokens, g.shared, g.shared, overlap_a.get(), overlap_b.get(), prepared);
            auto activated = expert_swiglu(queue, overlap_a.get(), overlap_b.get(), overlap_active.get(),
                                            std::size_t(tokens) * g.shared, pair);
            auto down_prepared = ops::prepare_packed_a16(queue, overlap_active.get(), resident_shared_down->view.signs,
                                                         tokens, down_bank.width, overlap_down_prepared.get(), activated);
            shared_done = ops::project_packed_a16(queue, resident_shared_down->view, resident_shared_down->encoding,
                overlap_down_prepared.get(), 0, down_bank.rows, tokens, shared.get(), down_prepared);
        }

        auto compute_shared = [&] {
            auto shared_a = allocate<Bf16>(0), shared_b = allocate<Bf16>(0);
            auto shared_active = allocate<Bf16>(0);
            bool activated = false;
            if (shared_a8 && (nine_bits(*resident_gate) || nine_bits(*resident_up))) {
                const ops::ProtectedA8Workspace window{shared_codes.get(), shared_scales.get(), shared_counts.get(),
                    shared_columns.get(), shared_values.get(), shared_rotation.get(), true};
                shared_a = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                shared_b = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                project_window(*resident_gate, g.shared, window, tokens, shared_a.get());
                project_window(*resident_up, g.shared, window, tokens, shared_b.get());
            } else if (shared_a8) {
                // Prefill windows: gate and up banks in one launch with the SwiGLU in the epilogue (one pass over the activations,
                // no intermediate projections).
                static const bool swiglu_pair = std::getenv("SHIFTER_B70_NO_SHARED_SWIGLU_PAIR") == nullptr &&
                                                std::getenv("SHIFTER_B70_NO_DENSE_ESIMD") == nullptr;
                const std::int8_t* gate_vnni = nullptr;
                const std::int8_t* up_vnni = nullptr;
                static const bool swiglu_vnni = std::getenv("SHIFTER_B70_SWIGLU_VNNI") != nullptr;   // A/B probe
                // D70: short windows read the two banks in place; long ones repack them per call into transient VNNI tiles (2 MB
                // here; the transposed loads of the in-place read cost ~2% of a long window in this pair)
                const bool rows_pair = !swiglu_vnni && swiglu_pair && tokens >= 128 && rows_dense && tokens <= in_place_tokens(*resident_gate) &&
                    !resident_gate->gathered && !resident_up->gathered &&
                    resident_up->encoding == resident_gate->encoding &&
                    ops::project_dense_a8_swiglu_esimd_rows_supported(resident_gate->encoding, resident_gate->view, resident_up->view, g.shared, tokens);
                auto gate_tiles = allocate<std::int8_t>(0), up_tiles = allocate<std::int8_t>(0);
                if (!rows_pair && swiglu_pair && tokens >= 128 && ops::project_dense_a8_swiglu_esimd_supported(resident_gate->view, resident_up->view, g.shared, tokens)) {
                    if (rows_dense && !swiglu_vnni && dense_tiles_ready(*resident_gate, 0, g.shared) && dense_tiles_ready(*resident_up, 0, g.shared)) {
                        const auto bytes = std::size_t(g.shared) * resident_gate->view.width;
                        gate_tiles = gpu_workspace<std::int8_t>(bytes);
                        up_tiles = gpu_workspace<std::int8_t>(bytes);
                        settle(dense_tiles(*resident_gate, 0, g.shared, gate_tiles.get()));
                        settle(dense_tiles(*resident_up, 0, g.shared, up_tiles.get()));
                        gate_vnni = gate_tiles.get();
                        up_vnni = up_tiles.get();
                    } else if (!resident_gate->view.interleaved && !resident_up->view.interleaved) {
                        gate_vnni = dense_vnni_cache(*resident_gate, g.shared);
                        up_vnni = dense_vnni_cache(*resident_up, g.shared);
                    }
                }
                if (rows_pair) {
                    shared_active = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                    const auto started = std::chrono::steady_clock::now();
                    settle(ops::project_dense_a8_swiglu_esimd_rows(queue, resident_gate->encoding, resident_gate->view, resident_up->view, g.shared,
                                                                   *shared_a8, shared_active.get()));
                    if (prefill_timing)
                        prefill_timing->prefill_a8_xmx_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                    activated = true;
                } else if (gate_vnni && up_vnni) {
                    shared_active = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                    const auto started = std::chrono::steady_clock::now();
                    settle(ops::project_dense_a8_swiglu_esimd(queue, resident_gate->view, resident_up->view, g.shared, gate_vnni, up_vnni,
                                                              *shared_a8, shared_active.get()));
                    if (prefill_timing)
                        prefill_timing->prefill_a8_xmx_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                    activated = true;
                } else {
                    shared_a = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                    shared_b = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                    project_prepared_a8(*resident_gate, 0, g.shared, *shared_a8, shared_a.get(), 1, nullptr, nullptr, nullptr);
                    project_prepared_a8(*resident_up, 0, g.shared, *shared_a8, shared_b.get(), 1, nullptr, nullptr, nullptr);
                }
            } else if (resident_gate && resident_up && matching_rotation(gate_bank, {&up_bank}) && a8_shared) {
                constexpr int slots = ops::protected_a8_correction_slots;
                const auto length = std::size_t(tokens) * g.width;
                auto codes = allocate<std::int8_t>(length);
                auto scales = allocate<float>(tokens), values = allocate<float>(std::size_t(tokens) * slots);
                auto counts = allocate<int>(tokens), columns = allocate<int>(std::size_t(tokens) * slots);
                auto rotation = gpu_workspace<Bf16>(resident_gate->view.signs ? length : 0);
                const ops::ProtectedA8Workspace workspace{codes.get(), scales.get(), counts.get(),
                    columns.get(), values.get(), rotation.get(), nine_bits(*resident_gate) || nine_bits(*resident_up)};
                const auto prepare_start = std::chrono::steady_clock::now();
                settle(ops::prepare_protected_a8(queue, input, nullptr, resident_gate->view.signs, tokens,
                                         g.width, workspace));
                if (prefill_timing) prefill_timing->prefill_a8_prepare_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - prepare_start).count();
                shared_a = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                shared_b = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                project_window(*resident_gate, g.shared, workspace, tokens, shared_a.get());
                project_window(*resident_up, g.shared, workspace, tokens, shared_b.get());
            } else if (resident_gate && resident_up && matching_rotation(gate_bank, {&up_bank}) && a16_shared) {
                shared_a = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                shared_b = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                auto prepared = allocate<float>(std::size_t(tokens) * g.width);
                settle(ops::prepare_packed_a16(queue, input, resident_gate->view.signs, tokens, g.width, prepared.get()));
                using Encoding = shifter_native::ops::PackedRowEncoding;
                const auto encoding = resident_gate->encoding;
                const bool paired_encoding = encoding == resident_up->encoding &&
                    (encoding == Encoding::SQ4 || encoding == Encoding::SQ5 || encoding == Encoding::SQ6 || encoding == Encoding::SQ8);
                if (paired_encoding && tokens <= 4 && mixer_subgroup_supported && g.width % 256 == 0) {
                    settle(ops::project_packed_pair_a16(queue, resident_gate->view, resident_up->view, encoding,
                        prepared.get(), tokens, g.shared, g.shared, shared_a.get(), shared_b.get()));
                } else {
                    auto gate_ready = ops::project_packed_a16(queue, resident_gate->view, resident_gate->encoding,
                        prepared.get(), 0, g.shared, tokens, shared_a.get());
                    auto up_ready = ops::project_packed_a16(queue, resident_up->view, resident_up->encoding,
                        prepared.get(), 0, g.shared, tokens, shared_b.get());
                    settle(gate_ready);
                    settle(up_ready);
                }
            } else {
                shared_a = linear(input, gate_bank, tokens, false, true);
                shared_b = linear(input, up_bank, tokens, false, true);
            }
            if (!activated) {
                shared_active = gpu_workspace<Bf16>(std::size_t(tokens) * g.shared);
                settle(expert_swiglu(queue, shared_a.get(), shared_b.get(), shared_active.get(),
                              std::size_t(tokens) * g.shared));
            }
            shared = linear(shared_active.get(), down_bank, tokens, false, true);
        };
        // Fork before the router so the shared chain overlaps the router, selection and routed kernels.
        sycl::event side_join;
        bool side_used = false;
        if (side_candidate && !overlap_shared && a16_shared && resident_gate && resident_up && matching_rotation(gate_bank, {&up_bank})) {
            SideBranch branch(*this, side_fork);
            compute_shared();
            side_join = branch.finish();
            side_used = true;
        }
        const int paths = int(total_paths);
        const auto routed_start = std::chrono::steady_clock::now();
        if (active_timing)
            active_timing->decode_expert_gather_seconds += std::chrono::duration<double>(routed_start - gather_start).count();
        using Encoding = shifter_native::ops::PackedRowEncoding;
        const bool fused_routed = direct_routes && mixer_subgroup_supported && routed_bank.width % 256 == 0 &&
            (routed_bank.encoding == Encoding::SIQ300 || routed_bank.encoding == Encoding::SIQ350 ||
             routed_bank.encoding == Encoding::SIQ425);
        Buffer<Bf16> routed = allocate<Bf16>(0);
        Buffer<int> routed_order = allocate<int>(0);
        float* scattered = nullptr;
        if (fused_moe) {
            routed_prefill_fused(tokens == 1 || reuse_input ? input : inputs.get(), base, tokens, ids.get(),
                                 shared_a8 ? &*shared_a8 : nullptr, routed, routed_order, coeff.get(), scattered);
            if (prefill_timing)
                prefill_timing->prefill_routed_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - routed_start).count();
        } else {
        auto gate_up = gpu_workspace<Bf16>(fused_routed ? 0 : total_paths * 2 * mid);
        auto active = gpu_workspace<Bf16>(total_paths * mid);
        active_route_info = route_info.get();
        project_experts(tokens == 1 || reuse_input ? input : inputs.get(), base + "experts.gate_up_proj", unique_experts,
                        path_slots.get(), ids.get(), paths, 2 * g.intermediate, fused_routed ? active.get() : gate_up.get(), tokens == 1,
                        reuse_input ? g.paths : 1, shared_a8 ? &*shared_a8 : nullptr, fused_routed,
                        overlap_shared && direct_routes && matching_rotation(gate_bank, {&routed_bank}) ? overlap_prepared.get() : nullptr,
                        shared_input_ready);
        if (active_timing) active_timing->decode_routed_gate_up_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - routed_start).count();
        if (!fused_routed)
            settle(expert_swiglu_interleaved(queue, gate_up.get(), active.get(), paths, g.intermediate));
        routed = gpu_workspace<Bf16>(total_paths * width);
        const auto down_start = std::chrono::steady_clock::now();
        project_experts(active.get(), base + "experts.down_proj", unique_experts, path_slots.get(), ids.get(),
                        paths, g.width, routed.get());
        if (active_timing) active_timing->decode_routed_down_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - down_start).count();
        if (active_timing)
            active_timing->decode_routed_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - routed_start).count();
        if (prefill_timing)
            prefill_timing->prefill_routed_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - routed_start).count();
        }
        active_route_info = nullptr;
        mark("x.routed");
        const auto shared_start = std::chrono::steady_clock::now();
        std::optional<SideScope> side_scope;
        if (!overlap_shared && op_sync().active && tokens <= 4 && std::getenv("SHIFTER_B70_SIDE_QUEUE") != nullptr)
            { side_scope.emplace(queue, side_queue()); if (std::getenv("SHIFTER_B70_DEBUG_SIDE")) std::fprintf(stderr, "side queue engaged tokens=%d\n", tokens); }
        if (overlap_shared) {
            settle(shared_done);
            shared_pending.pending = false;
        } else if (!side_used) {
            compute_shared();
        }
        if (active_timing)
            active_timing->decode_shared_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - shared_start).count();
        if (prefill_timing)
            prefill_timing->prefill_shared_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - shared_start).count();
        if (side_used) queue.ext_oneapi_submit_barrier({side_join});
        side_scope.reset();
        mark("x.shared");
        auto output = gpu_workspace<Bf16>(tokens * width);
        if (scattered)
            settle(moe_scatter_finalize(queue, scattered, shared.get(), shared_coeff.get(), tokens, g.width, output.get()));
        else
            settle(reduce_experts(queue, routed.get(), coeff.get(), shared.get(), shared_coeff.get(),
                           tokens, g.paths, g.width, output.get(), routed_order.get()));
        return {std::move(output), std::move(ids)};
    }

    // Gathers the packed Engram rows on the host. With batch rows this touches no device state, so it can run on a
    // background thread while the first layers execute; `embedding` is only written on the per-row fallback path.
    EngramHost engram_host(std::span<const int> ids, int first, int tokens, const std::string& base, Bf16* embedding, bool warm = false,
                           const std::shared_ptr<EngramRows>& pinned = nullptr) {
        auto* const timing = warm ? nullptr : active_timing;
        const auto engram_start = std::chrono::steady_clock::now();
        const auto lookup = base + "ple_embedding.";
        const int count = (g.ngrams - 1) * g.ngram_heads, width = g.engram_dim / count;
        if (engram_multipliers.empty()) {
            const auto load = [&](const char* suffix, std::vector<std::int64_t>& out) {
                const auto name = lookup + suffix;
                const auto values = raw<std::int64_t>(name, DType::I64);
                out.assign(values.get(), values.get() + desc(name).fields.at("weight").bytes / sizeof(std::int64_t));
            };
            load("layer_multipliers", engram_multipliers);
            load("ngram_heads_offsets", engram_offsets);
            load("ngram_heads_vocab_sizes", engram_sizes);
        }
        const auto* mult = engram_multipliers.data();
        const auto* offsets = engram_offsets.data();
        const auto* sizes = engram_sizes.data();
        std::vector<const Bank*> shards;
        std::vector<std::int64_t> boundaries{0};
        for (int i = 0; i < g.ple_shards; ++i) {
            shards.push_back(&desc(lookup + "ngram_embedding.shard_" + std::to_string(i) + ".weight"));
            boundaries.push_back(boundaries.back() + shards.back()->rows);
        }
        const auto& layout = *shards.front();
        const bool batch_rows = batched_table(layout) && std::all_of(shards.begin(), shards.end(), [&](const Bank* shard) {
            return batched_table(*shard) && shard->encoding == layout.encoding && shard->width == width &&
                shard->fields.at("q").row_bytes == layout.fields.at("q").row_bytes && state_bytes(*shard) == state_bytes(layout);
        });
        const auto selected_count = std::size_t(tokens) * count;
        const auto code_bytes = batch_rows ? layout.fields.at("q").row_bytes : 0;
        const auto group_bytes = batch_rows ? state_bytes(layout) : 0;
        const bool direct = pinned && batch_rows;
        std::vector<std::uint8_t> code_rows(direct ? 0 : selected_count * code_bytes), group_rows(direct ? 0 : selected_count * group_bytes);
        const auto codes = direct ? std::span(pinned->codes.get(), selected_count * code_bytes) : std::span(code_rows);
        const auto groups = direct ? std::span(pinned->groups.get(), selected_count * group_bytes) : std::span(group_rows);
        if (std::getenv("SHIFTER_B70_DEBUG_ENGRAM")) std::fprintf(stderr, "engram: tokens %d count %d selected %zu code_bytes %zu group_bytes %zu width %d batch_rows %d\n", tokens, count, selected_count, std::size_t(code_bytes), std::size_t(group_bytes), width, int(batch_rows));
        std::vector<Bf16> scale_rows(batch_rows && !direct ? selected_count : 0);
        const auto scales = direct ? std::span(pinned->scales.get(), selected_count) : std::span(scale_rows);
        struct PendingRow { std::size_t shard, shard_row, output_row; std::int64_t row; };
        // A wide prompt hashes and reads its rows by ranges of tokens. It leaves the row cache of the narrow steps alone: filling it takes
        // longer than all the reads.
        const bool wide = batch_rows && tokens >= 128;
        const auto look_up = [&](int begin, int end, std::vector<PendingRow>& pending_rows) {
        for (int i = begin; i < end; ++i) {
            const int position = first + i;
            const int id = ids[position];
            std::array<int, 3> recent{id, g.eos, g.eos};
            for (int n = 1; n < g.ngrams && n <= position; ++n) {
                const int token = ids[position - n];
                if (token == g.eos) break;
                recent[n] = token;
            }
            auto hash = std::uint64_t(id) * std::uint64_t(mult[0]);
            for (int n = 1; n < g.ngrams; ++n) {
                hash ^= std::uint64_t(recent[n]) * std::uint64_t(mult[n]);
                for (int head = 0; head < g.ngram_heads; ++head) {
                    const int j = (n - 1) * g.ngram_heads + head;
                    if (sizes[j] <= 0) throw std::invalid_argument("Invalid Engram vocabulary size");
                    auto row = std::bit_cast<std::int64_t>(hash) % sizes[j];
                    if (row < 0) row += sizes[j];
                    row += offsets[j];
                    if (row < 0 || row >= boundaries.back()) throw std::invalid_argument("Engram row out of range");
                    const auto shard = std::upper_bound(boundaries.begin(), boundaries.end(), row) - boundaries.begin() - 1;
                    const auto shard_row = std::size_t(row - boundaries[shard]);
                    const auto output_row = std::size_t(i) * count + j;
                    if (batch_rows) {
                        auto q_out = std::as_writable_bytes(std::span(codes.data() + output_row * code_bytes, code_bytes));
                        auto r_out = std::as_writable_bytes(std::span(groups.data() + output_row * group_bytes, group_bytes));
                        auto co_out = std::as_writable_bytes(std::span(scales.data() + output_row, std::size_t{1}));
                        if (wide) {
                            read_table_row(*shards[shard], shard_row, q_out, r_out);
                            read_table(shards[shard]->fields.at("co"), shard_row * sizeof(Bf16), co_out);
                            continue;
                        }
                        const auto cached = engram_rows.find(row);
                        if (cached != engram_rows.end()) {
                            if (timing) ++timing->decode_engram_cache_hits;
                            const auto* source = cached->second.data();
                            std::memcpy(q_out.data(), source, code_bytes);
                            std::memcpy(r_out.data(), source + code_bytes, group_bytes);
                            std::memcpy(co_out.data(), source + code_bytes + group_bytes, sizeof(Bf16));
                        } else {
                            if (timing) ++timing->decode_engram_cache_misses;
                            pending_rows.push_back({std::size_t(shard), shard_row, output_row, row});
                        }
                    } else {
                        auto staged = packed(*shards[shard], int(shard_row), 1);
                        auto* output = embedding + output_row * width;
                        settle(ops::materialize_packed_rows(queue, staged.view, staged.encoding, 0, 1, output));
                    }
                }
            }
        }
        };
        std::vector<PendingRow> pending_rows;
        if (wide) read_in_parallel(engram_workers, tokens, [&](int begin, int end) { std::vector<PendingRow> none; look_up(begin, end, none); });
        else look_up(0, tokens, pending_rows);
        const auto read_pending = [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                const auto& pending = pending_rows[i];
                const auto& fields = shards[pending.shard]->fields;
                auto q_out = std::as_writable_bytes(std::span(codes.data() + pending.output_row * code_bytes, code_bytes));
                auto r_out = std::as_writable_bytes(std::span(groups.data() + pending.output_row * group_bytes, group_bytes));
                auto co_out = std::as_writable_bytes(std::span(scales.data() + pending.output_row, std::size_t{1}));
                read_table_row(*shards[pending.shard], pending.shard_row, q_out, r_out);
                fields.at("co").read(file, pending.shard_row * sizeof(Bf16), co_out);
            }
        };
        if (pending_rows.size() >= 16) {
            constexpr int workers = EngramReadWorkers::count;
            std::array<std::exception_ptr, workers> errors{};
            const auto run = [&](int worker) {
                try { read_pending(pending_rows.size() * worker / workers, pending_rows.size() * (worker + 1) / workers); }
                catch (...) { errors[worker] = std::current_exception(); }
            };
            if (!engram_workers) engram_workers.emplace();
            engram_workers->run(run);
            for (const auto& error : errors) if (error) std::rethrow_exception(error);
        } else read_pending(0, pending_rows.size());
        constexpr std::size_t cache_limit = 64u << 20;
        const auto row_bytes = code_bytes + group_bytes + sizeof(Bf16);
        for (const auto& pending : pending_rows) {
            if (row_bytes > cache_limit - engram_row_cache_bytes) break;
            std::vector<std::byte> data(row_bytes);
            std::memcpy(data.data(), codes.data() + pending.output_row * code_bytes, code_bytes);
            std::memcpy(data.data() + code_bytes, groups.data() + pending.output_row * group_bytes, group_bytes);
            std::memcpy(data.data() + code_bytes + group_bytes, scales.data() + pending.output_row, sizeof(Bf16));
            if (engram_rows.emplace(pending.row, std::move(data)).second) engram_row_cache_bytes += row_bytes;
        }
        if (timing) timing->decode_engram_host_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - engram_start).count();
        EngramHost host;
        engram_batchable = batch_rows;
        host.batch_rows = batch_rows; host.code_bytes = code_bytes; host.group_bytes = group_bytes;
        host.selected_count = selected_count; host.encoding = layout.encoding; host.width = width;
        if (direct) host.pinned = pinned;
        host.codes = std::move(code_rows); host.groups = std::move(group_rows); host.scales = std::move(scale_rows);
        return host;
    }

    void engram(std::span<const int> ids, int first, int tokens, const std::string& base, Bf16* residual,
                VerifierPrefixes* prefixes = nullptr) {
        const auto engram_start = std::chrono::steady_clock::now();
        static const bool et_on = std::getenv("SHIFTER_B70_ENGRAM_TIMES") != nullptr;
        std::chrono::steady_clock::time_point et[10];
        int et_n = 0;
        const auto et_mark = [&] { if (et_on && et_n < 10) et[et_n++] = std::chrono::steady_clock::now(); };
        et_mark();
        TimedSection t_all("engram.t_all");
        { TimedSection warm_section("engram.wait_warm"); if (engram_warm.valid()) engram_warm.get(); }
        auto embedding = allocate<Bf16>(std::size_t(tokens) * g.engram_dim);
        EngramHost host = [&] {
            TimedSection prefetch_section(engram_prefetch.valid() ? "engram.wait_prefetch" : "engram.host_inline");
            return engram_prefetch.valid() ? engram_prefetch.get() : engram_host(ids, first, tokens, base, embedding.get());
        }();
        engram_prefetch = {};
        et_mark();   // 1: prefetch done
        const bool batch_rows = host.batch_rows;
        const auto selected_count = host.selected_count;
        auto& codes = host.codes; auto& groups = host.groups; auto& scales = host.scales;
        const int width = host.width;
        const auto lookup_unused = 0; (void)lookup_unused;
        const auto materialize_start = std::chrono::steady_clock::now();
        const Bf16* dense_input = embedding.get();
        if (batch_rows) {
            TimedSection copy_section("engram.copy");
            EngramRows rows = host.pinned ? std::move(*host.pinned) :
                EngramRows{allocate_pinned<std::uint8_t>(codes.size()), allocate_pinned<std::uint8_t>(groups.size()), allocate_pinned<Bf16>(scales.size())};
            const auto& [device_codes, device_groups, device_scales] = rows;
            if (!host.pinned) {
                std::copy(codes.begin(), codes.end(), device_codes.get());
                std::copy(groups.begin(), groups.end(), device_groups.get());
                std::copy(scales.begin(), scales.end(), device_scales.get());
            }
            const ops::PackedRowView view{device_codes.get(), device_groups.get(), device_scales.get(),
                                          nullptr, nullptr, nullptr, width, false};
            TimedSection materialize_section("engram.materialize_submit");
            settle(ops::materialize_packed_rows(queue, view, host.encoding, 0, int(selected_count), embedding.get()));
        }
        const auto projection_start = std::chrono::steady_clock::now();
        et_mark();   // 2: copies + materialize submitted
        TimedSection t_pre_proj("engram.t_pre_proj");
        TimedSection projection_section("engram.proj_submit");
        if (active_timing) {
            active_timing->decode_engram_lookup_seconds += std::chrono::duration<double>(projection_start - engram_start).count();
            active_timing->decode_engram_materialize_seconds += std::chrono::duration<double>(projection_start - materialize_start).count();
        }
        const auto& key_bank = desc(base + "key_proj.weight");
        const auto& value_bank = desc(base + "value_proj.weight");
        const bool pair = tokens <= 4 && !key_bank.packed && !value_bank.packed &&
            key_bank.width == value_bank.width;
        const auto* key_weights = pair ? resident_bf16(key_bank) : nullptr;
        const auto* value_weights = pair ? resident_bf16(value_bank) : nullptr;
        auto key = allocate<Bf16>(0), value = allocate<Bf16>(0);
        if (key_weights && value_weights) {
            key = allocate<Bf16>(std::size_t(tokens) * key_bank.rows);
            value = allocate<Bf16>(std::size_t(tokens) * value_bank.rows);
            if (ablating("engramproj")) { std::fill_n(key.get(), std::size_t(tokens) * key_bank.rows, Bf16{}); std::fill_n(value.get(), std::size_t(tokens) * value_bank.rows, Bf16{}); }
            else if (tokens <= 4 && key_bank.width == 2048 && key_bank.rows % 2 == 0 && value_bank.rows % 2 == 0 &&
                     (key_bank.rows + value_bank.rows) % 16 == 0 && !std::getenv("SHIFTER_B70_SERIAL_ENGRAM_PROJECTION"))
                settle(ops::project_bf16_pair_decode(queue, embedding.get(), key_weights, value_weights, tokens,
                    key_bank.rows, value_bank.rows, key.get(), value.get()));
            else
            settle(ops::project_bf16_pair(queue, embedding.get(), key_weights, value_weights, tokens, key_bank.width,
                key_bank.rows, value_bank.rows, key.get(), value.get()));
        } else {
            { TimedSection t_key("engram.t_key_linear"); key = linear(dense_input, key_bank, tokens, false, true); }
            { TimedSection t_val("engram.t_value_linear"); value = linear(dense_input, value_bank, tokens, false, true); }
        }
        const auto apply_start = std::chrono::steady_clock::now();
        et_mark();   // 3: projections submitted
        TimedSection apply_section("engram.apply_submit");
        if (active_timing) active_timing->decode_engram_projection_seconds +=
            std::chrono::duration<double>(apply_start - projection_start).count();
        TimedSection t_gain("engram.t_gains");
        const auto key_gain = f32_gain(base + "norm_key.weight");
        const auto query_gain = f32_gain(base + "norm_query.weight");
        const auto conv_gain = f32_gain(base + "norm_conv.weight");
        const auto conv = bf16_gain(desc(base + "conv1d.weight"));
        TimedSection t_alloc("engram.t_alloc");
        // The ESIMD window kernels only need the normalized gated rows and one float gate per (token, stream) row.
        const bool engram_esimd = engram_esimd_supported(queue, streams(tokens), g.ple_taps, prefixes != nullptr);
        auto nk = gpu_workspace<Bf16>(engram_esimd ? std::size_t(tokens) * g.streams * 2 : std::size_t(tokens) * g.full_width());
        auto nq = gpu_workspace<Bf16>(engram_esimd ? 0 : std::size_t(tokens) * g.full_width());
        auto gate = gpu_workspace<Bf16>(engram_esimd ? 0 : std::size_t(tokens) * g.full_width());
        auto ng = gpu_workspace<Bf16>(std::size_t(tokens) * g.full_width());
        if (!engram_history)
            engram_history = zero_state<Bf16>(std::size_t(g.ple_taps - 1) * g.ngrams * g.full_width(), export_in_memory);
        if (prefixes && !prefixes->engram_history)
            prefixes->engram_history = allocate_device<Bf16>(std::size_t(tokens) * (g.ple_taps - 1) * g.ngrams * g.full_width());
        et_mark();   // 4: gains + workspaces ready
        TimedSection t_apply("engram.t_apply");
        settle(apply_engram(queue, streams(tokens), key.get(), value.get(),
            {key_gain.pointer, query_gain.pointer, conv_gain.pointer, conv.pointer}, {nk.get(), nq.get(), gate.get(), ng.get()},
            g.ple_taps, g.ngrams, g.eps, engram_history.get(), residual, {},
            prefixes ? prefixes->engram_history.get() : nullptr));
        et_mark();   // 5: apply submitted
        if (et_on && et_n == 6) {
            std::fprintf(stderr, "engram_times tokens=%d: prefetch_wait %.2f copy+mat %.2f proj %.2f gains+alloc %.2f apply_submit %.2f ms\n", tokens,
                1e3 * std::chrono::duration<double>(et[1] - et[0]).count(), 1e3 * std::chrono::duration<double>(et[2] - et[1]).count(),
                1e3 * std::chrono::duration<double>(et[3] - et[2]).count(), 1e3 * std::chrono::duration<double>(et[4] - et[3]).count(),
                1e3 * std::chrono::duration<double>(et[5] - et[4]).count());
        }
        if (active_timing) active_timing->decode_engram_apply_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - apply_start).count();
    }
};

}  // namespace

std::vector<float> forward_tokens(sycl::queue& queue, const std::filesystem::path& artifact,
                                  const Tree& inventory, std::span<const int> token_ids,
                                  const LayerObserver& observe, const ScoreObserver& observe_scores, int score_from,
                                  std::size_t resident_weight_budget, bool a8_projections, int prefill_chunk, bool protected_kv, bool xmx_router, bool gpu_attention_prepare, bool fast_router, bool matrix_attention) {
    if (prefill_chunk <= 0) throw std::invalid_argument("Invalid Qwen4 scoring chunk");
    EngineState engine;
    const EngineScope scope(engine);
    TokenForward forward(queue, artifact, inventory, resident_weight_budget, protected_kv, true, xmx_router, gpu_attention_prepare, fast_router, matrix_attention);
    forward.set_lanes_only_default(a8_projections);   // A8 prefill never reads the row-major experts
    return forward.run(token_ids, observe, observe_scores, score_from, 0, prefill_chunk, nullptr, a8_projections);
}

VerifierParity check_verifier_parity(sycl::queue& queue, const std::filesystem::path& artifact,
                                     const Tree& inventory, std::span<const int> token_ids,
                                     int window, std::size_t resident_weight_budget, bool protected_kv) {
    if (token_ids.empty() || window <= 1)
        throw std::invalid_argument("Verifier parity requires a nonempty sequence and window greater than one");
    // Both sides start from an empty protected cache and exercise cached verifier
    // semantics, regardless of whether the first test window has five or more rows.
    EngineState engine;
    const EngineScope scope(engine);
    TokenForward forward(queue, artifact, inventory, resident_weight_budget, protected_kv, false);
    const Geometry geometry(inventory);
    const auto hidden_width = std::size_t(geometry.full_width());
    const auto layer_count = geometry.layers.size();
    std::vector<Bf16> states(token_ids.size() * layer_count * hidden_width);
    const auto save_layer = [&](int position, int layer, const LayerTrace& trace) {
        if (trace.residual.size() != hidden_width) throw std::runtime_error("Verifier state shape changed");
        const auto offset = (std::size_t(position) * layer_count + layer) * hidden_width;
        std::copy(trace.residual.begin(), trace.residual.end(), states.begin() + offset);
    };
    std::vector<float> batched;
    const auto collect = [&](std::span<const float> row) { batched.insert(batched.end(), row.begin(), row.end()); };
    forward.run(token_ids, save_layer, collect, 0, 0, window);
    forward.reset();
    VerifierParity result;
    std::size_t offset = 0;
    const auto compare_layer = [&](int position, int layer, const LayerTrace& trace) {
        if (trace.residual.size() != hidden_width) throw std::runtime_error("Verifier state shape changed");
        const auto start = (std::size_t(position) * layer_count + layer) * hidden_width;
        for (std::size_t i = 0; i < hidden_width; ++i)
            if (trace.residual[i] != states[start + i]) ++result.state_mismatches;
        result.state_values += hidden_width;
    };
    const auto compare = [&](std::span<const float> row) {
        if (offset > batched.size() || row.size() > batched.size() - offset)
            throw std::runtime_error("Verifier parity output shape changed");
        for (std::size_t i = 0; i < row.size(); ++i) {
            const float expected = batched[offset + i], actual = row[i];
            if (std::bit_cast<std::uint32_t>(expected) != std::bit_cast<std::uint32_t>(actual)) ++result.mismatches;
            result.max_absolute_difference = std::max(result.max_absolute_difference, std::fabs(expected - actual));
        }
        offset += row.size();
        ++result.rows;
    };
    forward.run(token_ids, compare_layer, compare, 0, 0, 1);
    if (offset != batched.size()) throw std::runtime_error("Verifier parity output row count changed");
    result.values = offset;
    return result;
}

VerifierParity check_verifier_transaction(sycl::queue& queue, const std::filesystem::path& artifact,
                                          const Tree& inventory, std::span<const int> token_ids,
                                          int prefix, int window, int keep, std::size_t resident_weight_budget, bool protected_kv) {
    EngineState engine;
    const EngineScope scope(engine);
    TokenForward forward(queue, artifact, inventory, resident_weight_budget, protected_kv);
    return forward.check_transaction(token_ids, prefix, window, keep);
}

MtpProbe probe_mtp(sycl::queue& queue, const std::filesystem::path& artifact,
                   const Tree& inventory, std::span<const int> token_ids,
                   int prefix, int depth, std::size_t resident_weight_budget) {
    EngineState engine;
    const EngineScope scope(engine);
    TokenForward forward(queue, artifact, inventory, resident_weight_budget);
    return forward.probe_draft(token_ids, prefix, depth);
}

MtpRounds check_mtp_rounds(sycl::queue& queue, const std::filesystem::path& artifact,
                           const Tree& inventory, std::span<const int> token_ids,
                           int prefix, int depth, int rounds, std::size_t resident_weight_budget, bool adaptive,
                           const std::vector<double>& depth_costs_ms, bool exercise_sparse_index, bool protected_kv, bool fast_router) {
    // HIP's small fresh-prefill shortcut is disabled when MTP is configured.
    EngineState engine;
    const EngineScope scope(engine);
    TokenForward forward(queue, artifact, inventory, resident_weight_budget, protected_kv, false, false, false, fast_router);
    return forward.check_draft_rounds(token_ids, prefix, depth, rounds, adaptive, depth_costs_ms, exercise_sparse_index);
}

ForwardTiming time_forward_tokens(sycl::queue& queue, const std::filesystem::path& artifact,
                                  const Tree& inventory, std::span<const int> token_ids,
                                  int prefill_tokens, int prefill_chunk, bool a8_projections,
                                  std::size_t resident_weight_budget, int warmups, bool protected_kv, bool xmx_router, bool gpu_attention_prepare, bool matrix_attention) {
    if (warmups < 0) throw std::invalid_argument("Forward timing warmups must be nonnegative");
    EngineState engine;
    const EngineScope scope(engine);
    TokenForward forward(queue, artifact, inventory, resident_weight_budget, protected_kv, true, xmx_router, gpu_attention_prepare, false, matrix_attention);
    forward.set_lanes_only_default(a8_projections);   // A8 prefill never reads the row-major experts
    for (int i = 0; !std::getenv("SHIFTER_B70_EXPORT_STATE") && i < warmups; ++i) {
        ForwardTiming warmup;
        forward.run(token_ids, {}, {}, 0, prefill_tokens, prefill_chunk, &warmup, a8_projections);
        forward.reset();
    }
    ForwardTiming timing;
    timing.final_logits = forward.run(
        token_ids, {}, {}, 0, prefill_tokens, prefill_chunk, &timing, a8_projections);
    const auto& logits = timing.final_logits;
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float score) { return std::isfinite(score); }))
        throw std::runtime_error("Qwen4 timing run produced invalid logits");
    timing.top_token = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (const char* dump = std::getenv("SHIFTER_B70_DUMP_FINAL_LOGITS")) {   // diagnostic: raw float32 logits of the last position
        if (std::FILE* file = std::fopen(dump, "wb")) { std::fwrite(logits.data(), sizeof(float), logits.size(), file); std::fclose(file); }
    }
    return timing;
}

struct InProcessPrefill::Impl {
    nlohmann::json inventory;
    EngineState engine;
    std::unique_ptr<TokenForward> owned;      // built, called and destroyed under the engine's scope
    std::thread worker;
    std::exception_ptr failure;
    Result result;
    Impl(sycl::queue& queue, const std::filesystem::path& artifact, const nlohmann::json& description, std::size_t budget,
         std::shared_ptr<ExternalWeights> weights)
        : inventory(description) {
        const EngineScope scope(engine);
        owned = std::make_unique<TokenForward>(queue, artifact, inventory, budget, true, true, true, true, false, false);
        auto& forward = *owned;
        forward.set_lanes_only_default(true);
        forward.enable_in_process(std::move(weights));
    }
    ~Impl() {
        if (worker.joinable()) worker.join();
        const EngineScope scope(engine);
        owned.reset();
    }
    struct Bound {
        EngineScope scope;
        TokenForward& forward;
        TokenForward* operator->() { return &forward; }
    };
    Bound forward() { return {EngineScope(engine), *owned}; }     // bound until the end of the full expression

    void run(const std::vector<int>& token_ids, const PromptFeatures& features, int window, const Chunk* chunk = nullptr) {
        const EngineScope scope(engine);
        auto& forward = *owned;
        using Clock = std::chrono::steady_clock;
        const auto seconds = [](auto from, auto to) { return std::chrono::duration<double>(to - from).count(); };
        forward.reset_issue_seconds();
        const auto begun = Clock::now();
        forward.begin_external_prompt(features);
        ForwardTiming timing;
        const auto started = Clock::now();
        const int n = int(token_ids.size());
        result = {};
        forward.set_export_window(window > 0 && window < n ? window : 0);
        if (chunk) {
            result.logits = forward.run_chunk(token_ids, *chunk, timing);
            if (!chunk->scores && forward.stage_output()) {
                result.rows = forward.stage_output();
                result.rows_bytes = std::size_t(n - chunk->first) * forward.row_bytes();
            }
        } else result.logits = forward.run(token_ids, {}, {}, 0, n, window > 0 && window < n ? window : n, &timing, true);
        const auto ran = Clock::now();
        forward.wait_queue();
        const auto drained = Clock::now();
        result.seconds = seconds(started, drained);
        result.stats = {{"plan", seconds(begun, started)}, {"run", seconds(started, ran)}, {"drain", seconds(ran, drained)},
                        {"issue", forward.issue_seconds()},
                        {"embedding", timing.prefill_embedding_seconds}, {"mix", timing.prefill_mix_seconds},
                        {"gdn", timing.prefill_gdn_seconds}, {"attention", timing.prefill_full_attention_seconds},
                        {"experts", timing.prefill_experts_seconds}, {"head", timing.prefill_head_seconds},
                        {"router", timing.prefill_router_seconds}, {"engram", timing.prefill_engram_seconds}};
        result.stats.push_back({"dense_built_mb", double(forward.take_dense_built()) / 1048576.0});
        result.stats.push_back({"resident_mb", double(forward.resident_bytes()) / 1048576.0});
        result.stats.push_back({"banks_mb", double(forward.bank_bytes()) / 1048576.0});
        const auto calls = forward.take_scratch_calls();
        result.stats.insert(result.stats.end(), {{"alloc_s", calls.allocate_seconds}, {"alloc_n", double(calls.allocates)},
                                                 {"free_s", calls.free_seconds}, {"free_n", double(calls.frees)}});
        result.host_trace = forward.take_host_marks();
        result.repack_trace = forward.take_trace();
        const auto counters = forward.external_counters();
        result.miss_bytes = counters[0];
        result.file_bytes = counters[1];
        result.copied_dense_bytes = counters[2];
        if (!chunk) forward.reset();       // a stage keeps its state for the next chunk
    }
};

InProcessPrefill::InProcessPrefill(sycl::queue& queue, const std::filesystem::path& artifact, const nlohmann::json& inventory,
                                   std::size_t resident_weight_budget, std::shared_ptr<ExternalWeights> weights)
    : impl_(std::make_unique<Impl>(queue, artifact, inventory, resident_weight_budget, std::move(weights))) {}

InProcessPrefill::~InProcessPrefill() = default;

void InProcessPrefill::set_direct_sink(const std::string& key, void* pointer, std::size_t bytes) { impl_->forward()->set_direct_sink(key, pointer, bytes); }
void InProcessPrefill::clear_direct_sinks() { impl_->forward()->clear_direct_sinks(); }
void InProcessPrefill::trim() { impl_->forward()->trim_resident(); }
void InProcessPrefill::map_tables() { impl_->forward()->map_tables(); }
void InProcessPrefill::set_budget(std::size_t grant_bytes, std::size_t arena_bytes, bool keep) { impl_->forward()->configure_memory(grant_bytes, arena_bytes, keep); }
void InProcessPrefill::set_slice(int tokens) { impl_->forward()->set_slice(tokens); }
void InProcessPrefill::set_lane_store(bool enabled) { impl_->forward()->set_lane_store(enabled); }
void InProcessPrefill::set_lane_slots(const std::vector<bool>& layers) { impl_->forward()->set_lane_slots(layers); }

InProcessPrefill::MemoryReport InProcessPrefill::memory(bool reset_peaks, bool sites_wanted) {
    auto& ledger = impl_->engine.ledger;
    MemoryReport report;
    std::map<std::tuple<std::string, std::string>, std::pair<std::size_t, std::size_t>> sites, peak_sites;
    static const char* const kind_names[] = {"device", "shared", "host"};
    // "R ns::Class::function(args)" becomes "Class::function:line"
    const auto place = [](const char* tag, const char* function, unsigned line) {
        std::string name = function ? function : "?";
        name = name.substr(0, name.find('('));
        name = name.substr(name.rfind(' ') == std::string::npos ? 0 : name.rfind(' ') + 1);
        const auto last = name.rfind("::");
        const auto before = last == std::string::npos || last == 0 ? std::string::npos : name.rfind("::", last - 1);
        if (before != std::string::npos) name = name.substr(before + 2);
        if (name.rfind("sycl_backend::", 0) == 0) name = name.substr(14);
        return (tag ? std::string(tag) + " " : std::string()) + name + ":" + std::to_string(line);
    };
    {
        const std::lock_guard lock(ledger.mutex);
        report.device = ledger.current[MemoryLedger::device];
        report.shared = ledger.current[MemoryLedger::shared];
        report.host = ledger.current[MemoryLedger::host];
        report.device_peak = ledger.peak[MemoryLedger::device];
        report.shared_peak = ledger.peak[MemoryLedger::shared];
        report.host_peak = ledger.peak[MemoryLedger::host];
        report.gpu_peak = ledger.gpu_peak;
        report.in_use_peak = ledger.in_use_peak;
        if (sites_wanted) {
            for (const auto& [pointer, entry] : ledger.live) {
                auto& site = sites[{kind_names[entry.kind], place(entry.tag, entry.function, entry.line)}];
                site.first += entry.bytes;
                ++site.second;
            }
            for (const auto& [pointer, entry] : ledger.arena_live) {
                auto& site = sites[{"in-arena", place(nullptr, entry.function, entry.line)}];
                site.first += entry.bytes;
                ++site.second;
            }
            for (const auto& [key, value] : ledger.peak_sites) {
                auto& site = peak_sites[{kind_names[std::get<0>(key)], place(std::get<1>(key), std::get<2>(key), std::get<3>(key))}];
                site.first += value.first;
                site.second += value.second;
            }
        }
    }
    for (const auto& [key, value] : peak_sites) report.peak_sites.push_back({std::get<0>(key), std::get<1>(key), value.first, value.second});
    std::sort(report.peak_sites.begin(), report.peak_sites.end(), [](const auto& a, const auto& b) { return a.bytes > b.bytes; });
    for (const auto& [key, value] : sites) report.sites.push_back({std::get<0>(key), std::get<1>(key), value.first, value.second});
    std::sort(report.sites.begin(), report.sites.end(), [](const auto& a, const auto& b) { return a.bytes > b.bytes; });
    {
        const auto arena = impl_->forward()->arena_stats();
        report.arena_capacity = arena.capacity; report.arena_used = arena.used; report.arena_peak = arena.peak;
        report.arena_served = arena.served; report.arena_refused = arena.refused;
    }
    if (sites_wanted) {
        const auto cached = impl_->forward()->cached_bytes();
        report.cached_device = cached.first;
        report.cached_shared = cached.second;
    }
    if (reset_peaks) ledger.reset_peaks();
    return report;
}

void InProcessPrefill::start(std::span<const int> token_ids, const PromptFeatures& features, int window) {
    if (impl_->worker.joinable()) throw std::logic_error("a prefill is already running");
    impl_->failure = nullptr;
    impl_->forward()->begin_exports();
    impl_->worker = std::thread([impl = impl_.get(), tokens = std::vector<int>(token_ids.begin(), token_ids.end()), features, window] {
        try { impl->run(tokens, features, window); } catch (...) { impl->failure = std::current_exception(); }
        impl->forward()->close_exports();
    });
}

void InProcessPrefill::set_media(PromptMedia media) { impl_->forward()->set_media(std::move(media)); }
void InProcessPrefill::set_layers(int first, int stop) { impl_->forward()->set_layers(first, stop); }
int InProcessPrefill::chunk_end() { return impl_->forward()->stage_end; }

void InProcessPrefill::drop_state() {
    if (impl_->worker.joinable()) throw std::logic_error("a prefill is running");
    impl_->forward()->wait_queue();
    impl_->forward()->reset();
}

void InProcessPrefill::adopt(int position, int limit, const std::map<std::string, std::vector<char>>& planes) {
    if (impl_->worker.joinable()) throw std::logic_error("a prefill is running");
    impl_->forward()->wait_queue();
    try { impl_->forward()->adopt(position, limit, planes); }
    catch (...) { impl_->forward()->reset(); throw; }
}

void InProcessPrefill::start_chunk(std::span<const int> token_ids, const Chunk& chunk, const PromptFeatures& features) {
    if (impl_->worker.joinable()) throw std::logic_error("a prefill is already running");
    if (chunk.first < 0 || std::size_t(chunk.first) >= token_ids.size()) throw std::invalid_argument("an empty chunk");
    impl_->failure = nullptr;
    impl_->forward()->begin_exports();
    impl_->forward()->stage_rows(chunk, int(token_ids.size()) - chunk.first);
    impl_->worker = std::thread([impl = impl_.get(), tokens = std::vector<int>(token_ids.begin(), token_ids.end()), chunk, features] {
        try { impl->run(tokens, features, 0, &chunk); }
        catch (...) {
            impl->failure = std::current_exception();
            try { impl->forward()->reset(); } catch (...) {}       // half a chunk is no state to go on from
        }
        impl->forward()->close_exports();
    });
}

std::vector<InProcessPrefill::Plane> InProcessPrefill::layer(int layer) {
    std::vector<Plane> planes;
    for (auto& view : impl_->forward()->wait_exported(layer)) planes.push_back({std::move(view.name), view.data, view.bytes});
    return planes;
}

InProcessPrefill::Result InProcessPrefill::finish() {
    if (!impl_->worker.joinable()) throw std::logic_error("no prefill is running");
    impl_->forward()->abandon_exports();   // the importer is done (or gone): a window waiting for it to take earlier units goes on
    impl_->worker.join();
    if (impl_->failure) std::rethrow_exception(impl_->failure);
    return std::move(impl_->result);
}

InProcessPrefill::Result InProcessPrefill::prefill(std::span<const int> token_ids, const PromptFeatures& features) {
    start(token_ids, features);
    auto result = finish();
    for (auto& view : impl_->forward()->exported_planes()) result.planes.push_back({std::move(view.name), view.data, view.bytes});
    return result;
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
