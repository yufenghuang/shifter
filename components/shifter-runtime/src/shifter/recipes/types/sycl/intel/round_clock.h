#pragma once
// SHIFTER_ROUND_CLOCK=file: when the card ended what the host gave it, on the host's clock (CLOCK_MONOTONIC, Python's perf_counter), without a command
// of its own on the card: a thread looks at the events of the launches and notes when each is complete. Of the launches behind a host wait the first
// first() are followed one by one, later ones by the last of each submission. Measurement only: one core is busy while something is followed.
// One belongs to the queue of one card; the queue's owner destroys it while the queue is alive, and the file is written then.
//   file: a line each, times in us: "launch NUMBER FROM TO END LABEL": the host's call from .. to, the card's end; NUMBER counts from the last host wait
//                                   "submitted NUMBER FROM TO END": a whole submission, NUMBER launches since the wait
//                                   "mark TIME LABEL": the host was there
#include "shifter/native/host/sycl_overrides.h"
#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace shifter_sycl {

class RoundClock {
public:
    static std::uint32_t first() {                                   // SHIFTER_ROUND_CLOCK_FIRST: 2000 follows every launch of a pass
        static const char* const count = shifter::host::sycl_diagnostics.round_clock_first.get();
        static const std::uint32_t n = count ? std::uint32_t(std::atoi(count)) : 60;
        return n;
    }
    static const char* wanted() {
        static const char* const file = shifter::host::sycl_diagnostics.round_clock.get();
        return file && *file ? file : nullptr;
    }
    static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    RoundClock() : ring_(kRing), thread_([this] { follow(); }) {}
    RoundClock(const RoundClock&) = delete;
    ~RoundClock() {
        stop_ = true;
        thread_.join();
        if (FILE* out = std::fopen(wanted(), "a")) {
            for (const Entry& e : ended_) print(out, e);
            for (const Mark& m : marks_) std::fprintf(out, "mark %.1f %s\n", m.at, m.label);
            if (dropped_) std::fprintf(out, "dropped %llu\n", (unsigned long long)dropped_);
            std::fclose(out);
        }
    }

    // Around one launch on `queue`, by the thread that submits.
    bool follows() const { return number_ < first(); }
    void launch(sycl::queue& queue, double from, const std::string& label) {
        const std::uint32_t n = number_++;
        if (n < first()) push(queue, n, from, &label);
    }
    void skip() { ++number_; }
    void submitted(sycl::queue& queue, double from) { push(queue, number_, from, nullptr); }
    void waited() { number_ = 0; }                                   // the next launch is the first behind a host wait
    void mark(const char* label) { marks_.push_back({now(), label}); }

private:
    struct Entry { std::uint32_t number = 0; bool whole = false; double from = 0, to = 0, end = 0; std::string label; std::optional<sycl::event> event; };
    struct Mark { double at; const char* label; };
    static constexpr std::size_t kRing = 16384;

    static void print(FILE* out, const Entry& e) {
        std::fprintf(out, "%s %u %.1f %.1f %.1f %s\n", e.whole ? "submitted" : "launch", e.number, e.from, e.to, e.end, e.label.c_str());
    }
    void push(sycl::queue& queue, std::uint32_t number, double from, const std::string* label) {
        const double to = now();
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head - tail_.load(std::memory_order_acquire) == kRing) { ++dropped_; return; }
        Entry& e = ring_[head % kRing];
        e.number = number, e.whole = !label, e.from = from, e.to = to, e.end = 0;
        e.label = label ? *label : std::string();
        e.event = queue.ext_oneapi_get_last_event();
        head_.store(head + 1, std::memory_order_release);
    }
    void follow() {
        for (;;) {
            const std::size_t tail = tail_.load(std::memory_order_relaxed);
            if (tail == head_.load(std::memory_order_acquire)) {
                if (stop_) return;
                pause();
                continue;
            }
            Entry& e = ring_[tail % kRing];
            try {
                while (!stop_ && e.event && e.event->get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) pause();
                e.end = stop_ ? 0 : now();
            } catch (...) { e.end = -1; }                            // the queue reports it to its own user
            e.event.reset();
            ended_.push_back(std::move(e));
            tail_.store(tail + 1, std::memory_order_release);
        }
    }
    static void pause() {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }

    std::vector<Entry> ring_;
    std::vector<Entry> ended_;                                       // the thread's until it has joined
    std::vector<Mark> marks_;
    std::atomic<std::size_t> head_{0}, tail_{0};
    std::atomic<bool> stop_{false};
    std::uint32_t number_ = 0;
    std::uint64_t dropped_ = 0;
    std::thread thread_;                                             // last: it uses the others
};

}  // namespace shifter_sycl
