#pragma once
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace shifter_native::host {

// Runs one round at a time on a thread of its own, while the caller publishes the round before it. Both sides spin for a while before they
// sleep: a round takes a few milliseconds, and waking a thread would cost a noticeable part of what this saves.
class RoundWorker {
public:
    RoundWorker() : thread_([this] { run(); }) {}
    ~RoundWorker() {
        wait();
        state_.store(Stop, std::memory_order_release);
        state_.notify_all();
        thread_.join();
    }
    RoundWorker(const RoundWorker&) = delete;
    RoundWorker& operator=(const RoundWorker&) = delete;
    // `round` handles its own errors. The one before it has ended.
    void start(std::function<void()> round) {
        wait();
        round_ = std::move(round);
        state_.store(Busy, std::memory_order_release);
        state_.notify_all();
    }
    // Until no round runs; at once on the worker's own thread, which works for the round.
    void wait() const {
        if (state_.load(std::memory_order_acquire) == Busy && std::this_thread::get_id() != thread_.get_id()) leave(Busy, std::chrono::milliseconds(50));
    }

private:
    enum State : int { Idle, Busy, Stop };
    void leave(State state, std::chrono::microseconds spin) const {
        const auto until = std::chrono::steady_clock::now() + spin;
        for (unsigned n = 1; state_.load(std::memory_order_acquire) == state; ++n) {
#if defined(__x86_64__)
            _mm_pause();
#endif
            if (n % 256 == 0 && std::chrono::steady_clock::now() > until) state_.wait(state, std::memory_order_acquire);
        }
    }
    void run() {
        for (;;) {
            leave(Idle, std::chrono::milliseconds(2));
            if (state_.load(std::memory_order_acquire) == Stop) return;
            round_();
            state_.store(Idle, std::memory_order_release);
            state_.notify_all();
        }
    }
    std::function<void()> round_;
    std::atomic<int> state_{Idle};
    std::thread thread_;        // last: it uses the others
};

}  // namespace shifter_native::host
