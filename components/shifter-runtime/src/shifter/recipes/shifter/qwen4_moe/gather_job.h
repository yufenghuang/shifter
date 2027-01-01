// SPDX-License-Identifier: Apache-2.0
// One gather of a wide chunk's input rows: its token rows, then, if deferred, its Engram rows, in pieces that the pool's tasks and the
// waiting thread claim. The waiting thread takes what nobody has started: a sleeping task needed 1.0-1.4 ms to wake (RTX 5090 host) for a
// gather of 0.15 ms, and one that comes late finds nothing to do.
#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <latch>
#include <mutex>

namespace shifter_native::models::qwen4_moe {

class GatherJob {
public:
    using Rows = std::function<void(std::size_t, std::size_t)>;

    // `token_rows` must live until finish_tokens returns. An empty `engram_rows` means that nothing is deferred.
    GatherJob(std::size_t rows, std::size_t pieces, const Rows& token_rows, Rows engram_rows)
        : rows_(rows), engram_rows_(std::move(engram_rows)), tokens_(pieces, &token_rows), engram_(engram_rows_ ? pieces : 0, &engram_rows_) {}

    void work() noexcept {
        run(tokens_);
        run(engram_);
    }
    void finish_tokens() {
        run(tokens_);
        tokens_.wait();
        if (!tokens_.failure) return;
        cancel_engram();
        std::rethrow_exception(tokens_.failure);
    }
    void finish_engram() {
        run(engram_);
        engram_.wait();
        if (engram_.failure) std::rethrow_exception(engram_.failure);
    }
    // Pieces that nobody has started are dropped; the inputs are free when this returns.
    void cancel_engram() noexcept {
        while (engram_.next.fetch_add(1) < engram_.pieces) engram_.left.count_down();
        engram_.wait();
    }

private:
    struct Part {
        Part(std::size_t pieces, const Rows* rows) : pieces(pieces), rows(rows), left(std::ptrdiff_t(pieces)) {}
        // Only pieces already running are left: a short spin before the thread sleeps.
        void wait() const noexcept {
            for (int i = 0; i < 100000; ++i) if (left.try_wait()) return;
            left.wait();
        }
        const std::size_t pieces;
        const Rows* rows;       // read only with a piece in hand
        std::atomic<std::size_t> next{0};
        std::latch left;
        std::exception_ptr failure;
    };
    void run(Part& part) noexcept {
        for (std::size_t i; (i = part.next.fetch_add(1)) < part.pieces;) {
            try {
                (*part.rows)(i * rows_ / part.pieces, (i + 1) * rows_ / part.pieces);
            } catch (...) {
                std::lock_guard lock(mutex_);
                if (!part.failure) part.failure = std::current_exception();
            }
            part.left.count_down();
        }
    }

    const std::size_t rows_;
    const Rows engram_rows_;
    Part tokens_, engram_;
    std::mutex mutex_;
};

} // namespace shifter_native::models::qwen4_moe
