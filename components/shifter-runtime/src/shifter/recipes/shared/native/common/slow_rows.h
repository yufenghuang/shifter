#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>

namespace shifter_native::host {

// Table rows in a file that the page cache may not hold. One after another they take a disk read each; announced together, the disk
// reads them side by side. Announcing costs a system call a row, so it is done only for the next few thousand rows after a gather that waited.
class SlowRows {
public:
    [[nodiscard]] bool expected() const noexcept { return left_.load(std::memory_order_relaxed) > 0; }

    // Runs a gather of `rows` rows and learns from its time.
    template<class Gather>
    void gather(std::size_t rows, Gather&& work) {
        using Clock = std::chrono::steady_clock;
        const auto began = Clock::now();
        work();
        if (Clock::now() - began > kSlow * rows) left_.store(kRows, std::memory_order_relaxed);
        else if (expected()) left_.fetch_sub(long(rows), std::memory_order_relaxed);
    }

private:
    static constexpr std::chrono::microseconds kSlow{15};    // a row; from the page cache it takes 1 to 2
    static constexpr long kRows = 4096;                     // 256 decoded tokens, or 8 blocks of a prompt
    std::atomic<long> left_{0};
};

} // namespace shifter_native::host
