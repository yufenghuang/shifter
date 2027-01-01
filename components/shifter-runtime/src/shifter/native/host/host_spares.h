#pragma once

#include "host_bytes.h"

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

namespace shifter_native {

// Large host buffers whose pages are already there. The first write to fresh memory waits for the kernel page by page (65 MB: about 12 ms on four
// threads), so a helper thread prepares the next buffers between two uses.
class HostSpares {
public:
    static constexpr std::size_t kLeast = std::size_t(4) << 20;    // smaller ones cost less than the bookkeeping
    explicit HostSpares(std::size_t kept = 2) : kept_(kept) {}

    // A prepared buffer of this size, or a fresh one.
    HostBytes take(std::size_t size) {
        if (size >= kLeast) {
            const std::lock_guard lock(mutex_);
            for (auto spare = ready_.begin(); spare != ready_.end(); ++spare)
                if (spare->size() == size) {
                    auto found = std::move(*spare);
                    ready_.erase(spare);
                    return found;
                }
        }
        return HostBytes(size);
    }
    // To call after a use, when nothing waits: prepares buffers of `size` for the next ones. Those of another size are given back.
    void prepare(std::size_t size) {
        if (size < kLeast) return;
        const std::lock_guard lock(mutex_);
        wanted_ = size;
        if (!worker_.joinable()) worker_ = std::jthread([this](std::stop_token stop) { run(stop); });
        work_.notify_one();
    }
    std::size_t bytes() const { const std::lock_guard lock(mutex_); std::size_t sum = 0; for (const auto& spare : ready_) sum += spare.size(); return sum; }

private:
    void run(std::stop_token stop) {
        std::unique_lock lock(mutex_);
        for (;;) {
            if (!work_.wait(lock, stop, [&] { return missing(); })) return;
            const auto size = wanted_;
            std::erase_if(ready_, [&](const HostBytes& spare) { return spare.size() != size; });
            if (ready_.size() >= kept_) continue;
            lock.unlock();
            HostBytes made;
            try {
                made = HostBytes(size);
                for (std::size_t at = 0; at < size && !stop.stop_requested(); at += 4096) made.data()[at] = std::byte{0};
            } catch (const std::bad_alloc&) { made = {}; }
            lock.lock();
            if (made.empty()) wanted_ = 0;                          // no room: the next use makes its own
            else if (wanted_ == size && ready_.size() < kept_) ready_.push_back(std::move(made));
        }
    }
    bool missing() const {
        if (!wanted_) return false;
        if (ready_.size() < kept_) return true;
        for (const auto& spare : ready_) if (spare.size() != wanted_) return true;
        return false;
    }
    const std::size_t kept_;
    mutable std::mutex mutex_;
    std::condition_variable_any work_;
    std::vector<HostBytes> ready_;
    std::size_t wanted_ = 0;
    std::jthread worker_;                                           // last: it ends before what it uses
};

}  // namespace shifter_native
