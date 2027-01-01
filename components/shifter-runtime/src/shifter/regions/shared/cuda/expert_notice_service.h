#pragma once

#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/regions/shared/cuda/expert_notify.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <thread>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace shifter_native::cuda_slots {

template<class Mailbox>
class MappedExpertService {
public:
    using Execute = std::function<void(const Mailbox&)>;

    explicit MappedExpertService(Execute execute) {
        auto* host = new (memory_.data()) Mailbox{};
        void* pointer{};
        CUDA_CHECK(cudaHostGetDevicePointer(&pointer, host, 0));
        device = static_cast<Mailbox*>(pointer);
        thread_ = std::thread([this, host, execute = std::move(execute)] {
            unsigned last = 0;
            auto deadline = std::chrono::steady_clock::now();
            while (!stop_.load(std::memory_order_relaxed)) {
                const auto sequence = std::atomic_ref(host->ready).load(std::memory_order_acquire);
                if (sequence == last) {
                    if (std::chrono::steady_clock::now() > deadline)
                        std::this_thread::sleep_for(std::chrono::microseconds(20));
                    else {
#if defined(__x86_64__)
                        _mm_pause();
#else
                        std::this_thread::yield();
#endif
                    }
                    continue;
                }
                last = sequence;
                if (!failed_.load(std::memory_order_relaxed)) {
                    try {
                        execute(*host);
                    } catch (...) {
                        failure_ = std::current_exception();
                        failed_.store(true, std::memory_order_release);
                    }
                }
                // The caller checks the failure after the stream drains.
                std::atomic_ref(host->done).store(sequence, std::memory_order_release);
                deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
            }
        });
    }

    ~MappedExpertService() {
        stop_.store(true, std::memory_order_relaxed);
        thread_.join();
    }

    void check() const {
        if (failed_.load(std::memory_order_acquire)) std::rethrow_exception(failure_);
    }

    Mailbox* device{};

private:
    PinnedHostBuffer memory_{sizeof(Mailbox)};
    std::atomic<bool> stop_{false}, failed_{false};
    std::exception_ptr failure_;
    std::thread thread_;
};

using ExpertNoticeService = MappedExpertService<Notice>;

}  // namespace shifter_native::cuda_slots
