#pragma once

#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <cstdint>

namespace shifter_native::ops::idle {

// One wave of dependent multiply-adds on `stream` until *turn (host memory the card reads) no longer holds `mine`, and for about 20 ms at most.
hipError_t stay_awake(const std::uint32_t* turn, std::uint32_t mine, hipStream_t stream);

// Keeps a card's clocks up while it waits for other cards. A card with nothing to do lowers them within 3 ms, and its next work pays for it
// (R9700, a stage of 20 layers: 3.86 ms instead of 3.03). Of no model: whoever schedules several cards calls wait() behind a card's work and
// work() in front of its next.
class ClockKeeper {
public:
    explicit ClockKeeper(int device) : context_(device), stream_(context_) { *turn() = 0; }
    ~ClockKeeper() {
        *turn() = 0;
        hipStreamSynchronize(stream_.stream());
    }
    ClockKeeper(const ClockKeeper&) = delete;
    ClockKeeper& operator=(const ClockKeeper&) = delete;

    void work() noexcept { *turn() = 0; }
    void wait() {
        context_.bind_to_current_thread();
        if (!++last_) ++last_;
        *turn() = last_;
        CUDA_CHECK(stay_awake(const_cast<const std::uint32_t*>(turn()), last_, stream_.stream()));
    }

private:
    volatile std::uint32_t* turn() noexcept { return static_cast<volatile std::uint32_t*>(word_.data()); }

    DeviceContext context_;
    PinnedHostBuffer word_{64};
    CudaStream stream_;
    std::uint32_t last_ = 0;
};

} // namespace shifter_native::ops::idle
