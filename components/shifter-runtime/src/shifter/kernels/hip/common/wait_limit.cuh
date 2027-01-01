// The time limit of a wait inside a kernel.
#pragma once
#include <hip/hip_runtime.h>

namespace shifter_native::ops::common {

// Ends, by a trap, a wait that nothing will end, as for a counter that was not zero. Only a wave's own time counts. The driver takes every
// queue of a process off the card when Linux moves host pages the card has mapped, for seconds, while the wall clock runs on. So the time
// between two looks counts for 10 us at most, and a clock that reads behind the last look for as much.
struct WaitLimit {
    unsigned long long last = wall_clock64(), waited = 0;

    __device__ __forceinline__ bool over(unsigned long long ticks) {         // of 10 ns
        const unsigned long long now = wall_clock64(), passed = now - last;
        last = now;
        waited += passed < 1000 ? passed : 1000;
        return waited > ticks;
    }
};

} // namespace shifter_native::ops::common
