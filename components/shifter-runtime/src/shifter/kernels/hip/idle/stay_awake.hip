#include "clock_keeper.h"

namespace shifter_native::ops::idle {
namespace {
constexpr int kRounds = 15000, kSteps = 1024;       // a round takes about 1.4 us at 3 GHz

__global__ __launch_bounds__(32) void stay(const volatile std::uint32_t* turn, std::uint32_t mine) {
    float x = float(threadIdx.x) * 0.001f + 1.0f;
#pragma unroll 1
    for (int round = 0; round < kRounds; ++round) {
#pragma unroll 16
        for (int i = 0; i < kSteps; ++i) x = __builtin_fmaf(x, 1.0000001f, 0.0000001f);
        asm volatile("" :: "v"(x));                 // nothing reads it
        if (*turn != mine) return;
    }
}
} // namespace

hipError_t stay_awake(const std::uint32_t* turn, std::uint32_t mine, hipStream_t stream) {
    stay<<<1, 32, 0, stream>>>(turn, mine);
    return hipGetLastError();
}
} // namespace shifter_native::ops::idle
