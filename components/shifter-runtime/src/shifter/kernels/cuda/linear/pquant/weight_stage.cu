#include "shifter/kernels/cuda/linear/pquant/weight_stage.h"
#include <cstdint>

namespace shifter_native::ops {
namespace {

__device__ __forceinline__ unsigned long long stage_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Block b asks for chunks b, b + blocks, ... of the ranges taken as one list, so the ranges named first arrive first.
__global__ __launch_bounds__(32) void weight_stage(const WeightStage ranges, unsigned pace) {
#if __CUDA_ARCH__ >= 900
    if (threadIdx.x) return;
    constexpr std::size_t chunk = 32768;
    std::size_t index = blockIdx.x;
    unsigned long long due = stage_clock() + static_cast<unsigned long long>(blockIdx.x) * pace / gridDim.x;
    #pragma unroll 1
    for (int i = 0; i < ranges.count; ++i) {
        const auto* codes = static_cast<const unsigned char*>(ranges.codes[i]);
        if (reinterpret_cast<std::uintptr_t>(codes) & 15u) continue;
        const std::size_t bytes = ranges.bytes[i] & ~std::size_t(15), count = (bytes + chunk - 1) / chunk;
        #pragma unroll 1
        for (; index < count; index += gridDim.x, due += pace) {
            while (stage_clock() < due) {}
            const unsigned size = unsigned(index * chunk + chunk <= bytes ? chunk : bytes - index * chunk);
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(codes + index * chunk), "r"(size));
        }
        index -= count;
    }
#endif
}

}  // namespace

cudaError_t stage_weights(const WeightStage& ranges, unsigned blocks, unsigned pace, cudaStream_t stream) {
    if (!ranges.count || !blocks) return cudaSuccess;
    weight_stage<<<blocks, 32, 0, stream>>>(ranges, pace);
    return cudaGetLastError();
}

}  // namespace shifter_native::ops
