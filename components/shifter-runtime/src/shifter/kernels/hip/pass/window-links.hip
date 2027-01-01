// Launches of a narrow window that are not part of a layer, as links of the chain: the feature taps and the Engram projections.
// The arithmetic is that of regions/shifter/qwen4_moe/hip/pointwise.cu. An ordinary launch here would wait for the read-ahead.
#include "shifter/kernels/hip/pass/pass.h"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include <hip/hip_bf16.h>
#include "r4d_chain.h"
#include "r4d_emit.h"

namespace shifter_native::ops::pass {
namespace {
using B = __hip_bfloat16;

__global__ __launch_bounds__(256) void tap_link(const uint4* __restrict__ x, const int* __restrict__ pos, uint4* ring, long base, int ring_rows,
                                                R4dTail) {
    r4d_chain_wait();
    const long row = (base + (pos[blockIdx.x] & (ring_rows - 1))) * 256;
    ring[row + threadIdx.x] = x[long(blockIdx.x) * 256 + threadIdx.x];
    r4d_chain_done();
}

__global__ __launch_bounds__(256) void engram_link(const B* __restrict__ input, const B* __restrict__ weights,
                                                                  B* __restrict__ output, int rows, int columns, R4dTail) {
    constexpr int width = 2048, warps = 8, span = width / warps, steps = span / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, tile = blockIdx.x * 16;
    const int k0 = warp * span + 8 * t;
    const auto* wa = reinterpret_cast<const uint4*>(weights + std::int64_t(tile + g) * width + k0);
    const auto* wb = reinterpret_cast<const uint4*>(weights + std::int64_t(tile + g + 8) * width + k0);
    uint4 a[steps], c8[steps];
    #pragma unroll
    for (int s = 0; s < steps; ++s) {
        a[s] = __ldg(wa + 4 * s);
        c8[s] = __ldg(wb + 4 * s);
    }
    r4d_chain_wait();
    __shared__ float partial[warps][16][8];
    // One pass over the weights for every eight columns.
    #pragma unroll 1
    for (int base = 0; base < columns; base += 8) {
        const bool live = base + g < columns;
        const auto* xs = reinterpret_cast<const uint4*>(input + std::int64_t(live ? base + g : 0) * width + k0);
        float c[4] = {};
        #pragma unroll
        for (int s = 0; s < steps; ++s) {
            const uint4 x = live ? __ldg(xs + 4 * s) : make_uint4(0, 0, 0, 0);
            shifter_native::ops::common::mma_bf16(c[0], c[1], c[2], c[3], a[s].x, c8[s].x, a[s].y, c8[s].y, x.x, x.y);
            shifter_native::ops::common::mma_bf16(c[0], c[1], c[2], c[3], a[s].z, c8[s].z, a[s].w, c8[s].w, x.z, x.w);
        }
        *reinterpret_cast<float2*>(&partial[warp][g][2 * t]) = make_float2(c[0], c[1]);
        *reinterpret_cast<float2*>(&partial[warp][g + 8][2 * t]) = make_float2(c[2], c[3]);
        __syncthreads();
        if (threadIdx.x < 128) {
            const int r = threadIdx.x >> 3, j = base + (threadIdx.x & 7);
            if (j < columns) {
                float sum = 0.f;
                #pragma unroll
                for (int w = 0; w < warps; ++w) sum += partial[w][r][j - base];
                output[std::int64_t(j) * rows + tile + r] = __float2bfloat16_rn(sum);
            }
        }
        if (base + 8 < columns) __syncthreads();
    }
    r4d_chain_done();
}
} // namespace

hipError_t tap(const void* input, const void* positions, void* ring, std::int64_t first_row, int ring_rows, int rows, hipStream_t stream) {
    if (rows < 1 || rows > kRows) return hipErrorInvalidValue;
    return R4D_EMIT(stream, tap_link, dim3(rows), dim3(256), 0, static_cast<const uint4*>(input), static_cast<const int*>(positions),
                    static_cast<uint4*>(ring), long(first_row), ring_rows) ? hipErrorLaunchFailure : hipSuccess;
}

hipError_t engram_project(const void* input, const void* weights, void* output, int outputs, int rows, hipStream_t stream) {
    if (rows < 1 || rows > kRows || outputs % 16) return hipErrorInvalidValue;
    return R4D_EMIT(stream, engram_link, dim3(outputs / 16), dim3(256), 0, static_cast<const B*>(input), static_cast<const B*>(weights),
                    static_cast<B*>(output), outputs, rows) ? hipErrorLaunchFailure : hipSuccess;
}
} // namespace shifter_native::ops::pass
