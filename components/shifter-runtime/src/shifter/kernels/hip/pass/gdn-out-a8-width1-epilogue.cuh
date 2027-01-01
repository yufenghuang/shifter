// Grouped SQ8 GDN output epilogue at width one.
// The existing native multi-head completion region supplies its counters.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "shifter_quant/hip/hadamard.cuh"

#include <cstdint>

namespace shifter_gdn_out_a8 {
constexpr int HeadWidth = 128, HeadsPerTransform = 4, RotationWidth = 512;

// One wave prepares one signed-H512 group of the existing BF16 row.
__device__ __forceinline__ void prepare_group(
    const std::uint16_t* bf16_output, const std::int8_t* signs,
    std::int8_t* codes, float* scales, int group) {
    const int tid = threadIdx.x % 32;
    const int base = group * RotationWidth;
    float rotated[RotationWidth / 32];
    shifter_native::ops::detail::signed_h512_warp<RotationWidth>(
        [&](int col) { return __uint_as_float(unsigned(bf16_output[base + col]) << 16); },
        signs + base, rotated);

    #pragma unroll
    for (int part = 0; part < HeadsPerTransform; ++part) {
        float peak = 0.f;
        #pragma unroll
        for (int j = 0; j < HeadWidth / 32; ++j)
            peak = fmaxf(peak, fabsf(rotated[part * (HeadWidth / 32) + j]));
        #pragma unroll
        for (int delta = 16; delta > 0; delta /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, delta));
        const float scale = peak > 0.f ? peak * (1.f / 127.f) : 1.f;
        const float inverse = 1.f / scale;
        if (tid == 0) scales[base / HeadWidth + part] = scale;
        #pragma unroll
        for (int j = 0; j < HeadWidth / 32; ++j) {
            const float scaled = rotated[part * (HeadWidth / 32) + j] * inverse;
            const int code = __float2int_rn(fminf(127.f, fmaxf(-127.f, scaled)));
            codes[base + part * HeadWidth + j * 32 + tid] = static_cast<std::int8_t>(code);
        }
    }
}

// Call after the final normalized BF16 row stores from all producer lanes.
// Exactly one producer block per head participates. A launch owns this
// counter range until it completes, as in Radiance's native pair epilogue.
__device__ __forceinline__ void finish_width_one(
    const std::uint16_t* bf16_output, const std::int8_t* signs,
    std::int8_t* codes, float* scales, unsigned* counters, int head) {
    const int tid = threadIdx.x;
    const int group = head / HeadsPerTransform;
    unsigned* const counter = counters + group;
    __shared__ unsigned arrival;

    __threadfence();
    __syncthreads();
    if (tid == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (arrival != HeadsPerTransform - 1 || tid >= 32) return;
    __threadfence();
    prepare_group(bf16_output, signs, codes, scales, group);
    if (tid == 0)
        __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// The rows [first, first + count) of one sequence, count <= the block's wave count (eight): every
// head of the group has stored its normalised BF16 rows before it arrives, and the group's last
// arrival prepares the rows, one row a wave. Each sequence owns its own counters (a launch owns
// them until it completes, as above). The counter is cleared at the last arrival, ahead of the
// work: the other three blocks of the group have already left.
__device__ __forceinline__ void finish_rows(
    const std::uint16_t* bf16_output, const std::int8_t* signs, std::int8_t* codes, float* scales,
    std::size_t row_pitch, std::size_t code_pitch, std::size_t scale_pitch,
    unsigned* counters, int head, int first, int count) {
    const int tid = threadIdx.x;
    const int group = head / HeadsPerTransform;
    unsigned* const counter = counters + group;
    __shared__ unsigned arrival;

    __threadfence();
    __syncthreads();
    if (tid == 0)
        arrival = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (arrival != HeadsPerTransform - 1) return;
    if (tid == 0) __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
    for (int row = tid / 32; row < count; row += blockDim.x / 32) {
        const std::size_t r = std::size_t(first + row);
        prepare_group(bf16_output + r * row_pitch, signs, codes + r * code_pitch,
                      scales + r * scale_pitch, group);
    }
}
} // namespace shifter_gdn_out_a8
