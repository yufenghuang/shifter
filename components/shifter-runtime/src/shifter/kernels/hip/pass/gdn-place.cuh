// Where a lane of the linear attention projections finds its codes. The matrix cores take any eight columns a fragment as long as the
// activations and the weights agree, so a lane takes 32 consecutive bytes of its weight row for a step of 64 columns, the first half
// below lane 16. The codes are rows, or Shifter's tiles of 16 rows by 128 columns (2 KiB, plain rows inside), which every other kernel
// reads too.
#pragma once
#include "r4d_fp8_wmma.h"

template <bool Tiled>
struct GdnPlace {
    static __device__ __forceinline__ const uint8_t* base(const uint8_t* weights, int row, int width, int lane) {
        return weights + static_cast<size_t>(row) * width + static_cast<size_t>(r4d_fp8::frag_c(lane)) * (Tiled ? 128 : width) + (lane >> 4) * 32;
    }
    static __device__ __forceinline__ int step(int s) { return Tiled ? (s >> 1) * 2048 + (s & 1) * 64 : s * 64; }
    static __device__ __forceinline__ int column(int frag, int lane) { return frag * 8 + (lane >> 4) * 32; }
};
