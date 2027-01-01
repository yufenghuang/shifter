#include "hip/hip_runtime.h"
// The down and inject projections of the multi-column hyper-connection chain on SQ9 or BF16 rows.
// Included from materialize.cu.
#pragma once

// Each warp contracts 16 rows with 128 columns of a K slice (KS blocks split a stream). BF16 rows take the normalized
// vector. SQ9 rows take its rotation: the rotated activation is the
// sum of two BF16 values, so the codes multiply the FP32 rotation to about 16 bits, as the SQ8 chain does with two INT8
// slices. Grid: (streams * row blocks * KS, column tiles). hc_finish_down adds the partial sums.
constexpr int kHcFloatRowBlocks = (kHcRows + 15) / 16, kHcFloatSplit = 2;

template<int NT, PackedRowEncoding E>
__global__ __launch_bounds__(256) void hc_down_float(const PackedHcRead args, int columns) {
    constexpr int Parts = E == PackedRowEncoding::BF16 ? 1 : 2, KS = kHcFloatSplit, hidden = kHcWidth * kHcStreams;
    static_assert(kHcWidth / KS / 8 == 128);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int stream = blockIdx.x / (kHcFloatRowBlocks * KS), row0 = blockIdx.x / KS % kHcFloatRowBlocks * 16;
    const int split = blockIdx.x % KS, c0 = blockIdx.y * 8 * NT;
    const int k0 = split * (kHcWidth / KS) + warp * 128 + 32 * t;
    if (!tid) pdl::trigger_dependents();
    // The weights do not depend on the producer.
    float_rows::Codes<E> codes[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = row0 + g + 8 * h;
        const bool down = row < kHcRank;
        const auto* bank = down ? args.down.codes : args.inject.codes;
        // Rows past the last one repeat it; nothing reads their sums.
        const int at = down ? row : min(row - kHcRank, kHcStreams - 1);
        codes[h].load(bank + at * float_rows::bytes<E>(hidden) + float_rows::bytes<E>(stream * kHcWidth + k0));
    }
    pdl::wait_for_dependencies();
    float acc[NT][4]{};
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const auto* rotation = static_cast<const __hip_bfloat16*>(Parts == 1 ? static_cast<const void*>(args.normalized) : args.rotation) +
            std::size_t(min(c0 + nt * 8 + g, columns - 1)) * Parts * hidden + stream * kHcWidth + k0;
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            float_rows::Values x;
            x.load(rotation + part * hidden);
            float_rows::multiply(acc[nt], codes[0], codes[1], x);
        }
    }
    __shared__ float partial[8][16][8 * NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        *reinterpret_cast<float2*>(&partial[warp][g][8 * nt + 2 * t]) = make_float2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<float2*>(&partial[warp][g + 8][8 * nt + 2 * t]) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
    for (int o = tid; o < 16 * 8 * NT; o += 256) {
        const int r = o / (8 * NT), c = o % (8 * NT);
        if (row0 + r >= kHcRows || c0 + c >= columns) continue;
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += partial[w][r][c];
        args.rotated[(c0 + c) * hidden + (stream * KS + split) * kHcRows + row0 + r] = sum;
    }
}
