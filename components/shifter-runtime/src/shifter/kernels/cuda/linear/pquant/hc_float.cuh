// The down and inject projections of the multi-column hyper-connection chain on SQ8, SQ9 or BF16 rows.
// Included from materialize.cu.
#pragma once

// Each warp contracts 16 * MT rows with 128 columns of a K slice (KS blocks split a stream). BF16 rows take the
// normalized vector. SQ9 and SQ8 rows take its rotation: the rotated activation is the
// sum of two BF16 values, so the codes multiply the FP32 rotation to about 16 bits, as the SQ8 chain does with two INT8
// slices. Grid: (streams * row blocks * KS, column tiles). hc_finish_down adds the partial sums. MT changes only which
// block computes a row, not the row's operations.
constexpr int kHcFloatRowBlocks = (kHcRows + 15) / 16, kHcFloatSplit = 2;

template<int NT, PackedRowEncoding E, int MT = 1>
__global__ __launch_bounds__(256) void hc_down_float(const PackedHcRead args, int columns) {
    constexpr int Parts = E == PackedRowEncoding::BF16 ? 1 : 2, KS = kHcFloatSplit, hidden = kHcWidth * kHcStreams;
    static_assert(kHcWidth / KS / 8 == 128);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    constexpr int Rows = 16 * MT, RowBlocks = (kHcFloatRowBlocks + MT - 1) / MT;
    const int stream = blockIdx.x / (RowBlocks * KS), row0 = blockIdx.x / KS % RowBlocks * Rows;
    const int split = blockIdx.x % KS, c0 = blockIdx.y * 8 * NT;
    const int k0 = split * (kHcWidth / KS) + warp * 128 + 32 * t;
    if (!tid) pdl::trigger_dependents();
    // The weights do not depend on the producer. They are converted to BF16 ahead of it too: the wait depends on the
    // converted words, or the compiler leaves the conversion behind it.
    float_rows::Values codes[MT][2];
    unsigned converted = 0;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + 16 * mt + g + 8 * h;
            const bool down = row < kHcRank;
            const auto* bank = down ? args.down.codes : args.inject.codes;
            // Rows past the last one repeat it; nothing reads their sums.
            const int at = down ? row : min(row - kHcRank, kHcStreams - 1);
            float_rows::Codes<E> packed;
            packed.load(bank + at * float_rows::bytes<E>(hidden) + float_rows::bytes<E>(stream * kHcWidth + k0));
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                codes[mt][h].w[i] = packed.pair(2 * i);
                converted ^= codes[mt][h].w[i];
            }
        }
    }
    pdl::wait_for_dependencies_after(converted, columns);
    float acc[NT][MT][4]{};
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const auto* rotation = static_cast<const __nv_bfloat16*>(Parts == 1 ? static_cast<const void*>(args.normalized) : args.rotation) +
            std::size_t(min(c0 + nt * 8 + g, columns - 1)) * Parts * hidden + stream * kHcWidth + k0;
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            float_rows::Values x;
            x.load(rotation + part * hidden);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) float_rows::multiply(acc[nt][mt], codes[mt][0], codes[mt][1], x);
        }
    }
    __shared__ float partial[8][Rows][8 * NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            *reinterpret_cast<float2*>(&partial[warp][16 * mt + g][8 * nt + 2 * t]) = make_float2(acc[nt][mt][0], acc[nt][mt][1]);
            *reinterpret_cast<float2*>(&partial[warp][16 * mt + g + 8][8 * nt + 2 * t]) = make_float2(acc[nt][mt][2], acc[nt][mt][3]);
        }
    }
    __syncthreads();
    for (int o = tid; o < Rows * 8 * NT; o += 256) {
        const int r = o / (8 * NT), c = o % (8 * NT);
        if (row0 + r >= kHcRows || c0 + c >= columns) continue;
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += partial[w][r][c];
        args.rotated[(c0 + c) * hidden + (stream * KS + split) * kHcRows + row0 + r] = sum;
    }
}

// The up projection of SQ8 rows with the gates and the mix: 32 output features across the four streams for eight columns.
// Each warp contracts 16 rows over all of K, and holds its codes in registers as BF16
// before the wait. 64 blocks a tile of columns instead of 256 read a quarter of the activations.
// The block shape follows Basalt's grouped_up_kernel (hc_fp8_mix_up.cuh, MIT), which follows NInfer (Apache-2.0).
constexpr int kHcUpFeatures = 32;

__global__ __launch_bounds__(256, 2) void hc_up_rows(const PackedHcRead args, int columns) {
    constexpr int Rows = kHcUpFeatures * kHcStreams, Steps = kHcRank / 16, hidden = kHcWidth * kHcStreams;
    static_assert(Rows == 128 && kHcRank == 256 && kHcFloatSplit == 2 && kHcRows % 4 == 0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int feature = blockIdx.x * kHcUpFeatures, c0 = blockIdx.y * 8;
    const auto source = [&](int r) { return (r / kHcUpFeatures) * kHcWidth + feature + r % kHcUpFeatures; };
    if (!tid) pdl::trigger_dependents();
    unsigned a[Steps][4], converted = 0;
    float scale[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int at = source(warp * 16 + g + 8 * h);
        const auto* from = reinterpret_cast<const uint4*>(args.up.codes + std::int64_t(at) * kHcRank);
        #pragma unroll
        for (int k = 0; k < Steps; ++k) {
            const uint4 v = from[k];
            const unsigned four = __byte_perm(t < 2 ? v.x : v.y, t < 2 ? v.z : v.w, t & 1 ? 0x7632 : 0x5410);
            float_rows::s8x4_to_bf16(four, a[k][h], a[k][2 + h]);
            converted ^= a[k][h] ^ a[k][2 + h];
        }
        scale[h] = float_rows::scale(args.up.scales, at);
    }
    if (!tid && !blockIdx.y)
        for (int i = 0; i < kHcUpFeatures / 8; ++i) hc_read_ahead(args.read_ahead, blockIdx.x * (kHcUpFeatures / 8) + i);
    float sign = 0.f;
    if (args.half_rotated) {
        sign = __bfloat162float(static_cast<const __nv_bfloat16*>(args.half_signs)[feature + lane]);
        converted ^= __float_as_uint(sign);
    }
    pdl::wait_for_dependencies_after(converted, columns);
    __shared__ __align__(16) __nv_bfloat16 latent[8][kHcRank + 8], stream_value[8][Rows + 8];
    __shared__ float mixed[8][Rows + 1];
    {
        const bool live = c0 + warp < columns;
        const auto* from = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(args.low_rank) + std::int64_t(c0 + warp) * kHcRank);
        *reinterpret_cast<uint4*>(&latent[warp][lane * 8]) = live ? from[lane] : make_uint4(0, 0, 0, 0);
        if (lane < Rows / 8 && live)
            *reinterpret_cast<uint4*>(&stream_value[warp][lane * 8]) = *reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(args.normalized) + std::int64_t(c0 + warp) * hidden + source(lane * 8));
    }
    __syncthreads();
    // A sum for each quarter of K, added in order: the bits of hc_up_mix_cols.
    float quarter[4][4]{}, acc[4];
    #pragma unroll
    for (int k = 0; k < Steps; ++k) {
        const auto* b = &latent[g][16 * k + 2 * t];
        auto& sum = quarter[k / (Steps / 4)];
        common::mma_bf16(sum[0], sum[1], sum[2], sum[3], a[k][0], a[k][1], a[k][2], a[k][3],
                         *reinterpret_cast<const unsigned*>(b), *reinterpret_cast<const unsigned*>(b + 8));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = quarter[0][i] + quarter[1][i] + quarter[2][i] + quarter[3][i];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = warp * 16 + g + 8 * h;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 2 * t + i;
            if (c0 + c < columns) mixed[c][r] = hc_weighted_value(acc[2 * h + i] * scale[h], stream_value[c][r]);
        }
    }
    __syncthreads();
    if (c0 + warp < columns) {
        const float* v = mixed[warp] + lane;
        const auto mixed_value = __float2bfloat16_rn((v[0] + v[kHcUpFeatures] + v[2 * kHcUpFeatures] + v[3 * kHcUpFeatures]) / kHcStreams);
        const auto at = std::int64_t(c0 + warp) * kHcWidth + feature + lane;
        static_cast<__nv_bfloat16*>(args.output)[at] = mixed_value;
        if (args.half_rotated) {      // the first stages of rotate_h512_bf16, inside a warp
            float h = __bfloat162float(mixed_value) * sign;
            #pragma unroll
            for (int stride = 1; stride < 32; stride *= 2) {
                const float other = __shfl_xor_sync(0xffffffffu, h, stride);
                h = (lane & stride) ? other - h : h + other;
            }
            args.half_rotated[at] = h;
        }
    }
}
