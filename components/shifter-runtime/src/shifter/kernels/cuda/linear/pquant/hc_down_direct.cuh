#pragma once

// The hyperconnection down projection of a few columns with its reduction in the same launch: a block owns whole rows, so it adds
// the partial sums that hc_down_mma and hc_small::down_small leave to a kernel of their own. INT8 dots in integer arithmetic; the
// conversions and floating-point sums follow the chain it replaces, so results do not depend on which of the two ran.
//
// Included from materialize.cu (needs PackedHcRead and the kHc* constants).
namespace hc_direct {
constexpr int kTotal = kHcWidth * kHcStreams, kThreadK = kTotal / 256;

// hc_norm_rotate_cols leaves two INT8 slices a column (z = scale[stream] * (coarse + fine / 254)); hc_down_mma sums 64 values of K
// a warp, eight warps a block, four blocks a stream. It also projects the injection rows.
struct TwoSlices {
    static constexpr int kSlices = 2, kChunkK = 64, kRows = kHcRows;
    static __device__ __forceinline__ const std::int8_t* codes(const PackedHcRead& a, int, int column, int slice) {
        return reinterpret_cast<const std::int8_t*>(a.rotation) + std::size_t(column) * 4 * kTotal + slice * kTotal;
    }
    static __device__ __forceinline__ float partial(const int (&v)[2]) { return fmaf(float(v[1]), 1.f / 254.f, float(v[0])); }
    // Part p of 16 of one row: a quarter of a stream. The products stay products of their own, as when a kernel stored them.
    static __device__ __forceinline__ float part(const PackedHcRead& a, int, int column, int p, const float* chunk) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += chunk[p * 8 + i];
        const auto* scales = reinterpret_cast<const float*>(codes(a, 0, column, 2));
        return __fmul_rn(sum, scales[p / 4]);
    }
    static __device__ __forceinline__ float total(const PackedHcRead&, int, int, const float* parts) {
        float v = 0.f;
        #pragma unroll
        for (int stream = 0; stream < 4; ++stream) {
            float t = parts[stream * 4];
            #pragma unroll
            for (int split = 1; split < 4; ++split) t += parts[stream * 4 + split];
            v = stream ? v + t : t;
        }
        return v;
    }
    static __device__ __forceinline__ float injection(const PackedHcRead&, int, int, int, float projected) { return projected; }
};

#if SHIFTER_NATIVE_HAS_TMA
// hc_small::norm_rotate_encode leaves one INT8 slice with a scale per 256 values of K, and the injection dots of each stream.
struct SegmentScales {
    static constexpr int kSlices = 1, kChunkK = hc_small::kSegmentK, kRows = kHcRank;
    static __device__ __forceinline__ const std::int8_t* codes(const PackedHcRead& a, int columns, int column, int) {
        return reinterpret_cast<const std::int8_t*>(hc_small::Scratch::of(a, columns).codes) + std::size_t(column) * kTotal;
    }
    static __device__ __forceinline__ float partial(const int (&v)[1]) { return float(v[0]); }
    static __device__ __forceinline__ float part(const PackedHcRead&, int, int, int p, const float* chunk) { return chunk[p]; }
    // The order of the column chain: hc_small::down_small folds the two segments of each of its 16 partitions into one partial,
    // and finish_small_down adds the partials in order. FP32 sums do not associate: one row must give the same bits alone and
    // inside a window.
    static __device__ __forceinline__ float total(const PackedHcRead& a, int columns, int column, const float* parts) {
        const float* scales = hc_small::Scratch::of(a, columns).control + column * hc_small::kParts;
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < hc_small::kDownParts; ++i)
            sum += fmaf(parts[2 * i + 1], scales[2 * i + 1], fmaf(parts[2 * i], scales[2 * i], 0.f));
        return sum;
    }
    static __device__ __forceinline__ float injection(const PackedHcRead& a, int columns, int column, int row, float) {
        const float* dots = hc_small::Scratch::of(a, columns).injection + column * 16;
        float sum = 0.f;
        #pragma unroll
        for (int stream = 0; stream < kHcStreams; ++stream) sum += dots[stream * kHcStreams + row];
        return sum;
    }
};
#endif

// Grid: (kHcRows / 2, column tiles). Writes the low-rank activation and the injection gates.
template <class Input, int Cols>
__global__ __launch_bounds__(256) void down(const PackedHcRead args, int columns) {
    constexpr int Chunks = kTotal / Input::kChunkK, ChunkThreads = Input::kChunkK / kThreadK;
    constexpr int Parts = Input::kSlices == 2 ? 16 : Chunks, Values = 2 * Cols;
    const int tid = threadIdx.x, row0 = blockIdx.x * 2, c0 = blockIdx.y * Cols;
    const bool inject = row0 >= kHcRank, projects = row0 < Input::kRows;
    if (!tid) pdl::trigger_dependents();
    __shared__ __align__(16) float chunk[Values][Chunks];
    __shared__ __align__(16) float parts[Values][Parts];
    const auto bank = inject ? args.inject : args.down;
    const int row = inject ? row0 - kHcRank : row0;
    if (projects) {
        // The weights do not depend on the producer kernel.
        uint4 w[2][2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                w[r][i] = reinterpret_cast<const uint4*>(reinterpret_cast<const std::int8_t*>(bank.codes) +
                                                         std::size_t(row + r) * kTotal + tid * kThreadK)[i];
        pdl::wait_for_dependencies();
        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            if (c0 + c >= columns) break;
            int dot[2][Input::kSlices]{};
            #pragma unroll
            for (int s = 0; s < Input::kSlices; ++s) {
                const auto* x = reinterpret_cast<const uint4*>(Input::codes(args, columns, c0 + c, s) + tid * kThreadK);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 v = x[i];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        dot[r][s] = __dp4a(int(w[r][i].x), int(v.x), dot[r][s]);
                        dot[r][s] = __dp4a(int(w[r][i].y), int(v.y), dot[r][s]);
                        dot[r][s] = __dp4a(int(w[r][i].z), int(v.z), dot[r][s]);
                        dot[r][s] = __dp4a(int(w[r][i].w), int(v.w), dot[r][s]);
                    }
                }
                #pragma unroll
                for (int step = ChunkThreads / 2; step; step /= 2)
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) dot[r][s] += __shfl_xor_sync(0xffffffffu, dot[r][s], step);
            }
            if (tid % ChunkThreads == 0)
                #pragma unroll
                for (int r = 0; r < 2; ++r) chunk[c * 2 + r][tid / ChunkThreads] = Input::partial(dot[r]);
        }
        __syncthreads();
        for (int i = tid; i < Values * Parts; i += 256) {
            const int value = i / Parts, column = c0 + value / 2;
            if (column < columns) parts[value][i % Parts] = Input::part(args, columns, column, i % Parts, chunk[value]);
        }
        __syncthreads();
    } else {
        pdl::wait_for_dependencies();
    }
    if (tid >= Values || c0 + tid / 2 >= columns) return;
    const int column = c0 + tid / 2, r = row + tid % 2;
    const float sum = projects ? Input::total(args, columns, column, parts[tid]) : 0.f;
    if (inject) {
        static_cast<__nv_bfloat16*>(args.injection)[column * kHcStreams + r] =
            __float2bfloat16_rn(Input::injection(args, columns, column, r, sum) * float_rows::scale(args.inject.scales, r));
    } else {
        const float a = round_bf16(round_bf16(sum * float_rows::scale(args.down.scales, r)) / kHcStreams);
        static_cast<__nv_bfloat16*>(args.low_rank)[column * kHcRank + r] = __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
    }
}

template <class Input>
cudaError_t launch(const PackedHcRead& args, int columns, cudaStream_t stream) {
    const auto go = [&](auto kernel, int tile) {
        return pdl::launch_dependent({dim3(kHcRows / 2, (columns + tile - 1) / tile), 256, 0, stream}, kernel, args, columns);
    };
    return columns == 1 ? go(down<Input, 1>, 1) : columns == 2 ? go(down<Input, 2>, 2) : go(down<Input, 4>, 4);
}
}  // namespace hc_direct
