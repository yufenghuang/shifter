// Width-one SQ8 shared-expert projections with BF16 activations (A16).
//
// Same arithmetic as the accepted GDN A16 pilot (gdn-out-a16-width1.hip): the input row is
// rotated with Shifter's signed-H512 in the workgroup, then each weight row is contracted in
// production Shifter's lane-to-column order with scalar FMAs and a wave reduction, and the
// per-row BF16 scale is applied once. One template serves both shapes:
//   gate/up  N=1024 K=2048   (rows 0..511 gate, 512..1023 up, as stacked in the checkpoint)
//   down     N=2048 K=512
// Four waves per workgroup, RowsPerWave rows per wave.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "shifter_quant/hip/hadamard.cuh"
#include "shifter_quant/hip/convert.cuh"
#include "r4d_chain.h"
#include "r4d_emit.h"

#include <cstdint>

namespace {
using Bf16 = __hip_bfloat16;
constexpr int Threads = 128;

// Every lane requests its weight words and row scale first (see the kernel for when), so their
// latency overlaps the rotation of the activation row. The contraction keeps
// the accepted GDN A16 order: columns in blocks of 256 (lane*8 within a block), eight scalar FMAs
// per 8-byte load, then one wave reduction and the BF16 row scale.
template<int K, int RowsPerWave>
struct Weights {
    uint2 w[RowsPerWave][K / 256];
    float scale[RowsPerWave];
};

template<int K, int RowsPerWave>
__device__ __forceinline__ void preload(Weights<K, RowsPerWave>& r, const std::int8_t* codes,
                                        const Bf16* scales, int first_row, int lane) {
    #pragma unroll
    for (int row = 0; row < RowsPerWave; ++row) {
        #pragma unroll
        for (int c = 0; c < K / 256; ++c)
            r.w[row][c] = *reinterpret_cast<const uint2*>(
                codes + static_cast<size_t>(first_row + row) * K + c * 256 + lane * 8);
        r.scale[row] = __bfloat162float(scales[first_row + row]);
    }
}

template<int K, int RowsPerWave>
__device__ __forceinline__ void shexp_a16_body(
    const Bf16* input, const Weights<K, RowsPerWave>& r, const std::int8_t* signs, Bf16* output,
    int first_row) {
    constexpr int Chunk = K < 2048 ? K : 2048;
    const int lane = threadIdx.x % 32;
    const int wave = threadIdx.x / 32;
    __shared__ __align__(16) Bf16 rotated[Chunk];
    float sums[RowsPerWave]{};

    #pragma unroll
    for (int base = 0; base < K; base += Chunk) {
        const int group = wave * 512;
        if (Chunk == 2048 || group < Chunk) {
            float values[16];
            shifter_native::ops::detail::signed_h512_warp<512>(
                [&](int column) { return __bfloat162float(input[base + group + column]); },
                signs + base + group, values);
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                rotated[group + i * 32 + lane] = __float2bfloat16_rn(values[i]);
        }
        __syncthreads();

        #pragma unroll
        for (int chunk = 0; chunk < Chunk; chunk += 256) {
            const int column = chunk + lane * 8;
            const auto x = *reinterpret_cast<const uint4*>(rotated + column);
            const auto* x_pairs = reinterpret_cast<const Bf16*>(&x);
            #pragma unroll
            for (int row = 0; row < RowsPerWave; ++row) {
                const auto w = r.w[row][(base + chunk) / 256];
                const auto* w_bytes = reinterpret_cast<const std::int8_t*>(&w);
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    sums[row] = fmaf(float(w_bytes[i]), __bfloat162float(x_pairs[i]), sums[row]);
            }
        }
        if (base + Chunk < K) __syncthreads();
    }

    #pragma unroll
    for (int row = 0; row < RowsPerWave; ++row) {
        #pragma unroll
        for (int stride = 16; stride; stride /= 2)
            sums[row] += __shfl_down_sync(0xffffffffu, sums[row], stride);
        if (lane == 0)
            output[first_row + row] = __float2bfloat16_rn(sums[row] * r.scale[row]);
    }
}

// grid.y selects the activation row, so a wider step stays correct (it rereads the weights per
// row; only M = 1 is tuned). Early: the weight words are requested before the chain wait, so they
// stream while the producer (the hyperconnection read) is still finishing. Only worth it when the
// producer does not itself stream weights at the time (measured slower for the shared expert).
template<class Chain, int K, int N, int RowsPerWave, bool Early>
__global__ __launch_bounds__(Threads) void shexp_sq8_a16_w1(
    const Bf16* input, const std::int8_t* codes, const Bf16* scales,
    const std::int8_t* signs, Bf16* output, R4dTail) {
    const int first_row = blockIdx.x * (4 * RowsPerWave) + (threadIdx.x / 32) * RowsPerWave;
    Weights<K, RowsPerWave> r;
#ifdef SHEXP_PRELOAD_BEFORE_WAIT
    // Measured slower in the integrated decode (146.6 vs 148.6 tok/s): the weight reads start while
    // the routed kernel's tail is still streaming and steal its bandwidth.
    preload<K, RowsPerWave>(r, codes, scales, first_row, threadIdx.x % 32);
#else
    if constexpr (Early) preload<K, RowsPerWave>(r, codes, scales, first_row, threadIdx.x % 32);
#endif
    if constexpr (Chain::on) r4d_chain_wait_vec();
#ifndef SHEXP_PRELOAD_BEFORE_WAIT
    // Weight words are requested as soon as the producer is done and land while the activation row
    // is rotated, instead of after it.
    if constexpr (!Early) preload<K, RowsPerWave>(r, codes, scales, first_row, threadIdx.x % 32);
#endif
    shexp_a16_body<K, RowsPerWave>(input + static_cast<size_t>(blockIdx.y) * K, r, signs,
                                   output + static_cast<size_t>(blockIdx.y) * N, first_row);
    if constexpr (Chain::on) r4d_chain_done();
}

// 2..8 rows. The step's rows are rotated once, by one small launch (a wave a 512-wide group of a row,
// the same rotation and the same bf16 narrowing as the width-one kernel's), and the contraction then
// loads the weight words once for the whole step: each workgroup stages the rotated rows in LDS and
// every lane walks its columns in the width-one kernel's order against each row, so a row's result is
// the one the width-one kernel gives it. (Rotating inside every workgroup, as the width-one kernel
// does for its single row, cost about 1.7 us a row a wave: 8 rows were no faster than eight launches.)
template<class Chain, int K>
__global__ __launch_bounds__(32) void shexp_rotate_rows(const Bf16* input, const std::int8_t* signs,
                                                        Bf16* rotated, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    const int lane = threadIdx.x;
    const size_t row = blockIdx.y;
    const int group = blockIdx.x * 512;
    float values[16];
    shifter_native::ops::detail::signed_h512_warp<512>(
        [&](int column) { return __bfloat162float(input[row * K + group + column]); },
        signs + group, values);
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        rotated[row * K + group + i * 32 + lane] = __float2bfloat16_rn(values[i]);
    if constexpr (Chain::on) r4d_chain_done();
}

template<class Chain, int K, int N, int RowsPerWave, int MaxM>
__global__ __launch_bounds__(Threads) void shexp_sq8_a16_multi(
    const Bf16* rotated_in, const std::int8_t* codes, const Bf16* scales, Bf16* output,
    unsigned rows, R4dTail) {
    constexpr int Chunk = K < 2048 ? K : 2048;
    const int lane = threadIdx.x % 32;
    const int first_row = blockIdx.x * (4 * RowsPerWave) + (threadIdx.x / 32) * RowsPerWave;
    Weights<K, RowsPerWave> r;
    // The weights and their scales are constants of the step: read before the wait for the rows.
    preload<K, RowsPerWave>(r, codes, scales, first_row, lane);
    if constexpr (Chain::on) r4d_chain_wait();
    __shared__ __align__(16) Bf16 xs[MaxM * Chunk];
    float sums[MaxM][RowsPerWave];
    #pragma unroll
    for (int m = 0; m < MaxM; ++m)
        #pragma unroll
        for (int row = 0; row < RowsPerWave; ++row) sums[m][row] = 0.f;

    #pragma unroll
    for (int base = 0; base < K; base += Chunk) {
        for (unsigned i = threadIdx.x; i < rows * (Chunk / 8); i += Threads) {
            const unsigned m = i / (Chunk / 8), c = i % (Chunk / 8);
            reinterpret_cast<uint4*>(xs)[m * (Chunk / 8) + c] =
                reinterpret_cast<const uint4*>(rotated_in + static_cast<size_t>(m) * K + base)[c];
        }
        __syncthreads();
        #pragma unroll
        for (int chunk = 0; chunk < Chunk; chunk += 256) {
            const int column = chunk + lane * 8;
            float wf[RowsPerWave][8];
            #pragma unroll
            for (int row = 0; row < RowsPerWave; ++row) {
                const auto w = r.w[row][(base + chunk) / 256];
                const auto* w_bytes = reinterpret_cast<const std::int8_t*>(&w);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wf[row][i] = float(w_bytes[i]);
            }
            #pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (static_cast<unsigned>(m) >= rows) break;
                const auto x = *reinterpret_cast<const uint4*>(xs + m * Chunk + column);
                const auto* x_pairs = reinterpret_cast<const Bf16*>(&x);
                #pragma unroll
                for (int row = 0; row < RowsPerWave; ++row)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        sums[m][row] = fmaf(wf[row][i], __bfloat162float(x_pairs[i]), sums[m][row]);
            }
        }
        if (base + Chunk < K) __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MaxM; ++m) {
        if (static_cast<unsigned>(m) >= rows) break;
        #pragma unroll
        for (int row = 0; row < RowsPerWave; ++row) {
            float v = sums[m][row];
            #pragma unroll
            for (int stride = 16; stride; stride /= 2) v += __shfl_down_sync(0xffffffffu, v, stride);
            if (lane == 0)
                output[static_cast<size_t>(m) * N + first_row + row] = __float2bfloat16_rn(v * r.scale[row]);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
}

// Rows per wave by shape: enough rows per workgroup to amortise the redundant rotation of the
// activation row, few enough that the preloaded weight words stay in registers.
#ifndef SHEXP_ROWS_PER_WAVE
#define SHEXP_ROWS_PER_WAVE 2
#endif
#ifndef DENSE_QG_ROWS_PER_WAVE
#define DENSE_QG_ROWS_PER_WAVE 4
#endif
#ifndef DENSE_KV_ROWS_PER_WAVE
#define DENSE_KV_ROWS_PER_WAVE 1
#endif
#ifndef DENSE_OUT_ROWS_PER_WAVE
#define DENSE_OUT_ROWS_PER_WAVE 2
#endif
#ifndef DENSE_QKV_EARLY
#define DENSE_QKV_EARLY 0
#endif
template<int K, int N, int Rpw, bool Early = false>
int launch(RadStream stream, bool chain, unsigned m, const Bf16* input, const std::int8_t* codes,
           const Bf16* scales, const std::int8_t* signs, Bf16* output) {
    static_assert(N % (4 * Rpw) == 0, "rows must tile the workgroup");
    const dim3 grid(N / (4 * Rpw), m), block(Threads);
    if (chain)
        return R4D_EMIT(stream, (shexp_sq8_a16_w1<r4dchain, K, N, Rpw, Early>), grid, block, 0,
                        input, codes, scales, signs, output);
    return R4D_EMIT(stream, (shexp_sq8_a16_w1<R4dUnchained, K, N, Rpw, Early>), grid, block, 0,
                    input, codes, scales, signs, output);
}
template<int K, int N, int Rpw, int MaxM, class Chain>
int launch_multi_form(RadStream stream, unsigned m, const Bf16* input, const std::int8_t* codes,
                      const Bf16* scales, const std::int8_t* signs, Bf16* rotated, Bf16* output) {
    static_assert(N % (4 * Rpw) == 0, "rows must tile the workgroup");
    int rc = R4D_EMIT(stream, (shexp_rotate_rows<Chain, K>), dim3(K / 512, m), dim3(32), 0, input, signs, rotated);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(stream, (shexp_sq8_a16_multi<Chain, K, N, Rpw, MaxM>), dim3(N / (4 * Rpw)), dim3(Threads), 0,
                    rotated, codes, scales, output, m);
}

template<int K, int N, int Rpw, int MaxM>
int launch_multi(RadStream stream, bool chain, unsigned m, const Bf16* input, const std::int8_t* codes,
                 const Bf16* scales, const std::int8_t* signs, Bf16* rotated, Bf16* output) {
    return chain ? launch_multi_form<K, N, Rpw, MaxM, r4dchain>(stream, m, input, codes, scales, signs, rotated, output)
                 : launch_multi_form<K, N, Rpw, MaxM, R4dUnchained>(stream, m, input, codes, scales, signs, rotated, output);
}

template<int K, int N, int Rpw>
int dispatch_multi(RadStream stream, bool chain, unsigned m, const Bf16* input, const std::int8_t* codes,
                   const Bf16* scales, const std::int8_t* signs, Bf16* rotated, Bf16* output) {
    if (m <= 2) return launch_multi<K, N, Rpw, 2>(stream, chain, m, input, codes, scales, signs, rotated, output);
    if (m <= 4) return launch_multi<K, N, Rpw, 4>(stream, chain, m, input, codes, scales, signs, rotated, output);
    return launch_multi<K, N, Rpw, 8>(stream, chain, m, input, codes, scales, signs, rotated, output);
}
} // namespace

// Dense SQ8 projections at width one with BF16 activations. Shapes (rows x k):
//   1024x2048 shared gate/up, 2048x512 shared down,
//   8192x2048 attention query|gate, 512x2048 attention K and V, 2048x4096 attention output.
int emit_shexp_sq8_a16_w1(RadStream stream, bool chain, unsigned m, int rows, int k, const Bf16* input,
                         const std::int8_t* codes, const Bf16* scales, const std::int8_t* signs,
                         Bf16* output) {
    if (!m || !input || !codes || !scales || !signs || !output) return RAD_E_INVAL;
    if (rows == 1024 && k == 2048)
        return launch<2048, 1024, SHEXP_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, output);
    if (rows == 2048 && k == 512)
        return launch<512, 2048, SHEXP_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, output);
    if (rows == 8192 && k == 2048)
        return launch<2048, 8192, DENSE_QG_ROWS_PER_WAVE, DENSE_QKV_EARLY != 0>(stream, chain, m, input, codes, scales, signs, output);
    if (rows == 512 && k == 2048)
        return launch<2048, 512, DENSE_KV_ROWS_PER_WAVE, DENSE_QKV_EARLY != 0>(stream, chain, m, input, codes, scales, signs, output);
    if (rows == 2048 && k == 4096)
        return launch<4096, 2048, DENSE_OUT_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, output);
    return RAD_E_SHAPE;
}

// The same projections at 2..8 rows: `rotated` is scratch for the rotated rows (m * k bf16).
int emit_shexp_sq8_a16_multi(RadStream stream, bool chain, unsigned m, int rows, int k, const Bf16* input,
                             const std::int8_t* codes, const Bf16* scales, const std::int8_t* signs,
                             Bf16* rotated, Bf16* output) {
    if (m < 2 || m > 8 || !input || !codes || !scales || !signs || !rotated || !output) return RAD_E_INVAL;
    if (rows == 1024 && k == 2048)
        return dispatch_multi<2048, 1024, SHEXP_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, rotated, output);
    if (rows == 2048 && k == 512)
        return dispatch_multi<512, 2048, SHEXP_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, rotated, output);
    if (rows == 8192 && k == 2048)
        return dispatch_multi<2048, 8192, DENSE_QG_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, rotated, output);
    if (rows == 512 && k == 2048)
        return dispatch_multi<2048, 512, DENSE_KV_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, rotated, output);
    if (rows == 2048 && k == 4096)
        return dispatch_multi<4096, 2048, DENSE_OUT_ROWS_PER_WAVE>(stream, chain, m, input, codes, scales, signs, rotated, output);
    return RAD_E_SHAPE;
}
