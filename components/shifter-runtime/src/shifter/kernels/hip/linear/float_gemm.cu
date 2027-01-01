#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/float_gemm.h"

#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter_quant/hip/convert.cuh"

#include <cstdint>
#include <type_traits>
#include <utility>

// The products of a prefill window for gfx12: BF16 (router, index and control projections) and INT8 with exact INT32 sums. A block
// owns kRows weight rows and kTokens tokens and walks K in steps of 64 bytes: two steps lie in shared memory, the next ones in
// registers, so global loads run while the matrix instructions do. Weights are the A operand and tokens the B operand: each lane
// ends with eight consecutive rows of one token.
namespace shifter_native::ops {
namespace {

typedef short v8s __attribute__((ext_vector_type(8)));
typedef short v2s __attribute__((ext_vector_type(2)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int kThreads = 256, kStepBytes = 64;

template<int Rows, int Tokens, int RowWaves>
struct FloatGemmShape {
    static constexpr int kRows = Rows, kTokens = Tokens, kRowWaves = RowWaves, kTokenWaves = kThreads / 32 / RowWaves;
    static constexpr int kRowTiles = Rows / (16 * kRowWaves), kTokenTiles = Tokens / (16 * kTokenWaves);
    static constexpr int kRowLoads = Rows * (kStepBytes / 16) / kThreads, kTokenLoads = Tokens * (kStepBytes / 16) / kThreads;
    static_assert(kRowTiles * 16 * kRowWaves == Rows && kTokenTiles * 16 * kTokenWaves == Tokens);
    static_assert(kRowLoads * kThreads == Rows * 4 && kTokenLoads * kThreads == Tokens * 4);
};
using WideShape = FloatGemmShape<256, 64, 4>;        // the router with one row more, the Engram projections
using IndexShape = FloatGemmShape<320, 64, 4>;       // 640 rows in two blocks
using ControlShape = FloatGemmShape<64, 256, 1>;
using Int8Shape = FloatGemmShape<128, 256, 2>;
using Int8ShortShape = FloatGemmShape<64, 128, 2>;   // up to 128 tokens: more blocks, so that a short window fills the card

// What a lane adds to its eight sums from sixteen bytes of a weight row and of a token, and how it writes them.
struct FloatProducts {
    using Sums = v8f; using Element = __hip_bfloat16;
    static constexpr int kBytes = 2;
    static __device__ __forceinline__ Sums add(uint4 a, uint4 b, Sums sums) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(v8s, a), __builtin_bit_cast(v8s, b), sums);
    }
    static __device__ __forceinline__ void store(Element* out, const Sums& s) {
        *reinterpret_cast<uint4*>(out) = make_uint4(common::pack_bf16x2(s[0], s[1]), common::pack_bf16x2(s[2], s[3]),
                                                    common::pack_bf16x2(s[4], s[5]), common::pack_bf16x2(s[6], s[7]));
    }
};
struct Int8Products {
    using Sums = v8i; using Element = int;
    static constexpr int kBytes = 1;
    // Two steps of sixteen columns. Weights and tokens are cut alike, and the order of exact sums does not matter.
    static __device__ __forceinline__ Sums add(uint4 a, uint4 b, Sums sums) {
        sums = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i{int(a.x), int(a.y)}, true, v2i{int(b.x), int(b.y)}, sums, false);
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i{int(a.z), int(a.w)}, true, v2i{int(b.z), int(b.w)}, sums, false);
    }
    static __device__ __forceinline__ void store(Element* out, const Sums& s) {
        reinterpret_cast<int4*>(out)[0] = make_int4(s[0], s[1], s[2], s[3]);
        reinterpret_cast<int4*>(out)[1] = make_int4(s[4], s[5], s[6], s[7]);
    }
};

// f(0) .. f(N - 1) with constant indices: arrays indexed by an unrolled loop's counter stayed in scratch memory.
template<int N, class F>
__device__ __forceinline__ void each(F f) {
    [&]<int... I>(std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }(std::make_integer_sequence<int, N>{});
}

// Where 16-byte piece `piece` of a row's step lies: turned by row pairs, so a wave's lanes read different banks.
__device__ __forceinline__ int piece_offset(int row, int piece) { return row * kStepBytes + ((piece ^ ((row >> 1) & 3)) << 4); }

__device__ __forceinline__ float dot8(v4u a, v4u b, float sum) {
    const auto dot2 = [](unsigned x, unsigned y, float z) {
        return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(v2s, x), __builtin_bit_cast(v2s, y), z, false);
    };
    return dot2(a.w, b.w, dot2(a.z, b.z, dot2(a.y, b.y, dot2(a.x, b.x, sum))));
}

// OneMore: the row after the block's rows as well, from the token pieces each thread holds anyway.
template<class P, class S, bool OneMore>
__global__ __launch_bounds__(kThreads) void window_gemm_kernel(const unsigned char* __restrict__ weights,
        const unsigned char* __restrict__ input, typename P::Element* __restrict__ output, int width, int tokens, int stride) {
    const int pitch = width * P::kBytes, steps = pitch / kStepBytes;     // even, four or more
    static_assert(!OneMore || (S::kTokenLoads == 1 && std::is_same_v<P, FloatProducts>));
    struct Pieces { v4u rows[S::kRowLoads], tokens[S::kTokenLoads], more; };
    __shared__ __align__(16) unsigned char staged_rows[2][S::kRows * kStepBytes];
    __shared__ __align__(16) unsigned char staged_tokens[2][S::kTokens * kStepBytes];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, line = lane & 15, half = lane >> 4;
    const int first_row = blockIdx.y * S::kRows, first_token = blockIdx.x * S::kTokens;
    const int row_base = wave % S::kRowWaves * 16 * S::kRowTiles, token_base = wave / S::kRowWaves * 16 * S::kTokenTiles;

    const auto fetch = [&](int step, Pieces& p) {
        const int at = step * kStepBytes;
        each<S::kRowLoads>([&](auto i) {
            const int n = tid + i * kThreads;
            p.rows[i] = *reinterpret_cast<const v4u*>(weights + std::int64_t(first_row + (n >> 2)) * pitch + at + (n & 3) * 16);
        });
        each<S::kTokenLoads>([&](auto i) {
            const int n = tid + i * kThreads, token = first_token + (n >> 2);
            p.tokens[i] = token < tokens ? *reinterpret_cast<const v4u*>(input + std::int64_t(token) * pitch + at + (n & 3) * 16)
                                         : v4u{0, 0, 0, 0};
        });
        if constexpr (OneMore)
            p.more = *reinterpret_cast<const v4u*>(weights + std::int64_t(first_row + S::kRows) * pitch + at + (tid & 3) * 16);
    };
    float more = 0;
    const auto commit = [&](int stage, const Pieces& p) {
        each<S::kRowLoads>([&](auto i) {
            const int n = tid + i * kThreads;
            *reinterpret_cast<v4u*>(staged_rows[stage] + piece_offset(n >> 2, n & 3)) = p.rows[i];
        });
        each<S::kTokenLoads>([&](auto i) {
            const int n = tid + i * kThreads;
            *reinterpret_cast<v4u*>(staged_tokens[stage] + piece_offset(n >> 2, n & 3)) = p.tokens[i];
        });
        if constexpr (OneMore) more = dot8(p.more, p.tokens[0], more);
    };
    typename P::Sums sums[S::kTokenTiles][S::kRowTiles];
#pragma unroll
    for (int t = 0; t < S::kTokenTiles; ++t)
#pragma unroll
        for (int r = 0; r < S::kRowTiles; ++r) sums[t][r] = typename P::Sums{};
    const auto compute = [&](int stage) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            uint4 a[S::kRowTiles], b[S::kTokenTiles];
#pragma unroll
            for (int r = 0; r < S::kRowTiles; ++r)
                a[r] = *reinterpret_cast<const uint4*>(staged_rows[stage] + piece_offset(row_base + 16 * r + line, 2 * part + half));
#pragma unroll
            for (int t = 0; t < S::kTokenTiles; ++t)
                b[t] = *reinterpret_cast<const uint4*>(staged_tokens[stage] + piece_offset(token_base + 16 * t + line, 2 * part + half));
#pragma unroll
            for (int t = 0; t < S::kTokenTiles; ++t)
#pragma unroll
                for (int r = 0; r < S::kRowTiles; ++r) sums[t][r] = P::add(a[r], b[t], sums[t][r]);
        }
    };

    // Step n is computed from stage n & 1. Its loads start two steps earlier.
    Pieces next, after;
    fetch(0, next);
    commit(0, next);
    fetch(1, next);
    for (int step = 0; step < steps; step += 2) {
        __syncthreads();
        if (step + 2 < steps) fetch(step + 2, after);
        __builtin_amdgcn_sched_barrier(0);
        compute(0);
        __builtin_amdgcn_sched_barrier(0);
        commit(1, next);
        __syncthreads();
        if (step + 3 < steps) fetch(step + 3, next);
        __builtin_amdgcn_sched_barrier(0);
        compute(1);
        __builtin_amdgcn_sched_barrier(0);
        if (step + 2 < steps) commit(0, after);
    }

#pragma unroll
    for (int t = 0; t < S::kTokenTiles; ++t) {
        const int token = first_token + token_base + 16 * t + line;
        // A matrix instruction needs every lane: keep it out of the condition below.
#pragma unroll
        for (int r = 0; r < S::kRowTiles; ++r) asm volatile("" : "+v"(sums[t][r]));
        if (token >= tokens) continue;
#pragma unroll
        for (int r = 0; r < S::kRowTiles; ++r)
            P::store(output + std::int64_t(token) * stride + first_row + row_base + 16 * r + 8 * half, sums[t][r]);
    }
    if constexpr (OneMore) {
        more += __shfl_xor(more, 1);
        more += __shfl_xor(more, 2);
        const int token = first_token + (tid >> 2);
        if (!(tid & 3) && token < tokens) output[std::int64_t(token) * stride + first_row + S::kRows] = __float2bfloat16(more);
    }
}

template<class P, class S, bool OneMore = false>
hipError_t launch(const void* weights, const void* input, void* output, int rows, int width, int tokens, int stride, hipStream_t stream) {
    pdl::chain::begin(stream);
    window_gemm_kernel<P, S, OneMore><<<dim3((tokens + S::kTokens - 1) / S::kTokens, rows / S::kRows), kThreads, 0, stream>>>(
        static_cast<const unsigned char*>(weights), static_cast<const unsigned char*>(input),
        static_cast<typename P::Element*>(output), width, tokens, stride);
    return hipGetLastError();
}

}  // namespace

bool supports_float_gemm(int rows, int width, int tokens, int stride) {
    return width >= 128 && width % 64 == 0 && tokens > 8 && stride >= rows && stride % 8 == 0 &&
        (rows == WideShape::kRows + 1 || rows == ControlShape::kRows || rows % WideShape::kRows == 0 || rows % IndexShape::kRows == 0);
}

hipError_t float_gemm(const void* weights, const void* input, void* output, int rows, int width, int tokens, int stride,
                      hipStream_t stream) {
    if (!supports_float_gemm(rows, width, tokens, stride)) return hipErrorInvalidValue;
    if (rows == WideShape::kRows + 1) return launch<FloatProducts, WideShape, true>(weights, input, output, rows, width, tokens, stride, stream);
    if (rows == ControlShape::kRows) return launch<FloatProducts, ControlShape>(weights, input, output, rows, width, tokens, stride, stream);
    if (rows % WideShape::kRows == 0) return launch<FloatProducts, WideShape>(weights, input, output, rows, width, tokens, stride, stream);
    return launch<FloatProducts, IndexShape>(weights, input, output, rows, width, tokens, stride, stream);
}

bool supports_int8_gemm(int rows, int width, int tokens, int stride) {
    return rows > 0 && rows % Int8Shape::kRows == 0 && width >= 256 && width % 128 == 0 && tokens > 0 && stride >= rows && stride % 4 == 0;
}

hipError_t int8_gemm(const void* weights, const void* input, int* output, int rows, int width, int tokens, int stride, hipStream_t stream) {
    if (!supports_int8_gemm(rows, width, tokens, stride)) return hipErrorInvalidValue;
    return tokens <= Int8ShortShape::kTokens
        ? launch<Int8Products, Int8ShortShape>(weights, input, output, rows, width, tokens, stride, stream)
        : launch<Int8Products, Int8Shape>(weights, input, output, rows, width, tokens, stride, stream);
}

}  // namespace shifter_native::ops
