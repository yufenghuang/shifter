#include "hip/hip_runtime.h"
#pragma once
// The matrix products of the vision tower on RDNA 4: y[m][n] = epilogue(act[m] * scale[n] * (x[m] W[n]^T) + bias[n]), with INT8
// codes on both sides and the whole sum in INT32, or in FP16 with FP32 sums and no scales. The schedule:
// a block owns 128 outputs by 64 * TM rows, both operands go through shared memory in steps of 64 bytes, the
// next step waits in registers, and eight waves take 4 x TM tiles each.
//
// A lane (c = lane % 16, h = lane / 16) of a WMMA holds row c, columns 8 h + e of the weights, column c of the tokens, and ends
// with outputs 8 h + e of token c.
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shifter_native::vision {

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));

enum class Codes { Int8, Sq4, Half };       // of the weights: one a byte; packed SQ4 planes; FP16 numbers on both sides

struct ProductOperands {
    const void* x;                          // [tokens][columns]
    const float* act;                       // [tokens]; null in FP16
    const std::uint8_t *weight, *states;    // [rows][columns], or SQ4 bases [rows][columns / 2] and states [rows][columns / 16]
    const float *scale, *bias;              // [rows]; no scale in FP16
    int tokens, rows, columns;              // columns: a multiple of 128 in INT8, of 8 in FP16
};

// Four signed bytes from four bases (16 bits) and their state (bit 0 append, bit 1 shift).
__device__ __forceinline__ unsigned expand_sq4(unsigned bases, unsigned state) {
    unsigned v = (bases | bases << 8) & 0x00ff00ffu;
    v = ((v | v << 4) & 0x0f0f0f0fu) ^ 0x08080808u;                 // base + 8
    const unsigned shift = state >> 1 & 1u;
    v = (v << 1 | (state & 1u) * 0x01010101u) << shift;             // the code + (16 << shift), below 64: no carries
    return ((v | 0x80808080u) - (0x10101010u << shift)) ^ 0x80808080u;
}

// An epilogue has two halves, so that the reads run ahead of the writes:
//   before(token, row)                  what the store needs from memory, for outputs row ... row + 7
//   store(token, row, high, v, before)  high: the lane's h
template <Codes C, int TM, class Epilogue>
__global__ __launch_bounds__(256) void product_k(ProductOperands p, Epilogue epilogue) {
    constexpr bool Half = C == Codes::Half;
    constexpr int BN = 128, BM = 64 * TM, Pitch = 18;               // Pitch: words of a staged row; 72 bytes avoid bank conflicts
    constexpr int Step = Half ? 32 : 64;                            // columns in 64 bytes
    constexpr int GroupedRows = 8, GroupedTokens = 32 / TM;         // neighbouring blocks that run together
    __shared__ __align__(16) unsigned staged_w[BN * Pitch], staged_x[BM * Pitch];
    using Sums = std::conditional_t<Half, v8f, v8i>;

    const int across = (p.rows + BN - 1) / BN, down = (p.tokens + BM - 1) / BM, span = across * GroupedTokens;
    const int block = blockIdx.x, sm = block / span, gm = min(GroupedTokens, down - sm * GroupedTokens), in_row = block - sm * span;
    const int sn = in_row / (GroupedRows * gm), gn = min(GroupedRows, across - sn * GroupedRows), inner = in_row - sn * GroupedRows * gm;
    const int n0 = (sn * GroupedRows + inner % gn) * BN, m0 = (sm * GroupedTokens + inner / gn) * BM;
    const int thread = threadIdx.x, lane = thread % 32, wave = thread / 32, wn = wave % 2, wm = wave / 2, word = thread % 4;

    const int steps = (p.columns + Step - 1) / Step;
    const std::size_t row_words = Half ? p.columns / 8 : p.columns / 16;            // of 16 bytes, in a row
    const auto* xs = static_cast<const uint4*>(p.x);
    int row_w[2], to[TM];
    std::size_t at_x[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = (thread + 256 * i) / 4;
        if (i < 2) row_w[i] = min(n0 + row, p.rows - 1);
        at_x[i] = std::size_t(min(m0 + row, p.tokens - 1)) * row_words;
        to[i] = row * Pitch + word * 4;
    }
    uint4 w[2], x[TM];
    const auto fetch = [&](int t) {
        const int at = t * 4 + word;
        const bool inside = !Half || at < int(row_words);           // FP16 rows may end within a step
        const int column = inside ? at : 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if constexpr (C == Codes::Sq4) {
                const uint2 bases = reinterpret_cast<const uint2*>(p.weight)[std::size_t(row_w[i]) * row_words + column];
                const unsigned state = p.states[std::size_t(row_w[i]) * row_words + column];
                w[i] = make_uint4(expand_sq4(bases.x & 0xffffu, state), expand_sq4(bases.x >> 16, state >> 2),
                                  expand_sq4(bases.y & 0xffffu, state >> 4), expand_sq4(bases.y >> 16, state >> 6));
            } else {
                w[i] = reinterpret_cast<const uint4*>(p.weight)[std::size_t(row_w[i]) * row_words + column];
                if (!inside) w[i] = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            x[i] = xs[at_x[i] + column];
            if (!inside) x[i] = make_uint4(0, 0, 0, 0);
        }
    };
    Sums acc[4][TM];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TM; ++j) acc[i][j] = Sums{};
    const int c = lane % 16, h = lane / 16;
    fetch(0);
    for (int t = 0; t < steps; ++t) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < 2) *reinterpret_cast<uint4*>(staged_w + to[i]) = w[i];
            *reinterpret_cast<uint4*>(staged_x + to[i]) = x[i];
        }
        __syncthreads();
        fetch(min(t + 1, steps - 1));
        // A fragment is eight elements: 16 bytes in FP16, 8 in INT8.
        constexpr int Pieces = Half ? 2 : 4, Words = Half ? 8 : 4, Side = Half ? 4 : 2;
        using Fragment = std::conditional_t<Half, uint4, v2i>;
#pragma unroll
        for (int k = 0; k < Pieces; ++k) {
            Fragment a[4], b[TM];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                a[i] = *reinterpret_cast<const Fragment*>(staged_w + (wn * 64 + i * 16 + c) * Pitch + k * Words + h * Side);
#pragma unroll
            for (int j = 0; j < TM; ++j)
                b[j] = *reinterpret_cast<const Fragment*>(staged_x + (wm * 16 * TM + j * 16 + c) * Pitch + k * Words + h * Side);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TM; ++j) {
                    if constexpr (Half)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(v8h, a[i]), __builtin_bit_cast(v8h, b[j]), acc[i][j]);
                    else
                        acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[i], true, b[j], acc[i][j], false);
                }
        }
        __syncthreads();
    }

    // The reads of a tile's store run two tiles ahead. Those of all 16 at once would not fit the registers of a wave.
    using Before = decltype(epilogue.before(0, 0));
    constexpr int Tiles = 4 * TM, Ahead = 1;
    const auto token_of = [&](int tile) { return m0 + wm * 16 * TM + tile / 4 * 16 + c; };
    const auto row_of = [&](int tile) { return n0 + wn * 64 + tile % 4 * 16 + h * 8; };
    const auto read_for = [&](int tile) { return epilogue.before(min(token_of(tile), p.tokens - 1), min(row_of(tile), p.rows - 8)); };
    Before before[Ahead + 1];
    float act[TM], scale[4][8], bias[4][8];
#pragma unroll
    for (int j = 0; j < TM; ++j) act[j] = Half ? 1.0f : p.act[min(token_of(4 * j), p.tokens - 1)];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = min(row_of(i), p.rows - 8);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            scale[i][e] = Half ? 1.0f : p.scale[row + e];
            bias[i][e] = p.bias[row + e];
        }
    }
#pragma unroll
    for (int tile = 0; tile < Ahead; ++tile) before[tile] = read_for(tile);
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        if (tile + Ahead < Tiles) before[(tile + Ahead) % (Ahead + 1)] = read_for(tile + Ahead);
        const int i = tile % 4, j = tile / 4, token = token_of(tile), row = row_of(tile);
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = Half ? float(acc[i][j][e]) + bias[i][e] : fmaf(float(acc[i][j][e]) * act[j], scale[i][e], bias[i][e]);
        epilogue.store(token, row, h, v, before[tile % (Ahead + 1)], token < p.tokens && row < p.rows);
    }
}

struct Nothing {};
__device__ __forceinline__ uint4 halves(const float (&v)[8]) {
    unsigned w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const __half2 two = __floats2half2_rn(v[2 * e], v[2 * e + 1]);
        w[e] = *reinterpret_cast<const unsigned*>(&two);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <class T>
struct AddTo {
    T* x;
    int width;
    struct Old { float v[8]; };
    __device__ __forceinline__ Old before(int token, int row) const {
        const T* at = x + std::size_t(token) * width + row;
        Old old;
        if constexpr (sizeof(T) == 2) {
            const uint4 four = *reinterpret_cast<const uint4*>(at);
            const v8h h = __builtin_bit_cast(v8h, four);
#pragma unroll
            for (int e = 0; e < 8; ++e) old.v[e] = float(h[e]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) old.v[e] = at[e];
        }
        return old;
    }
    __device__ __forceinline__ void store(int token, int row, int, float (&v)[8], const Old& old, bool inside) const {
        if (!inside) return;
        T* at = x + std::size_t(token) * width + row;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] += old.v[e];
        if constexpr (sizeof(T) == 2) *reinterpret_cast<uint4*>(at) = halves(v);
        else {
#pragma unroll
            for (int e = 0; e < 8; ++e) at[e] = v[e];
        }
    }
};

template <bool Exact>
struct GeluTo {
    __half* y;
    int width;
    __device__ __forceinline__ Nothing before(int, int) const { return {}; }
    __device__ __forceinline__ void store(int token, int row, int, float (&v)[8], Nothing, bool inside) const {
        if (!inside) return;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = Exact ? gelu_erf(v[e]) : gelu_tanh(v[e]);
        *reinterpret_cast<uint4*>(y + std::size_t(token) * width + row) = halves(v);
    }
};

struct StoreWide {
    float* y;
    int width;
    __device__ __forceinline__ Nothing before(int, int) const { return {}; }
    __device__ __forceinline__ void store(int token, int row, int, float (&v)[8], Nothing, bool inside) const {
        if (!inside) return;
        auto* to = reinterpret_cast<float4*>(y + std::size_t(token) * width + row);
        to[0] = make_float4(v[0], v[1], v[2], v[3]);
        to[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
};

struct StoreTo {
    __hip_bfloat16* y;
    int width;
    __device__ __forceinline__ Nothing before(int, int) const { return {}; }
    __device__ __forceinline__ void store(int token, int row, int, float (&v)[8], Nothing, bool inside) const {
        if (!inside) return;
        unsigned w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const auto bits = [](float x) { const unsigned b = __float_as_uint(x); return (b + 0x7fffu + (b >> 16 & 1u)) >> 16; };
            w[e] = bits(v[2 * e]) | bits(v[2 * e + 1]) << 16;
        }
        *reinterpret_cast<uint4*>(y + std::size_t(token) * width + row) = make_uint4(w[0], w[1], w[2], w[3]);
    }
};

// QKV with its rows ordered by rotated pair: pair p has rows p / 8 * 16 + p % 8 and 8 more, so the two halves of a wave hold the
// two numbers of the same pairs, and one exchange gives a lane both.
struct SplitPairs {
    const float* rotary;            // [n][36][cos, sin]
    __half *q, *k, *v;              // [heads][n][80]
    float* levels;                  // [heads] rises to the step of V's INT8 codes, its largest magnitude / 127; or null
    int n, heads;
    struct Turn { float4 of[4]; };
    __device__ __forceinline__ Turn before(int token, int row) const {
        const int pair = row / 16 * 8;
        Turn turn;
#pragma unroll
        for (int f = 0; f < 2; ++f) {                   // four pairs never cross a head: it has 36
            const auto* at = reinterpret_cast<const float4*>(rotary + (std::size_t(token) * (kHead / 2) + (pair + 4 * f) % (kHead / 2)) * 2);
            turn.of[2 * f] = at[0];
            turn.of[2 * f + 1] = at[1];
        }
        return turn;
    }
    __device__ __forceinline__ void store(int token, int row, int high, float (&own)[8], const Turn& turn, bool inside) const {
        constexpr int P = kHead / 2;
        const int pair = row / 16 * 8;
        float other[8], y[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) other[e] = __shfl_xor_sync(0xffffffffu, own[e], 16);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int all = pair + 4 * f, part = all / (heads * P), rem = all % (heads * P), head = rem / P, j = rem % P;
            float peak = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float4 two = turn.of[2 * f + e / 2];
                const float cos = part < 2 ? (e & 1 ? two.z : two.x) : 1.0f, sin = part < 2 ? (e & 1 ? two.w : two.y) : 0.0f;
                y[4 * f + e] = high ? other[4 * f + e] * sin + own[4 * f + e] * cos : own[4 * f + e] * cos - other[4 * f + e] * sin;
                peak = fmaxf(peak, fabsf(y[4 * f + e]));
            }
            if (inside) {
                const __half2 a = __floats2half2_rn(y[4 * f], y[4 * f + 1]), b = __floats2half2_rn(y[4 * f + 2], y[4 * f + 3]);
                __half* to = (part == 0 ? q : part == 1 ? k : v) + (std::size_t(head) * n + token) * kHeadRow + j + high * P;
                *reinterpret_cast<uint2*>(to) = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
            }
            if (levels) {                               // the lanes of a wave share their outputs, and so the head
                float most = inside && part == 2 ? peak : 0.0f;
#pragma unroll
                for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
                if (threadIdx.x % 32 == 0 && part == 2) atomicMax(reinterpret_cast<int*>(levels + head), __float_as_int(most / 127.0f));   // both >= 0
            }
        }
    }
};

// Two tiles of tokens a wave fill the card better with small images.
template <class Epilogue>
void launch_product(Codes codes, const ProductOperands& p, Epilogue epilogue, hipStream_t stream) {
    const auto launch = [&]<Codes C, int TM>() {
        constexpr int BM = 64 * TM;
        product_k<C, TM><<<unsigned((p.rows + 127) / 128) * unsigned((p.tokens + BM - 1) / BM), 256, 0, stream>>>(p, epilogue);
    };
    const auto wide = [&]<Codes C>() { if (p.tokens < 1500) launch.template operator()<C, 2>(); else launch.template operator()<C, 4>(); };
    if (codes == Codes::Int8) wide.template operator()<Codes::Int8>();
    else if (codes == Codes::Sq4) wide.template operator()<Codes::Sq4>();
    else wide.template operator()<Codes::Half>();
}

} // namespace shifter_native::vision
