#include "hip/hip_runtime.h"
#pragma once
// Attention of a vision block without a mask on RDNA 4: one head and 16 queries a wave.
// S^T = K Q^T, so a lane of the sums owns one query and holds eight of its keys. After the softmax that fragment already is the
// operand P^T of O^T += V^T P^T, and the weights never leave the registers. Keys come in tiles of 128, values transposed.
//
// Fragments: see products.cuh. Rows of a head are padded from 72 to 80 columns.
#include "shifter/regions/shared/hip/vision/products.cuh"

namespace shifter_native::vision {

inline constexpr int kKeys = 128;                       // of a tile
constexpr int key_tiles(int n) { return (n + kKeys - 1) / kKeys; }

__device__ __forceinline__ float other_half(float v) { return __shfl_xor_sync(0xffffffffu, v, 16); }

// ---- FP16 ----

// V [heads][n][80] -> [heads][tile][80 columns][128 keys], zero past the image and the head.
__global__ __launch_bounds__(kKeys) void value_tiles_k(const __half* __restrict__ rows, __half* __restrict__ out, int n) {
    constexpr int Column = kKeys / 8;                   // 16-byte words of a column
    __shared__ __align__(16) unsigned short staged[kKeys * kHeadRow];
    const int head = blockIdx.y, thread = threadIdx.x, key = blockIdx.x * kKeys + thread;
    const auto* from = reinterpret_cast<const uint4*>(rows + (std::size_t(head) * n + min(key, n - 1)) * kHeadRow);
#pragma unroll
    for (int i = 0; i < kHeadRow / 8; ++i)
        reinterpret_cast<uint4*>(staged)[thread * (kHeadRow / 8) + i] = key < n ? from[i] : make_uint4(0, 0, 0, 0);
    __syncthreads();
    auto* to = reinterpret_cast<uint4*>(out + (std::size_t(head) * key_tiles(n) + blockIdx.x) * kKeys * kHeadRow);
    for (int i = thread; i < kHeadRow * Column; i += kKeys) {
        const int column = i / Column, first = i % Column * 8;
        unsigned w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            w[e] = staged[(first + 2 * e) * kHeadRow + column] | unsigned(staged[(first + 2 * e + 1) * kHeadRow + column]) << 16;
        to[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// Q, K: [heads][n][80]; V from `value_tiles_k`; O: [n][heads * 72]. The running maximum is only a reference: the sums are
// rescaled when a score exceeds it by more than an FP16 weight can hold.
template <int WAVES>
__global__ __launch_bounds__(32 * WAVES) void attention_half_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                               const __half* __restrict__ V, __half* __restrict__ O, int n, int heads, float scale) {
    constexpr int T = 32 * WAVES, Steps = kHeadRow / 16, KP = kHeadRow / 8 + 1, VP = kKeys / 8 + 1;     // KP, VP: 16-byte words of a staged row
    constexpr int KW = kKeys * kHeadRow / 8, L = (KW + T - 1) / T;                                      // words of a tile of K or V
    constexpr float Grow = 14.0f;
    __shared__ __align__(16) uint4 sk[kKeys * KP];
    __shared__ __align__(16) uint4 sv[kHeadRow * VP];
    const int thread = threadIdx.x, lane = thread % 32, wave = thread / 32, c = lane % 16, h = lane / 16, head = blockIdx.y;
    const int query = blockIdx.x * (WAVES * 16) + wave * 16 + c, tiles = key_tiles(n);
    const auto* qs = reinterpret_cast<const uint4*>(Q + (std::size_t(head) * n + min(query, n - 1)) * kHeadRow);
    const auto* ks = reinterpret_cast<const uint4*>(K + std::size_t(head) * n * kHeadRow);
    const auto* vs = reinterpret_cast<const uint4*>(V + std::size_t(head) * tiles * kKeys * kHeadRow);
    v8h q[Steps];
    v8f acc[Steps];
#pragma unroll
    for (int t = 0; t < Steps; ++t) {
        q[t] = __builtin_bit_cast(v8h, qs[2 * t + h]);
#pragma unroll
        for (int e = 0; e < 8; ++e) q[t][e] = _Float16(float(q[t][e]) * scale);
        acc[t] = v8f{};
    }
    uint4 kr[L], vr[L];
    const auto fetch = [&](int tile) {
#pragma unroll
        for (int i = 0; i < L; ++i) {
            const int at = min(thread + i * T, KW - 1), row = min(tile * kKeys + at / (kHeadRow / 8), n - 1);   // keys past the image are masked
            kr[i] = ks[std::size_t(row) * (kHeadRow / 8) + at % (kHeadRow / 8)];
            vr[i] = vs[std::size_t(tile) * KW + at];
        }
    };
    float reference = -1.0e30f, sum = 0;
    const auto attend = [&]<bool Tail>(int tile) {      // Tail: the tile holds keys past the image, as only the last one can
        for (int m = 0; m < kKeys / 16; ++m) {
            v8f s = {};
#pragma unroll
            for (int t = 0; t < Steps; ++t)
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(v8h, sk[(m * 16 + c) * KP + 2 * t + h]), q[t], s);
            float score[8], peak = -1.0e30f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                score[e] = Tail && tile * kKeys + m * 16 + h * 8 + e >= n ? -1.0e30f : s[e];
                peak = fmaxf(peak, score[e]);
            }
            if (__any_sync(0xffffffffu, peak > reference + Grow)) {
                const float now = fmaxf(reference, fmaxf(peak, other_half(peak))), fade = __builtin_amdgcn_exp2f(reference - now);
#pragma unroll
                for (int t = 0; t < Steps; ++t) acc[t] *= fade;
                sum *= fade;
                reference = now;
            }
            v8h p;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float value = __builtin_amdgcn_exp2f(score[e] - reference);
                p[e] = _Float16(value);
                sum += value;
            }
#pragma unroll
            for (int t = 0; t < Steps; ++t)
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(v8h, sv[(t * 16 + c) * VP + 2 * m + h]), p, acc[t]);
        }
    };
    fetch(0);
    for (int tile = 0; tile < tiles; ++tile) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < L; ++i) {
            const int at = thread + i * T;
            if (at >= KW) continue;
            sk[at / (kHeadRow / 8) * KP + at % (kHeadRow / 8)] = kr[i];
            sv[at / (kKeys / 8) * VP + at % (kKeys / 8)] = vr[i];
        }
        __syncthreads();
        fetch(min(tile + 1, tiles - 1));
        if ((tile + 1) * kKeys > n) attend.template operator()<true>(tile); else attend.template operator()<false>(tile);
    }
    const float inverse = 1.0f / (sum + other_half(sum));
    if (query >= n) return;
    auto* out = reinterpret_cast<uint4*>(O + (std::size_t(query) * heads + head) * kHead);
#pragma unroll
    for (int t = 0; t < Steps; ++t) {
        if (t == Steps - 1 && h == 1) continue;         // the padding of the head
        float o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = acc[t][e] * inverse;
        out[2 * t + h] = halves(o);
    }
}

// ---- INT8 ----
//
// Queries have a scale a row, keys and values one a head. The softmax weights of a query are integers below 2^16 under one scale
// and multiply as two digits; the high one is skipped where a wave has none. The scale follows the row's running sum, which a
// column of ones in the padding of V counts along with the products: past four times `limit`, or at a weight that does not fit,
// it grows, and the row's INT32 sums shift with it.

struct HeadScales { float key, value, longest, unused; };       // code -> value of K and V, and a bound of the length of K's rows of codes

// Bit c of word o: the sign of element c in output o of the Hadamard matrix of order 20 (Paley, from the squares modulo 19).
__device__ constexpr unsigned kPaley20[20] = {0x0, 0x9ea19, 0x3d433, 0x7a865, 0xf50c9, 0xea193, 0xd4327, 0xa864f, 0x50c9f, 0xa193d,
                                              0x4327b, 0x864f5, 0xc9eb, 0x193d5, 0x327a9, 0x64f51, 0xc9ea1, 0x93d43, 0x27a87, 0x4f50d};
// A row of Q or K in the orthonormal basis H4 x H20 (72 padded to 80), which leaves every score as it was. A lane holds the row.
__device__ __forceinline__ void turn_row(const __half* row, float (&out)[80]) {
    float x[80], y[80];
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const v8h eight = __builtin_bit_cast(v8h, reinterpret_cast<const uint4*>(row)[i]);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[8 * i + e] = float(eight[e]) * 0.11180339887498949f;      // the norm of the basis is sqrt(80)
    }
#pragma unroll
    for (int i = 0; i < 20; ++i) {
        const float a = x[i] + x[i + 40], b = x[i + 20] + x[i + 60], c = x[i] - x[i + 40], d = x[i + 20] - x[i + 60];
        y[i] = a + b; y[i + 20] = a - b; y[i + 40] = c + d; y[i + 60] = c - d;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {                       // H20: sums and differences of neighbours, ten to an output
        float both[2][10];
#pragma unroll
        for (int i = 0; i < 10; ++i) {
            both[0][i] = y[q * 20 + 2 * i] + y[q * 20 + 2 * i + 1];
            both[1][i] = y[q * 20 + 2 * i] - y[q * 20 + 2 * i + 1];
        }
#pragma unroll
        for (int o = 0; o < 20; ++o) {
            float sum = 0;
#pragma unroll
            for (int i = 0; i < 10; ++i) {
                const unsigned first = kPaley20[o] >> (2 * i) & 1u, second = kPaley20[o] >> (2 * i + 1) & 1u;
                const float term = both[first ^ second][i];
                sum = first ? sum - term : sum + term;
            }
            out[q * 20 + o] = sum;
        }
    }
}
__device__ __forceinline__ float largest(const float (&v)[80]) {
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 80; ++i) peak = fmaxf(peak, fabsf(v[i]));
    return peak;
}
__device__ __forceinline__ void write_codes(std::int8_t* to, const float (&v)[80], float scale) {
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        unsigned w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) w[k] |= (unsigned(__float2int_rn(v[16 * i + 4 * k + e] * scale)) & 255u) << 8 * e;
        }
        reinterpret_cast<uint4*>(to)[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// Q -> codes [heads][n][80] and a scale a row; the largest element and length of K's rows -> `peaks` [heads][2].
__global__ void query_codes_k(const __half* __restrict__ Q, const __half* __restrict__ K, std::int8_t* __restrict__ codes, float* __restrict__ act,
                              float* __restrict__ peaks, int n) {
    const int head = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    float peak = 0, square = 0, v[80];
    if (t < n) {
        const std::size_t row = std::size_t(head) * n + t;
        turn_row(Q + row * kHeadRow, v);
        const float most = fmaxf(largest(v), 1.0e-6f);
        write_codes(codes + row * kHeadRow, v, 127.0f / most);
        act[row] = most / 127.0f;
        turn_row(K + row * kHeadRow, v);
        peak = largest(v);
#pragma unroll
        for (int i = 0; i < 80; ++i) square += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
        square = fmaxf(square, __shfl_xor_sync(0xffffffffu, square, o));
    }
    if (threadIdx.x % 32 == 0) {                        // all are >= 0, so their bits compare like integers
        atomicMax(reinterpret_cast<int*>(peaks + 2 * head), __float_as_int(peak));
        atomicMax(reinterpret_cast<int*>(peaks + 2 * head + 1), __float_as_int(square));
    }
}
// K -> codes [heads][tiles * 128][80], V -> codes [heads][tiles][80][128 keys], and the scales of each head. Rows of K behind the
// image repeat its last one, so that no score exceeds those of real keys; their values are zero.
__global__ __launch_bounds__(kKeys) void key_value_codes_k(const __half* __restrict__ K, const __half* __restrict__ V, std::int8_t* __restrict__ keys,
                                                           std::int8_t* __restrict__ values, const float* __restrict__ peaks, const float* __restrict__ levels,
                                                           HeadScales* __restrict__ scales, int n) {
    constexpr int Column = kKeys / 16;                  // 16-byte words of a column
    __shared__ __align__(16) std::int8_t staged[kKeys * kHeadRow];
    const int head = blockIdx.y, thread = threadIdx.x, own = blockIdx.x * kKeys + thread, t = min(own, n - 1), tiles = key_tiles(n);
    const float key = fmaxf(peaks[2 * head], 1.0e-6f) / 127.0f, value = fmaxf(levels[head], 1.0e-8f);
    if (blockIdx.x == 0 && thread == 0) scales[head] = {key, value, sqrtf(peaks[2 * head + 1]) / key + 5.0f, 0};     // no row of codes is longer
    float v[80];
    const std::size_t row = std::size_t(head) * n + t;
    turn_row(K + row * kHeadRow, v);
    write_codes(keys + (std::size_t(head) * tiles * kKeys + own) * kHeadRow, v, 1.0f / key);
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const v8h eight = __builtin_bit_cast(v8h, reinterpret_cast<const uint4*>(V + row * kHeadRow)[i]);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[8 * i + e] = own < n ? float(eight[e]) : 0.0f;
    }
    write_codes(staged + thread * kHeadRow, v, 1.0f / value);
    __syncthreads();
    // Column 72, in the padding of the head, holds ones for the keys of the image: its products are the sums of the weights.
    auto* to = reinterpret_cast<uint4*>(values + (std::size_t(head) * tiles + blockIdx.x) * kKeys * kHeadRow);
    for (int i = thread; i < kHeadRow * Column; i += kKeys) {
        const int column = i / Column, first = i % Column * 16;
        unsigned w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int at = first + 4 * k + e;
                const unsigned code = column == kHead ? unsigned(int(blockIdx.x) * kKeys + at < n) : unsigned(staged[at * kHeadRow + column]) & 255u;
                w[k] |= code << 8 * e;
            }
        }
        to[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// Scores are summed from the bits of 1.5 * 2^23 on: such an integer is, read as FP32, that number plus the sum.
inline constexpr int kOrigin = 0x4b400000;
inline constexpr float kOriginValue = 12582912.0f;

struct Row {                            // a query of the lane's column; its weights are 2^(score - offset + 16)
    float act, offset, most;            // most: no score of the row is larger
    float to, from;                     // the bits of a weight are asfloat(sum) * to + from
    __device__ __forceinline__ void start(float scale, float at) {
        act = scale;
        offset = at;
        to = act * 8388608.0f;
        from = (127.0f - offset) * 8388608.0f - kOriginValue * to;      // its rounding moves all weights of a row alike
    }
    template <int N>
    __device__ __forceinline__ void grow(int by, v8i (&acc)[N]) {
        start(act, offset + float(by));
#pragma unroll
        for (int t = 0; t < N; ++t) acc[t] >>= min(by, 31);
    }
};
__device__ __forceinline__ unsigned pack_weights(float a, float b) {    // rounds, and saturates at 65,535
    return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pknorm_u16(a, b));
}
// The bits of 2^(score - offset), with 2^f = 1 + f within an octave: at most 6% off, and alike for all weights on average.
// Limited: the scores may pass the format; they then stay at its largest number.
template <bool Limited>
__device__ __forceinline__ uint4 weights_of(const v8i& s, const Row& row) {        // of keys 0 2, 1 3, 4 6, 5 7
    float x[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float bits = __builtin_fmaf(__int_as_float(s[e]), row.to, row.from);
        bits = fmaxf(bits, 0.0f);
        if constexpr (Limited) bits = fminf(bits, 2139095039.0f);
        x[e] = __uint_as_float(unsigned(bits));
    }
    return make_uint4(pack_weights(x[0], x[2]), pack_weights(x[1], x[3]), pack_weights(x[4], x[6]), pack_weights(x[5], x[7]));
}
__device__ __forceinline__ bool is_full(unsigned p) { return (p & 0xffffu) == 0xffffu || p >> 16 == 0xffffu; }

template <int WAVES, int MANY>
__global__ __launch_bounds__(32 * WAVES) void attention_codes_k(const std::int8_t* __restrict__ Q, const float* __restrict__ act,
                                                                const std::int8_t* __restrict__ K, const std::int8_t* __restrict__ V,
                                                                const HeadScales* __restrict__ all, __half* __restrict__ O, int n, int heads,
                                                                float scale_log2, int limit) {
    constexpr int T = 32 * WAVES, Steps = kHeadRow / 16, KP = kHeadRow / 8 + 1, VP = kKeys / 8 + 1;     // KP, VP: 8-byte words of a staged row
    constexpr int KW = kKeys * kHeadRow / 16, L = (KW + T - 1) / T;                                     // 16-byte words of a tile of K or V
    __shared__ __align__(16) v2i sk[kKeys * KP];
    __shared__ __align__(16) v2i sv[kHeadRow * VP];
    const int thread = threadIdx.x, lane = thread % 32, wave = thread / 32, c = lane % 16, h = lane / 16, head = blockIdx.y, tiles = key_tiles(n);
    const int first = blockIdx.x * (WAVES * MANY * 16) + wave * MANY * 16 + c;
    const HeadScales scales = all[head];
    const auto* ks = reinterpret_cast<const uint4*>(K + std::size_t(head) * tiles * kKeys * kHeadRow);
    const auto* vs = reinterpret_cast<const uint4*>(V + std::size_t(head) * tiles * kKeys * kHeadRow);
    const auto upper = [&](int v) { const int o = __shfl_xor_sync(0xffffffffu, v, 16); return h ? v : o; };     // the value of the lane's column in h = 1
    v2i q[MANY][Steps];
    v8i acc[MANY][Steps];
    Row row[MANY];
#pragma unroll
    for (int i = 0; i < MANY; ++i) {
        const std::size_t at = std::size_t(head) * n + min(first + i * 16, n - 1);
        row[i].start(act[at] * scales.key * scale_log2, -300.0f);
        int norm = 0;
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
            q[i][t] = reinterpret_cast<const v2i*>(Q + at * kHeadRow)[2 * t + h];
            acc[i][t] = v8i{};
#pragma unroll
            for (int e = 0; e < 8; ++e) { const int code = int(unsigned(q[i][t][e / 4]) << (24 - e % 4 * 8)) >> 24; norm += code * code; }
        }
        row[i].most = row[i].act * sqrtf(float(norm) + other_half(float(norm))) * scales.longest;
    }
    uint4 kr[L], vr[L];
    const auto fetch = [&](int tile) {
#pragma unroll
        for (int i = 0; i < L; ++i) {
            const std::size_t at = std::size_t(tile) * KW + min(thread + i * T, KW - 1);
            kr[i] = ks[at];
            vr[i] = vs[at];
        }
    };
    const auto values = [&](int m, int t) { return sv[(t * 16 + c) * VP + 2 * m + h]; };
    // The rare part of a step: weights that do not fit, and high digits.
    const auto deep = [&](const v8i& s, int m, uint4 p, Row& r, v8i (&sums)[Steps]) {
        if (__any_sync(0xffffffffu, is_full(p.x) || is_full(p.y) || is_full(p.z) || is_full(p.w))) {
            const int mine = is_full(p.x) || is_full(p.y) || is_full(p.z) || is_full(p.w), other = __shfl_xor_sync(0xffffffffu, mine, 16);
            float top = -1.0e30f, own = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) top = fmaxf(top, (__int_as_float(s[e]) - kOriginValue) * r.act);
            top = fmaxf(top, other_half(top));
            const float start = fmaxf(r.offset, ceilf(top));
#pragma unroll
            for (int e = 0; e < 8; ++e) own += __builtin_amdgcn_exp2f((__int_as_float(s[e]) - kOriginValue) * r.act - start + 16.0f);
            own += other_half(own);
            const float before = float(upper(sums[Steps - 1][0])) * __builtin_amdgcn_exp2f(r.offset - start);
            const float want = start + fmaxf(0.0f, ceilf(log2f(fmaxf((own + before) / float(limit), 1.0e-30f))));
            r.grow(mine | other ? int(fminf(want - r.offset, 4096.0f)) : 0, sums);
            p = weights_of<true>(s, r);
        }
        const v2i high = {int((p.x >> 8 & 0xff00ffu) | (p.y & 0xff00ff00u)), int((p.z >> 8 & 0xff00ffu) | (p.w & 0xff00ff00u))};
        if (__any_sync(0xffffffffu, (high[0] | high[1]) != 0))
#pragma unroll
            for (int t = 0; t < Steps; ++t)
                sums[t] += __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, values(m, t), false, high, v8i{}, false) << 8;
        return v2i{int((p.x & 0xff00ffu) | (p.y & 0xff00ffu) << 8), int((p.z & 0xff00ffu) | (p.w & 0xff00ffu) << 8)};
    };
    fetch(0);
    for (int tile = 0; tile < tiles; ++tile) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < L; ++i) {
            const int at = thread + i * T;
            if (at >= KW) continue;
            const int a = at / Steps * KP + at % Steps * 2, b = at / (kKeys / 16) * VP + at % (kKeys / 16) * 2;
            sk[a] = v2i{int(kr[i].x), int(kr[i].y)}; sk[a + 1] = v2i{int(kr[i].z), int(kr[i].w)};
            sv[b] = v2i{int(vr[i].x), int(vr[i].y)}; sv[b + 1] = v2i{int(vr[i].z), int(vr[i].w)};
        }
        __syncthreads();
        fetch(min(tile + 1, tiles - 1));
        bool wide[MANY];                                // can a score still be 2^127 above the scale? Rarely after the first tile
#pragma unroll
        for (int i = 0; i < MANY; ++i) wide[i] = __any_sync(0xffffffffu, row[i].most - row[i].offset > 126.0f);
        for (int m = 0; m < kKeys / 16; ++m) {
            v8i s[MANY];
#pragma unroll
            for (int i = 0; i < MANY; ++i) s[i] = v8i{} + kOrigin;
#pragma unroll
            for (int t = 0; t < Steps; ++t) {
                const v2i k = sk[(m * 16 + c) * KP + 2 * t + h];
#pragma unroll
                for (int i = 0; i < MANY; ++i) s[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, k, true, q[i][t], s[i], false);
            }
            v2i low[MANY];
#pragma unroll
            for (int i = 0; i < MANY; ++i) {
                const uint4 p = wide[i] ? weights_of<true>(s[i], row[i]) : weights_of<false>(s[i], row[i]);
                low[i] = v2i{int(p.x | p.y << 8), int(p.z | p.w << 8)};
                if (__any_sync(0xffffffffu, ((p.x | p.y | p.z | p.w) & 0xff00ff00u) != 0)) low[i] = deep(s[i], m, p, row[i], acc[i]);
            }
#pragma unroll
            for (int t = 0; t < Steps; ++t) {
                const v2i v = values(m, t);
#pragma unroll
                for (int i = 0; i < MANY; ++i) acc[i][t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v, false, low[i], acc[i][t], false);
            }
        }
#pragma unroll
        for (int i = 0; i < MANY; ++i)
            if (__any_sync(0xffffffffu, h == 1 && acc[i][Steps - 1][0] > 2 * limit)) {
                const int sum = upper(acc[i][Steps - 1][0]);
                row[i].grow(sum > 2 * limit ? int(ceilf(log2f(float(sum) / float(limit)))) : 0, acc[i]);
            }
    }
#pragma unroll
    for (int i = 0; i < MANY; ++i) {
        const int query = first + i * 16;
        const float inverse = scales.value / float(max(upper(acc[i][Steps - 1][0]), 1));
        if (query >= n) continue;
        auto* out = reinterpret_cast<uint4*>(O + (std::size_t(query) * heads + head) * kHead);
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
            if (t == Steps - 1 && h == 1) continue;     // the padding of the head
            float o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = float(acc[i][t][e]) * inverse;
            out[2 * t + h] = halves(o);
        }
    }
}

} // namespace shifter_native::vision
