#pragma once
// Attention of a vision block with both products in INT8. Queries have a scale a row, keys and values one a head. The softmax
// weights of a query are integers below 2^16 under one scale 2^e and multiply as two INT8 digits; the high one is skipped where a
// warp has none. The scale follows the row's running sum: past four times `limit`, or at a weight that does not fit, it grows until
// the sum is within `limit`, and the row's INT32 sums shift with it.
//
// On GA102 the matrix unit shares its pipe with FP32 and integer additions, but not with exponentials, shifts, logic and byte
// permutations. One stream of matrix instructions therefore runs beside the rest: the scores of a tile of 64 keys, whose weights
// are made eight keys behind, and the products of the weights of the tile before.
#include "shifter/regions/shared/cuda/vision/attention.cuh"

namespace shifter_native::vision {
__device__ __forceinline__ void mma_u8s8(int* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Q: [heads][n][96] with scales QA [heads][n]; K: [heads][tiles][6][8][8 keys][16 columns] with scales KA [heads]; V: [heads][tiles][9][4]
// [8 columns][16 keys] with scales VA [heads], in the order of `value_key`; O: [n][heads * 72]. limit: see above,
// in units of 2^e. A tile is 64 keys.
template <int QW, int WARPS>
__global__ __launch_bounds__(WARPS * 32) void attention_int8_k(const std::int8_t* __restrict__ Q, const std::int8_t* __restrict__ K, const std::int8_t* __restrict__ V,
    __half* __restrict__ O, int n, int heads, float scale_log2, int limit, const float* __restrict__ QA,
    const float* __restrict__ KA, const float* __restrict__ VA) {
    namespace c = ops::common;
    constexpr int BK = 64, HQ = 96, DQ = 112, BQ = QW * WARPS, M = QW / 16, THREADS = WARPS * 32, KS = 3, NT = 9, KT = 8;
    constexpr int KB = HQ * BK, VB = 72 * BK, TB = KB + VB;
    extern __shared__ __align__(16) unsigned char raw[];
    auto* sq = reinterpret_cast<std::int8_t*>(raw); auto* tile = sq;
    const int h = blockIdx.y, q0 = blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tg = lane & 3;
    const int tiles = (n + 63) / 64;
    const auto *Qh = Q + (std::size_t) h * n * HQ, *Kh = K + (std::size_t) h * tiles * KB, *Vh = V + (std::size_t) h * tiles * VB;
    for (int i = tid; i < BQ * 6; i += THREADS) {
        const int r = i / 6, col = i % 6 * 16, row = q0 + r;
        *reinterpret_cast<uint4*>(&sq[r * DQ + col]) = row < n ? *reinterpret_cast<const uint4*>(Qh + (std::size_t) row * HQ + col) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    unsigned qa[M][KS][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const int r = warp * QW + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            c::ldmatrix_x4(qa[m][kk][0], qa[m][kk][1], qa[m][kk][2], qa[m][kk][3], c::smem_addr(&sq[r * DQ + (2 * kk + (lane >> 4)) * 16]));
        }
    __syncthreads();
    const float key_log2 = KA[h] * scale_log2;
    float query[M][2], e[M][2];
    int all[M][2] = {};
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = q0 + warp * QW + m * 16 + gq + half * 8;
            query[m][half] = row < n ? QA[(std::size_t) h * n + row] * key_log2 : 0.0f; e[m][half] = -300.0f;
        }
    const auto load = [&](int t, int slot) {        // a plain copy of the tile
        if (t >= tiles) return;
        const auto *k = Kh + (std::size_t) t * KB + tid * 16, *v = Vh + (std::size_t) t * VB + tid * 16;
        auto* to = tile + slot * TB + tid * 16;
#pragma unroll
        for (int i = 0; i < KB / 16; i += THREADS)
            if (i + THREADS <= KB / 16 || tid < KB / 16 - i) c::cp_async<16, ops::Cache::cg>(to + i * 16, k + i * 16);
        to += KB;
#pragma unroll
        for (int i = 0; i < VB / 16; i += THREADS)
            if (i + THREADS <= VB / 16 || tid < VB / 16 - i) c::cp_async<16, ops::Cache::cg>(to + i * 16, v + i * 16);
    };
    int o[M][NT][4] = {};
    load(0, 0); c::cp_commit();
    const int k_at = ((lane >> 3) & 1) * 1024 + (lane & 7) * 16, v_at = KB + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
    unsigned low[M][2][4] = {};                     // of the tile before: its products run while this tile's weights are made
    const auto values = [&](const std::int8_t* at, int dt, int kt) {
        unsigned b0, b1;
        c::ldmatrix_x2(b0, b1, c::smem_addr(at + v_at + (dt * 512 + kt * 256)));
#pragma unroll
        for (int m = 0; m < M; ++m) mma_u8s8(o[m][dt], low[m][kt], b0, b1);
    };
    int slot = 0;
    const std::int8_t* before = tile;
    for (int t = 0; t < tiles; ++t) {
        c::cp_wait<0>();
        __syncthreads();            // the tile is there, and nobody reads the one before the last any more
        const auto* at = tile + slot * TB;
        slot = slot == 2 ? 0 : slot + 1;
        load(t + 1, slot); c::cp_commit();
        const bool partial = t == tiles - 1 && (n & 63);
        unsigned pairs[M][2][KT], over[M][2] = {};
        int sum[M][2] = {};
        const auto scores = [&](int (&dot)[M][4], int nt) {
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                unsigned b0, b1;
                c::ldmatrix_x2(b0, b1, c::smem_addr(at + k_at + (kk * 2048 + nt * 128)));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    int* d = dot[m]; const unsigned* a = qa[m][kk];
                    c::mma_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
                }
            }
        };
#pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            int dot[M][4] = {};
            scores(dot, nt);
#pragma unroll
            for (int i = nt * 18 / KT; i < (nt + 1) * 18 / KT; ++i) values(before, i % 9, i / 9);
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const auto bits = [&](int j) {        // 2^23 + the weight
                        return __float_as_uint(__fadd_rn(power_of_two(__fmaf_rn((float) dot[m][2 * half + j], query[m][half], -e[m][half])), 8388608.0f));
                    };
                    const unsigned a = bits(0), b = bits(1);
                    pairs[m][half][nt] = __byte_perm(a, b, 0x5140);            // low a, low b, high a, high b
                    over[m][half] |= a | b;
                    sum[m][half] += (int) (a + b);
                }
        }
        before = at;
        bool redo = false;
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int& s = sum[m][half];
                s -= (int) (0x4b000000u * 2 * KT);
                s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
                redo |= (over[m][half] >> 16) != 0x4b00u || all[m][half] + s > 4 * limit;
            }
        if (__any_sync(0xffffffffu, redo || t == 0 || partial)) {        // rare: the scale of a row has to grow, or the image ends in this tile
            int dot[M][KT][4] = {};
#pragma unroll
            for (int nt = 0; nt < KT; ++nt) {
                int one[M][4] = {};
                scores(one, nt);
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int i = 0; i < 4; ++i) dot[m][nt][i] = one[m][i];
            }
            if (partial)
#pragma unroll
                for (int nt = 0; nt < KT; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        if (t * 64 + nt * 8 + tg * 2 + j >= n)
#pragma unroll
                            for (int m = 0; m < M; ++m) dot[m][nt][j] = dot[m][nt][2 + j] = -(1 << 30);
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float top = -INFINITY, x[KT][2], own = 0;
#pragma unroll
                    for (int nt = 0; nt < KT; ++nt) top = fmaxf(top, max(dot[m][nt][2 * half], dot[m][nt][2 * half + 1]) * query[m][half]);
                    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1)); top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
                    const float first = fmaxf(0.0f, ceilf(top - e[m][half] - 16.0f));       // no weight above 2^16
#pragma unroll
                    for (int nt = 0; nt < KT; ++nt)
#pragma unroll
                        for (int j = 0; j < 2; ++j) own += x[nt][j] = power_of_two((float) dot[m][nt][2 * half + j] * query[m][half] - (e[m][half] + first));
                    own += __shfl_xor_sync(0xffffffffu, own, 1); own += __shfl_xor_sync(0xffffffffu, own, 2);
                    const float want = ((float) all[m][half] * power_of_two(-first) + own + 40.0f) / (float) limit;     // 40: every weight may round up
                    const float up = want > 1.0f ? ceilf(log2f(want)) : 0.0f, f = power_of_two(-up);
                    const int by = min((int) (first + up), 31);
                    e[m][half] += first + up; all[m][half] >>= by;
#pragma unroll
                    for (int dt = 0; dt < NT; ++dt) { o[m][dt][2 * half] >>= by; o[m][dt][2 * half + 1] >>= by; }
                    int s = 0;
#pragma unroll
                    for (int nt = 0; nt < KT; ++nt) {
                        const unsigned a = __float_as_uint(x[nt][0] * f + 8388608.0f), b = __float_as_uint(x[nt][1] * f + 8388608.0f);
                        pairs[m][half][nt] = __byte_perm(a, b, 0x5140); s += (int) (a + b);
                    }
                    s -= (int) (0x4b000000u * 2 * KT);
                    s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
                    sum[m][half] = s;
                }
        }
        unsigned high[M][2][4], any = 0;
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                all[m][half] += sum[m][half];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const unsigned a = pairs[m][half][2 * r], b = pairs[m][half][2 * r + 1];
                    low[m][r >> 1][2 * (r & 1) + half] = __byte_perm(a, b, 0x5410); any |= high[m][r >> 1][2 * (r & 1) + half] = __byte_perm(a, b, 0x7632);
                }
            }
        if (__any_sync(0xffffffffu, any != 0))
#pragma unroll
            for (int kt = 0; kt < 2; ++kt)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const unsigned* a = high[m][kt];
                    if (__any_sync(0xffffffffu, (a[0] | a[1] | a[2] | a[3]) != 0))
#pragma unroll
                        for (int dt = 0; dt < NT; ++dt) {
                            unsigned b0, b1;
                            c::ldmatrix_x2(b0, b1, c::smem_addr(at + v_at + (dt * 512 + kt * 256)));
                            int w[4] = {}; mma_u8s8(w, a, b0, b1);
#pragma unroll
                            for (int i = 0; i < 4; ++i) o[m][dt][i] += w[i] << 8;
                        }
                }
    }
#pragma unroll
    for (int i = 0; i < 18; ++i) values(before, i % 9, i / 9);
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float inverse = VA[h] / (float) all[m][half]; const int row = q0 + warp * QW + m * 16 + gq + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<__half2*>(&O[(std::size_t) row * heads * 72 + h * 72 + dt * 8 + tg * 2]) = __floats2half2_rn(o[m][dt][2 * half] * inverse, o[m][dt][2 * half + 1] * inverse);
        }
}
// The key of a tile that lane group tg takes as byte j of its word at 16-key step r: the lane that holds a weight also holds
// its three neighbours in a byte operand, so no weight changes lanes.
__device__ __forceinline__ int value_key(int r, int tg, int j) { return (r * 2 + (j >> 1)) * 8 + tg * 2 + (j & 1); }

__global__ void value_codes_k(const __half* __restrict__ V, unsigned* __restrict__ codes, const float* __restrict__ scale, int n) {
    const int h = blockIdx.y, tiles = (n + 63) / 64;
    const float to = scale[h] > 0 ? 1.0f / scale[h] : 0.0f;
    for (int i = threadIdx.x; i < 72 * 16; i += blockDim.x) {           // [9][4][8][4] words
        const int tg = i & 3, column = i / 128 * 8 + (i >> 2 & 7), r = i >> 5 & 3;
        unsigned word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = blockIdx.x * 64 + value_key(r, tg, j);
            const int code = row < n ? __float2int_rn(__half2float(V[((std::size_t) h * n + row) * kHeadRow + column]) * to) : 0;
            word |= (unsigned) (code & 255) << 8 * j;
        }
        codes[((std::size_t) h * tiles + blockIdx.x) * 72 * 16 + i] = word;
    }
}

template <int QW = 32, int WARPS = 4>
void launch_attention_int8(const HeadCodes& q, const HeadCodes& k, const HeadCodes& v, __half* o, int n, int heads, cudaStream_t stream) {
    constexpr auto kernel = attention_int8_k<QW, WARPS>;
    constexpr int tile = 3 * 64 * (96 + 72), queries = QW * WARPS * 112;
    const int bytes = ops::common::prepare_shared<(tile > queries ? tile : queries), kernel, true>();
    const int limit = min(4 * n, 32768);        // the average weight is four units, or fewer from 8,192 patches on
    kernel<<<dim3((n + QW * WARPS - 1) / (QW * WARPS), heads), WARPS * 32, bytes, stream>>>(
        q.codes, k.codes, v.codes, o, n, heads, 1.4426950408889634f / sqrtf((float) kHead), limit, q.scale, k.scale, v.scale);
}

} // namespace shifter_native::vision
