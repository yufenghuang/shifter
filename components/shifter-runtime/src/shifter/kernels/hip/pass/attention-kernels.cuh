// The kernels of attention.hip.
//
// Derived from Radiance's libr4d (Apache-2.0, see LICENSE and NOTICE): r4d_gemm_bf16_nt_m64.hip (index_projection),
// gen_qk_norm_rope_gate.hip (prologue), r4d_attn_decode_h256_gqa6.hip and r4d_dt16.h (attend, combine),
// r4d_fused_quant.hip (gate), r4d_qsa_work_bkey_tail_bf16.hip (place of index_store), r4d_prefetch.hip (prefetch).
// Launch geometry, split law, reduction order and arithmetic are the experiment's. Modified for Shifter:
//   - keys and values are read from and written to Shifter's paged int8 cache (pages of 64 tokens by record offset, one FP16 scale a
//     vector, both in the normalised H256 basis), with the rounding and the rotary angles of the kernels that write it in a prefill;
//   - so the query is rotated into that basis in the prologue and the merged row out of it in the combine, as the experiment does for its
//     own rotated caches;
//   - index_store writes Shifter's index format (int8 blocks in the H128 basis) with commit_index's arithmetic;
//   - the gate leaves out the int8 codes that the experiment stores but does not read.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "shifter/kernels/hip/common/quant/integer.cuh"
#include "shifter/native/host/window_tree.h"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/normalization/rmsnorm/kernel/warp.cuh"
#include "shifter/kernels/hip/rope/kernels/rotate.cuh"

namespace shifter_pass_attention {
using Bf = __hip_bfloat16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef __fp16 v8hf __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
constexpr int kWidth = 2048, kDim = 256, kHeads = 16, kGroup = 8, kKvHeads = 2, kTile = 16, kInner = kHeads * kDim;
constexpr int kQueryGate = 2 * kInner, kKeyValue = kKvHeads * kDim;
constexpr int kIndexDim = 128, kIndexHeads = 4, kIndexWidth = kIndexDim * (kIndexHeads + 1), kRatio = 4;
// A row reads at most 512 complete blocks of four tokens and the tokens behind them: every key up to 2,051 tokens, chosen blocks from there on
// (attention-select.cuh). A row's list has 516 entries, whole tiles.
constexpr int kBudget = 512, kListed = kBudget + 4, kReach = kRatio * kBudget + kRatio - 1;
constexpr float kQueryScale = 0.0625f * 0.0625f * 1.44269504089f;   // H256's 1/16, the attention scale 1/16, log2(e)

struct Cache {
    const std::int64_t* pages;
    std::int8_t *key, *value;
    std::uint16_t *key_scale, *value_scale;
};

// ---- Index projection (r4dchain_gemm_bf16_nt_m64<1>): [rows][640] = x @ W^T, BF16 in and out, FP32 sums. A block is one 16-wide column
// tile by four slices of K (the experiment's law for 40 tiles), reduced in shared memory.
constexpr int kIndexSlices = 4, kIndexSteps = kWidth / kIndexSlices / 16;
template <class Chain>
__global__ __launch_bounds__(kIndexSlices * 32) void index_projection(
    const std::uint16_t* __restrict__ A, const std::uint16_t* __restrict__ W, std::uint16_t* __restrict__ C, int M, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    typedef __attribute__((address_space(1))) const unsigned long long* gu2;
    const auto fragment_at = [](gu2 p, int u) {
        union { unsigned long long w[2]; v8bf f; } x;
        x.w[0] = p[4 * u];
        x.w[1] = p[4 * u + 2];
        return x.f;
    };
    const auto offset = [](int row0, int lim, int lane) {
        const int r = min(row0 + (lane & 15), lim);
        return unsigned(r) * kWidth + 4u * unsigned(lane >> 4);
    };
    __shared__ float red[kIndexSlices * 256];
    const int tid = threadIdx.x, lane = tid & 31, slice = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int n0 = blockIdx.x * 16, base = slice * (kWidth / kIndexSlices);
    v8f acc = (v8f)(0.f);
    gu2 pw = (gu2)(const unsigned long long*)(W + offset(n0, kIndexWidth - 1, lane) + base);
    gu2 pa = (gu2)(const unsigned long long*)(A + offset(0, M - 1, lane) + base);
    // Must stay a loop, as with the experiment's run-time K: unrolled, it spills, and the compiler moves the last products into the
    // branch below, where the spilled operands of the inactive lanes are not reloaded.
    #pragma unroll 1
    for (int s = 0; s < kIndexSteps; s += 8) {
        #pragma unroll
        for (int u = 0; u < 8; ++u)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fragment_at(pa, u), fragment_at(pw, u), acc);
        pw += 32;
        pa += 32;
    }
    const int first = 8 * (lane >> 4);
    if (first < M) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) if (first + e < M) red[slice * 256 + e * 32 + lane] = acc[e];
    }
    lds_barrier();
    for (int idx = tid; idx < 256; idx += kIndexSlices * 32) {
        const int l = idx & 31, n = n0 + (l & 15), m = 8 * (l >> 4) + (idx >> 5);
        if (m < M) {
            float v = 0.f;
            #pragma unroll
            for (int s = 0; s < kIndexSlices; ++s) v += red[s * 256 + idx];
            C[std::size_t(m) * kIndexWidth + n] = f32_to_bf16(v);
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Prologue (gen_qk_norm_rope_gate_kernel<256, I8 store>): a block a (row, head), 16 query heads then two key heads, a thread a column.
// A key head's block stores the row's key and value. Shifter's cache holds the H256 basis, so the block's first wave (the second one for
// the value) transforms the finished vector: the query leaves as FP16 in that basis with the softmax scale folded in.
// v[2 i + j] is component 2 (lane + 32 i) + j. Strides ascend as in normalized_hadamard_d256_inplace, so the bits are the same.
__device__ __forceinline__ void hadamard(float (&v)[8], int lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { const float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
    r4d_fwht_xstage<8, 16>(v, lane);
    #pragma unroll
    for (int h = 2; h < 8; h *= 2)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
}

__device__ __forceinline__ void store_vector(float (&v)[8], int lane, std::int64_t record, int at, std::int8_t* codes, std::uint16_t* scales) {
    using namespace shifter_native::ops::common;
    hadamard(v, lane);
    float peak = 0.f;
    #pragma unroll
    for (float& e : v) { e *= 0.0625f; peak = fmaxf(peak, fabsf(e)); }
    const auto q = int8_fp16_scale(r4d_wave_max(peak));
    auto* to = reinterpret_cast<std::uint16_t*>(codes + record + std::int64_t(kDim) * at);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto a = std::uint8_t(int8_quant_code(v[2 * i], q.inverse_scale)), b = std::uint8_t(int8_quant_code(v[2 * i + 1], q.inverse_scale));
        to[lane + 32 * i] = std::uint16_t(a | b << 8);
    }
    if (!lane) reinterpret_cast<__half*>(scales)[record / 2 + at] = q.scale;
}

template <class Chain>
__global__ __launch_bounds__(kDim) void prologue(const Bf* query_gate, const Bf* keys, const Bf* values, const Bf* q_gain, const Bf* k_gain,
    const int* positions, const int* depths, Cache cache, std::uint32_t* query, int rows, float eps, R4dTail) {
    using namespace shifter_native::ops::detail;
    if constexpr (Chain::on) r4d_chain_wait();
    __shared__ float part[kDim / 32], vectors[2][kDim];
    constexpr int kRotary = 64, half = kRotary / 2;
    const int token = blockIdx.x, head = blockIdx.y, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const bool is_key = head >= kHeads;
    const int kv = head - kHeads;
    const Bf* in = is_key ? keys + std::size_t(token) * kKeyValue + kv * kDim : query_gate + std::size_t(token) * kQueryGate + head * 2 * kDim;
    const Bf* gain = is_key ? k_gain : q_gain;
    const bool rotated = t < kRotary, low = t < half;
    const int partner = rotated ? (low ? t + half : t - half) : t;
    const float own = __bfloat162float(in[t]), other = __bfloat162float(in[partner]);
    float sum = r4d_wave_sum(own * own);
    if (!lane) part[wave] = sum;
    __syncthreads();
    sum = 0.f;
    #pragma unroll
    for (int w = 0; w < kDim / 32; ++w) sum += part[w];
    const float inverse = rsqrtf(sum / float(kDim) + eps);
    const auto normed = [&](float v, int at) { return bf16_to_f32(f32_to_bf16(v * inverse * (__bfloat162float(gain[at]) + 1.f))); };
    float value = normed(own, t);
    if (rotated) {
        const float y = normed(other, partner);
        float sine, cosine;
        fixed_sincos<RopeKernelMode::D256R64>(depths, rows, token, low ? t : t - half, &sine, &cosine);
        value = low ? value * cosine - y * sine : y * sine + value * cosine;
    }
    vectors[0][t] = bf16_to_f32(f32_to_bf16(value));
    if (is_key) vectors[1][t] = __bfloat162float(values[std::size_t(token) * kKeyValue + kv * kDim + t]);
    __syncthreads();
    if (wave < (is_key ? 2 : 1)) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { v[2 * i] = vectors[wave][2 * (lane + 32 * i)]; v[2 * i + 1] = vectors[wave][2 * (lane + 32 * i) + 1]; }
        if (is_key) {
            const int position = positions[token], at = 64 * kv + (position & 63);
            store_vector(v, lane, cache.pages[position >> 6], at, wave ? cache.value : cache.key, wave ? cache.value_scale : cache.key_scale);
        } else {
            hadamard(v, lane);
            auto* to = query + (std::size_t(token) * kHeads + head) * (kDim / 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                to[lane + 32 * i] = __builtin_bit_cast(std::uint32_t, h2{_Float16(v[2 * i] * kQueryScale), _Float16(v[2 * i + 1] * kQueryScale)});
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Attention over one split's tiles of 16 keys: a wave holds 16 query vectors (two rows by eight heads).
__device__ __forceinline__ v8hf fragment(const std::uint32_t (&w)[4]) {
    return __builtin_bit_cast(v8hf, r4d_u32x4{w[0], w[1], w[2], w[3]});
}
// Eight int8 codes as four FP16 pairs, each code times the scale held in both halves of `scale`.
__device__ __forceinline__ void widen(uint2 raw, std::uint32_t scale, std::uint32_t (&w)[4]) {
    const std::uint32_t lo = raw.x ^ 0x80808080u, hi = raw.y ^ 0x80808080u;
    const h2 s = __builtin_bit_cast(h2, scale), bias = {(_Float16)1152.f, (_Float16)1152.f};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const std::uint32_t sel = std::uint32_t(2 * b) | 0x0c00u | std::uint32_t(2 * b + 1) << 16 | 0x0c000000u;
        w[b] = __builtin_bit_cast(std::uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(hi, lo, sel) | 0x64006400u) - bias) * s);
    }
}

// Of a draft tree the rows of the likeliest path, which stand in front, see the keys in front of them as in a line. The other rows' tiles from
// row 0's on are attend_side's.
__device__ __forceinline__ bool on_line(std::uint32_t tree, int row) { return int(shifter::window_tree::depth(tree, row)) == row; }
template <int Waves, bool Tree = false>
__device__ __forceinline__ void attend_body(const std::uint16_t* query, const Cache& cache, const int* positions, std::uint16_t* partial,
                                            float2* stats, int rows, int splits, std::uint32_t tree = 0) {
    constexpr int Steps = kDim / 16, Stride = kTile + 8, Threads = Waves * 32;
    // Octet o of the dimensions starts skew(o) halfwords late, so the stores of a wave fall on different banks.
    constexpr auto skew = [](int o) { return Waves >= 2 ? 16 * (o & 3) + 8 * ((o >> 2) & 1) + 128 * (o >> 2) : 0; };
    __shared__ __attribute__((aligned(16))) std::uint16_t values[kDim * Stride + skew(kDim / 8 - 1)];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, c = lane & 15, h = lane >> 4;
    __builtin_assume(tid < Threads);
    const int split = blockIdx.x / kKvHeads, kv = blockIdx.x % kKvHeads;
    // Contiguous segments of the launch's tiles.
    const int last = positions[rows - 1], tiles = last / kTile + 1, per = (tiles + splits - 1) / splits, begin = split * per;
    if (begin >= tiles) return;
    const int end = min(begin + per, tiles);
    const int vector = wave * 16 + c, live_row = vector / kGroup, row = live_row < rows ? live_row : rows - 1, head = kv * kGroup + vector % kGroup;
    const int limit = positions[row];
    const auto* qp = query + (std::size_t(row) * kHeads + head) * kDim + 8 * h;
    v8hf q[Steps];
    #pragma unroll
    for (int t = 0; t < Steps; ++t) q[t] = __builtin_bit_cast(v8hf, *reinterpret_cast<const r4d_u32x4*>(qp + 16 * t));
    v8f acc[Steps];
    #pragma unroll
    for (int t = 0; t < Steps; ++t) acc[t] = (v8f)(0.f);
    float reference = -3.0e38f, offset = 3.0e38f, total = 0.f;
    // An item is a pair of keys by eight dimensions.
    constexpr int Items = (kTile / 2) * (kDim / 8), Rounds = (Items + Threads - 1) / Threads;
    for (int tile = begin; tile < end; ++tile) {
        const int k0 = tile * kTile;
        const int keys = last - k0;              // keys past the last one repeat it: never an unwritten vector
        const std::int64_t record = cache.pages[k0 >> 6];
        const int slot = 64 * kv + (k0 & 63);
        const auto* key_codes = cache.key + record + std::int64_t(kDim) * slot;
        const auto* value_codes = cache.value + record + std::int64_t(kDim) * slot;
        const auto* key_scales = cache.key_scale + record / 2 + slot;
        const auto* value_scales = cache.value_scale + record / 2 + slot;
        lds_barrier();
        // Four rounds in flight: all eight of a one-wave block would not fit the registers.
        constexpr int Batch = Rounds < 4 ? Rounds : 4;
        #pragma unroll
        for (int base = 0; base < Rounds; base += Batch) {
            uint2 codes[Batch][2];
            std::uint32_t scale[Batch][2];
            #pragma unroll
            for (int r = 0; r < Batch; ++r) {
                const int u = tid + (base + r) * Threads;
                if (Items % Threads == 0 || u < Items)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int key = min(2 * (u % (kTile / 2)) + j, keys);
                        codes[r][j] = *reinterpret_cast<const uint2*>(value_codes + key * kDim + (u / (kTile / 2)) * 8);
                        scale[r][j] = ldg_u16(value_scales + key);
                    }
            }
            #pragma unroll
            for (int r = 0; r < Batch; ++r) {
                const int u = tid + (base + r) * Threads;
                if (Items % Threads == 0 || u < Items) {
                    const int pair = u % (kTile / 2), o = u / (kTile / 2);
                    const std::uint32_t a0 = codes[r][0].x ^ 0x80808080u, a1 = codes[r][0].y ^ 0x80808080u,
                                        b0 = codes[r][1].x ^ 0x80808080u, b1 = codes[r][1].y ^ 0x80808080u;
                    const h2 s = __builtin_bit_cast(h2, scale[r][0] | scale[r][1] << 16), bias = {(_Float16)1152.f, (_Float16)1152.f};
                    auto* to = &values[o * 8 * Stride + 2 * pair + skew(o)];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const std::uint32_t sel = std::uint32_t(b) | 0x0c00u | std::uint32_t(4 + b) << 16 | 0x0c000000u;
                        *reinterpret_cast<std::uint32_t*>(to + b * Stride) = __builtin_bit_cast(std::uint32_t,
                            (__builtin_bit_cast(h2, __builtin_amdgcn_perm(b0, a0, sel) | 0x64006400u) - bias) * s);
                        *reinterpret_cast<std::uint32_t*>(to + (4 + b) * Stride) = __builtin_bit_cast(std::uint32_t,
                            (__builtin_bit_cast(h2, __builtin_amdgcn_perm(b1, a1, sel) | 0x64006400u) - bias) * s);
                    }
                }
            }
        }
        lds_barrier();
        const int key = min(c, keys);
        const auto* kp = key_codes + key * kDim + 8 * h;
        const std::uint32_t ks = ldg_u16(key_scales + key), key_scale = ks | ks << 16;
        v8f s = (v8f)(0.f);
        #pragma unroll
        for (int g = 0; g < Steps; g += 8) {
            uint2 raw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) raw[j] = *reinterpret_cast<const uint2*>(kp + 16 * (g + j));
            sched_barrier();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                std::uint32_t w[4];
                widen(raw[j], key_scale, w);
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragment(w), q[g + j], s);
            }
        }
        const int first = k0 + 8 * h;
        if (__builtin_amdgcn_ballot_w32(first + 7 > limit)) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) s[e] = first + e <= limit ? s[e] : -INFINITY;
        }
        float peak = s[0];
        #pragma unroll
        for (int e = 1; e < 8; ++e) peak = fmaxf(peak, s[e]);
        // The FP16 probabilities hold 14 octaves above the reference.
        if (__builtin_amdgcn_ballot_w32(peak > reference + 14.f)) {
            const float moved = fmaxf(fmaxf(reference, fmaxf(peak, swap16(peak))), -3.0e38f), alpha = ex2(reference - moved);
            #pragma unroll
            for (int t = 0; t < Steps; ++t) acc[t] *= alpha;
            total *= alpha;
            reference = moved;
            offset = -moved;
        }
        std::uint32_t p[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            p[e] = __builtin_bit_cast(std::uint32_t, __builtin_amdgcn_cvt_pkrtz(ex2(s[2 * e] + offset), ex2(s[2 * e + 1] + offset)));
            typedef __fp16 f2 __attribute__((ext_vector_type(2)));
            total = __builtin_amdgcn_fdot2(__builtin_bit_cast(f2, p[e]), f2{(__fp16)1.f, (__fp16)1.f}, total, false);
        }
        const v8hf probability = fragment(p);
        const auto* vp = values + c * Stride + 8 * h + (Waves >= 2 ? 16 * (c >> 3) : 0);
        #pragma unroll
        for (int g = 0; g < Steps; g += 2) {
            v8hf v[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                v[j] = __builtin_bit_cast(v8hf, *reinterpret_cast<const r4d_u32x4*>(vp + (g + j) * 16 * Stride + skew(2 * (g + j))));
            sched_barrier();
            #pragma unroll
            for (int j = 0; j < 2; ++j) acc[g + j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v[j], probability, acc[g + j]);
        }
    }
    if (live_row >= rows) return;
    if constexpr (Tree) if (end * kTile > positions[0] && !on_line(tree, row)) return;
    // The split's average, bounded by the largest value, so FP16 holds it; its weight goes with the reference maximum.
    const float weight = total + swap16(total), inverse = weight > 0.f ? 1.f / weight : 0.f;
    const std::size_t to = (std::size_t(row) * kHeads + head) * splits + split;
    #pragma unroll
    for (int t = 0; t < Steps; ++t) {
        r4d_u32x4 w;
        #pragma unroll
        for (int e = 0; e < 4; ++e)
            w[e] = __builtin_bit_cast(std::uint32_t, __builtin_amdgcn_cvt_pkrtz(acc[t][2 * e] * inverse, acc[t][2 * e + 1] * inverse));
        *reinterpret_cast<r4d_u32x4*>(partial + to * kDim + 16 * t + 8 * h) = w;
    }
    if (h == 0) stats[to] = make_float2(reference, weight);
}

template <class Chain, int Waves>
__global__ __launch_bounds__(Waves * 32) __attribute__((amdgpu_waves_per_eu(1, 6))) void attend(
    const std::uint16_t* query, Cache cache, const int* positions, std::uint16_t* partial, float2* stats, int rows, int splits, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    attend_body<Waves>(query, cache, positions, partial, stats, rows, splits);
    if constexpr (Chain::on) r4d_chain_done();
}

template <class Chain, int Waves>
__global__ __launch_bounds__(Waves * 32) __attribute__((amdgpu_waves_per_eu(1, 6))) void attend_tree(
    const std::uint16_t* query, Cache cache, const int* positions, std::uint16_t* partial, float2* stats, int rows, int splits, const std::uint32_t* tree,
    R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    attend_body<Waves, true>(query, cache, positions, partial, stats, rows, splits, *tree);
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Combine (r4dchain_attn_splitkv_combine): a block a (row, head), a thread a column; four chains over the segments. Shifter's cache
// is in the H256 basis, so the merged row is taken out of it as the experiment does for its own rotated caches (ROT).
constexpr int kMaxSplits = 136;      // one tile each: the 2,051 keys below the selection budget, and some
template <class Chain>
__global__ __launch_bounds__(kDim) void combine(const std::uint16_t* partial, const float2* stats, const int* positions, std::uint16_t* out,
                                                int rows, int splits, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();        // `positions` is read by scalar loads

    __shared__ float weight[kMaxSplits], red[kDim];
    const int job = blockIdx.x, d = threadIdx.x;
    // The segments are those of the launch; a row reads the ones its own context reaches.
    const int per = (positions[rows - 1] / kTile + splits) / splits, used = (positions[job / kHeads] / kTile + per) / per;
    stats += std::size_t(job) * splits;
    partial += std::size_t(job) * splits * kDim + d;
    const float2 mine = d < used ? stats[d] : make_float2(-INFINITY, 0.f);
    red[d] = mine.x;
    __syncthreads();
    for (int off = kDim / 2; off; off >>= 1) {
        if (d < off) red[d] = fmaxf(red[d], red[d + off]);
        __syncthreads();
    }
    const float top = red[0];
    __syncthreads();
    const float w = mine.x <= -3.0e38f ? 0.f : ex2(mine.x - top) * mine.y;
    if (d < used) weight[d] = w;
    red[d] = w;
    __syncthreads();
    for (int off = kDim / 2; off; off >>= 1) {
        if (d < off) red[d] += red[d + off];
        __syncthreads();
    }
    const float total = red[0];
    __syncthreads();
    float chain[4] = {0.f, 0.f, 0.f, 0.f};
    int s = 0;
    for (; s + 16 <= used; s += 16) {        // sixteen reads in flight
        float v[16], w[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) { v[i] = float(__builtin_bit_cast(__fp16, partial[std::size_t(s + i) * kDim])); w[i] = weight[s + i]; }
        sched_barrier();
        #pragma unroll
        for (int i = 0; i < 16; ++i) chain[i % 4] = fmaf(w[i], v[i], chain[i % 4]);
    }
    for (; s + 4 <= used; s += 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            chain[i] = fmaf(weight[s + i], float(__builtin_bit_cast(__fp16, partial[std::size_t(s + i) * kDim])), chain[i]);
    }
    for (; s < used; ++s) chain[0] = fmaf(weight[s], float(__builtin_bit_cast(__fp16, partial[std::size_t(s) * kDim])), chain[0]);
    const float sum = chain[0] + chain[1] + chain[2] + chain[3];
    red[d] = total > 0.f ? sum / total : 0.f;
    __syncthreads();
    if (d < 32) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = red[d * 8 + j];
        r4d_fwht_wave<kDim>(v, d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) red[d * 8 + j] = v[j] * 0.0625f;
    }
    __syncthreads();
    out[std::size_t(job) * kDim + d] = f32_to_bf16(red[d]);
    if constexpr (Chain::on) r4d_chain_done();
}

// ---- Gate (r4dchain_gate_quant<1, ..>): bf16(sigmoid(gate)) times the row, rounded once more. A block a (row, head), a wave 128 columns.
// The experiment's kernel also stores int8 codes; its output projection (dense_a8) reads only this product and quantises it itself.
template <class Chain>
__global__ __launch_bounds__(64) void gate(const std::uint16_t* query_gate, const std::uint16_t* x, std::uint16_t* y, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const int job = blockIdx.x, at = (threadIdx.x >> 5) * 128 + (threadIdx.x & 31) * 4;
    const uint2 g = *reinterpret_cast<const uint2*>(query_gate + (std::size_t(job) * 2 + 1) * kDim + at),
                v = *reinterpret_cast<const uint2*>(x + std::size_t(job) * kDim + at);
    const auto one = [](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
        return f32_to_bf16(bf16_to_f32(f32_to_bf16(1.f / (1.f + expf(-bf16_to_f32(std::uint16_t(a)))))) * bf16_to_f32(std::uint16_t(b)));
    };
    *reinterpret_cast<uint2*>(y + std::size_t(job) * kDim + at) =
        make_uint2(one(g.x, v.x) | one(g.x >> 16, v.x >> 16) << 16, one(g.y, v.y) | one(g.y >> 16, v.y >> 16) << 16);
    if constexpr (Chain::on) r4d_chain_done();
}

// Rotary over the first 64 of 128 components in pairs (lane, lane + 32), then the normalised H128. x[i] is component lane + 32 i.
__device__ __forceinline__ float represented(float x) { return bf16_to_f32(f32_to_bf16(x)); }
__device__ __forceinline__ void index_basis(float (&x)[4], int lane, int position, float theta) {
    const float angle = position * powf(theta, -2.f * lane / 64), a = x[0], b = x[1];
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    const float cr = represented(cosine), sr = represented(sine);
    x[0] = represented(represented(a * cr) - represented(b * sr));
    x[1] = represented(represented(b * cr) + represented(a * sr));
    #pragma unroll
    for (int step = 1; step < 32; step *= 2)
        #pragma unroll
        for (float& e : x) { const float peer = __shfl_xor_sync(0xffffffffu, e, step); e = (lane & step) ? peer - e : e + peer; }
    #pragma unroll
    for (int step = 1; step <= 2; step *= 2)
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (!(i & step)) { const float p = x[i], q = x[i + step]; x[i] = p + q; x[i + step] = p - q; }
    #pragma unroll
    for (float& e : x) e *= 0.08838834764831844f;
}

// ---- The pooled key of the block of four tokens that ends at `position`. raw(p): component `col` of the token's raw index key.
// The arithmetic is commit_index's (regions/shifter/qwen4_moe/hip/qsa.cu). A block of 128 threads.
template <class Raw>
__device__ __forceinline__ void pool_block(int col, const Raw& raw, int position, const std::uint16_t* gain, std::int8_t* blocks, __half* scales,
                                           float theta, float eps) {
    __shared__ float partial[4], inverse, z[kIndexDim];
    const int lane = col & 31;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < kRatio; ++i) sum += bf16_to_f32(raw(position + 1 - kRatio + i));
    const float v = represented(sum / kRatio), part = r4d_wave_sum(v * v);
    if (!lane) partial[col / 32] = part;
    __syncthreads();
    if (!col) inverse = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / kIndexDim + eps);
    __syncthreads();
    z[col] = represented((v * inverse) * (1.f + bf16_to_f32(gain[col])));
    __syncthreads();
    if (col < 32) {
        float x[4] = {z[col], z[col + 32], z[col + 64], z[col + 96]};
        index_basis(x, lane, position + 1 - kRatio, theta);
        float peak = 0.f;
        #pragma unroll
        for (float e : x) peak = fmaxf(peak, fabsf(e));
        const __half stored = __float2half_rn(r4d_wave_max(peak) / 127.f);
        const float scale = __half2float(stored);
        const int block = position / kRatio;
        if (!lane) scales[block] = stored;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            blocks[std::size_t(block) * kIndexDim + lane + 32 * i] =
                std::int8_t(scale > 0 ? __float2int_rn(fminf(127.f, fmaxf(-127.f, x[i] / scale))) : 0);
    }
}

// ---- Index store: the row's raw index key into the ring and, at the end of a block of four tokens, the block's pooled key.
// Keys of rows of this window come from the projection. (A draft tree's rows stand here by their places: `settle_window` pools again what a path
// off the first rows leaves.)
template <class Chain>
__global__ __launch_bounds__(kIndexDim) void index_store(const std::uint16_t* packed, const int* positions, const std::uint16_t* gain,
    std::uint16_t* ring, int capacity, std::int8_t* blocks, __half* scales, float theta, float eps, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    const int row = blockIdx.x, col = threadIdx.x, position = positions[row], origin = positions[0];
    const auto raw = [&](int p) {
        return p >= origin ? packed[std::size_t(p - origin) * kIndexWidth + kIndexHeads * kIndexDim + col]
                           : ring[std::size_t(p % capacity) * kIndexDim + col];
    };
    ring[std::size_t(position % capacity) * kIndexDim + col] = raw(position);
    if ((position + 1) % kRatio == 0) pool_block(col, raw, position, gain, blocks, scales, theta, eps);
    if constexpr (Chain::on) r4d_chain_done();
}

// libr4d/r4d_prefetch.hip, r4dchain_prefetch: reads a weight's first bytes into the on-die cache. Its blocks count as done before
// they read, so nothing in the chain waits for them.
template <class Chain>
__global__ __launch_bounds__(256) void prefetch(const int4* __restrict__ p, std::size_t n16, R4dTail) {
    if constexpr (Chain::on) { r4d_chain_wait_vec(); r4d_chain_done(); }
    const std::size_t step = std::size_t(gridDim.x) * blockDim.x;
    unsigned acc = 0;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += step) {
        const int4 v = p[i];
        acc ^= unsigned(v.x ^ v.y ^ v.z ^ v.w);
    }
    asm volatile("" ::"v"(acc));
}

}  // namespace shifter_pass_attention
