#include "hip/hip_runtime.h"
// DFlash2 block drafter. The arithmetic is that of every backend's drafter: bf16 operands, fp32
// accumulation, INT8 projections with one scale per row, BF16 projections as stored.
#include "shifter/kernels/hip/block_drafter/block_drafter.h"
#include "shifter/kernels/hip/pass/drafter-i8.h"
#include "shifter/native/host/draft_times.h"
#include "shifter/native/host/dev_switches.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/decode_graph.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter_quant/hip/hadamard.cuh"
#include "shifter_quant/hip/packed_a16_sliced.cuh"

#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace shifter_native::ops {
namespace {

using B = __hip_bfloat16;
constexpr int H = 2048, FF = 6144, Heads = 16, KvHeads = 2, HD = 128, Rows = 8, Layers = 5, Qkv = 2560, TapWidth = Layers * H;
constexpr int CatchUp = 512, Ring = 4096, Window = 2048, TopK = 16, Rank = 256, Chunks = 64, KeyChunk = 32, KeyChunks = 65, Steps = 7;
constexpr float Eps = 1e-6f, Low = -3.0e38f;

struct Step { int hist, first, anchor, pad; };
struct Control : Step {
    std::uint8_t row[BlockDrafter::kPackedRow];
    std::int32_t tail[BlockDrafter::kTail];
};

// Every kernel starts beside the end of the one before it, where the card allows that, and waits here for its results. A kernel
// must wait even if it reads none of them: the next one relies on everything before this one being complete.
__device__ __forceinline__ void follow() {
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();     // not before: a queue of waiting kernels would hold the SMs
}

__device__ __forceinline__ float bf(B v) { return __bfloat162float(v); }
__device__ __forceinline__ B rb(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(~0u, v, s);
    return v;
}
template <class T>
__device__ __forceinline__ T warp_max(T v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) { const T o = __shfl_xor_sync(~0u, v, s); v = o > v ? o : v; }
    return v;
}
// One row of 2048 columns over 256 threads, eight columns each: 1 / rms.
__device__ __forceinline__ float row_scale(float squares) {
    __shared__ float parts[8];
    const float sum = warp_sum(squares);
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x >> 5] = sum;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (float p : parts) total += p;
    return rsqrtf(total / H + Eps);
}

// ---- matrix products: eight tokens at once on the matrix cores ----

__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    common::mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
// Two neighbouring SQ4 codes of a row as a bf16 pair (exact): a four-bit base each, and the append and shift bits of their group.
__device__ __forceinline__ unsigned sq4_pair(unsigned bases, unsigned state) {
    const unsigned offset = bases ^ 0x88u, shift = state >> 1 & 1u;       // base + 8
    const unsigned value = (((offset & 15u) | (offset & 0xf0u) << 12) * 2 + (state & 1u) * 0x00010001u) << shift;
    return common::subtract_bf16x2_bits(0x43004300u + value, shift ? 0x43204320u : 0x43104310u);
}

// y[t][n] = sum_k w[n][k] x[t][k]. A block takes 16 rows; its warps split k. Weights are stored in fragment order.
// GateUp: the matrix holds `rows` gate rows, then `rows` up rows; the output is silu(gate) * up in bf16.
// Sq4: `weights` holds the four-bit bases, and `states` a word pair for every two lanes and 128 columns, a byte per 16 columns.
enum class Stored { Bf16, Int8, Sq4 };
template <int K, int Split, Stored Kind, bool GateUp>
__global__ void matrix_rows(const std::uint8_t* weights, const std::uint8_t* states, const float* scales, const B* x, int ldx, int rows,
                            float* y, B* mid) {
    constexpr int Parts = GateUp ? 2 * Split : Split, Span = K / Split;
    __shared__ float sums[Parts][32][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, which = warp / Split;
    const int block = blockIdx.x + which * (rows / 16), column = lane >> 2, pair = (lane & 3) * 2;
    const int first = (warp % Split) * Span;
    const B* input = x + column * ldx + first + pair;
    float acc[4]{};
    // The operands of eight products (four of bf16 weights) are in flight before the first one needs any.
    constexpr int Bits = Kind == Stored::Bf16 ? 16 : Kind == Stored::Int8 ? 8 : 4, Ahead = Kind == Stored::Bf16 ? 64 : 128;
    constexpr int Loads = Ahead * Bits / 256, Products = Ahead / 16;          // a load is 16 bytes a lane: 256 / Bits columns
    static_assert(Span % Ahead == 0);
    const auto* w = reinterpret_cast<const uint4*>(weights + (std::int64_t(block) * K + first) * 2 * Bits) + lane;
    const auto* groups = reinterpret_cast<const uint2*>(states) + (std::int64_t(block) * K + first) / 128 * 16 + lane / 2;
    follow();
    for (int k = 0; k < Span; k += Ahead, w += 32 * Loads, groups += 16, input += Ahead) {
        uint4 v[Loads];
        uint2 state{};
        unsigned b[Products][2];
#pragma unroll
        for (int i = 0; i < Loads; ++i) v[i] = w[32 * i];
        if constexpr (Kind == Stored::Sq4) state = *groups;
#pragma unroll
        for (int i = 0; i < Products; ++i) {
            b[i][0] = *reinterpret_cast<const unsigned*>(input + 16 * i);
            b[i][1] = *reinterpret_cast<const unsigned*>(input + 16 * i + 8);
        }
        const auto word = [&](int i) { const uint4& q = v[i / 4]; return i % 4 == 0 ? q.x : i % 4 == 1 ? q.y : i % 4 == 2 ? q.z : q.w; };
#pragma unroll
        for (int i = 0; i < Products; ++i) {
            unsigned a[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                if constexpr (Kind == Stored::Bf16) a[n] = word(4 * i + n);
                else if constexpr (Kind == Stored::Int8) a[n] = detail::pquant_s8_pair_to_bf16(word(2 * i + n / 2) >> n % 2 * 16 & 0xffffu);
                else a[n] = sq4_pair(word(i) >> 8 * n & 0xffu, (i < 4 ? state.x : state.y) >> (i % 4 * 8 + 2 * n));
            }
            mma(acc, a, b[i][0], b[i][1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sums[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp) return;
    float out[2][4]{};
#pragma unroll
    for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) out[p / Split][i] += sums[p][lane][i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = blockIdx.x * 16 + column + (i / 2) * 8, token = pair + i % 2;
        float value = out[0][i];
        if constexpr (Kind != Stored::Bf16) value *= scales[row];
        if constexpr (GateUp) {
            float up = out[1][i];
            if constexpr (Kind != Stored::Bf16) up *= scales[rows + row];
            mid[token * rows + row] = rb(value / (1.0f + expf(-value)) * up);
        }
        else y[token * rows + row] = value;
    }
}

// x[t] -> H512(signs * x[t]) in bf16: the input of a matrix whose codes are in the signed Hadamard basis. A warp takes 512 columns.
__global__ void rotate_rows(const B* x, const std::int8_t* signs, int width, B* out) {
    follow();
    const int tile = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, at = tile % (width / 512) * 512;
    const std::int64_t row = std::int64_t(tile / (width / 512)) * width + at;
    float v[16];
    detail::signed_h512_warp<512>([&](int c) { return bf(x[row + c]); }, signs + at, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[row + i * 32 + lane] = rb(v[i]);
}

// ---- pointwise ----

__global__ void gather_taps(const Step* control, const B* ring, B* out) {
    follow();
    const int tap = blockIdx.x, row = blockIdx.y, position = control->hist - Rows + row;
    auto* dest = reinterpret_cast<uint4*>(out + row * TapWidth + tap * H) + threadIdx.x;
    const bool live = position >= control->first && position >= 0;
    const auto* source = reinterpret_cast<const uint4*>(ring + (std::int64_t(tap) * Ring + (position & (Ring - 1))) * H) + threadIdx.x;
    *dest = live ? *source : make_uint4(0, 0, 0, 0);
}
__device__ __forceinline__ void write_normed(const float (&v)[8], const B* weight, B* out) {
    float squares = 0;
#pragma unroll
    for (float x : v) squares += x * x;
    const float scale = row_scale(squares);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = rb(v[i] * scale * bf(weight[i]));
}
__global__ void normalize_rows(const float* in, const B* weight, B* out) {
    follow();
    const int c = threadIdx.x * 8;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = in[blockIdx.x * H + c + i];
    write_normed(v, weight + c, out + blockIdx.x * H + c);
}
// The pending token's packed embedding row (blocks of 32 columns: 32 bases, then 16 state bits below 8 bits a base;
// SQ8 and SQ9 have plain signed codes) or the mask row.
__global__ void begin_stream(const Control* control, const B* mask, const B* weight, float* stream, B* normed) {
    follow();
    const int c = threadIdx.x * 8;
    float v[8];
    if (blockIdx.x) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = bf(mask[c + i]);
    } else {
        std::uint16_t header[2];
        std::memcpy(header, control->row, 4);
        const float gain = bf(__ushort_as_bfloat16(header[0]));
        const int bases = header[1];
        const bool grouped = bases < 8;
        const std::uint8_t* block = control->row + 4 + c / 32 * (4 * bases + (grouped ? 2 : 0));
        const unsigned states = grouped ? block[4 * bases] | unsigned(block[4 * bases + 1]) << 8 : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int bit = (c % 32 + i) * bases, sign = 1 << (bases - 1);
            const unsigned word = block[bit / 8] | unsigned(block[bit / 8 + 1]) << 8;
            const int base = int(word >> (bit % 8) & ((1u << bases) - 1u));
            const unsigned state = states >> ((c % 32 / 4 + i / 4) * 2) & 3u;
            const int plain = (base ^ sign) - sign;
            v[i] = bf(rb(float(grouped ? (plain * 2 + int(state & 1u)) * (1 << (state >> 1)) : plain) * gain));
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) stream[blockIdx.x * H + c + i] = v[i];
    write_normed(v, weight + c, normed + blockIdx.x * H + c);
}
template <class T>
__device__ __forceinline__ void convolve(const T* x, const float* dyn, const B* base, int row, int c, float (&acc)[8]) {
#pragma unroll
    for (int off = 0; off < 2; ++off) {
        if (row < off) continue;
        const float d = dyn[row * 512 + off * 128 + c / 16];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += (bf(base[off * H + c + i]) + d) * float(x[(row - off) * H + c + i]);
    }
}
__global__ void convolve_in(const B* normed, const float* dyn, const B* base, B* out) {
    follow();
    const int c = threadIdx.x * 8;
    float acc[8]{};
    convolve(normed, dyn, base, blockIdx.x, c, acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[blockIdx.x * H + c + i] = rb(acc[i]);
}
// convolve_in and the rotation of its result, for a matrix whose codes are in the signed Hadamard basis.
__global__ void convolve_in_rotated(const B* normed, const float* dyn, const B* base, const std::int8_t* signs, B* out) {
    follow();
    const int row = blockIdx.x, at = threadIdx.x / 32 * 512, lane = threadIdx.x % 32;
    float v[16];
    detail::signed_h512_warp<512>([&](int c) {
        float acc = 0;
#pragma unroll
        for (int off = 0; off < 2; ++off)
            if (row >= off) acc += (bf(base[off * H + at + c]) + dyn[row * 512 + off * 128 + (at + c) / 16]) * bf(normed[(row - off) * H + at + c]);
        return bf(rb(acc));
    }, signs + at, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[row * H + at + i * 32 + lane] = rb(v[i]);
}
// `rotated`, if any: the normalized rows also in the basis of the matrix that reads them next.
__global__ void convolve_out(const float* projected, const float* dyn, const B* base, float* stream, const B* weight, B* normed,
                             const std::int8_t* signs, B* rotated) {
    follow();
    __shared__ __align__(16) B kept[H];
    const int c = threadIdx.x * 8, row = blockIdx.x;
    float acc[8]{};
    convolve(projected, dyn + 256, base + 2 * H, row, c, acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i] += stream[row * H + c + i]; stream[row * H + c + i] = acc[i]; }
    __align__(16) B out[8];
    write_normed(acc, weight + c, out);
    *reinterpret_cast<uint4*>(normed + row * H + c) = *reinterpret_cast<const uint4*>(out);
    if (!rotated) return;
    *reinterpret_cast<uint4*>(kept + c) = *reinterpret_cast<const uint4*>(out);
    __syncthreads();
    const int at = threadIdx.x / 32 * 512, lane = threadIdx.x % 32;
    if (at >= H) return;
    float v[16];
    detail::signed_h512_warp<512>([&](int column) { return bf(kept[at + column]); }, signs + at, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) rotated[row * H + at + i * 32 + lane] = rb(v[i]);
}

// Head norm and rotary position of one 128-column head on one warp: lane j owns columns 2j, 2j+1, 64+2j, 64+2j+1.
__device__ __forceinline__ void rope_head(const float* in, const B* weight, int position, B* out) {
    const int j = threadIdx.x % 32 * 2;
    float v[4] = {in[j], in[j + 1], in[64 + j], in[65 + j]};
    const float scale = rsqrtf(warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / HD + Eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf(rb(v[i] * scale)) * bf(weight[j + i % 2 + i / 2 * 64]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float s, c;
        sincosf(float(position) * exp2f(-(float(j + i) / 64.0f) * 23.253496664211536f), &s, &c);
        out[j + i] = rb(v[i] * c - v[i + 2] * s);
        out[64 + j + i] = rb(v[i + 2] * c + v[i] * s);
    }
}
__global__ void query_key_value(const Control* control, const float* qkv, const B* q_norm, const B* k_norm, B* q, B* keys, B* values) {
    follow();
    const int row = blockIdx.x, head = threadIdx.x / 32, position = control->hist + row, slot = position & (Ring - 1);
    const float* in = qkv + row * Qkv + head * HD;
    if (head < Heads) rope_head(in, q_norm, position, q + (row * Heads + head) * HD);
    else if (head < 18) rope_head(in, k_norm, position, keys + slot * 256 + (head - 16) * HD);
    else
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int c = threadIdx.x % 32 * 4 + i; values[slot * 256 + (head - 18) * HD + c] = rb(in[c]); }
}
// Context keys and values: raw rows [8][5 layers][K 256, V 256] into the rings.
__global__ void store_context(const Step* control, const float* raw, const std::uint8_t* weights, const std::int64_t* norms, B* ring) {
    follow();
    const int row = blockIdx.x, layer = blockIdx.y, part = threadIdx.x / 32, position = control->hist - Rows + row;
    if (position < control->first || position < 0) return;
    const float* in = raw + (row * Layers + layer) * 512 + part * HD;
    B* out = ring + (std::int64_t(layer) * 2 + part / 2) * Ring * 256 + (position & (Ring - 1)) * 256 + part % 2 * HD;
    if (part < 2) rope_head(in, reinterpret_cast<const B*>(weights + norms[layer]), position, out);
    else
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int c = threadIdx.x % 32 * 4 + i; out[c] = rb(in[c]); }
}

// ---- attention: one block per 32 keys and key/value head, then a softmax-weighted merge of the blocks ----

__device__ __forceinline__ int window_low(const Control* c, int row) { return max(max(c->hist + row - (Window - 1), 0), c->first); }

// Warp w owns queries 16w .. 16w + 15 of the head group: scores = q k^T, then the probability-weighted values.
// `causal`: a position of the block sees the block only up to itself, as the checkpoint was trained (attention.causal).
__global__ void attend_chunk(const Control* control, const B* q, const B* keys, const B* values, float2* stats, float* partial, bool causal) {
    follow();
    __shared__ __align__(16) B k[KeyChunk][HD], v[KeyChunk][HD];
    __shared__ float scores[64][KeyChunk];
    __shared__ __align__(16) B probability[64][KeyChunk];
    const int chunk = blockIdx.x, kv = blockIdx.y, begin = window_low(control, 0) + chunk * KeyChunk, last = control->hist + Rows - 1;
    if (begin > last) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {                // 128 threads, eight columns each: eight keys a pass
        const int item = threadIdx.x + i * 128, key = item / 16, c = item % 16 * 8, position = begin + key;
        const int at = (position & (Ring - 1)) * 256 + kv * HD + c;
        const bool live = position <= last;
        const uint4 none = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&k[key][c]) = live ? *reinterpret_cast<const uint4*>(keys + at) : none;
        *reinterpret_cast<uint4*>(&v[key][c]) = live ? *reinterpret_cast<const uint4*>(values + at) : none;
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, column = lane >> 2, pair = (lane & 3) * 2, first = warp * 16;
    const auto query_row = [&](int query) { return q + ((query >> 3) * Heads + kv * 8 + (query & 7)) * HD; };
    const auto word = [](const B* p) { return *reinterpret_cast<const unsigned*>(p); };
    float acc[4][4]{};
    const B *q0 = query_row(first + column) + pair, *q1 = query_row(first + column + 8) + pair;
#pragma unroll 2
    for (int c = 0; c < HD; c += 16) {
        const unsigned a[4] = {word(q0 + c), word(q1 + c), word(q0 + c + 8), word(q1 + c + 8)};
#pragma unroll
        for (int n = 0; n < 4; ++n) mma(acc[n], a, word(&k[n * 8 + column][c + pair]), word(&k[n * 8 + column][c + pair + 8]));
    }
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) scores[first + column + i / 2 * 8][n * 8 + pair + i % 2] = acc[n][i];
    __syncwarp();
    // Two lanes a query: masked softmax statistics of this block.
    const int query = first + lane / 2, half = lane % 2 * 16, low = window_low(control, query >> 3), high = causal ? control->hist + (query >> 3) : last;
    float mine[16], peak = Low;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int position = begin + half + i;
        mine[i] = position <= high && position >= low ? scores[query][half + i] * 0.08838834764831845f : Low;
        peak = fmaxf(peak, mine[i]);
    }
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
    float den = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float p = mine[i] <= -1e38f ? 0 : expf(mine[i] - peak);
        den += p;
        probability[query][half + i] = rb(p);
    }
    den += __shfl_xor_sync(~0u, den, 1);
    const int cell = (kv * KeyChunks + chunk) * 64;
    if (!(lane & 1)) stats[cell + query] = {peak, den};
    __syncwarp();
    // values: 16 tiles of eight columns, 32 keys deep
    unsigned a[2][4];
#pragma unroll
    for (int d = 0; d < 2; ++d) {
        a[d][0] = word(&probability[first + column][d * 16 + pair]);
        a[d][1] = word(&probability[first + column + 8][d * 16 + pair]);
        a[d][2] = word(&probability[first + column][d * 16 + pair + 8]);
        a[d][3] = word(&probability[first + column + 8][d * 16 + pair + 8]);
    }
    const auto both = [&](int key, int c) {
        return unsigned(__bfloat16_as_ushort(v[key][c])) | unsigned(__bfloat16_as_ushort(v[key + 1][c])) << 16; };
#pragma unroll 4
    for (int n = 0; n < 16; ++n) {
        float out[4]{};
#pragma unroll
        for (int d = 0; d < 2; ++d) mma(out, a[d], both(d * 16 + pair, n * 8 + column), both(d * 16 + pair + 8, n * 8 + column));
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<float2*>(partial + std::int64_t(cell + first + column + i * 8) * HD + n * 8 + pair) = {out[2 * i], out[2 * i + 1]};
    }
}
__global__ void attend_merge(const Control* control, const float2* stats, const float* partial, B* out) {
    follow();
    __shared__ float weights[KeyChunks];
    const int query = blockIdx.x, kv = blockIdx.y, chunks = (control->hist + Rows - 1 - window_low(control, 0)) / KeyChunk + 1;
    float peak = Low, den = 0;      // every thread reads all statistics: at most 65 of them
    for (int i = 0; i < chunks; ++i) peak = fmaxf(peak, stats[(kv * KeyChunks + i) * 64 + query].x);
    for (int i = 0; i < chunks; ++i) {
        const float2 s = stats[(kv * KeyChunks + i) * 64 + query];
        const float w = s.x <= -1e38f ? 0 : expf(s.x - peak);
        den += w * s.y;
        if (threadIdx.x == 0) weights[i] = w;
    }
    __syncthreads();
    float sum = 0;
    for (int i = 0; i < chunks; ++i) sum += weights[i] * partial[std::int64_t((kv * KeyChunks + i) * 64 + query) * HD + threadIdx.x];
    out[(query >> 3) * H + (kv * 8 + (query & 7)) * HD + threadIdx.x] = rb(sum / den);
}

// ---- candidates: the best 16 of a row, as ordered keys (score, then the lower index) ----

using Key = unsigned long long;
__device__ __forceinline__ Key key_of(float value, unsigned index) {
    const unsigned bits = __float_as_uint(value), ordered = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
    return Key(ordered) << 32 | ~index;
}
__device__ __forceinline__ float key_value(Key key) {
    const unsigned ordered = key >> 32;
    return __uint_as_float(ordered & 0x80000000u ? ordered & 0x7fffffffu : ~ordered);
}
template <int N>
__device__ __forceinline__ void take_best(Key (&mine)[N], Key* best) {        // per warp, 16 rounds
#pragma unroll
    for (int r = 0; r < TopK; ++r) {
        Key top = 0;
#pragma unroll
        for (Key v : mine) top = v > top ? v : top;
        const Key winner = warp_max(top);
        if ((threadIdx.x & 31) == 0) best[r] = winner;
#pragma unroll
        for (Key& v : mine) if (v == winner) v = 0;
    }
}
__device__ __forceinline__ void merge_best(Key (&staged)[128], Key* out) {
    __syncthreads();
    if (threadIdx.x >= 32) return;
    Key mine[4], best[TopK];
#pragma unroll
    for (int i = 0; i < 4; ++i) mine[i] = staged[threadIdx.x + 32 * i];
    take_best(mine, best);
    if (threadIdx.x == 0)
#pragma unroll
        for (int r = 0; r < TopK; ++r) out[r] = best[r];
}
__global__ void best_of_chunk(const B* logits, const std::int32_t* map, int rows, Key* out) {
    follow();
    __shared__ Key staged[128];
    const int span = (rows + Chunks - 1) / Chunks, first = blockIdx.y * span, last = min(rows, first + span);
    constexpr int Most = 5;                // 1280 scores a chunk
    Key mine[Most]{};
#pragma unroll
    for (int i = 0; i < Most; ++i) {
        const int at = first + i * 256 + threadIdx.x;
        if (at < last && map[at] >= 0) mine[i] = key_of(bf(logits[std::int64_t(blockIdx.x) * rows + at]), at);
    }
    take_best(mine, staged + threadIdx.x / 32 * TopK);
    merge_best(staged, out + (blockIdx.x * Chunks + blockIdx.y) * TopK);
}
__global__ void best_of_row(const Key* parts, const std::int32_t* map, float* values, std::int32_t* ids) {
    follow();
    __shared__ Key staged[128];
    __shared__ Key best[TopK];
    Key mine[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) mine[i] = parts[blockIdx.x * Chunks * TopK + i * 256 + threadIdx.x];
    take_best(mine, staged + threadIdx.x / 32 * TopK);
    merge_best(staged, best);
    __syncthreads();
    if (threadIdx.x < TopK) {
        const Key key = best[threadIdx.x];
        values[blockIdx.x * TopK + threadIdx.x] = key_value(key);
        ids[blockIdx.x * TopK + threadIdx.x] = map[~unsigned(key)];
    }
}

// ---- selector: warp c scores candidate c of the current depth after its predecessor ----

__device__ __forceinline__ float pair_score(const B* predecessor, const B* successor, const float* gate, int before, int token) {
    const int lane = threadIdx.x % 32 * 8;
    const B *p = predecessor + std::int64_t(before) * Rank + lane, *s = successor + std::int64_t(token) * Rank + lane;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += bf(s[i]) * (bf(p[i]) * gate[lane + i]);
    return warp_sum(sum);
}
__global__ void select_chain(const Control* control, const float* values, const std::int32_t* ids, const float* gate,
                             const B* predecessor, const B* successor, std::uint32_t* result) {
    follow();
    __shared__ float scores[TopK];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int before = control->anchor;
#pragma unroll 1
    for (int t = 0; t < Steps; ++t) {
        const float score = values[t * TopK + warp] + pair_score(predecessor, successor, gate + (t + 1) * Rank, before, ids[t * TopK + warp]);
        if (!lane) scores[warp] = score;
        __syncthreads();
        int best = 0;
        for (int i = 1; i < TopK; ++i) if (scores[i] > scores[best]) best = i;
        before = ids[t * TopK + best];
        if (threadIdx.x == 0) {
            float sum = 0, second = Low;
            for (int i = 0; i < TopK; ++i) { sum += expf(scores[i] - scores[best]); if (i != best) second = fmaxf(second, scores[i]); }
            result[t] = before;
            result[8 + t] = __float_as_uint(1.0f / sum);
            result[16 + t] = __float_as_uint(scores[best] - second);
        }
        __syncthreads();
    }
}
__global__ void apply_tail(const Control* control, std::int32_t* map) {
    follow();
    for (int i = threadIdx.x; i < BlockDrafter::kTail; i += blockDim.x) map[i] = control->tail[i];
}

} // namespace

template <class... KernelArgs, class... CallArgs>
void run(hipStream_t stream, dim3 grid, int threads, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    CUDA_CHECK(pdl::launch_overlapped({grid, dim3(threads), 0, stream}, kernel, std::forward<CallArgs>(args)...));
}

struct BlockDrafter::Impl {
    struct Lane {
        hipStream_t stream = nullptr;
        explicit Lane(bool chained) {
            CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            if (!chained) return;
            try { pdl::chain::configure(stream, 1); }
            catch (const std::runtime_error&) {}        // no counter is left: the same kernels with barriers
        }
        Lane(const Lane&) = delete;
        Lane& operator=(const Lane&) = delete;
        ~Lane() {
            hipStreamSynchronize(stream);
            pdl::chain::configure(stream, 0);
            hipStreamDestroy(stream);
        }
    };
    // One sequence: its rings, scratch, stream and captured draft. Recorded drafts of several sequences run side by side on streams of their
    // own; chained ones share a stream: a queue takes about 41 MiB of the card, which has room for only a few queues at a time.
    struct Sequence {
        std::shared_ptr<Lane> lane, beside;
        hipStream_t stream = nullptr, side = nullptr;      // recorded: the context's kernels run beside the first layer's
        hipEvent_t started = nullptr, context_ready = nullptr, behind = nullptr;
        bool queued = false;                               // a block behind the target's window uses the scratch until `behind`
        pass::RoundRecord* record = nullptr;
        pass::DraftWorth worth{};                          // of the windows its queued blocks propose (set_cut, set_tree)
        bool cut = false;
        float trust = 1;
        int tree = 0, room = pass::kRoundRows, every = 0;       // of those windows as draft trees (set_tree, limit_tree)
        int grows = 0;                                          // the most nodes of the tree that a block grows for the host
        bool grown = false, behind_grew = false;                // the last block that was taken left one; the queued one does
        float sharpness = 1;
        const B* features = nullptr;
        DeviceBuffer memory;
        PinnedHostBuffer pinned, ring_rows;
        Control *control, *host;
        Step *steps, *host_steps;
        std::uint32_t* result;
        std::int32_t *map, *cand_ids;
        B *tap_rows, *context, *context_rotated, *normed, *conv, *q, *attended, *mid, *rotated, *ring, *logits;
        float *fc, *raw_kv, *stream_rows, *dyn, *qkv, *projected, *partial, *gate, *cand;
        float2* stats;
        Key* parts;
        pass::DraftBuffers chained{};
        // The tokens of the sequence's own head rows, two lists: a draft that is queued may still read the one it was launched with.
        PinnedHostBuffer lists;
        int list = 0, queued_list = 0;
        bool listed = false;                    // the current list is newer than the rows on the card
        std::int32_t* tokens(int side) { return static_cast<std::int32_t*>(lists.data()) + side * kTail; }
        DecodeGraphDefinition graph;
        DecodeGraphExecutable exec;
        void settle() {
            if (queued) hipEventSynchronize(behind);
            queued = false;
        }
        ~Sequence() {
            settle();
            if (behind) hipEventDestroy(behind);
            if (stream) hipStreamSynchronize(stream);
            exec.reset();
            graph.reset();
            if (started) hipEventDestroy(started);
            if (context_ready) hipEventDestroy(context_ready);
        }
    };
    // Several chained sequences draft in one chain, `kDraftBatch` at a time (pass/drafter.h). A group keeps its block table while its
    // sequences stay the same.
    struct Batch {
        DeviceBuffer memory;
        PinnedHostBuffer pinned;
        pass::DraftBuffers buffers{};
        std::int32_t *tables = nullptr, *host = nullptr;     // [group][kDraftBatch][Ring / 8]
        std::vector<std::vector<int>> groups;
    };
    std::unique_ptr<Batch> batch;
    DeviceBuffer pages;                         // with a batch: the pages of all sequences
    BlockDrafterSetup s;
    DeviceBuffer weights;
    const std::uint8_t* w = nullptr;
    std::int64_t norms = 0;
    int scored = 0;
    bool timed = false;                         // DRAFT_TIMES (draft_times.h)
    PinnedHostBuffer stamps;                    // the clock at the draft's start, its head and its end
    runtime::DraftTimes times;
    DeviceBuffer base_memory;                   // chained: the proxy of the base vocabulary, or none: every token is scored
    pass::DraftRows base;
    std::vector<std::unique_ptr<Sequence>> sequences;

    // Chained: the draft head has a base vocabulary and context rows (design.md 6.5) unless `ids` is the whole one.
    bool reduced() const { return s.chained && !s.grouped && base_rows() < s.head_rows; }
    int base_rows() const { return scored - kTail; }
    int chained_rows() const { return reduced() ? scored : s.head_rows; }
    template <class Take>
    static void proxy_rows(pass::DraftRows& to, int rows, Take&& take) {
        take(to.planes, std::size_t(rows) * pass::kDraftProxyRow);
        take(to.gains, rows);
        take(to.ids, rows);
    }
    std::size_t base_layout(std::byte* memory) {
        std::size_t at = 0;
        proxy_rows(base, base_rows(), [&](auto*& pointer, std::size_t count) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(memory + at);
            at = (at + count * sizeof(*pointer) + 255) / 256 * 256;
        });
        return at;
    }
    // Pack the base vocabulary in the order of its tokens, so that equal scores go to the lower one, and no context rows for every sequence.
    void make_rows() {
        std::vector<std::int32_t> ids(s.ids.begin(), s.ids.end());
        std::sort(ids.begin(), ids.end());
        if (ids.front() < 0 || ids.back() >= s.head_rows || std::adjacent_find(ids.begin(), ids.end()) != ids.end())
            throw std::invalid_argument("the draft head's base vocabulary has missing or repeated tokens");
        PinnedHostBuffer list(ids.size() * sizeof(std::int32_t));
        std::memcpy(list.data(), ids.data(), list.size());
        base_memory = DeviceBuffer(Device::cuda(s.device), base_layout(nullptr));
        base_layout(static_cast<std::byte*>(base_memory.data()));
        const auto stream = sequences.front()->stream;
        {
            const pdl::chain::Scope chain(stream);
            CUDA_CHECK(pass::pack_rows(s, static_cast<const std::int32_t*>(list.data()), base, base_rows(), false, stream));
            for (auto& q : sequences) CUDA_CHECK(pass::pack_rows(s, q->tokens(0), q->chained.context_rows, kTail, false, stream));
        }
        CUDA_CHECK(hipStreamSynchronize(stream));
        for (auto& q : sequences) { q->chained.base = base; q->chained.base_rows = base_rows(); }
        if (batch) { batch->buffers.base = base; batch->buffers.base_rows = base_rows(); }
    }
    void set_tail(Sequence& q, const std::int32_t* tail) const {
        if (!reduced()) return;
        const int side = q.queued ? 1 - q.queued_list : 1 - q.list;
        std::memcpy(q.tokens(side), tail, kTail * sizeof(std::int32_t));
        q.list = side;
        q.listed = true;
    }
    // Bring the sequence's rows on the card up to date, in front of a draft.
    void refresh_rows(Sequence& q, hipStream_t stream) const {
        if (!std::exchange(q.listed, false)) return;
        CUDA_CHECK(pass::pack_rows(s, q.tokens(q.list), q.chained.context_rows, kTail, true, stream));
    }

    const B* bf16(std::int64_t at) const { return reinterpret_cast<const B*>(w + at); }

    const std::int8_t* signs(const DraftMatrix& m) const { return m.signs >= 0 ? reinterpret_cast<const std::int8_t*>(w + m.signs) : nullptr; }

    // y = x W^T for eight tokens in the matrix's own representation. The scratch `rotated` holds one input at a time; `x` null: it
    // holds this one already.
    template <int K, int Split, bool GateUp = false>
    void project(hipStream_t stream, const DraftMatrix& m, const B* x, B* rotated, int rows, float* y, B* mid = nullptr) const {
        if (m.signs >= 0) {
            if (x) run(stream, Rows * K / 2048, 128, rotate_rows, x, signs(m), K, rotated);
            x = rotated;
        }
        const auto* scales = reinterpret_cast<const float*>(w + m.scales);
        const int threads = 32 * Split * (GateUp ? 2 : 1);
        if (m.scales < 0) run(stream, rows / 16, threads, matrix_rows<K, Split, Stored::Bf16, GateUp>, w + m.codes, nullptr, nullptr, x, K, rows, y, mid);
        else if (m.states < 0) run(stream, rows / 16, threads, matrix_rows<K, Split, Stored::Int8, GateUp>, w + m.codes, nullptr, scales, x, K, rows, y, mid);
        else run(stream, rows / 16, threads, matrix_rows<K, Split, Stored::Sq4, GateUp>, w + m.codes, w + m.states, scales, x, K, rows, y, mid);
    }
    pass::DraftHost host(const Sequence& q) const {
        return {reinterpret_cast<const std::uint16_t*>(q.features), q.host->row,
                {s.tokens.codes, s.tokens.groups, static_cast<const std::uint16_t*>(s.tokens.scales), s.token_encoding}, q.result};
    }
    pass::DraftLane lane(const Sequence& q, const pass::DraftStep& step) const {
        const auto h = host(q);
        return {step, h.features, h.row, q.chained.pages, h.result, q.chained.context_rows};
    }
    void context_kernels(Sequence& q, const Step* step, hipStream_t stream) const {
        gather_taps<<<dim3(Layers, Rows), 256, 0, stream>>>(step, q.features, q.tap_rows);
        project<TapWidth, 8>(stream, s.fc, q.tap_rows, q.context_rotated, H, q.fc);
        run(stream, Rows, 256, normalize_rows, q.fc, bf16(s.hidden_norm), q.context);
        project<H, 4>(stream, s.context_kv, q.context, q.context_rotated, Qkv, q.raw_kv);
        run(stream, dim3(Rows, Layers), 128, store_context, step, q.raw_kv, w, reinterpret_cast<const std::int64_t*>(w + norms), q.ring);
    }
    // The input of `m` from a convolution, in the matrix's basis. Returns what `project` takes as its input.
    const B* convolve(Sequence& q, const DraftMatrix& m, const B* base) const {
        if (m.signs >= 0) run(q.stream, Rows, 128, convolve_in_rotated, q.normed, q.dyn, base, signs(m), q.rotated);
        else run(q.stream, Rows, 256, convolve_in, q.normed, q.dyn, base, q.conv);
        return m.signs >= 0 ? nullptr : q.conv;
    }
    // Add a sublayer's output to the stream and normalize it for `next`, the matrix that reads it (or null).
    const B* add(Sequence& q, const B* base, std::int64_t norm, const DraftMatrix* next) const {
        const auto* basis = next ? signs(*next) : nullptr;
        run(q.stream, Rows, 256, convolve_out, q.projected, q.dyn, base, q.stream_rows, bf16(norm), q.normed, basis, basis ? q.rotated : nullptr);
        return basis ? nullptr : q.normed;
    }
    void draft_kernels(Sequence& q) const {
        CUDA_CHECK(hipMemcpyAsync(q.control, q.host, sizeof(Control), hipMemcpyHostToDevice, q.stream));
        CUDA_CHECK(hipEventRecord(q.started, q.stream));
        CUDA_CHECK(hipStreamWaitEvent(q.side, q.started, 0));
        context_kernels(q, q.control, q.side);
        CUDA_CHECK(hipEventRecord(q.context_ready, q.side));
        // A kernel behind a copy or an event is launched as usual: only a kernel can be followed early.
        begin_stream<<<Rows, 256, 0, q.stream>>>(q.control, bf16(s.mask_row), bf16(s.layers[0].input_norm), q.stream_rows, q.normed);
        const B* input = q.normed;
        for (int i = 0; i < Layers; ++i) {
            const auto& l = s.layers[i];
            B *keys = q.ring + std::int64_t(i) * 2 * Ring * 256, *values = keys + Ring * 256;
            project<H, 8>(q.stream, l.attention_dyn, input, q.rotated, 512, q.dyn);
            project<H, 4>(q.stream, l.qkv, convolve(q, l.qkv, bf16(l.attention_base)), q.rotated, Qkv, q.qkv);
            run(q.stream, Rows, 640, query_key_value, q.control, q.qkv, bf16(l.q_norm), bf16(l.k_norm), q.q, keys, values);
            if (!i) CUDA_CHECK(hipStreamWaitEvent(q.stream, q.context_ready, 0));
            if (i) run(q.stream, dim3(KeyChunks, KvHeads), 128, attend_chunk, q.control, q.q, keys, values, q.stats, q.partial, s.causal);
            else attend_chunk<<<dim3(KeyChunks, KvHeads), 128, 0, q.stream>>>(q.control, q.q, keys, values, q.stats, q.partial, s.causal);
            run(q.stream, dim3(64, KvHeads), 128, attend_merge, q.control, q.stats, q.partial, q.attended);
            project<H, 4>(q.stream, l.out, q.attended, q.rotated, H, q.projected);
            input = add(q, bf16(l.attention_base), l.post_norm, &l.mlp_dyn);
            project<H, 8>(q.stream, l.mlp_dyn, input, q.rotated, 512, q.dyn);
            project<H, 4, true>(q.stream, l.gate_up, convolve(q, l.gate_up, bf16(l.mlp_base)), q.rotated, FF, nullptr, q.mid);
            project<FF, 8>(q.stream, l.down, q.mid, q.rotated, H, q.projected);
            const bool last = i + 1 == Layers;
            input = add(q, bf16(l.mlp_base), last ? s.final_norm : s.layers[i + 1].input_norm, last ? nullptr : &s.layers[i + 1].attention_dyn);
        }
        // normed[1..7] are the proposals' hidden rows
        project<H, 4>(q.stream, s.gate, q.normed, q.rotated, Rank, q.gate);
        if (s.head.signs) run(q.stream, Rows, 128, rotate_rows, q.normed + H, s.head.signs, H, q.rotated);
        run(q.stream, 1, 256, apply_tail, q.control, q.map + scored - kTail);
        CUDA_CHECK(project_mapped_rows(s.head, s.head_encoding, q.map, s.head.signs ? q.rotated : q.normed + H, H, scored, Steps, q.logits, q.stream));
        run(q.stream, dim3(Steps, Chunks), 256, best_of_chunk, q.logits, q.map, scored, q.parts);
        run(q.stream, Steps, 256, best_of_row, q.parts, q.map, q.cand, q.cand_ids);
        run(q.stream, 1, 512, select_chain, q.control, q.cand, q.cand_ids, q.gate, bf16(s.predecessor), bf16(s.successor), q.result);
        CUDA_CHECK(hipGetLastError());
    }
    bool batched() const { return s.chained && !s.grouped && s.features.size() > 1; }
    // What a chain of `lanes` sequences computes in; the products read two sequences at a time.
    template <class Take>
    void chain_buffers(pass::DraftBuffers& c, int lanes, Take&& take) const {
        const std::size_t rows = std::size_t(Rows) * lanes, scored = lanes > 1 ? rows : Steps;
        take(c.taps, rows * TapWidth);
        take(c.context, rows * H);
        take(c.raw_kv, rows * Qkv);
        take(c.stream, rows * H);
        take(c.normed, rows * H);
        take(c.dyn, rows * 512);
        take(c.qkv, rows * Qkv);
        take(c.q, rows * H);
        take(c.partial, lanes * pass::kDraftPartial);
        take(c.attended, rows * H);
        take(c.projected, rows * H);
        take(c.mid, rows * FF);
        take(c.gate, rows * Rank);
        take(c.logits, scored * chained_rows());
        take(c.hidden, scored * H);
        take(c.parts, scored * pass::kDraftChunks * pass::kDraftWide);
        take(c.cand, scored * pass::kDraftWide);
        take(c.cand_ids, scored * pass::kDraftWide);
        take(c.operand_scales, rows * (s.grouped ? pass::grouped::kWidestInput / pass::grouped::kScaleColumns : 1));
        if (s.grouped) {
            take(c.gated, rows * FF);
            take(c.gated_scales, rows * FF / pass::grouped::kScaleColumns);
            take(c.counters, pass::grouped::kGatedCounters);
        }
        take(c.operand_sums, H / 128 * ((scored + 15) / 16 * 16));
        take(c.used, 2 * pass::kDraftBatch);
        B* operand = nullptr;
        take(operand, rows * TapWidth);
        c.operand = operand;
    }
    std::size_t groups() const { return (s.features.size() + pass::kDraftBatch - 1) / pass::kDraftBatch; }
    std::size_t batch_layout(Batch& b, std::byte* base) const {
        std::size_t at = 0;
        const auto take = [&](auto*& pointer, std::size_t count) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(base + at);
            at = (at + count * sizeof(*pointer) + 255) / 256 * 256;
        };
        static_assert(pass::kDraftBatch % 2 == 0);
        chain_buffers(b.buffers, pass::kDraftBatch, take);
        take(b.tables, groups() * pass::kDraftBatch * (Ring / 8));
        return at;
    }
    std::size_t pages_bytes() const { return s.features.size() * Layers * pass::kDraftCacheLayer; }
    void make_batch() {
        const Device device = Device::cuda(s.device);
        pages = DeviceBuffer(device, pages_bytes());
        pages.fill();
        batch = std::make_unique<Batch>();
        auto& b = *batch;
        b.memory = DeviceBuffer(device, batch_layout(b, nullptr));
        b.memory.fill();
        batch_layout(b, static_cast<std::byte*>(b.memory.data()));
        b.buffers.pages = static_cast<std::uint8_t*>(pages.data());
        b.pinned = PinnedHostBuffer(groups() * pass::kDraftBatch * (Ring / 8) * sizeof(std::int32_t));
        b.host = static_cast<std::int32_t*>(b.pinned.data());
        b.groups.resize(groups());
        for (std::size_t i = 0; i < sequences.size(); ++i) sequences[i]->chained.pages = b.buffers.pages + i * Layers * pass::kDraftCacheLayer;
    }
    // The block table of the sequences that draft together. Every earlier draft has been waited for.
    void place(Batch& b, std::size_t group, const std::vector<int>& members, hipStream_t stream) const {
        if (b.groups[group] == members) return;
        const std::size_t at = group * pass::kDraftBatch * (Ring / 8), count = members.size() * (Ring / 8);
        for (std::size_t i = 0; i < count; ++i)
            b.host[at + i] = members[i / (Ring / 8)] * Layers * (Ring / 16) + int(i % (Ring / 16));
        CUDA_CHECK(hipMemcpyAsync(b.tables + at, b.host + at, count * sizeof(std::int32_t), hipMemcpyHostToDevice, stream));
        b.groups[group] = members;
    }
    // Lay out a sequence's scratch, once to measure it and once to assign it.
    std::size_t layout(Sequence& q, std::byte* base) const {
        std::size_t at = 0;
        const auto take = [&](auto*& pointer, std::size_t count) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(base + at);
            at = (at + count * sizeof(*pointer) + 255) / 256 * 256;
        };
        if (s.chained) {
            chain_buffers(q.chained, 1, take);
            if (reduced()) proxy_rows(q.chained.context_rows, kTail, take);
            if (!batched()) take(q.chained.pages, Layers * pass::kDraftCacheLayer);
            take(q.chained.block_table, Ring / 8);
            take(q.record, 1);
            return at;
        }
        take(q.control, 1);
        take(q.steps, CatchUp);
        take(q.map, scored);
        take(q.tap_rows, Rows * TapWidth);
        take(q.fc, Rows * H);
        take(q.context, Rows * H);
        take(q.context_rotated, Rows * TapWidth);
        take(q.raw_kv, Rows * Qkv);
        take(q.ring, std::size_t(Layers) * 2 * Ring * 256);
        take(q.stream_rows, Rows * H);
        take(q.normed, (Rows + 1) * H);
        take(q.conv, Rows * H);
        take(q.dyn, Rows * 512);
        take(q.qkv, Rows * Qkv);
        take(q.q, Rows * H);
        take(q.stats, KvHeads * KeyChunks * 64);
        take(q.partial, std::size_t(KvHeads) * KeyChunks * 64 * HD);
        take(q.attended, Rows * H);
        take(q.projected, Rows * H);
        take(q.mid, Rows * FF);
        take(q.rotated, Rows * FF);
        take(q.gate, Rows * Rank);
        take(q.logits, std::size_t(Steps) * scored);
        take(q.parts, Steps * Chunks * TopK);
        take(q.cand, Steps * TopK);
        take(q.cand_ids, Steps * TopK);
        return at;
    }
    void add_sequence(const void* features) {
        auto q = std::make_unique<Sequence>();
        if (!features) {
            q->ring_rows = PinnedHostBuffer(std::size_t(Ring) * TapWidth * sizeof(B));
            features = std::memset(q->ring_rows.data(), 0, q->ring_rows.size());
        }
        q->features = static_cast<const B*>(features);
        q->memory = DeviceBuffer(Device::cuda(s.device), layout(*q, nullptr));
        q->memory.fill();
        layout(*q, static_cast<std::byte*>(q->memory.data()));
        constexpr std::size_t steps = (sizeof(Control) + 255) / 256 * 256, result = steps + CatchUp * sizeof(Step);
        q->pinned = PinnedHostBuffer(result + kResult * 4);
        auto* host = static_cast<std::byte*>(q->pinned.data());
        std::memset(host, 0, q->pinned.size());
        q->host = reinterpret_cast<Control*>(host);
        q->host_steps = reinterpret_cast<Step*>(host + steps);
        q->result = reinterpret_cast<std::uint32_t*>(host + result);
        std::fill_n(q->host->tail, kTail, -1);
        if (reduced()) {
            q->lists = PinnedHostBuffer(2 * kTail * sizeof(std::int32_t));
            std::fill_n(q->tokens(0), 2 * kTail, -1);
        }
        if (s.chained) {
            std::int32_t table[Ring / 8];
            for (int i = 0; i < Ring / 8; ++i) table[i] = i % (Ring / 16);
            CUDA_CHECK(hipMemcpy(q->chained.block_table, table, sizeof(table), hipMemcpyHostToDevice));
            if (s.grouped) {
                q->chained.head_codes = reinterpret_cast<const unsigned*>(w + s.draft_head.codes);
                q->chained.head_scales = reinterpret_cast<const unsigned*>(w + s.draft_head.scales);
            }
        } else CUDA_CHECK(hipMemcpy(q->map, s.ids.data(), s.ids.size_bytes(), hipMemcpyHostToDevice));
        q->lane = s.chained && !sequences.empty() ? sequences.front()->lane : std::make_shared<Lane>(s.chained);
        q->stream = q->lane->stream;
        if (!s.chained) q->side = (q->beside = std::make_shared<Lane>(false))->stream;
        CUDA_CHECK(hipEventCreateWithFlags(&q->started, hipEventDisableTiming));
        CUDA_CHECK(hipEventCreateWithFlags(&q->context_ready, hipEventDisableTiming));
        CUDA_CHECK(hipEventCreateWithFlags(&q->behind, hipEventDisableTiming));
        // Recorded here, so that the graph's memory is charged to the budget the drafter is made in.
        if (!s.chained && !s.direct) {
            q->graph.capture(q->stream, [&] { draft_kernels(*q); });
            q->exec.instantiate(q->graph);
            q->exec.upload(q->stream);
        }
        sequences.push_back(std::move(q));
    }
};

BlockDrafter::BlockDrafter(const BlockDrafterSetup& setup) : impl_(std::make_unique<Impl>()) {
    auto& m = *impl_;
    if (setup.features.empty() || !setup.head.codes || !projects_mapped_rows(setup.head_encoding) || setup.ids.empty() ||
        setup.head.tile_columns != (setup.chained && !setup.grouped ? kHeadPlanes : 0) ||
        setup.ids.size() % 16 || (!setup.chained && setup.ids.size() + kTail > 1280 * Chunks) ||
        (setup.grouped && !setup.chained) || (setup.chained && (setup.head_rows < 16 || setup.head_rows % 16 || setup.head_rows > 2048 * pass::kDraftChunks)))
        throw std::invalid_argument("invalid block drafter setup");
    m.s = setup;
    if (aql::active()) m.s.direct = true;       // packets of our own queues cannot be captured in a graph
    m.scored = int(setup.ids.size()) + kTail;
    m.norms = std::int64_t((setup.weights.size() + 255) / 256 * 256);
    m.weights = DeviceBuffer(Device::cuda(setup.device), std::size_t(m.norms) + Layers * 8);
    std::int64_t norms[Layers];
    for (int i = 0; i < Layers; ++i) norms[i] = setup.layers[i].k_norm;
    m.weights.copy_from_host(setup.weights.data(), setup.weights.size());
    m.weights.copy_from_host(norms, sizeof(norms), std::size_t(m.norms));
    m.w = static_cast<const std::uint8_t*>(m.weights.data());
    if ((m.timed = dev::Switches().value("DRAFT_TIMES") != 0)) m.stamps = PinnedHostBuffer(3 * 8);
    for (const void* features : setup.features) m.add_sequence(features);
    if (m.batched()) m.make_batch();
    if (setup.temperature > 0) for (auto& q : m.sequences) { q->grows = Steps; q->sharpness = 1 / setup.temperature; }
    if (m.reduced()) m.make_rows();
    m.s.weights = {};
    m.s.ids = {};
}
BlockDrafter::~BlockDrafter() = default;

std::size_t BlockDrafter::device_bytes() const {
    std::size_t bytes = impl_->weights.size() + impl_->base_memory.size() + impl_->pages.size() + (impl_->batch ? impl_->batch->memory.size() : 0);
    for (const auto& q : impl_->sequences) bytes += q->memory.size() + q->exec.device_bytes();
    return bytes;
}

std::size_t BlockDrafter::required_bytes(const BlockDrafterSetup& setup) {
    Impl plan;
    plan.s.chained = setup.chained;
    plan.s.grouped = setup.grouped;
    plan.s.head_rows = setup.head_rows;
    plan.s.features = setup.features;
    plan.scored = int(setup.ids.size()) + kTail;
    Impl::Sequence sequence;
    Impl::Batch batch;
    return (setup.weights.size() + 255) / 256 * 256 + Layers * 8 + setup.features.size() * plan.layout(sequence, nullptr) +
           (plan.reduced() ? plan.base_layout(nullptr) : 0) + (plan.batched() ? plan.pages_bytes() + plan.batch_layout(batch, nullptr) : 0);
}

void* BlockDrafter::own_features(int sequence) const { return impl_->sequences.at(sequence)->ring_rows.data(); }

void BlockDrafter::catch_up(int sequence, std::span<const int> hist, int first) {
    auto& m = *impl_;
    auto& q = *m.sequences.at(sequence);
    q.settle();
    if (m.s.moved) m.s.moved->synchronize();
    if (m.s.chained) {
        const pdl::chain::Scope chain(q.stream);
        for (std::size_t at = 0; m.batch && at < hist.size(); at += pass::kDraftBatch) {
            const auto places = hist.subspan(at, std::min<std::size_t>(pass::kDraftBatch, hist.size() - at));
            pass::DraftLanes lanes{};
            for (std::size_t i = 0; i < places.size(); ++i) lanes.of[i] = m.lane(q, {places[i], first, 0});
            CUDA_CHECK(pass::draft_contexts(m.s, m.w, m.batch->buffers, lanes, int(places.size()), q.stream));
        }
        if (!m.batch) for (const int at : hist) CUDA_CHECK(pass::draft_context(m.s, m.w, q.chained, m.host(q), {at, first, 0}, q.stream));
        return;
    }
    for (std::size_t at = 0; at < hist.size(); at += CatchUp) {
        const std::size_t count = std::min<std::size_t>(CatchUp, hist.size() - at);
        CUDA_CHECK(hipStreamSynchronize(q.stream));       // the steps of an earlier call are read by now
        for (std::size_t i = 0; i < count; ++i) q.host_steps[i] = {hist[at + i], first, 0, 0};
        CUDA_CHECK(hipMemcpyAsync(q.steps, q.host_steps, count * sizeof(Step), hipMemcpyHostToDevice, q.stream));
        for (std::size_t i = 0; i < count; ++i) m.context_kernels(q, q.steps + i, q.stream);
    }
    CUDA_CHECK(hipGetLastError());
}

bool BlockDrafter::follows() const { return impl_->s.chained && impl_->s.tokens.codes; }
pass::RoundRecord* BlockDrafter::record(int sequence) const { return impl_->sequences.at(sequence)->record; }

void BlockDrafter::draft_behind(int sequence, int first, hipStream_t stream) {
    auto& m = *impl_;
    auto& q = *m.sequences.at(sequence);
    if (!follows()) throw std::invalid_argument("this drafter cannot follow the target on the card");
    const pass::DraftStep step{0, first, 0, q.record, q.cut ? &q.worth : nullptr, q.trust, q.cut ? q.tree : q.grows, q.every, q.room, q.sharpness};
    auto* const stamps = m.timed ? static_cast<std::uint64_t*>(m.stamps.data()) : nullptr;
    q.chained.stamps = stamps ? stamps + 1 : nullptr;
    {
        const pdl::chain::Scope chain(stream);
        if (stamps) CUDA_CHECK(pass::draft_stamp(stamps, stream));
        m.refresh_rows(q, stream);
        CUDA_CHECK(pass::draft_context(m.s, m.w, q.chained, m.host(q), step, stream));
        CUDA_CHECK(pass::draft_block(m.s, m.w, q.chained, m.host(q), step, stream));
        if (stamps) CUDA_CHECK(pass::draft_stamp(stamps + 2, stream));
    }
    CUDA_CHECK(hipEventRecord(q.behind, stream));
    q.queued = true;
    q.behind_grew = (q.cut ? q.tree : q.grows) > 0;
    q.queued_list = q.list;
}

namespace {
void set_worth(float (&to)[8], std::span<const float> worth) {         // a width that the runtime has no cost of never pays
    for (std::size_t n = 0; n < 8; ++n) to[n] = n < worth.size() ? worth[n] : 1e30f;
}
}
void BlockDrafter::set_cut(int sequence, std::span<const float> worth, float trust) {
    auto& q = *impl_->sequences.at(sequence);
    q.cut = !worth.empty();
    set_worth(q.worth.line, worth);
    q.trust = trust;
}
void BlockDrafter::set_tree(int sequence, int most, float temperature, std::span<const float> worth) {
    auto& q = *impl_->sequences.at(sequence);
    q.tree = most;
    q.sharpness = 1 / temperature;
    set_worth(q.worth.tree, worth);
}
static_assert(BlockDrafter::kResult == pass::kResultWords);
const std::uint32_t* BlockDrafter::grown(int sequence, float temperature) const {
    const auto& q = *impl_->sequences.at(sequence);
    if (!q.grown) throw std::logic_error("the last block of this sequence grew no draft tree for the host");
    if (std::abs(q.sharpness * temperature - 1) > 1e-3f) throw std::invalid_argument("the card grew this draft tree at another temperature");
    return q.result + pass::kGrownAt;
}
int BlockDrafter::tree(int sequence) const { const auto& q = *impl_->sequences.at(sequence); return q.cut ? q.tree : 0; }
void BlockDrafter::limit_tree(int sequence, int rows, int every) {
    auto& q = *impl_->sequences.at(sequence);
    q.room = rows;
    q.every = every;
}
bool BlockDrafter::cuts(int sequence) const { return impl_->sequences.at(sequence)->cut; }

void BlockDrafter::set_tail(int sequence, const std::int32_t* tail) { impl_->set_tail(*impl_->sequences.at(sequence), tail); }

void BlockDrafter::take(int sequence, std::uint32_t* result) {
    auto& q = *impl_->sequences.at(sequence);
    if (!q.queued) throw std::logic_error("no block is queued behind the target");
    CUDA_CHECK(hipEventSynchronize(q.behind));
    q.queued = false;
    q.grown = q.behind_grew;
    if (impl_->timed) {
        const auto* at = static_cast<const std::uint64_t*>(impl_->stamps.data());
        impl_->times.add(at[0] * 1e-5, at[2] * 1e-5, (at[2] - at[1]) * 1e-5);
    }
    std::memcpy(result, q.result, kResult * 4);
}

void BlockDrafter::cycle(std::span<const Draft> drafts, std::uint32_t* results) {
    auto& m = *impl_;
    if (m.s.moved) m.s.moved->synchronize();        // nearly always long done: the commit began with it
    for (const auto& d : drafts) {
        auto& q = *m.sequences.at(d.sequence);
        q.settle();
        q.grown = m.s.chained && (q.tree || q.grows);
        q.host->hist = d.hist;          // the stream's last draft was waited for, and catch-up does not read this block
        q.host->first = d.first;
        q.host->anchor = d.anchor;
        std::memcpy(q.host->row, d.packed_row, kPackedRow);
        if (d.tail) {
            std::memcpy(q.host->tail, d.tail, sizeof(q.host->tail));
            m.set_tail(q, d.tail);
        }
    }
    const bool together = m.batch && drafts.size() > 1;
    for (std::size_t at = 0; together && at < drafts.size(); at += pass::kDraftBatch) {
        const auto group = drafts.subspan(at, std::min<std::size_t>(pass::kDraftBatch, drafts.size() - at));
        const auto stream = m.sequences.front()->stream;
        std::vector<int> members;
        pass::DraftLanes lanes{};
        for (std::size_t i = 0; i < group.size(); ++i) {
            const auto& d = group[i];
            members.push_back(d.sequence);
            const auto& q = *m.sequences[d.sequence];
            lanes.of[i] = m.lane(*m.sequences[d.sequence], {d.hist, d.first, d.anchor, nullptr, nullptr, 1, std::max(q.tree, q.grows), q.every, q.room, q.sharpness});
        }
        m.place(*m.batch, at / pass::kDraftBatch, members, stream);
        auto buffers = m.batch->buffers;
        buffers.block_table = m.batch->tables + at * (Ring / 8);
        const pdl::chain::Scope chain(stream);
        for (const auto& d : group) m.refresh_rows(*m.sequences[d.sequence], stream);
        CUDA_CHECK(pass::draft_lanes(m.s, m.w, buffers, lanes, int(group.size()), stream));
    }
    for (std::size_t i = 0; !together && i < drafts.size(); ++i) {
        const auto& d = drafts[i];
        auto& q = *m.sequences[d.sequence];
        if (m.s.chained) {
            const pdl::chain::Scope chain(q.stream);
            // A block for a tree also chooses the window's rows, like one queued behind a window. Without a tree the host does.
            const pass::DraftStep step{d.hist, d.first, d.anchor, nullptr, q.cut && q.tree ? &q.worth : nullptr, q.trust, std::max(q.tree, q.grows), q.every, q.room, q.sharpness};
            m.refresh_rows(q, q.stream);
            CUDA_CHECK(pass::draft_context(m.s, m.w, q.chained, m.host(q), step, q.stream));
            CUDA_CHECK(pass::draft_block(m.s, m.w, q.chained, m.host(q), step, q.stream));
        }
        else if (m.s.direct) m.draft_kernels(q);
        else q.exec.launch(q.stream);
    }
    for (std::size_t i = 0; i < drafts.size(); ++i) {
        auto& q = *m.sequences[drafts[i].sequence];
        CUDA_CHECK(hipStreamSynchronize(q.stream));
        std::memcpy(results + i * kResult, q.result, kResult * 4);
    }
}

} // namespace shifter_native::ops
