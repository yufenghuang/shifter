// DFlash2 block drafter. The arithmetic is that of every backend's drafter: bf16 operands, fp32
// accumulation, INT8 projections with one scale per row, BF16 projections as stored.
#include "shifter/kernels/cuda/block_drafter/block_drafter.h"
#include "shifter/kernels/cuda/block_drafter/draft_head.h"
#include "shifter/kernels/cuda/linear/pquant/packed_codes.cuh"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/decode_graph.h"
#include "shifter/native/host/dev_switches.h"
#include "shifter/native/host/draft_times.h"
#include "shifter/native/host/proposal_tail.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter_quant/cuda/hadamard.cuh"
#include "shifter_quant/cuda/packed_a16_sliced.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <atomic>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace shifter_native::ops {
namespace draft_tree = shifter::draft_tree;
namespace window_tree = shifter::window_tree;
namespace {

using B = __nv_bfloat16;
constexpr int H = 2048, FF = 6144, Heads = 16, KvHeads = 2, HD = 128, Rows = 8, Layers = 5, Qkv = 2560, TapWidth = Layers * H;
constexpr int CatchUp = 512, Ring = 4096, Window = 2048, TopK = 16, Rank = 256, KeyChunk = 32, KeyChunks = 65, Steps = 7;
constexpr float Eps = 1e-6f, Low = -3.0e38f;

// One draft's position. `features` and `ring`: of the sequence, in a batch, whose kernels find them here; null for a sequence alone,
// whose kernels get them as parameters and do not wait for a second read.
struct Step { int hist, first, anchor, pad; const B* features; B* ring; };
// A batch drafts for several sequences ("lanes") in one pass: lane g has the control block g, and its eight rows are 8g .. 8g + 7 of
// every scratch array. All lanes read the weights once.
struct Control : Step {
    std::uint8_t row[BlockDrafter::kPackedRow];
    std::int32_t tail[BlockDrafter::kTail];
    int started;        // main-stream matrices started in the running draft (draft_ahead); the host's copy stays 0
    std::uint32_t round;    // of this draft: what the chain writes to the sequence's mark
};

template <class C>
__device__ __forceinline__ B* layer_ring(const C* control, B* ring, int layer) { return (ring ? ring : control->ring) + std::int64_t(layer) * 2 * Ring * 256; }

// Every kernel starts beside the end of the one before it, where the card allows that, and waits here for its results. A kernel
// must wait even if it reads none of them: the next one relies on everything before this one being complete.
__device__ __forceinline__ void follow() {
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();     // not before: a queue of waiting kernels would hold the SMs
}
// The same for a kernel that loads its static data (scales, signs, norm weights) into registers first: read after the wait, each
// would cost a DRAM round trip on the draft's path.  `loaded`: the loaded words in any combination; `positive`: a parameter of
// at least one (pdl::wait_for_dependencies_after).
__device__ __forceinline__ void follow_after(unsigned loaded, int positive) {
    pdl::wait_for_dependencies_after(loaded, positive);
    if (!threadIdx.x) pdl::trigger_dependents();
}

// Weights a kernel reads after its wait, asked into L2 before it, while the kernel before it still runs.  Block 0 asks
// (prefetches from many blocks at once are dropped).
__device__ __forceinline__ void fetch_line(const void* at) { asm volatile("prefetch.global.L2 [%0];" :: "l"(at)); }
__device__ __forceinline__ void fetch(const void* data, int bytes) {
    if (blockIdx.x || blockIdx.y) return;
    for (int at = threadIdx.x * 128; at < bytes; at += blockDim.x * 128) fetch_line(static_cast<const char*>(data) + at);
}
__device__ __forceinline__ unsigned long long device_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ---- the block pass's weights, asked into L2 ahead of the matrix kernels that read them ----

// Ranges of weight bytes in the order they are asked: first those asked at once (matrix -1: the context's, which run beside
// the first layer's and hold its attention up), then the main stream's matrices in the order they are read; before[k]: bytes of
// matrices 0..k-1.
struct AheadPlan {
    static constexpr int kRanges = 80, kMatrices = 40;
    const std::uint8_t* at[kRanges];
    std::uint32_t bytes[kRanges], offset[kRanges], before[kMatrices + 1];
    std::int8_t matrix[kRanges];
    int ranges, matrices;

    void add(const std::uint8_t* from, std::uint32_t size, bool now) {       // a range of the matrix being listed (matrices)
        const int r = ranges++;
        at[r] = from, bytes[r] = size, matrix[r] = now ? -1 : std::int8_t(matrices);
        if (now) return;
        offset[r] = before[matrices + 1] - before[matrices];
        before[matrices + 1] += size;
    }
};
// Runs beside the draft on a stream of its own.  Without it each matrix kernel waits for DRAM for the whole of its weights;
// with it they are mostly in L2 when the kernel starts.  A block asks one 32 KB chunk in gridDim.x / 2 of the list, never
// more than `window` bytes ahead of the matrix that started last (`progress` counts them), and skips what has started.  The
// second half of the blocks asks each matrix again once the matrix kAgain before it has started: a request can be dropped
// or its lines evicted, and the second one is still in time.  Ends once the whole list is asked, or after 3 ms.
constexpr int kAheadBlocks = 8, kAheadMB = 48, kAgain = 2;
__global__ __launch_bounds__(32) void draft_ahead(const AheadPlan plan, const int* progress, std::uint32_t window) {
#if __CUDA_ARCH__ >= 900
    if (threadIdx.x) return;
    constexpr std::uint32_t chunk = 32768;
    const unsigned blocks = gridDim.x / 2;
    const bool again = blockIdx.x >= blocks;
    const unsigned long long start = device_ns();
    std::uint32_t index = blockIdx.x % blocks;
    for (int r = 0; r < plan.ranges; ++r) {
        const int k = plan.matrix[r];
        const std::uint32_t count = (plan.bytes[r] + chunk - 1) / chunk;
        for (; index < count; index += blocks) {
            const std::uint32_t from = index * chunk, size = min(chunk, plan.bytes[r] - from);
            if (k < 0) {
                if (!again) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(plan.at[r] + from), "r"(size));
                continue;
            }
            const std::uint32_t end = plan.before[k] + plan.offset[r] + from + size;
            int started;
            for (;;) {
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(started) : "l"(progress) : "memory");
                if (started > k || (again ? k < started + kAgain : end <= plan.before[min(started, plan.matrices)] + window)) break;
                if (device_ns() - start > 3000000ull) return;
                __nanosleep(64);
            }
            if (started > k) continue;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(plan.at[r] + from), "r"(size));
        }
        index -= count;
    }
#endif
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
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two neighbouring SQ4 codes of a row as a bf16 pair (exact): a four-bit base each, and the append and shift bits of their group.
__device__ __forceinline__ unsigned sq4_pair(unsigned bases, unsigned state) {
    const unsigned offset = bases ^ 0x88u, shift = state >> 1 & 1u;       // base + 8
    const unsigned value = (((offset & 15u) | (offset & 0xf0u) << 12) * 2 + (state & 1u) * 0x00010001u) << shift;
    return common::subtract_bf16x2_bits(0x43004300u + value, shift ? 0x43204320u : 0x43104310u);
}

// The rows that a matrix reads in its signed Hadamard basis are stored in the order of its operands: blocks of 16
// columns, within a block the rows, within a row the four elements a lane takes, (k, k + 1, k + 8, k + 9). A lane then
// loads both operands of a product at once, and a warp's load is 256 contiguous bytes instead of rows 12 KB apart.
__device__ __forceinline__ int operand_index(int row, int k) {
    return k / 16 * (Rows * 16) + row * 16 + (k % 8 / 2 * 4 + k % 16 / 8 * 2 + k % 2);
}
// A 512-column block of four rows, a warp a row (`v`: its Hadamard output), into operand order as whole 128-byte lines,
// which a warp's own row does not fill: the rows meet in shared memory, and a warp writes a quarter of the 32 column
// blocks, four bytes a lane (two elements of row lane / 8, which the order keeps together).
__device__ __forceinline__ void write_operands(const float (&v)[16], B (&staged)[4][528], B* out, int at, int row0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) staged[warp][i * 32 + lane] = rb(v[i]);
    __syncthreads();
    const int row = lane / 8, q = lane % 8, element = q % 2 * 8 + q / 2 * 2;
    B* to = out + (at / 16 + warp) * (Rows * 16) + (row0 + row) * 16 + q * 2;
#pragma unroll
    for (int b = 0; b < 8; ++b)
        *reinterpret_cast<unsigned*>(to + b * 4 * (Rows * 16)) = *reinterpret_cast<const unsigned*>(&staged[row][(b * 4 + warp) * 16 + element]);
}

// y[t][n] = sum_k w[n][k] x[t][k]. A block takes 16 rows; its warps split k. Weights are stored in fragment order.
// GateUp: the matrix holds `rows` gate rows, then `rows` up rows; the output is silu(gate) * up in bf16.
// Sq4: `weights` holds the four-bit bases, and `states` a word pair for every two lanes and 128 columns, a byte per 16 columns.
enum class Stored { Bf16, Int8, Sq4 };
// Ordered: x is in operand order (above), else rows of `ldx`.
// Lanes: blocks of eight tokens that share the weights; each has its own accumulators and sums in the order it has alone.
template <int K, int Split, Stored Kind, bool GateUp, bool Ordered, int Lanes>
__global__ void matrix_rows(const std::uint8_t* weights, const std::uint8_t* states, const float* scales, const B* x, int ldx, int rows,
                            float* y, B* mid, int* progress) {
    constexpr int Parts = GateUp ? 2 * Split : Split, Span = K / Split;
    __shared__ float sums[Lanes][Parts][32][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, which = warp / Split;
    const int block = blockIdx.x + which * (rows / 16), column = lane >> 2, pair = (lane & 3) * 2;
    const int first = (warp % Split) * Span;
    const B* input = x + column * ldx + first + pair;
    if (Ordered) input = x + first / 16 * (Rows * 16) + column * 16 + 2 * pair;
    float acc[Lanes][4]{};
    // The operands of eight products (four of bf16 weights) are in flight before the first one needs any.
    constexpr int Bits = Kind == Stored::Bf16 ? 16 : Kind == Stored::Int8 ? 8 : 4, Ahead = Kind == Stored::Bf16 ? 64 : 128;
    constexpr int Loads = Ahead * Bits / 256, Products = Ahead / 16;          // a load is 16 bytes a lane: 256 / Bits columns
    static_assert(Span % Ahead == 0);
    const auto* w = reinterpret_cast<const uint4*>(weights + (std::int64_t(block) * K + first) * 2 * Bits) + lane;
    const auto* groups = reinterpret_cast<const uint2*>(states) + (std::int64_t(block) * K + first) / 128 * 16 + lane / 2;
    // The weights do not depend on the kernel before this one: they come to the cache while it ends.
    if (lane % 8 == 0)
        for (int i = 0; i < Span / Ahead * Loads; ++i) asm volatile("prefetch.global.L2 [%0];" :: "l"(w + 32 * i));
    float scale[2][2]{};        // of warp 0's output rows: gate or plain rows, then up rows
    unsigned loaded = 0;
    if (Kind != Stored::Bf16 && !warp)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int part = 0; part < (GateUp ? 2 : 1); ++part) {
                scale[part][i] = scales[part * rows + blockIdx.x * 16 + column + i * 8];
                loaded ^= __float_as_uint(scale[part][i]);
            }
    follow_after(loaded, rows);
    if (progress && !blockIdx.x && !threadIdx.x) atomicAdd(progress, 1);     // the asks ahead of it move on
    for (int k = 0; k < Span; k += Ahead, w += 32 * Loads, groups += 16, input += Ordered ? Ahead * Rows : Ahead) {
        uint4 v[Loads];
        uint2 state{};
        unsigned b[Products][2];
#pragma unroll
        for (int i = 0; i < Loads; ++i) v[i] = w[32 * i];
        if constexpr (Kind == Stored::Sq4) state = *groups;
        const auto operands = [&](int i, int g, unsigned (&to)[2]) {
            const B* from = input + std::int64_t(g) * Rows * (Ordered ? K : ldx);
            if (Ordered) {
                const uint2 both = *reinterpret_cast<const uint2*>(from + Rows * 16 * i);
                to[0] = both.x;
                to[1] = both.y;
            } else {
                to[0] = *reinterpret_cast<const unsigned*>(from + 16 * i);
                to[1] = *reinterpret_cast<const unsigned*>(from + 16 * i + 8);
            }
        };
        if constexpr (Lanes == 1)
#pragma unroll
            for (int i = 0; i < Products; ++i) operands(i, 0, b[i]);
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
            if constexpr (Lanes == 1) mma(acc[0], a, b[i][0], b[i][1]);
            else {
                unsigned lanes[Lanes][2];
#pragma unroll
                for (int g = 0; g < Lanes; ++g) operands(i, g, lanes[g]);
#pragma unroll
                for (int g = 0; g < Lanes; ++g) mma(acc[g], a, lanes[g][0], lanes[g][1]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < Lanes; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) sums[g][warp][lane][i] = acc[g][i];
    __syncthreads();
    if (warp) return;
#pragma unroll 1
    for (int g = 0; g < Lanes; ++g) {
        float out[2][4]{};
#pragma unroll
        for (int p = 0; p < Parts; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) out[p / Split][i] += sums[g][p][lane][i];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = blockIdx.x * 16 + column + (i / 2) * 8, token = g * Rows + pair + i % 2;
            float value = out[0][i];
            if constexpr (Kind != Stored::Bf16) value *= scale[0][i / 2];
            if constexpr (GateUp) {
                float up = out[1][i];
                if constexpr (Kind != Stored::Bf16) up *= scale[1][i / 2];
                mid[token * rows + row] = rb(value / (1.0f + expf(-value)) * up);
            }
            else y[token * rows + row] = value;
        }
    }
}

// x[t] -> H512(signs * x[t]) in bf16: the input of a matrix whose codes are in the signed Hadamard basis. A warp takes 512
// columns.  Ordered: in the matrix's operand order, a CTA taking a column block of four rows (else rows of `width`, a CTA
// taking four such blocks of rows in turn).
template <bool Ordered>
__global__ void rotate_rows(const B* x, const std::int8_t* signs, int width, B* out) {
    fetch(signs, width);
    follow();
    __shared__ __align__(16) B staged[4][528];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, tile = blockIdx.x * 4 + warp;
    if (Ordered) {                          // the lane of a batch
        const int blocks = Rows / 4 * (width / 512), g = blockIdx.x / blocks, block = blockIdx.x % blocks;
        const int at = block / (Rows / 4) * 512, row0 = block % (Rows / 4) * 4;
        const std::int64_t base = std::int64_t(g) * Rows * width, row = base + std::int64_t(row0 + warp) * width + at;
        float v[16];
        detail::signed_h512_warp<512>([&](int c) { return bf(x[row + c]); }, signs + at, v);
        write_operands(v, staged, out + base, at, row0);
        return;
    }
    const int at = tile % (width / 512) * 512, token = tile / (width / 512);
    const std::int64_t row = std::int64_t(token) * width + at;
    float v[16];
    detail::signed_h512_warp<512>([&](int c) { return bf(x[row + c]); }, signs + at, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[row + i * 32 + lane] = rb(v[i]);
}
// The proposals' hidden rows of a batch, seven a lane, without gaps and in the head's basis if it has one.
__global__ void gather_proposals(const B* normed, const std::int8_t* signs, B* out) {
    follow();
    const int at = threadIdx.x / 32 * 512, lane = threadIdx.x % 32;
    const B* in = normed + (blockIdx.x / Steps * Rows + blockIdx.x % Steps + 1) * H + at;
    B* to = out + blockIdx.x * H + at;
    float v[16];
    if (signs) detail::signed_h512_warp<512>([&](int c) { return bf(in[c]); }, signs + at, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) to[i * 32 + lane] = signs ? rb(v[i]) : in[i * 32 + lane];
}

// ---- pointwise ----

template <class C>
__global__ void gather_taps(const C* control, const B* ring, B* out) {
    follow();
    control += blockIdx.y / Rows;
    if (!ring) ring = control->features;
    const int tap = blockIdx.x, row = blockIdx.y % Rows, position = control->hist - Rows + row;
    auto* dest = reinterpret_cast<uint4*>(out + blockIdx.y * TapWidth + tap * H) + threadIdx.x;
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
    fetch(weight, H * sizeof(B));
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
    control += blockIdx.x / Rows;
    const int c = threadIdx.x * 8;
    float v[8];
    if (blockIdx.x % Rows) {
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
        if (row % Rows < off) continue;
        const float d = dyn[row * 512 + off * 128 + c / 16];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += (bf(base[off * H + c + i]) + d) * float(x[(row - off) * H + c + i]);
    }
}
__global__ void convolve_in(const B* normed, const float* dyn, const B* base, B* out) {
    fetch(base, 2 * H * sizeof(B));
    follow();
    const int c = threadIdx.x * 8;
    float acc[8]{};
    convolve(normed, dyn, base, blockIdx.x, c, acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[blockIdx.x * H + c + i] = rb(acc[i]);
}
// convolve_in and the rotation of its result (in operand order), for a matrix whose codes are in the signed Hadamard basis.
__global__ void convolve_in_rotated(const B* normed, const float* dyn, const B* base, const std::int8_t* signs, B* out) {
    fetch(base, 2 * H * sizeof(B));
    fetch(signs, H);
    follow();
    __shared__ __align__(16) B staged[4][528];
    constexpr int blocks = Rows / 4 * (H / 512);
    const int g = blockIdx.x / blocks, block = blockIdx.x % blocks;
    const int at = block / (Rows / 4) * 512, row0 = block % (Rows / 4) * 4, own = row0 + threadIdx.x / 32, row = g * Rows + own;
    float v[16];
    detail::signed_h512_warp<512>([&](int c) {
        float acc = 0;
#pragma unroll
        for (int off = 0; off < 2; ++off)
            if (own >= off) acc += (bf(base[off * H + at + c]) + dyn[row * 512 + off * 128 + (at + c) / 16]) * bf(normed[(row - off) * H + at + c]);
        return bf(rb(acc));
    }, signs + at, v);
    write_operands(v, staged, out + g * Rows * H, at, row0);
}
// `rotated`, if any: the normalized rows also in the basis (and operand order) of the matrix that reads them next.
__global__ void convolve_out(const float* projected, const float* dyn, const B* base, float* stream, const B* weight, B* normed,
                             const std::int8_t* signs, B* rotated) {
    fetch(base + 2 * H, 2 * H * sizeof(B));
    fetch(weight, H * sizeof(B));
    if (rotated) fetch(signs, H);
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
    for (int i = 0; i < 16; ++i) rotated[row / Rows * (Rows * H) + operand_index(row % Rows, at + i * 32 + lane)] = rb(v[i]);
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
__global__ void query_key_value(const Control* control, const float* qkv, const B* q_norm, const B* k_norm, B* q, B* ring, int layer) {
    fetch(q_norm, HD * sizeof(B));
    fetch(k_norm, HD * sizeof(B));
    follow();
    control += blockIdx.x / Rows;
    B *keys = layer_ring(control, ring, layer), *values = keys + Ring * 256;
    const int row = blockIdx.x, head = threadIdx.x / 32, position = control->hist + row % Rows, slot = position & (Ring - 1);
    const float* in = qkv + row * Qkv + head * HD;
    if (head < Heads) rope_head(in, q_norm, position, q + (row * Heads + head) * HD);
    else if (head < 18) rope_head(in, k_norm, position, keys + slot * 256 + (head - 16) * HD);
    else
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int c = threadIdx.x % 32 * 4 + i; values[slot * 256 + (head - 18) * HD + c] = rb(in[c]); }
}
// Context keys and values: raw rows [8][5 layers][K 256, V 256] into the rings.
template <class C>
__global__ void store_context(const C* control, const float* raw, const std::uint8_t* weights, const std::int64_t* norms, B* ring) {
    follow();
    control += blockIdx.x / Rows;
    const int row = blockIdx.x, layer = blockIdx.y, part = threadIdx.x / 32, position = control->hist - Rows + row % Rows;
    if (position < control->first || position < 0) return;
    const float* in = raw + (row * Layers + layer) * 512 + part * HD;
    B* out = layer_ring(control, ring, layer) + std::int64_t(part / 2) * Ring * 256 + (position & (Ring - 1)) * 256 + part % 2 * HD;
    if (part < 2) rope_head(in, reinterpret_cast<const B*>(weights + norms[layer]), position, out);
    else
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int c = threadIdx.x % 32 * 4 + i; out[c] = rb(in[c]); }
}

// ---- attention: one block per 32 keys and key/value head, then a softmax-weighted merge of the blocks ----

__device__ __forceinline__ int window_low(const Control* c, int row) { return max(max(c->hist + row - (Window - 1), 0), c->first); }

// Warp w owns queries 16w .. 16w + 15 of the head group: scores = q k^T, then the probability-weighted values.
// `causal`: a position of the block sees the block only up to itself, as the checkpoint was trained (attention.causal).
__global__ void attend_chunk(const Control* control, const B* q, B* ring, int layer, float2* stats, float* partial, bool causal) {
    const int g = blockIdx.z;
    control += g, q += g * Rows * H, stats += g * (KvHeads * KeyChunks * 64), partial += std::int64_t(g) * (KvHeads * KeyChunks * 64) * HD;
    const B *keys = layer_ring(control, ring, layer), *values = keys + Ring * 256;
    __shared__ __align__(16) B k[KeyChunk][HD], v[KeyChunk][HD];
    __shared__ float scores[64][KeyChunk];
    __shared__ __align__(16) B probability[64][KeyChunk];
    const int chunk = blockIdx.x, kv = blockIdx.y, begin = window_low(control, 0) + chunk * KeyChunk, last = control->hist + Rows - 1;
    // This chunk's keys and values into L2 while the queries are made (a head's 128 columns are two lines of 128 bytes).
    if (const int key = begin + threadIdx.x % 64 / 2; key <= last)
        fetch_line((threadIdx.x < 64 ? keys : values) + (key & (Ring - 1)) * 256 + kv * HD + threadIdx.x % 2 * 64);
    follow();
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
    const int g = blockIdx.z;
    control += g, stats += g * (KvHeads * KeyChunks * 64), partial += std::int64_t(g) * (KvHeads * KeyChunks * 64) * HD, out += g * Rows * H;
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

// ---- candidates of a row, as ordered keys (score, then the lower index) ----

using Key = unsigned long long;
__device__ __forceinline__ Key key_of(float value, unsigned index) {
    const unsigned bits = __float_as_uint(value), ordered = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
    return Key(ordered) << 32 | ~index;
}
__device__ __forceinline__ float key_value(Key key) {
    const unsigned ordered = key >> 32;
    return __uint_as_float(ordered & 0x80000000u ? ordered & 0x7fffffffu : ~ordered);
}
#include "draft_head.cuh"

// ---- selector: warp c scores candidate c of the current depth after its predecessor ----

__device__ __forceinline__ float pair_score(const B* predecessor, const B* successor, const float* gate, int before, int token) {
    const int lane = threadIdx.x % 32 * 8;
    const B *p = predecessor + std::int64_t(before) * Rank + lane, *s = successor + std::int64_t(token) * Rank + lane;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += bf(s[i]) * (bf(p[i]) * gate[lane + i]);
    return warp_sum(sum);
}
// The score of every step the walk could take, for the draft tree that the host grows (draft_tree::Table): group 0 scores the first guess's candidates behind the
// pending token, group 1 + 16 (d - 1) + p those of guess d behind candidate p of the guess before, with the walk's own sums.
__device__ void step_table(const Control* control, const float* values, const std::int32_t* ids, const float* gate, const B* predecessor,
                           const B* successor, std::uint32_t* table, int group) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = group ? 1 + (group - 1) / TopK : 0, p = group ? (group - 1) % TopK : 0;
    const std::int32_t token = ids[t * TopK + warp];
    const float score = values[t * TopK + warp] +
        pair_score(predecessor, successor, gate + (t + 1) * Rank, group ? ids[(t - 1) * TopK + p] : control->anchor, token);
    if (lane) return;
    if (!p) table[t * TopK + warp] = std::uint32_t(token);
    table[(Steps + group) * TopK + warp] = __float_as_uint(score);
}
// The next depth waits for this one's winner only, so a step ends with the winner; the confidences are computed after the
// chain, warp t for depth t, and each depth's three result words are written once (pinned host memory), the winner at once: the
// host gathers its rows meanwhile. `mark`: one block of the draft is left, the card is free for other work. Table: the blocks behind the first
// one of every lane write what a draft tree can take, beside the chains, behind the lanes' marks.
constexpr int kTableBlocks = 1 + TopK * (Steps - 1);
template <bool Table>
__global__ void select_chain(const Control* control, const float* values, const std::int32_t* ids, const float* gate,
                             const B* predecessor, const B* successor, std::uint32_t* result, std::uint32_t* mark) {
    follow();
    if constexpr (Table)
        if (const int lanes = gridDim.x / (1 + kTableBlocks), at = int(blockIdx.x) - lanes; at >= 0) {
            const int g = at / kTableBlocks;
            return step_table(control + g, values + g * Steps * TopK, ids + g * Steps * TopK, gate + g * Rows * Rank, predecessor, successor,
                              mark + lanes + g * BlockDrafter::kTable, at % kTableBlocks);
        }
    const int g = blockIdx.x;
    if (!threadIdx.x) *static_cast<volatile std::uint32_t*>(mark + g) = control[g].round;
    control += g, values += g * Steps * TopK, ids += g * Steps * TopK, gate += g * Rows * Rank, result += g * BlockDrafter::kResult;
    __shared__ float scores[Steps][TopK];
    __shared__ std::int32_t tokens[Steps][TopK];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int before = control->anchor, chosen[Steps];
#pragma unroll 1
    for (int t = 0; t < Steps; ++t) {
        const std::int32_t token = ids[t * TopK + warp];
        const float score = values[t * TopK + warp] + pair_score(predecessor, successor, gate + (t + 1) * Rank, before, token);
        if (!lane) scores[t][warp] = score, tokens[t][warp] = token;
        __syncthreads();
        int best = lane % TopK;                             // the first of the largest, as a scan would find it
        float high = scores[t][best];
#pragma unroll
        for (int bit = TopK / 2; bit; bit /= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, high, bit);
            const int at = __shfl_xor_sync(0xffffffffu, best, bit);
            if (other > high || (other == high && at < best)) high = other, best = at;
        }
        before = chosen[t] = tokens[t][__shfl_sync(0xffffffffu, best, 0)];
        if (!threadIdx.x) static_cast<volatile std::uint32_t*>(result)[t] = std::uint32_t(before);
    }
    if (warp < Steps && !lane) {
        int best = 0;
        for (int i = 1; i < TopK; ++i) if (scores[warp][i] > scores[warp][best]) best = i;
        float sum = 0, second = Low;
        int beside = -1;
        for (int i = 0; i < TopK; ++i) {
            sum += expf(scores[warp][i] - scores[warp][best]);
            if (i != best && scores[warp][i] > second) second = scores[warp][i], beside = i;
        }
        result[8 + warp] = __float_as_uint(1.0f / sum), result[16 + warp] = __float_as_uint(scores[warp][best] - second);
        // The second choice behind the same predecessor: what a leaf of the window verifies.
        result[24 + warp] = std::uint32_t(beside < 0 ? -1 : tokens[warp][beside]);
        result[32 + warp] = __float_as_uint(beside < 0 ? 0.0f : expf(second - scores[warp][best]) / sum);
    }
}
// ---- the block queued behind the target's window ----

struct Licensed { std::int32_t token[Rows]; int width, hist, first, bits; std::uint32_t round, tree; };

// The card accepts the window as a greedy host does: the leading matches of the drafts, then that row's best token, which is
// the next block's anchor. Its embedding row, interleaved from the target's planes as begin_stream reads it, goes into the
// sequence's control block with the block's position. Tree: the window is a draft tree, and the target left the features of an accepted path at
// its window rows: they move to its positions in the text.
template <bool Tree>
__global__ void place_block(Licensed w, const std::int32_t* winners, PackedRows tokens, Control* control, B* features) {
    __shared__ std::uint32_t codes[576], states[32];
    __shared__ int accepted, anchor;
    __shared__ unsigned path;
    const int tid = threadIdx.x;
    if (!tid) {
        int n = 0;
        while (n + 1 < w.width && w.token[n + 1] == winners[n]) ++n;
        accepted = n;
        anchor = winners[n];
        if constexpr (Tree) {
            const auto found = draft_tree::accepted(w.tree, w.token, winners, w.width);
            accepted = found.count - 1, anchor = winners[found.last], path = found.path;
        }
    }
    __syncthreads();
    if constexpr (Tree)
        for (int n = 1; n <= accepted; ++n) {           // a path's row n is at least n: read before it is written
            constexpr int vectors = H / 8;
            const int row = window_tree::on_path(path, n);
            if (row == n) continue;
            const int from = (w.hist + row) & (Ring - 1), to = (w.hist + n) & (Ring - 1);
            for (int i = tid; i < Layers * vectors; i += blockDim.x) {
                auto* tap = reinterpret_cast<uint4*>(features) + std::int64_t(i / vectors) * Ring * vectors;
                tap[std::int64_t(to) * vectors + i % vectors] = tap[std::int64_t(from) * vectors + i % vectors];
            }
        }
    const int bits = w.bits, block = 4 * bits, state_bytes = bits < 8 ? 2 : 0, code_bytes = H / 8 * bits, stride = block + state_bytes;
    const auto* source = reinterpret_cast<const std::uint32_t*>(tokens.codes + std::int64_t(anchor) * code_bytes);
    for (int i = tid; i < code_bytes / 4; i += blockDim.x) codes[i] = source[i];
    if (state_bytes) {
        const auto* group = reinterpret_cast<const std::uint32_t*>(tokens.groups + std::int64_t(anchor) * (H / 16));
        for (int i = tid; i < H / 64; i += blockDim.x) states[i] = group[i];
    }
    __syncthreads();
    const std::uint32_t header = static_cast<const std::uint16_t*>(tokens.scales)[anchor] | std::uint32_t(bits) << 16;
    const int words = (4 + 64 * stride + 3) / 4;
    auto* row = reinterpret_cast<std::uint32_t*>(control->row);
    for (int word = tid; word < words; word += blockDim.x) {
        std::uint32_t value = 0;
        if (!word) value = header;
        else
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int at = word * 4 - 4 + k, b = at / stride, o = at % stride;
                if (b >= 64) continue;
                const unsigned byte = o < block ? reinterpret_cast<const std::uint8_t*>(codes)[b * block + o]
                                                : reinterpret_cast<const std::uint8_t*>(states)[b * 2 + o - block];
                value |= byte << (8 * k);
            }
        row[word] = value;
    }
    if (!tid) {
        control->hist = w.hist + accepted + 1;
        control->first = w.first;
        control->anchor = anchor;
        control->round = w.round;
    }
}

} // namespace

template <class... KernelArgs, class... CallArgs>
void run(cudaStream_t stream, dim3 grid, int threads, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    CUDA_CHECK(pdl::launch_overlapped({grid, dim3(threads), 0, stream}, kernel, std::forward<CallArgs>(args)...));
}

template <class Launch>
static void with_head_bits(PackedRowEncoding encoding, Launch&& launch) {
    switch (encoding) {
    case PackedRowEncoding::SQ4: return launch.template operator()<4>();
    case PackedRowEncoding::SQ5: return launch.template operator()<5>();
    case PackedRowEncoding::SQ6: return launch.template operator()<6>();
    default: return launch.template operator()<8>();
    }
}
template <class Take>
static void proxy_rows(ProxyRows& to, std::size_t rows, Take&& take) {
    take(to.codes, rows * (H / 64));
    take(to.gains, rows);
    take(to.ids, rows);
}
// The base vocabulary in the order of its tokens, so that equal scores go to the lower one.
static std::vector<std::int32_t> ordered_base(std::span<const std::int32_t> tokens) {
    std::vector<std::int32_t> ids(tokens.begin(), tokens.end());
    std::sort(ids.begin(), ids.end());
    if (ids.empty() || ids.front() < 0 || std::adjacent_find(ids.begin(), ids.end()) != ids.end())
        throw std::invalid_argument("the draft head's base vocabulary has missing or repeated tokens");
    return ids;
}

struct BlockDrafter::Impl {
    struct Batch;
    // One sequence: its rings, scratch, stream and captured draft. Drafts of several sequences run side by side.
    struct Sequence {
        cudaStream_t stream = nullptr, side = nullptr;      // the context's kernels run beside the first layer's
        cudaStream_t ahead = nullptr;                       // the weight follower's (draft_ahead)
        cudaEvent_t started = nullptr, context_ready = nullptr, placed = nullptr, followed = nullptr, ahead_done = nullptr;
        std::uint32_t* mark = nullptr;      // [lanes], pinned: the round of the last draft that left the card free
        std::uint32_t round = 0;
        const B* features = nullptr;
        DeviceBuffer memory;
        PinnedHostBuffer pinned, ring_rows;
        Control *control, *host;
        Step *steps, *host_steps;
        std::uint32_t* result;
        std::int32_t* cand_ids;
        B *tap_rows, *context, *context_rotated, *normed, *conv, *q, *attended, *mid, *rotated, *ring;
        float *fc, *raw_kv, *stream_rows, *dyn, *qkv, *projected, *partial, *gate, *cand;
        float2* stats;
        Key* parts;
        ProxyRows context_rows;     // the lanes' own rows of the draft head, kTail each
        Hidden queries;
        float* scores;
        DecodeGraphDefinition graph;
        DecodeGraphExecutable exec;
        bool queued = false;        // a launched draft whose result nobody took yet
        bool feeding = false;       // context steps were queued on `stream` since the last draft
        Batch* batch = nullptr;      // the batch that holds the queued draft
        int lane = 0;
        bool behind = false;                    // the queued draft follows a window
        std::uint64_t switch_generation = 1;    // of the development switches the graph was recorded with
        ~Sequence() {
            if (stream) cudaStreamSynchronize(stream);
            exec.reset();
            graph.reset();
            if (started) cudaEventDestroy(started);
            if (context_ready) cudaEventDestroy(context_ready);
            if (placed) cudaEventDestroy(placed);
            if (followed) cudaEventDestroy(followed);
            if (ahead_done) cudaEventDestroy(ahead_done);
            if (ahead) cudaStreamDestroy(ahead);
            if (side) cudaStreamDestroy(side);
            if (stream) cudaStreamDestroy(stream);
        }
    };
    // The scratch, streams and graphs of drafts for up to eight sequences at once. Their rings stay their own.
    struct Batch {
        static constexpr int kMost = 8;
        Sequence q;
        int lanes = 0;                              // most sequences
        int lanes_run = 0;                          // of the last launch, padded: its tables lie behind that many marks
        DecodeGraphDefinition graphs[3];            // of 2, 4 and 8 lanes
        DecodeGraphExecutable execs[3];
        ~Batch() { if (q.stream) cudaStreamSynchronize(q.stream); }
    };
    BlockDrafterSetup s;
    DeviceBuffer weights;
    const std::uint8_t* w = nullptr;
    std::int64_t norms = 0;
    int base_rows = 0;                  // of the draft head: the base vocabulary, one copy for all sequences
    DeviceBuffer base_memory;
    ProxyRows base{};
    mutable dev::Switches switches;
    bool timed = false;                 // DRAFT_TIMES (draft_times.h)
    cudaEvent_t origin = nullptr;
    runtime::DraftTimes times;
    bool times_open = false;
    ~Impl() { if (origin) cudaEventDestroy(origin); }
    long ahead_mb = 0;          // the weight follower's window (draft_ahead); 0 where the card has no bulk prefetch
    std::vector<std::unique_ptr<Sequence>> sequences;
    std::vector<std::unique_ptr<Batch>> batches;        // one for every eight sequences; none for a single one

    const B* bf16(std::int64_t at) const { return reinterpret_cast<const B*>(w + at); }

    const std::int8_t* signs(const DraftMatrix& m) const { return m.signs >= 0 ? reinterpret_cast<const std::int8_t*>(w + m.signs) : nullptr; }

    // y = x W^T for eight tokens in the matrix's own representation. The scratch `rotated` holds one input at a time; `x` null: it
    // holds this one already.
    // `progress`, if any, counts the matrix as started (the follower's asks move on).
    template <int K, int Split, bool GateUp = false>
    void project(int lanes, cudaStream_t stream, const DraftMatrix& m, const B* x, B* rotated, int rows, float* y, B* mid = nullptr,
                 int* progress = nullptr) const {
        if (m.signs >= 0) {
            if (x) run(stream, lanes * Rows * K / 2048, 128, rotate_rows<true>, x, signs(m), K, rotated);
            matrix<K, Split, GateUp, true>(lanes, stream, m, rotated, rows, y, mid, progress);
        } else
            matrix<K, Split, GateUp, false>(lanes, stream, m, x, rows, y, mid, progress);
    }
    template <int K, int Split, bool GateUp, bool Ordered>
    void matrix(int lanes, cudaStream_t stream, const DraftMatrix& m, const B* x, int rows, float* y, B* mid, int* progress) const {
        const auto* scales = m.scales < 0 ? nullptr : reinterpret_cast<const float*>(w + m.scales);
        const auto* states = m.states < 0 ? nullptr : w + m.states;
        const int threads = 32 * Split * (GateUp ? 2 : 1);
        const auto launch = [&]<int Lanes>() {
            const auto kernel = m.scales < 0 ? matrix_rows<K, Split, Stored::Bf16, GateUp, Ordered, Lanes>
                              : m.states < 0 ? matrix_rows<K, Split, Stored::Int8, GateUp, Ordered, Lanes>
                                             : matrix_rows<K, Split, Stored::Sq4, GateUp, Ordered, Lanes>;
            run(stream, rows / 16, threads, kernel, w + m.codes, states, scales, x, K, rows, y, mid, progress);
        };
        lanes == 1 ? launch.template operator()<1>() : lanes == 2 ? launch.template operator()<2>()
                   : lanes == 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    }
    // The next matrix of the plan: the weights of `rows` rows of K codes (and SQ4 group states).
    void plan_matrix(AheadPlan& plan, const DraftMatrix& m, int rows, int K, bool now = false) const {
        const int bits = m.scales < 0 ? 16 : m.states < 0 ? 8 : 4;
        if (!now) plan.before[plan.matrices + 1] = plan.before[plan.matrices];
        plan.add(w + m.codes, std::uint32_t(std::size_t(rows) * K * bits / 8), now);
        if (m.states >= 0) plan.add(w + m.states, std::uint32_t(std::size_t(rows) * K / 16), now);
        if (!now) ++plan.matrices;
    }
    // The context's matrices, then the matrices of the block pass on the main stream in the order draft_kernels launches them.
    AheadPlan ahead_plan() const {
        AheadPlan plan{};
        plan_matrix(plan, s.fc, H, TapWidth, true);
        plan_matrix(plan, s.context_kv, Qkv, H, true);
        for (const auto& l : s.layers) {
            plan_matrix(plan, l.attention_dyn, 512, H);
            plan_matrix(plan, l.qkv, Qkv, H);
            plan_matrix(plan, l.out, H, H);
            plan_matrix(plan, l.mlp_dyn, 512, H);
            plan_matrix(plan, l.gate_up, 2 * FF, H);
            plan_matrix(plan, l.down, H, FF);
        }
        plan_matrix(plan, s.gate, Rank, H);
        return plan;
    }
    template <class C>
    void context_kernels(Sequence& q, const C* step, cudaStream_t stream, int lanes = 1) const {
        const int rows = lanes * Rows;
        gather_taps<<<dim3(Layers, rows), 256, 0, stream>>>(step, q.features, q.tap_rows);
        project<TapWidth, 8>(lanes, stream, s.fc, q.tap_rows, q.context_rotated, H, q.fc);
        run(stream, rows, 256, normalize_rows, q.fc, bf16(s.hidden_norm), q.context);
        project<H, 4>(lanes, stream, s.context_kv, q.context, q.context_rotated, Qkv, q.raw_kv);
        run(stream, dim3(rows, Layers), 128, store_context<C>, step, q.raw_kv, w, reinterpret_cast<const std::int64_t*>(w + norms), q.ring);
    }
    // The input of `m` from a convolution, in the matrix's basis. Returns what `project` takes as its input.
    const B* convolve(Sequence& q, int lanes, const DraftMatrix& m, const B* base) const {
        if (m.signs >= 0) run(q.stream, lanes * Rows, 128, convolve_in_rotated, q.normed, q.dyn, base, signs(m), q.rotated);
        else run(q.stream, lanes * Rows, 256, convolve_in, q.normed, q.dyn, base, q.conv);
        return m.signs >= 0 ? nullptr : q.conv;
    }
    // Add a sublayer's output to the stream and normalize it for `next`, the matrix that reads it (or null).
    const B* add(Sequence& q, int lanes, const B* base, std::int64_t norm, const DraftMatrix* next) const {
        const auto* basis = next ? signs(*next) : nullptr;
        run(q.stream, lanes * Rows, 256, convolve_out, q.projected, q.dyn, base, q.stream_rows, bf16(norm), q.normed, basis, basis ? q.rotated : nullptr);
        return basis ? nullptr : q.normed;
    }
    void draft_kernels(Sequence& q, int lanes = 1) const {
        const int rows = lanes * Rows, all = base_rows + lanes * kTail;     // rows of the draft head
        // DFT_AHEAD=MB: the follower's window (draft_ahead); 0 leaves it out.
        const long ahead = switches.value("DFT_AHEAD", ahead_mb);
        int* progress = ahead > 0 ? &q.control->started : nullptr;
        CUDA_CHECK(cudaMemcpyAsync(q.control, q.host, lanes * sizeof(Control), cudaMemcpyHostToDevice, q.stream));
        CUDA_CHECK(cudaEventRecord(q.started, q.stream));
        CUDA_CHECK(cudaStreamWaitEvent(q.side, q.started, 0));
        context_kernels(q, q.control, q.side, lanes);
        pack_rows<true>(nullptr, q.control, q.context_rows, lanes * kTail, q.side);
        CUDA_CHECK(cudaEventRecord(q.context_ready, q.side));
        if (progress) {
            CUDA_CHECK(cudaStreamWaitEvent(q.ahead, q.started, 0));
            draft_ahead<<<2 * kAheadBlocks, 32, 0, q.ahead>>>(ahead_plan(), progress, std::uint32_t(ahead << 20));
            CUDA_CHECK(cudaEventRecord(q.ahead_done, q.ahead));
        }
        // A kernel behind a copy or an event is launched as usual: only a kernel can be followed early.
        begin_stream<<<rows, 256, 0, q.stream>>>(q.control, bf16(s.mask_row), bf16(s.layers[0].input_norm), q.stream_rows, q.normed);
        const B* input = q.normed;
        for (int i = 0; i < Layers; ++i) {
            const auto& l = s.layers[i];
            project<H, 8>(lanes, q.stream, l.attention_dyn, input, q.rotated, 512, q.dyn, nullptr, progress);
            project<H, 4>(lanes, q.stream, l.qkv, convolve(q, lanes, l.qkv, bf16(l.attention_base)), q.rotated, Qkv, q.qkv, nullptr, progress);
            run(q.stream, rows, 640, query_key_value, q.control, q.qkv, bf16(l.q_norm), bf16(l.k_norm), q.q, q.ring, i);
            if (!i) CUDA_CHECK(cudaStreamWaitEvent(q.stream, q.context_ready, 0));
            if (i) run(q.stream, dim3(KeyChunks, KvHeads, lanes), 128, attend_chunk, q.control, q.q, q.ring, i, q.stats, q.partial, s.causal);
            else attend_chunk<<<dim3(KeyChunks, KvHeads, lanes), 128, 0, q.stream>>>(q.control, q.q, q.ring, i, q.stats, q.partial, s.causal);
            run(q.stream, dim3(64, KvHeads, lanes), 128, attend_merge, q.control, q.stats, q.partial, q.attended);
            project<H, 4>(lanes, q.stream, l.out, q.attended, q.rotated, H, q.projected, nullptr, progress);
            input = add(q, lanes, bf16(l.attention_base), l.post_norm, &l.mlp_dyn);
            project<H, 8>(lanes, q.stream, l.mlp_dyn, input, q.rotated, 512, q.dyn, nullptr, progress);
            project<H, 4, true>(lanes, q.stream, l.gate_up, convolve(q, lanes, l.gate_up, bf16(l.mlp_base)), q.rotated, FF, nullptr, q.mid, progress);
            project<FF, 8>(lanes, q.stream, l.down, q.mid, q.rotated, H, q.projected, nullptr, progress);
            const bool last = i + 1 == Layers;
            input = add(q, lanes, bf16(l.mlp_base), last ? s.final_norm : s.layers[i + 1].input_norm, last ? nullptr : &s.layers[i + 1].attention_dyn);
        }
        // normed[1..7] are the proposals' hidden rows
        project<H, 4>(lanes, q.stream, s.gate, q.normed, q.rotated, Rank, q.gate, nullptr, progress);
        const B* hidden = lanes > 1 || s.head.signs ? q.rotated : q.normed + H;
        if (lanes > 1) run(q.stream, lanes * Steps, 128, gather_proposals, q.normed, s.head.signs, q.rotated);
        else if (s.head.signs) run(q.stream, Rows, 128, rotate_rows<false>, q.normed + H, s.head.signs, H, q.rotated);
        constexpr int most = 4 * Steps;          // up to 28 rows read the proxy once
        run(q.stream, lanes * Steps, 256, quantise_hidden, hidden, most, q.queries);
        for (int at = 0; at < lanes * Steps; at += most) {
            const int count = std::min(most, lanes * Steps - at);
            run(q.stream, all / 64, 128, count > 16 ? screen<4> : count > 8 ? screen<2> : screen<1>, base, base_rows, q.context_rows, q.queries, most, at, count,
                q.scores, all);
        }
        const int chunks = all / kChunkRows;
        run(q.stream, dim3(lanes * Steps, chunks), 256, best_of_chunk, q.scores, base_rows, all, Steps, q.parts, static_cast<float2*>(nullptr));
        head_bits([&]<int Bits>() {
            run(q.stream, lanes * Steps, 512, refine<Bits>, q.parts, chunks, hidden, s.head, base.ids, base_rows, q.context_rows.ids, q.cand, q.cand_ids);
        });
        run(q.stream, s.table ? lanes * (1 + kTableBlocks) : lanes, 512, s.table ? select_chain<true> : select_chain<false>, q.control, q.cand, q.cand_ids, q.gate, bf16(s.predecessor), bf16(s.successor), q.result, q.mark);
        if (progress) CUDA_CHECK(cudaStreamWaitEvent(q.stream, q.ahead_done, 0));
        CUDA_CHECK(cudaGetLastError());
    }
    template <class Launch>
    void head_bits(Launch&& launch) const { with_head_bits(s.head_encoding, std::forward<Launch>(launch)); }
    template <bool Update>
    void pack_rows(const std::int32_t* ids, const Control* control, ProxyRows to, int rows, cudaStream_t stream) const {
        head_bits([&]<int Bits>() { run(stream, rows / 16, 512, pack_proxy<Bits, Update>, s.head, ids, control, to); });
    }
    std::size_t base_layout(std::byte* memory) {
        std::size_t at = 0;
        proxy_rows(base, base_rows, [&](auto*& pointer, std::size_t count) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(memory + at);
            at = (at + count * sizeof(*pointer) + 255) / 256 * 256;
        });
        return at;
    }
    void make_base() {
        const auto ids = ordered_base(s.ids);
        const auto device = Device::cuda(s.device);
        base_memory = DeviceBuffer(device, base_layout(nullptr));
        base_layout(static_cast<std::byte*>(base_memory.data()));
        DeviceBuffer list(device, ids.size() * sizeof(std::int32_t));
        list.copy_from_host(ids.data(), list.size());
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        pack_rows<false>(static_cast<const std::int32_t*>(list.data()), nullptr, base, base_rows, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }
    // Lay out a sequence's scratch, once to measure it and once to assign it.
    std::size_t layout(Sequence& q, std::byte* base, int lanes = 1, bool batch = false) const {
        std::size_t at = 0;
        const auto take = [&](auto*& pointer, std::size_t count) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(base + at);
            at = (at + count * sizeof(*pointer) + 255) / 256 * 256;
        };
        take(q.control, lanes);
        if (!batch) take(q.steps, CatchUp);
        proxy_rows(q.context_rows, std::size_t(lanes) * kTail, take);
        take(q.tap_rows, std::size_t(lanes) * Rows * TapWidth);
        take(q.fc, std::size_t(lanes) * Rows * H);
        take(q.context, std::size_t(lanes) * Rows * H);
        take(q.context_rotated, std::size_t(lanes) * Rows * TapWidth);
        take(q.raw_kv, std::size_t(lanes) * Rows * Qkv);
        if (!batch) take(q.ring, std::size_t(Layers) * 2 * Ring * 256);
        take(q.stream_rows, std::size_t(lanes) * Rows * H);
        take(q.normed, (lanes * Rows + 1) * H);
        take(q.conv, std::size_t(lanes) * Rows * H);
        take(q.dyn, std::size_t(lanes) * Rows * 512);
        take(q.qkv, std::size_t(lanes) * Rows * Qkv);
        take(q.q, std::size_t(lanes) * Rows * H);
        take(q.stats, std::size_t(lanes) * KvHeads * KeyChunks * 64);
        take(q.partial, std::size_t(lanes) * KvHeads * KeyChunks * 64 * HD);
        take(q.attended, std::size_t(lanes) * Rows * H);
        take(q.projected, std::size_t(lanes) * Rows * H);
        take(q.mid, std::size_t(lanes) * Rows * FF);
        take(q.rotated, std::size_t(lanes) * Rows * FF);
        take(q.gate, std::size_t(lanes) * Rows * Rank);
        const std::size_t slots = (lanes + 3) / 4 * kScreenRows;
        take(q.queries.codes, slots * (H / 16));
        take(q.queries.scales, slots);
        take(q.queries.sums, slots);
        take(q.scores, std::size_t(lanes) * Steps * (base_rows + lanes * kTail));
        take(q.parts, std::size_t(lanes) * Steps * kMostChunks * kPicked);
        take(q.cand, std::size_t(lanes) * Steps * TopK);
        take(q.cand_ids, std::size_t(lanes) * Steps * TopK);
        return at;
    }
    // Scratch, streams and events of a sequence, or of a batch.
    void prepare(Sequence& q, int lanes, bool batch) const {
        q.memory = DeviceBuffer(Device::cuda(s.device), layout(q, nullptr, lanes, batch));
        q.memory.fill();
        layout(q, static_cast<std::byte*>(q.memory.data()), lanes, batch);
        const std::size_t steps = (lanes * sizeof(Control) + 255) / 256 * 256, result = steps + (batch ? 0 : CatchUp * sizeof(Step));
        q.pinned = PinnedHostBuffer(result + lanes * (kResult + 1 + kTable) * 4);
        auto* host = static_cast<std::byte*>(q.pinned.data());
        std::memset(host, 0, q.pinned.size());
        q.host = reinterpret_cast<Control*>(host);
        q.host_steps = reinterpret_cast<Step*>(host + steps);
        q.result = reinterpret_cast<std::uint32_t*>(host + result);
        q.mark = std::fill_n(q.result, lanes * kResult, 0u);
        std::fill_n(q.mark, lanes, 0u);
        for (int g = 0; g < lanes; ++g) std::fill_n(q.host[g].tail, kTail, -1);
        CUDA_CHECK(cudaStreamCreateWithFlags(&q.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&q.side, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&q.ahead, cudaStreamNonBlocking));
        for (auto* event : {&q.ahead_done, &q.started, &q.context_ready, &q.placed, &q.followed})
            CUDA_CHECK(cudaEventCreateWithFlags(event, timed ? cudaEventDefault : cudaEventDisableTiming));
    }
    void add_sequence(const void* features) {
        auto q = std::make_unique<Sequence>();
        if (!features) {
            q->ring_rows = PinnedHostBuffer(std::size_t(Ring) * TapWidth * sizeof(B));
            features = std::memset(q->ring_rows.data(), 0, q->ring_rows.size());
        }
        q->features = static_cast<const B*>(features);
        prepare(*q, 1, false);
        // Recorded here, so that the graph's memory is charged to the budget the drafter is made in.
        record(*q);
        sequences.push_back(std::move(q));
    }
    // The lanes of batch `index` of a drafter for this many sequences; 0: there is none.
    static int batch_lanes(std::size_t sequences, int index, int fixed) {
        const int left = int(sequences) - index * Batch::kMost;
        return left < 2 || fixed + Batch::kMost * kTail > kChunkRows * kMostChunks ? 0 : left > 4 ? 8 : left > 2 ? 4 : 2;
    }
    void add_batches() {
        for (int lanes; (lanes = batch_lanes(sequences.size(), int(batches.size()), base_rows)) > 0;) {
            auto batch = std::make_unique<Batch>();
            batch->lanes = lanes;
            prepare(batch->q, lanes, true);
            record(*batch);
            batches.push_back(std::move(batch));
        }
    }
    // Wait for a batch and give its sequences the results nobody took.
    void settle(Batch& batch) const {
        CUDA_CHECK(cudaStreamSynchronize(batch.q.stream));
        for (const auto& q : sequences)
            if (q->batch == &batch) {
                std::memcpy(q->result, batch.q.result + q->lane * kResult, kResult * 4);
                if (s.table) std::memcpy(q->mark + 1, batch.q.mark + batch.lanes_run + q->lane * kTable, kTable * 4);
                q->batch = nullptr;
            }
    }
    void settle(Sequence& q) const {
        if (q.batch) settle(*q.batch);
        else CUDA_CHECK(cudaStreamSynchronize(q.stream));
    }
    // Development switches changed: the draft is recorded again. The sequence's stream is idle after.
    void record_again(Sequence& q) const {
        if (q.switch_generation == switches.generation()) return;
        CUDA_CHECK(cudaStreamSynchronize(q.stream));
        q.exec.reset();
        q.graph.reset();
        record(q);
        std::fprintf(stderr, "dev switches changed: drafter graph recorded again\n");
    }
    void record(Batch& batch) const {
        batch.q.switch_generation = switches.generation();
        for (int k = 0; 2 << k <= batch.lanes; ++k) {
            batch.graphs[k].capture(batch.q.stream, [&] { draft_kernels(batch.q, 2 << k); });
            batch.execs[k].instantiate(batch.graphs[k]);
            batch.execs[k].upload(batch.q.stream);
        }
    }
    void record_again(Batch& batch) const {
        if (batch.q.switch_generation == switches.generation()) return;
        CUDA_CHECK(cudaStreamSynchronize(batch.q.stream));
        for (auto& exec : batch.execs) exec.reset();
        for (auto& graph : batch.graphs) graph.reset();
        record(batch);
    }
    void record(Sequence& q) const {
        q.switch_generation = switches.generation();
        q.graph.capture(q.stream, [&] { draft_kernels(q); });
        q.exec.instantiate(q.graph);
        q.exec.upload(q.stream);
    }
};

BlockDrafter::BlockDrafter(const BlockDrafterSetup& setup) : impl_(std::make_unique<Impl>()) {
    auto& m = *impl_;
    if (setup.features.empty() || !setup.head.codes || !projects_mapped_rows(setup.head_encoding) || setup.head.tile_columns || setup.ids.empty() ||
        setup.ids.size() % kChunkRows || setup.ids.size() + kTail > kChunkRows * kMostChunks)
        throw std::invalid_argument("invalid block drafter setup");
    if (const int bits = int(setup.token_encoding); setup.tokens.codes &&
        ((bits != 4 && bits != 5 && bits != 6 && bits != 8 && bits != 9) || !setup.tokens.scales ||
         (bits < 8) != (setup.tokens.groups != nullptr)))
        throw std::invalid_argument("invalid block drafter embedding planes");
    m.s = setup;
    m.base_rows = int(setup.ids.size());
    m.norms = std::int64_t((setup.weights.size() + 255) / 256 * 256);
    m.weights = DeviceBuffer(Device::cuda(setup.device), std::size_t(m.norms) + Layers * 8);
    std::int64_t norms[Layers];
    for (int i = 0; i < Layers; ++i) norms[i] = setup.layers[i].k_norm;
    m.weights.copy_from_host(setup.weights.data(), setup.weights.size());
    m.weights.copy_from_host(norms, sizeof(norms), std::size_t(m.norms));
    m.w = static_cast<const std::uint8_t*>(m.weights.data());
    cudaDeviceProp card{};
    CUDA_CHECK(cudaGetDeviceProperties(&card, setup.device));
    m.ahead_mb = card.major >= 9 ? std::min<long>(kAheadMB, card.l2CacheSize >> 21) : 0;      // within half of L2
    if ((m.timed = m.switches.value("DRAFT_TIMES") != 0)) CUDA_CHECK(cudaEventCreate(&m.origin));
    m.make_base();
    for (const void* features : setup.features) m.add_sequence(features);
    m.add_batches();
    m.s.weights = {};
    m.s.ids = {};
}
BlockDrafter::~BlockDrafter() = default;

std::size_t BlockDrafter::device_bytes() const {
    std::size_t bytes = impl_->weights.size() + impl_->base_memory.size();
    for (const auto& q : impl_->sequences) bytes += q->memory.size() + q->exec.device_bytes();
    for (const auto& batch : impl_->batches) {
        bytes += batch->q.memory.size();
        for (const auto& exec : batch->execs) bytes += exec.device_bytes();
    }
    return bytes;
}

std::size_t BlockDrafter::required_bytes(const BlockDrafterSetup& setup) {
    Impl plan;
    plan.base_rows = int(setup.ids.size());
    Impl::Sequence sequence;
    std::size_t bytes = plan.base_layout(nullptr) + (setup.weights.size() + 255) / 256 * 256 + Layers * 8 + setup.features.size() * plan.layout(sequence, nullptr);
    for (int k = 0, lanes; (lanes = Impl::batch_lanes(setup.features.size(), k, int(setup.ids.size()))) > 0; ++k) bytes += plan.layout(sequence, nullptr, lanes, true);
    return bytes;
}

void* BlockDrafter::own_features(int sequence) const { return impl_->sequences.at(sequence)->ring_rows.data(); }

void BlockDrafter::catch_up(int sequence, std::span<const int> hist, int first) {
    auto& m = *impl_;
    auto& q = *m.sequences.at(sequence);
    for (std::size_t at = 0; at < hist.size(); at += CatchUp) {
        const std::size_t count = std::min<std::size_t>(CatchUp, hist.size() - at);
        CUDA_CHECK(cudaStreamSynchronize(q.stream));       // the steps of an earlier call are read by now
        for (std::size_t i = 0; i < count; ++i) q.host_steps[i] = {hist[at + i], first, 0, 0};
        CUDA_CHECK(cudaMemcpyAsync(q.steps, q.host_steps, count * sizeof(Step), cudaMemcpyHostToDevice, q.stream));
        for (std::size_t i = 0; i < count; ++i) m.context_kernels(q, q.steps + i, q.stream);
        q.feeding = true;
    }
    CUDA_CHECK(cudaGetLastError());
}

void BlockDrafter::launch(std::span<const Draft> drafts) {
    auto& m = *impl_;
    const auto place = [&](Control& to, const Draft& d) {
        to.hist = d.hist;
        to.first = d.first;
        to.anchor = d.anchor;
        std::memcpy(to.row, d.packed_row, kPackedRow);
    };
    std::size_t next = 0;
    for (auto& entry : m.batches) {
        auto& batch = *entry;
        const int count = int(std::min<std::size_t>(batch.lanes, drafts.size() - next));
        if (count < 2) break;
        m.settle(batch);                            // a draft nobody took still reads the blocks
        m.record_again(batch);
        const int size = count > 4 ? 2 : count > 2 ? 1 : 0, lanes = 2 << size;
        for (int g = 0; g < lanes; ++g) {
            const bool own = g < count;             // a lane without a sequence repeats the first one's draft
            const auto& d = drafts[next + (own ? g : 0)];
            auto& q = *m.sequences.at(d.sequence);
            if (own) {
                if (q.queued) m.settle(q);
                if (d.tail) std::memcpy(q.host->tail, d.tail, sizeof(q.host->tail));
                if (q.feeding) {                    // its context steps come first
                    CUDA_CHECK(cudaEventRecord(q.followed, q.stream));
                    CUDA_CHECK(cudaStreamWaitEvent(batch.q.stream, q.followed, 0));
                    q.feeding = false;
                }
                q.batch = &batch;
                q.lane = g;
                q.queued = true;
            }
            auto& to = batch.q.host[g];
            place(to, d);
            to.features = q.features;
            to.ring = q.ring;
            std::memcpy(to.tail, q.host->tail, sizeof(to.tail));
        }
        batch.lanes_run = lanes;
        batch.execs[size].launch(batch.q.stream);
        next += count;
    }
    for (; next < drafts.size(); ++next) {
        const auto& d = drafts[next];
        auto& q = *m.sequences.at(d.sequence);
        if (q.queued) m.settle(q);
        m.record_again(q);
        place(*q.host, d);              // the stream's last draft was waited for, and catch-up does not read this block
        if (d.tail) std::memcpy(q.host->tail, d.tail, sizeof(q.host->tail));
        q.exec.launch(q.stream);
        q.feeding = false;
        q.queued = true;
    }
}

void BlockDrafter::take(int sequence, std::uint32_t* result) {
    auto& q = *impl_->sequences.at(sequence);
    if (!q.queued) throw std::logic_error("no block draft is queued");
    impl_->settle(q);
    if (std::exchange(q.behind, false) && impl_->timed) {
        float begin = 0, end = 0;
        CUDA_CHECK(cudaEventElapsedTime(&begin, impl_->origin, q.placed));
        CUDA_CHECK(cudaEventElapsedTime(&end, impl_->origin, q.followed));
        impl_->times.add(begin, end);
    }
    std::memcpy(result, q.result, kResult * 4);
    q.queued = false;
}

std::span<const std::uint32_t> BlockDrafter::candidates(int sequence) const {
    const auto& q = *impl_->sequences.at(sequence);
    return impl_->s.table ? std::span<const std::uint32_t>(q.mark + 1, kTable) : std::span<const std::uint32_t>{};
}

draft_tree::Grown BlockDrafter::grown(int sequence, float temperature) const {
    const auto table = candidates(sequence);
    if (table.empty() || !(temperature > 0)) throw std::logic_error("this drafter leaves no candidates for a draft tree");
    return draft_tree::grow({table.data(), kGuesses}, temperature);
}

bool BlockDrafter::follows() const { return impl_->s.tokens.codes != nullptr; }

BlockDrafter::Mark BlockDrafter::draft_behind(int sequence, int first, int hist, std::span<const int> window,
                                       const std::int32_t* winners, cudaStream_t stream, std::uint32_t tree) {
    auto& m = *impl_;
    auto& q = *m.sequences.at(sequence);
    if (!follows() || window.empty() || window.size() > Rows || !winners)
        throw std::invalid_argument("this drafter cannot follow this window on the card");
    if (q.queued) m.settle(q);          // a draft nobody took still reads the block
    m.record_again(q);
    q.feeding = false;
    std::fill_n(q.result, Steps, ~0u);
    Licensed licensed{};
    licensed.round = ++q.round;
    std::copy(window.begin(), window.end(), licensed.token);
    licensed.width = int(window.size());
    licensed.tree = tree;
    licensed.hist = hist;
    licensed.first = first;
    licensed.bits = int(m.s.token_encoding);
    if (m.timed && !m.times_open) { CUDA_CHECK(cudaEventRecord(m.origin, stream)); m.times_open = true; }
    auto* features = const_cast<B*>(q.features);
    if (!tree) place_block<false><<<1, 128, 0, stream>>>(licensed, winners, m.s.tokens, q.host, features);
    else place_block<true><<<1, 128, 0, stream>>>(licensed, winners, m.s.tokens, q.host, features);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(q.placed, stream));
    CUDA_CHECK(cudaStreamWaitEvent(q.stream, q.placed, 0));
    q.exec.launch(q.stream);
    CUDA_CHECK(cudaEventRecord(q.followed, q.stream));
    q.queued = q.behind = true;
    return {q.mark, q.round};
}

void BlockDrafter::Mark::wait(cudaStream_t stream) const {
    void* at = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&at, word, 0));
    if (cuStreamWaitValue32(stream, reinterpret_cast<CUdeviceptr>(at), value, CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS)
        throw std::runtime_error("a stream cannot wait for the block draft");
}

std::int32_t BlockDrafter::early(int sequence, int k) const {
    auto& q = *impl_->sequences.at(sequence);
    if (!q.queued || !q.behind || k < 0 || k >= Steps) return -1;
    std::atomic_ref word(q.result[k]);
    for (unsigned spin = 1;; ++spin) {
        if (const auto id = std::int32_t(word.load(std::memory_order_acquire)); id >= 0) return id;
        if (spin % 4096 == 0 && cudaEventQuery(q.followed) != cudaErrorNotReady) return std::int32_t(word.load(std::memory_order_acquire));
    }
}

void BlockDrafter::set_tail(int sequence, const std::int32_t* tail) {
    auto& q = *impl_->sequences.at(sequence);
    if (q.queued) throw std::logic_error("a queued draft still reads the proposal tail");
    std::memcpy(q.host->tail, tail, sizeof(q.host->tail));
}

void BlockDrafter::cycle(std::span<const Draft> drafts, std::uint32_t* results) {
    launch(drafts);
    for (std::size_t i = 0; i < drafts.size(); ++i) take(drafts[i].sequence, results + i * kResult);
}

// ---- the head alone (draft_head.h) ----

struct DraftHead::Impl {
    DraftHeadSetup s;
    int base_rows = 0;
    std::vector<bool> known;                    // tokens of the base vocabulary
    std::vector<host::ProposalTail> tails;
    DeviceBuffer memory;
    PinnedHostBuffer staged;                    // [sequences][kContext]: the tokens on their way to the card
    ProxyRows base, own;
    std::int32_t* wanted = nullptr;             // [sequences][kContext]
    B* rotated = nullptr;
    Hidden queries{};
    float* scores = nullptr;
    Key* parts = nullptr;
    float2* sums = nullptr;

    static std::size_t layout(Impl& m, std::byte* memory, std::size_t base_rows, int sequences) {
        std::size_t at = 0;
        const auto take = [&](auto*& pointer, std::size_t count) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(memory + at);
            at = (at + count * sizeof(*pointer) + 255) / 256 * 256;
        };
        const std::size_t rows = sequences, padded = (rows + kScreenRows - 1) / kScreenRows * kScreenRows;
        proxy_rows(m.base, base_rows, take);
        proxy_rows(m.own, rows * kContext, take);
        take(m.wanted, rows * kContext);
        take(m.rotated, rows * H);
        take(m.queries.codes, padded / 8 * (H / 64) * 32);
        take(m.queries.scales, padded);
        take(m.queries.sums, padded);
        take(m.scores, rows * (base_rows + kContext));
        take(m.parts, rows * kMostChunks * kPicked);
        take(m.sums, rows * kMostChunks);
        return at;
    }
};

std::size_t DraftHead::required_bytes(std::size_t base_rows, int sequences) {
    Impl plan;
    return Impl::layout(plan, nullptr, base_rows, sequences);
}

DraftHead::DraftHead(const DraftHeadSetup& setup) : impl_(std::make_unique<Impl>()) {
    auto& m = *impl_;
    if (!setup.head.codes || !projects_mapped_rows(setup.encoding) || setup.head.tile_columns || setup.ids.empty() || setup.ids.size() % kChunkRows ||
        setup.ids.size() + kContext > kChunkRows * kMostChunks || setup.sequences < 1 || setup.sequences > kMostRows)
        throw std::invalid_argument("invalid draft head setup");
    m.s = setup;
    m.base_rows = int(setup.ids.size());
    const auto ids = ordered_base(setup.ids);
    if (ids.back() >= setup.vocabulary) throw std::invalid_argument("the draft head's base vocabulary has tokens the target lacks");
    m.known.resize(setup.vocabulary);
    for (int id : ids) m.known[id] = true;
    m.tails.assign(setup.sequences, host::ProposalTail(kContext));
    const auto device = Device::cuda(setup.device);
    m.memory = DeviceBuffer(device, required_bytes(ids.size(), setup.sequences));
    Impl::layout(m, static_cast<std::byte*>(m.memory.data()), ids.size(), setup.sequences);
    m.staged = PinnedHostBuffer(std::size_t(setup.sequences) * kContext * sizeof(std::int32_t));
    DeviceBuffer list(device, ids.size() * sizeof(std::int32_t));
    list.copy_from_host(ids.data(), list.size());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    with_head_bits(setup.encoding, [&]<int Bits>() {
        run(stream, m.base_rows / 16, 512, pack_proxy<Bits, false>, m.s.head, static_cast<const std::int32_t*>(list.data()), static_cast<const Control*>(nullptr), m.base);
    });
    // No sequence has context rows yet.
    std::vector<float> none(std::size_t(setup.sequences) * kContext, -1.0f);
    CUDA_CHECK(cudaMemcpyAsync(m.own.gains, none.data(), none.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(m.own.ids, 0xff, none.size() * sizeof(std::int32_t), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    m.s.ids = {};
}
DraftHead::~DraftHead() = default;

int DraftHead::rows() const { return impl_->base_rows; }
std::size_t DraftHead::device_bytes() const { return impl_->memory.size(); }
void DraftHead::reset(int sequence) { impl_->tails.at(sequence).reset(); }

void DraftHead::refresh(int sequence, std::span<const int> history, int pending, cudaStream_t stream) {
    auto& m = *impl_;
    auto& tail = m.tails.at(sequence);
    if (!tail.refresh(history, pending, m.known)) return;
    const std::size_t at = std::size_t(sequence) * kContext, bytes = kContext * sizeof(std::int32_t);
    auto* staged = static_cast<std::int32_t*>(m.staged.data()) + at;
    std::memcpy(staged, tail.table().data(), bytes);
    CUDA_CHECK(cudaMemcpyAsync(m.wanted + at, staged, bytes, cudaMemcpyHostToDevice, stream));
    const ProxyRows own{m.own.codes + at * (H / 64), m.own.gains + at, m.own.ids + at};
    with_head_bits(m.s.encoding, [&]<int Bits>() {
        pack_proxy<Bits, true><<<kContext / 16, 512, 0, stream>>>(m.s.head, m.wanted + at, static_cast<const Control*>(nullptr), own);
    });
    CUDA_CHECK(cudaGetLastError());
}

void DraftHead::propose(const void* hidden, std::span<const int> sequences, std::int32_t* winners, float* share, cudaStream_t stream) const {
    const auto& m = *impl_;
    const int rows = int(sequences.size()), all = m.base_rows + kContext, chunks = all / kChunkRows;
    if (rows < 1 || rows > m.s.sequences || std::ranges::any_of(sequences, [&](int s) { return s < 0 || s >= m.s.sequences; }))
        throw std::invalid_argument("invalid rows of a draft head");
    RowSequences of{};
    std::ranges::copy(sequences, of.of);
    const B* x = static_cast<const B*>(hidden);
    // The first kernel is launched as usual: only one of these may be followed early.
    if (m.s.head.signs) {
        rotate_rows<false><<<rows, 128, 0, stream>>>(x, m.s.head.signs, H, m.rotated);
        x = m.rotated;
        run(stream, rows, 256, quantise_hidden, x, kScreenRows, m.queries);
    } else {
        quantise_hidden<<<rows, 256, 0, stream>>>(x, kScreenRows, m.queries);
    }
    run(stream, m.base_rows / 64, 128, rows > 16 ? screen<4> : rows > 8 ? screen<2> : screen<1>, m.base, m.base_rows, m.own, m.queries, kScreenRows, 0, rows,
        m.scores, all);
    run(stream, dim3(kContext / 64, rows), 128, screen_context, m.own, m.base_rows, of, m.queries, m.scores, all);
    run(stream, dim3(rows, chunks), 256, best_of_chunk, m.scores, m.base_rows, all, kMostRows, m.parts, share ? m.sums : nullptr);
    with_head_bits(m.s.encoding, [&]<int Bits>() {
        run(stream, rows, 512, take_best<Bits>, m.parts, chunks, m.sums, x, m.s.head, m.base.ids, m.base_rows, m.own.ids, of, winners, share);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops
