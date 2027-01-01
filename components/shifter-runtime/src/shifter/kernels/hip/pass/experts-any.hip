// The routed and the shared experts of a narrow window for every packed format: SIQ3.00, SIQ3.50, SIQ4.25, SQ4, SQ5, SQ6 and SQ8 rows or
// 128-column tiles, read where the file's banks lie. The kernels of routed-gate-persist.cuh and row-scale/routed-down-persist.cuh stay for
// the formats they were written for; these take the others with the same arithmetic (row-scale/row-int8.cuh): one activation scale a row,
// INT8 dot products, one INT32 sum a row.
//
// Both kernels hand out units of rows as the waves become free. Routes are sorted by expert, and a unit reads an expert's rows once for all
// of its routes. A lane reads 32 consecutive columns of a row at a time, `quad_bits` bytes; every load of a unit is issued before the first
// is used. The gate/up kernel takes activations that `prepare_gate_rows` has rotated and quantised: they depend on the input alone, so that
// launch runs beside the router.
#include "shifter/kernels/hip/pass/pass.h"
#include "shifter/kernels/hip/pass/experts-any.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "shifter_quant/hip/hadamard.cuh"
#include "row-scale/prepare-v.cuh"
#include "row-scale/row-int8.cuh"
#include "shifter/kernels/hip/linear/pquant/packed_codes.cuh"

namespace shifter_native::ops::pass::any {
namespace {

using Bf = __hip_bfloat16;
using E = PackedRowEncoding;
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x4_any __attribute__((ext_vector_type(4), aligned(1)));      // the formats of 14 and 17 bytes a piece are not aligned
typedef unsigned u32_any __attribute__((aligned(1)));
typedef unsigned short u16_any __attribute__((aligned(1)));

constexpr int kWidth = 2048, kInner = 512, kMaxRoutes = 256, kWaves = 8, kBlocks = 96;
constexpr int kLaunches = 5;        // routed and shared, gate/up and down, and the dense rows: launches that may run beside each other count apart
__device__ unsigned g_ticket[kLaunches], g_done[kLaunches];

// 32 weights of one row.
template <E Code>
struct Piece {
    static constexpr int bytes = quad_bits(Code), words = (bytes + 3) / 4;
    unsigned w[words];
    unsigned short states;
    __device__ __forceinline__ void load(const std::uint8_t* at, const std::uint8_t* group) {
        if constexpr (bytes >= 16) {
            const u32x4 v = bytes % 4 ? u32x4(__builtin_nontemporal_load(reinterpret_cast<const u32x4_any*>(at)))
                                      : __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(at));
            w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        }
        if constexpr (bytes < 16) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) w[i] = __builtin_nontemporal_load(reinterpret_cast<const u32_any*>(at) + i);
            if constexpr (bytes == 14) w[3] = *reinterpret_cast<const u16_any*>(at + 12);
        } else if constexpr (bytes == 17) w[4] = at[16];
        else if constexpr (bytes == 20) w[4] = __builtin_nontemporal_load(reinterpret_cast<const unsigned*>(at + 16));
        else if constexpr (bytes == 24) {
            const uint2 v = *reinterpret_cast<const uint2*>(at + 16);
            w[4] = v.x; w[5] = v.y;
        } else if constexpr (bytes == 32) {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(at + 16));
            w[4] = v.x; w[5] = v.y; w[6] = v.z; w[7] = v.w;
        }
        if constexpr (grouped_encoding(Code)) states = *reinterpret_cast<const unsigned short*>(group);
    }
    __device__ __forceinline__ unsigned field(int quad) const {        // bits past the field are left in
        const int bit = quad * bytes, index = bit >> 5, shift = bit & 31;
        return shift + bytes <= 32 ? w[index] >> shift : __funnelshift_r(w[index], w[index + 1], shift);
    }
    // The 32 weights as signed bytes, four a word.
    __device__ __forceinline__ void decode(const unsigned* book, unsigned (&four)[8]) const {
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const unsigned f = field(q);
            if constexpr (Code == E::SQ8) four[q] = f;
            else if constexpr (Code == E::SIQ300 || Code == E::SIQ350) {
                constexpr int index_bits = magnitude_index_bits(Code), entries = 1 << index_bits;
                const unsigned magnitudes = book[f & (entries - 1)], negative = book[entries + ((f >> index_bits) & 15u)];
                // -m = ~m + 1 byte by byte; a negative zero must not carry into the next byte
                const unsigned flipped = magnitudes ^ negative;
                four[q] = ((flipped & 0x7f7f7f7fu) + (negative & 0x01010101u)) ^ (flipped & 0x80808080u);
            } else if constexpr (Code == E::SIQ425) {
                const auto* pairs = reinterpret_cast<const unsigned short*>(book);
                four[q] = pairs[f & 255u] | static_cast<unsigned>(pairs[256u + ((f >> 8) & 511u)]) << 16;
            } else {
                constexpr int bits = static_cast<int>(Code);
                const unsigned state = (states >> (2 * q)) & 3u;
                if constexpr (bits == 4) four[q] = packed::packed_group<4>(f, state);
                else four[q] = packed::packed_group_spread<bits>(f, state);
            }
            asm volatile("" : "+v"(four[q]));       // one after the other: interleaved, their intermediate values spill
        }
    }
};
static_assert(shifter_row_int8::kFitsInt32<kWidth, 128, 1>);

// A codebook in shared memory; behind the magnitudes the byte masks of the sixteen sign patterns.
template <E Code>
constexpr int kBookWords = Code == E::SIQ300 ? 256 + 16 : Code == E::SIQ350 ? 1024 + 16 : Code == E::SIQ425 ? 384 : 1;
template <E Code>
__device__ __forceinline__ void stage_book(const std::int8_t* first, const std::int8_t* second, unsigned* book) {
    if constexpr (Code == E::SIQ425) {
        for (int i = threadIdx.x; i < 384; i += blockDim.x)
            book[i] = i < 128 ? reinterpret_cast<const unsigned*>(first)[i] : reinterpret_cast<const unsigned*>(second)[i - 128];
    } else if constexpr (codebook_encoding(Code)) {
        constexpr int entries = 1 << magnitude_index_bits(Code);
        for (int i = threadIdx.x; i < entries; i += blockDim.x) book[i] = reinterpret_cast<const unsigned*>(first)[i];
        if (threadIdx.x < 16) book[entries + threadIdx.x] = ((threadIdx.x * 0x00204081u) & 0x01010101u) * 0xffu;
    }
}

// Rows of a wave's unit: decoded once for all of its tokens, 128 registers.
template <E Code, int V, int S>
struct Weights {
    unsigned four[V][S][8];
    __device__ __forceinline__ void take(const Piece<Code> (&piece)[V][S], const unsigned* book) {
        #pragma unroll
        for (int i = 0; i < V; ++i)
            #pragma unroll
            for (int s = 0; s < S; ++s) piece[i][s].decode(book, four[i][s]);
    }
};
__device__ __forceinline__ int dot4(unsigned weights, unsigned act, int sum) { return __dp4a(static_cast<int>(weights), static_cast<int>(act), sum); }

// Which 128 columns of a bank: rows as they are, or tiles of sixteen rows (tile_element of packed_codes.cuh).
__device__ __forceinline__ int column_block(bool tiled, int row, int block, int blocks) {
    return tiled ? (row & ~15) * blocks + block * 16 + (row & 15) : row * blocks + block;
}
template <E Code>
__device__ __forceinline__ void load_piece(Piece<Code>& piece, const Rows& bank, bool tiled, int row, int block, int blocks, int quarter) {
    const std::ptrdiff_t at = column_block(tiled, row, block, blocks);
    piece.load(bank.codes + at * (4 * Piece<Code>::bytes) + quarter * Piece<Code>::bytes, bank.groups + at * 8 + quarter * 2);
}

// The routes of a launch by expert, in shared memory. `one`: a shared expert, whose routes are the rows.
struct Runs {
    int expert[kMaxRoutes], start[kMaxRoutes + 1], count;
    unsigned char ok[kMaxRoutes];
};
__device__ __forceinline__ void find_runs(Runs& runs, bool one, const int* sorted, const int* offsets, int routes) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (one) {
        if (tid < routes) { runs.expert[tid] = 0; runs.ok[tid] = 1; }
        if (tid == 0) { runs.start[0] = 0; runs.start[1] = routes; runs.count = 1; }
        __syncthreads();
        return;
    }
    if (tid < kMaxRoutes) { runs.expert[tid] = -1; runs.ok[tid] = 0; }
    __syncthreads();
    const int lo = offsets[tid], hi = offsets[tid + 1];
    for (int r = max(lo, 0); r < min(hi, routes); ++r) runs.expert[r] = tid;
    if (tid < routes) {
        const int slot = sorted[tid];
        runs.ok[tid] = slot >= 0 && slot < routes;
    }
    __syncthreads();
    if (wave == 0) {
        int count = 0;
        #pragma unroll 1
        for (int chunk = 0; chunk * 32 < routes; ++chunk) {
            const int r = chunk * 32 + lane;
            const bool start = r < routes && (r == 0 || runs.expert[r] != runs.expert[r - 1]);
            const unsigned mask = __builtin_amdgcn_ballot_w32(start);
            if (start) runs.start[count + __builtin_popcount(mask & ((1u << lane) - 1u))] = r;
            count += __builtin_popcount(mask);
        }
        if (lane == 0) { runs.start[count] = routes; runs.count = count; }
    }
    __syncthreads();
}

// Units 0 .. total - 1 over the waves of the launch. The counters are zero between launches: the last block puts them back.
template <class Unit>
__device__ __forceinline__ void hand_out(int launch, int total, const Unit& serve) {
    const int lane = threadIdx.x & 31, waves = gridDim.x * kWaves;
    int unit = blockIdx.x * kWaves + (threadIdx.x >> 5);
    while (unit < total) {
        unsigned ticket = 0;        // asked for now, read when this unit is done
        if (lane == 0) ticket = __hip_atomic_fetch_add(&g_ticket[launch], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        serve(unit);
        unit = waves + static_cast<int>(__builtin_amdgcn_readfirstlane(ticket));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned done = __hip_atomic_fetch_add(&g_done[launch], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done == gridDim.x - 1) {
            __hip_atomic_store(&g_ticket[launch], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_done[launch], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// codes[row][2048], scales[row]: the signed H512 rotation of a BF16 row in INT8 under one scale. A block takes one row.
__global__ __launch_bounds__(128) void prepare_gate_rows(const Bf* input, const std::int8_t* signs, std::int8_t* codes, float* scales, R4dTail) {
    __shared__ float peaks[kWidth / 512];
    r4d_chain_wait();
    __syncthreads();
    const int row = blockIdx.x;
    shifter_gdn_out_a8::prepare_row<kWidth>(reinterpret_cast<const std::uint16_t*>(input) + std::ptrdiff_t(row) * kWidth, signs,
                                            codes + std::ptrdiff_t(row) * kWidth, scales + row, peaks, threadIdx.x >> 5, true);
    r4d_chain_done();
}

// The products of the gate/up kernel, rotated in place for the down kernel. A wave takes one row of 512.
__global__ __launch_bounds__(256) void rotate_products(Bf* rows, const std::int8_t* signs, int count, R4dTail) {
    r4d_chain_wait();
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row < count) {
        Bf* at = rows + std::ptrdiff_t(row) * kInner;
        float values[16];
        shifter_native::ops::detail::signed_h512_warp<512>([&](int col) { return __bfloat162float(at[col]); }, signs, values);
        #pragma unroll
        for (int i = 0; i < 16; ++i) at[i * 32 + lane] = __float2bfloat16_rn(values[i]);
    }
    r4d_chain_done();
}

__device__ __forceinline__ Bf rounded_swiglu(Bf gate, Bf up) {       // as routed-gate-persist.cuh
    const float g = __bfloat162float(gate);
    return __float2bfloat16_rn((g / (1.f + expf(-g))) * __bfloat162float(up));
}

// products[route][512] = silu(gate) * up. A unit is half as many rows of each matrix as it holds; a lane covers 64 of the 2,048 columns.
constexpr int kGateRows = 8;
template <E Code>
__global__ __launch_bounds__(32 * kWaves) void gate_up(const std::int8_t* codes, const float* act_scales, Banks banks, const std::int8_t* first,
                                                       const std::int8_t* second, const int* sorted, const int* offsets, Bf* products,
                                                       int routes, int launch, R4dTail) {
    constexpr int V = kGateRows, kSteps = 2, kPairLane = 4;
    __shared__ alignas(16) unsigned book[kBookWords<Code>];
    __shared__ Runs runs;
    stage_book<Code>(first, second, book);
    r4d_chain_wait();
    __syncthreads();
    const bool one = !banks.codes, tiled = banks.tiled;
    find_runs(runs, one, sorted, offsets, routes);
    const int lane = threadIdx.x & 31, quarter = lane & 3, groups = __builtin_amdgcn_readfirstlane(runs.count);
    hand_out(launch, groups * (kInner / (V / 2)), [&](int unit) {
        const int b = unit / groups, g = unit - b * groups, row0 = b * (V / 2);
        const int begin = __builtin_amdgcn_readfirstlane(runs.start[g]), end = __builtin_amdgcn_readfirstlane(runs.start[g + 1]);
        const int expert = __builtin_amdgcn_readfirstlane(runs.expert[begin]);
        if (expert < 0) {
            if (lane < V / 2) for (int r = begin; r < end; ++r) products[std::ptrdiff_t(r) * kInner + row0 + lane] = __float2bfloat16_rn(0.f);
            return;
        }
        Rows bank[2];
        if (one) { bank[0] = banks.one[0]; bank[1] = banks.one[1]; }
        else {
            bank[0] = {banks.codes[expert], banks.groups ? banks.groups[expert] : nullptr, banks.scales[expert]};
            bank[1] = {bank[0].codes + std::ptrdiff_t(kInner) * 16 * 4 * Piece<Code>::bytes, bank[0].groups + kInner * 16 * 8, static_cast<const Bf*>(bank[0].scales) + kInner};
        }
        Piece<Code> w[V][kSteps];
        #pragma unroll
        for (int i = 0; i < V; ++i)
            #pragma unroll
            for (int s = 0; s < kSteps; ++s) load_piece(w[i][s], bank[i & 1], tiled, row0 + i / 2, (lane >> 2) + 8 * s, 16, quarter);
        Weights<Code, V, kSteps> weights;
        weights.take(w, book);
        // The value this lane holds after the reduce-scatter: even ones are gate rows, odd ones the up rows beside them.
        const int mine = lane / (32 / V), row = row0 + mine / 2;
        const float scale = __bfloat162float(static_cast<const Bf*>(mine & 1 ? bank[1].scales : bank[0].scales)[row]);
        #pragma unroll 1
        for (int r = begin; r < end; ++r) {
            if (!runs.ok[r]) {
                if (lane < V / 2) products[std::ptrdiff_t(r) * kInner + row0 + lane] = __float2bfloat16_rn(0.f);
                continue;
            }
            const int token = one ? r : sorted[r] / kPaths;
            const float act_scale = act_scales[token];
            int sum[V] = {};
            #pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const auto* x = reinterpret_cast<const u32x4*>(codes + std::ptrdiff_t(token) * kWidth + ((lane >> 2) + 8 * s) * 128 + quarter * 32);
                const u32x4 x0 = x[0], x1 = x[1];
                const unsigned act[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int i = 0; i < V; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sum[i] = dot4(weights.four[i][s][j], act[j], sum[i]);
            }
            shifter_row_int8::scatter_steps<V, V, 16>(sum, lane);
            const Bf value = __float2bfloat16_rn(shifter_row_int8::scaled_dot(sum[0], act_scale, scale));
            const Bf other = __float2bfloat16_rn(r4d_xor_lane<kPairLane>(__bfloat162float(value)));
            if (!(lane & (2 * kPairLane - 1))) products[std::ptrdiff_t(r) * kInner + row] = rounded_swiglu(value, other);
        }
    });
    r4d_chain_done();
}

// output[route][2048] from rotated products: down_sq4_xm for any format.
template <E Code>
__global__ __launch_bounds__(32 * kWaves) void down(const Bf* products, Banks banks, const std::int8_t* first, const std::int8_t* second,
                                                    const int* sorted, const int* offsets, Bf* output, int routes, int launch, R4dTail) {
    constexpr int kUnitRows = 32;
    __shared__ alignas(16) unsigned book[kBookWords<Code>];
    __shared__ Runs runs;
    stage_book<Code>(first, second, book);
    r4d_chain_wait();
    __syncthreads();
    const bool one = !banks.codes, tiled = banks.tiled;
    find_runs(runs, one, sorted, offsets, routes);
    const int lane = threadIdx.x & 31, slice = lane & 15, half = lane >> 4, groups = __builtin_amdgcn_readfirstlane(runs.count);
    hand_out(launch, groups * (kWidth / kUnitRows), [&](int unit) {
        const int b = unit / groups, g = unit - b * groups, base = b * kUnitRows;
        const int begin = __builtin_amdgcn_readfirstlane(runs.start[g]), end = __builtin_amdgcn_readfirstlane(runs.start[g + 1]);
        const int expert = __builtin_amdgcn_readfirstlane(runs.expert[begin]);
        if (expert < 0) {
            for (int r = begin; r < end; ++r) output[std::ptrdiff_t(r) * kWidth + base + lane] = __float2bfloat16_rn(0.f);
            return;
        }
        const Rows bank = one ? banks.one[0] : Rows{banks.codes[expert], banks.groups ? banks.groups[expert] : nullptr, banks.scales[expert]};
        Piece<Code> w[16][1];
        #pragma unroll
        for (int i = 0; i < 16; ++i) load_piece(w[i][0], bank, tiled, base + 2 * i + half, slice >> 2, 4, slice & 3);
        Weights<Code, 16, 1> weights;
        weights.take(w, book);
        const int mine = base + 2 * static_cast<int>(red16_row(slice)) + half;
        const float scale = __bfloat162float(static_cast<const Bf*>(bank.scales)[mine]);
        #pragma unroll 1
        for (int r = begin; r < end; ++r) {
            if (!runs.ok[r]) {
                output[std::ptrdiff_t(r) * kWidth + base + lane] = __float2bfloat16_rn(0.f);
                continue;
            }
            const u32x4* x = reinterpret_cast<const u32x4*>(products + std::ptrdiff_t(r) * kInner + slice * 32);
            const u32x4 x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
            const unsigned raw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
            const shifter_row_int8::RowCodes act = shifter_row_int8::quantise_bf16_row(raw);
            int c[16] = {};
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) c[i] = dot4(weights.four[i][0][j], act.act[j], c[i]);
            const int total = shifter_row_int8::red16_half(c, slice);
            output[std::ptrdiff_t(r) * kWidth + mine] = __float2bfloat16_rn(shifter_row_int8::scaled_dot(total, act.scale, scale));
        }
    });
    r4d_chain_done();
}

// outputs[m][token][...] = rows of matrix m times every token's row of 2,048: gate/up without the product. The matrices follow each other.
template <E Code>
__global__ __launch_bounds__(32 * kWaves) void dense(const std::int8_t* codes, const float* act_scales, Dense w, int tokens, R4dTail) {
    constexpr int V = kGateRows, kSteps = 2;
    static_assert(!codebook_encoding(Code));
    r4d_chain_wait();
    __syncthreads();
    const int lane = threadIdx.x & 31, quarter = lane & 3;
    int total = 0;
    #pragma unroll
    for (int m = 0; m < kDense; ++m) total += w.rows[m] / V;
    hand_out(4, total, [&](int unit) {
        int m = 0, row0 = unit * V;
        while (row0 >= w.rows[m]) row0 -= w.rows[m++];
        const int mine = row0 + lane / (32 / V);
        const Rows bank = w.bank[m];
        Piece<Code> piece[V][kSteps];
        #pragma unroll
        for (int i = 0; i < V; ++i)
            #pragma unroll
            for (int s = 0; s < kSteps; ++s) load_piece(piece[i][s], bank, false, row0 + i, (lane >> 2) + 8 * s, 16, quarter);
        Weights<Code, V, kSteps> weights;
        weights.take(piece, nullptr);
        const float scale = __bfloat162float(static_cast<const Bf*>(bank.scales)[mine]);
        #pragma unroll 1
        for (int t = 0; t < tokens; ++t) {
            const float act_scale = act_scales[t];
            int sum[V] = {};
            #pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const auto* x = reinterpret_cast<const u32x4*>(codes + std::ptrdiff_t(t) * kWidth + ((lane >> 2) + 8 * s) * 128 + quarter * 32);
                const u32x4 x0 = x[0], x1 = x[1];
                const unsigned act[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int i = 0; i < V; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sum[i] = dot4(weights.four[i][s][j], act[j], sum[i]);
            }
            shifter_row_int8::scatter_steps<V, V, 16>(sum, lane);
            if (!(lane & (32 / V - 1)))
                static_cast<Bf*>(w.output[m])[std::ptrdiff_t(t) * w.stride[m] + mine] = __float2bfloat16_rn(shifter_row_int8::scaled_dot(sum[0], act_scale, scale));
        }
    });
    r4d_chain_done();
}

// ---- Rows computed in floating point: SQ9 codes and plain BF16 values, times BF16 activations (rotated ones for SQ9).
template <E Code>
struct FloatPiece {         // 32 columns of a row
    static constexpr int words = Code == E::BF16 ? 16 : 9;
    unsigned w[words];
    __device__ __forceinline__ void load(const std::uint8_t* at) {
        #pragma unroll
        for (int i = 0; i < words / 4; ++i) {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_any*>(at) + i);
            w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w;
        }
        if constexpr (words == 9) w[8] = __builtin_nontemporal_load(reinterpret_cast<const unsigned*>(at) + 8);
    }
    // Columns 2 p and 2 p + 1 as two BF16 values; every 9-bit code is exact in BF16.
    __device__ __forceinline__ unsigned pair(int p) const {
        if constexpr (Code == E::BF16) return w[p];
        else {
            const int bit = 18 * p, index = bit >> 5, shift = bit & 31;
            const unsigned two = shift > 14 ? __funnelshift_r(w[index], w[index + 1], shift) : w[index] >> shift;
            const float low = static_cast<float>(static_cast<int>(two << 23) >> 23), high = static_cast<float>(static_cast<int>(two << 14) >> 23);
            return __float_as_uint(low) >> 16 | (__float_as_uint(high) & 0xffff0000u);
        }
    }
};
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float dot2(unsigned a, unsigned b, float sum) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), sum, false);
}
// shifter_row_int8::scatter_steps in FP32. The order of a value's additions follows from the lanes alone, so its bits do not depend on N.
template <int N, int Count, int D>
__device__ __forceinline__ void scatter_float(float (&cur)[N], int lane) {
    if constexpr (D >= 1) {
        if constexpr (Count > 1) {
            const bool upper = lane & D;
            #pragma unroll
            for (int i = 0; i < Count / 2; ++i) {
                const float send = upper ? cur[i] : cur[i + Count / 2], keep = upper ? cur[i + Count / 2] : cur[i];
                cur[i] = keep + r4d_xor_lane<D>(send);
            }
            scatter_float<N, Count / 2, D / 2>(cur, lane);
        } else {
            cur[0] += r4d_xor_lane<D>(cur[0]);
            scatter_float<N, 1, D / 2>(cur, lane);
        }
    }
}
// Rows a wave (K = 512: a half wave) holds at once, so that weights and sums fit its registers.
template <E Code, int K, int T>
constexpr int kFloatRows = (K == 4096 ? 4 : 8) / (Code == E::BF16 && K >= 2048 ? 2 : 1) / (T < 16 ? 1 : Code == E::SQ9 && K == 4096 ? 4 : 2);

// outputs[m][token][row] = rows of matrix m times the token's K activations. T: tokens the sums have room for.
template <E Code, int K, int T>
__global__ __launch_bounds__(32 * kWaves) void float_dense(const std::uint8_t* activations, Dense w, int tokens, R4dTail) {
    constexpr int L = K == 512 ? 16 : 32, S = K / (32 * L), V = kFloatRows<Code, K, T>, N = V * T, kUnit = V * (32 / L), B = 4 * FloatPiece<Code>::words;
    r4d_chain_wait();
    __syncthreads();
    const int lane = threadIdx.x & 31, column = lane & (L - 1), half = lane / L;
    int total = 0;
    #pragma unroll
    for (int m = 0; m < kDense; ++m) total += w.rows[m] / kUnit;
    hand_out(4, total, [&](int unit) {
        int m = 0, row0 = unit * kUnit;
        while (row0 >= w.rows[m]) row0 -= w.rows[m++];
        const Rows bank = w.bank[m];
        row0 += half * V;
        FloatPiece<Code> piece[V][S];
        #pragma unroll
        for (int v = 0; v < V; ++v)
            #pragma unroll
            for (int s = 0; s < S; ++s) piece[v][s].load(bank.codes + (std::ptrdiff_t(row0 + v) * (K / 32) + s * L + column) * B);
        float sum[N] = {};
        #pragma unroll
        for (int s = 0; s < S; ++s)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                u32x4 x[T];
                #pragma unroll
                for (int t = 0; t < T; ++t)
                    x[t] = *reinterpret_cast<const u32x4*>(activations + (std::ptrdiff_t(t < tokens ? t : 0) * K + (s * L + column) * 32 + q * 8) * 2);
                #pragma unroll
                for (int v = 0; v < V; ++v)
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const unsigned weight = piece[v][s].pair(4 * q + p);
                        #pragma unroll
                        for (int t = 0; t < T; ++t) sum[v * T + t] = dot2(weight, x[t][p], sum[v * T + t]);
                    }
            }
        scatter_float<N, N, L / 2>(sum, lane);
        constexpr int Own = N > L ? N / L : 1, Copies = N < L ? L / N : 1;
        if (column % Copies) return;
        #pragma unroll
        for (int j = 0; j < Own; ++j) {
            const int at = column / Copies * Own + j, t = at % T, row = row0 + at / T;
            if (t >= tokens) continue;
            const float scale = bank.scales ? __bfloat162float(static_cast<const Bf*>(bank.scales)[row]) : 1.f;
            static_cast<Bf*>(w.output[m])[std::ptrdiff_t(t) * w.stride[m] + row] = __float2bfloat16_rn(sum[j] * scale);
        }
    });
    r4d_chain_done();
}

// rotated[row][columns]: the signed H512 rotation of BF16 rows in BF16. A wave takes 512 columns.
__global__ __launch_bounds__(32) void rotate_rows(const Bf* input, const std::int8_t* signs, Bf* rotated, int columns, R4dTail) {
    r4d_chain_wait();
    const int lane = threadIdx.x, base = blockIdx.x * 512;
    const std::ptrdiff_t at = std::ptrdiff_t(blockIdx.y) * columns + base;
    float values[16];
    shifter_native::ops::detail::signed_h512_warp<512>([&](int col) { return __bfloat162float(input[at + col]); }, signs + base, values);
    #pragma unroll
    for (int i = 0; i < 16; ++i) rotated[at + i * 32 + lane] = __float2bfloat16_rn(values[i]);
    r4d_chain_done();
}

template <class Launch>
int by_format(E code, const Launch& launch) {
    switch (code) {
    case E::SIQ300: return launch.template operator()<E::SIQ300>();
    case E::SIQ350: return launch.template operator()<E::SIQ350>();
    case E::SIQ425: return launch.template operator()<E::SIQ425>();
    case E::SQ4: return launch.template operator()<E::SQ4>();
    case E::SQ5: return launch.template operator()<E::SQ5>();
    case E::SQ6: return launch.template operator()<E::SQ6>();
    case E::SQ8: return launch.template operator()<E::SQ8>();
    default: return RAD_E_SHAPE;
    }
}

} // namespace

bool supports(E code) { return codebook_encoding(code) || grouped_encoding(code) || code == E::SQ8; }

int emit_prepare(hipStream_t stream, const void* input, const std::int8_t* signs, std::int8_t* codes, float* scales, int rows) {
    return R4D_EMIT(stream, prepare_gate_rows, dim3(rows), dim3(128), 0, static_cast<const Bf*>(input), signs, codes, scales);
}
int emit_rotate(hipStream_t stream, void* products, const std::int8_t* signs, int count) {
    return R4D_EMIT(stream, rotate_products, dim3((count + 7) / 8), dim3(256), 0, static_cast<Bf*>(products), signs, count);
}
int emit_gate_up(hipStream_t stream, E code, const std::int8_t* codes, const float* scales, const Banks& banks, const std::int8_t* first,
                 const std::int8_t* second, const int* sorted, const int* offsets, void* products, int routes) {
    if (routes > kMaxRoutes) return RAD_E_SHAPE;
    return by_format(code, [&]<E Code>() {
        return R4D_EMIT(stream, gate_up<Code>, dim3(kBlocks), dim3(32 * kWaves), 0, codes, scales, banks, first, second, sorted, offsets,
                        static_cast<Bf*>(products), routes, banks.codes ? 0 : 1);
    });
}
int emit_dense(hipStream_t stream, E code, const std::int8_t* codes, const float* scales, const Dense& weights, int tokens) {
    return by_format(code, [&]<E Code>() {
        if constexpr (codebook_encoding(Code)) return int(RAD_E_SHAPE);
        else return R4D_EMIT(stream, dense<Code>, dim3(kBlocks), dim3(32 * kWaves), 0, codes, scales, weights, tokens);
    });
}
int emit_rotate_rows(hipStream_t stream, const void* input, const std::int8_t* signs, void* rotated, int columns, int rows) {
    return R4D_EMIT(stream, rotate_rows, dim3(columns / 512, rows), dim3(32), 0, static_cast<const Bf*>(input), signs, static_cast<Bf*>(rotated), columns);
}
int emit_float_dense(hipStream_t stream, E code, const void* activations, int columns, const Dense& weights, int tokens) {
    const auto launch = [&]<E Code, int K, int T>() {
        return R4D_EMIT(stream, (float_dense<Code, K, T>), dim3(kBlocks), dim3(32 * kWaves), 0, static_cast<const std::uint8_t*>(activations), weights, tokens);
    };
    const auto widths = [&]<E Code, int K>() {
        return tokens == 1 ? launch.template operator()<Code, K, 1>() : tokens <= 4 ? launch.template operator()<Code, K, 4>()
             : tokens <= 8 ? launch.template operator()<Code, K, 8>() : launch.template operator()<Code, K, 16>();
    };
    const auto shapes = [&]<E Code>() {
        return columns == 512 ? widths.template operator()<Code, 512>() : columns == 2048 ? widths.template operator()<Code, 2048>()
             : columns == 4096 ? widths.template operator()<Code, 4096>() : int(RAD_E_SHAPE);
    };
    if (tokens < 1 || tokens > 16) return RAD_E_SHAPE;
    return code == E::SQ9 ? shapes.template operator()<E::SQ9>() : code == E::BF16 ? shapes.template operator()<E::BF16>() : int(RAD_E_SHAPE);
}
int emit_down(hipStream_t stream, E code, const void* products, const Banks& banks, const std::int8_t* first, const std::int8_t* second,
              const int* sorted, const int* offsets, void* output, int routes) {
    if (routes > kMaxRoutes) return RAD_E_SHAPE;
    return by_format(code, [&]<E Code>() {
        return R4D_EMIT(stream, down<Code>, dim3(kBlocks), dim3(32 * kWaves), 0, static_cast<const Bf*>(products), banks, first, second, sorted,
                        offsets, static_cast<Bf*>(output), routes, banks.codes ? 2 : 3);
    });
}

} // namespace shifter_native::ops::pass::any
