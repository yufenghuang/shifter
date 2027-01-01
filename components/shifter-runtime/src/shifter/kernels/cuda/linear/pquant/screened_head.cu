// The copy and its scoring pass follow Basalt's two-stage verification head (src/kernels/cuda/mx_vhead.cu, head_proxy.cuh;
// MIT, see THIRD_PARTY_NOTICES), refitted here from packed rows of any encoding as M5N does for its SQ5 head.
#include "shifter/kernels/cuda/linear/pquant/screened_head.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

namespace shifter_native::ops {
namespace {
using B = __nv_bfloat16;
constexpr int H = ScreenedHead::kWidth, Columns = ScreenedHead::kColumns, Groups = H / 32, Units = H / 128, Tile = 16;
constexpr int Warps = 4, UnitsPerWarp = Units / Warps, GroupsPerWarp = UnitsPerWarp * 4, Bins = 1024, Maxima = 2048;
constexpr int Span = 128, Scales = H / Span;                                              // weights a scale, scales a row
constexpr int CodeQuads = GroupsPerWarp / 8, ScaleQuads = GroupsPerWarp * 32 / Span / 4;  // 16-byte loads of a lane for one tile
constexpr float BinsPerLogit = 8.0f;

struct Scratch {
    unsigned histogram[Columns][Bins];
    float threshold[Columns];
    unsigned finished;
    int listed;
};
__device__ __forceinline__ float low() { return __int_as_float(0xff800000); }

// ---- fit ----

// The sign of a weight stands for plus or minus the root mean square of its group: two levels one step apart.
__device__ __forceinline__ float step_of(const float (&w)[Span]) {
    float square = 0;
    for (float v : w) square += v * v;
    return 2.0f * sqrtf(square / Span);
}
// One thread for every scale. Tile layout: warp, lane, words of two groups of 32 columns, one bit for each of the four tensor-core operands.
__global__ void fit_rows(const B* values, int first, int count, unsigned* codes, __half* scales) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * Scales) return;
    const int row = first + i / Scales, place = i % Scales;
    float w[Span];
    for (int k = 0; k < Span; ++k) w[k] = __bfloat162float(values[std::int64_t(i) * Span + k]);
    const __half scale = __float2half(step_of(w));
    const std::int64_t part = std::int64_t(row / Tile) * Warps + place * (Span / 32) / GroupsPerWarp;
    const int g = row % 8, half_tile = row % Tile / 8;
    for (int s = 0; s < Span / 32; ++s) {
        const int at = (place * (Span / 32) + s) % GroupsPerWarp, to = at / 2;
        for (int t = 0; t < 4; ++t) {
            unsigned word = 0;
            for (int half = 0; half < 2; ++half)
                for (int b = 0; b < 4; ++b)
                    word |= unsigned(w[32 * s + 16 * half + 4 * t + b] >= 0) << (8 * b + 2 * half + half_tile + at % 2 * 4);
            atomicOr(codes + ((part * CodeQuads + to / 4) * 32 + g * 4 + t) * 4 + to % 4, word);
        }
    }
    const int own = place % (GroupsPerWarp * 32 / Span);
    scales[(((part * ScaleQuads + own / 4) * 8 + g) * 4 + own % 4) * 2 + half_tile] = scale;
}

// ---- activation ----

// A block for every column, eight values a thread: BF16 for the packed rows; INT8 with one scale a column for the copy, and for every 32 values
// that scale with the offset of the codes' zero point, as the scoring pass takes them.
__global__ __launch_bounds__(256) void prepare_input(const float* input, B* rounded, std::int8_t* codes, float2* parts) {
    constexpr int Each = 8, Lanes = 32 / Each;
    __shared__ float peaks[8];
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();
    const int at = threadIdx.x * Each, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const std::int64_t place = std::int64_t(blockIdx.x) * H + at;
    float value[Each], peak = 0;
#pragma unroll
    for (int i = 0; i < Each; ++i) {
        value[i] = input[place + i];
        rounded[place + i] = __float2bfloat16_rn(value[i]);
        peak = fmaxf(peak, fabsf(value[i]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, o));
    if (!lane) peaks[warp] = peak;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
    const float scale = peak > 0 ? peak * (1.0f / 127.0f) : 1.0f, inverse = 1.0f / scale;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < Each; ++i) {
        const int q = max(-127, min(127, __float2int_rn(value[i] * inverse)));
        codes[place + i] = std::int8_t(q);
        sum += q;
    }
#pragma unroll
    for (int o = Lanes / 2; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if (!(threadIdx.x % Lanes)) parts[blockIdx.x * Groups + at / 32] = make_float2(scale, -0.5f * scale * float(sum));
}

// ---- scores ----

__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void count_maximum(float& best, int columns, Scratch* scratch) {
#pragma unroll
    for (int o = 8; o; o >>= 1) best = fmaxf(best, __shfl_xor_sync(~0u, best, o));
    const int column = threadIdx.x / 16;
    if (!(threadIdx.x & 15) && column < columns && best > low())
        atomicAdd(&scratch->histogram[column][min(Bins - 1, max(0, int(floorf(best * BinsPerLogit)) + Bins / 2))], 1u);
    best = low();
}
// Persistent blocks of four warps, 16 rows a tile. The next tile's weights are on their way while the current one is scored, and the first
// tile's while the kernel in front still runs. The last block turns the maxima of disjoint row groups into every column's threshold.
__global__ __launch_bounds__(Warps * 32) void score_rows(const uint4* codes, const uint4* scales, const std::int8_t* x, const float2* parts,
                                                          B* out, int rows, int columns, int keep, float margin, Scratch* scratch) {
    __shared__ float4 factors[Groups][4];
    __shared__ float partial[Warps][16][9];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4, tiles = rows / Tile;
    int tile = blockIdx.x;
    constexpr unsigned Mask = 0x01010101u;
    uint4 w[CodeQuads], s[ScaleQuads];
    const auto load = [&](int from, uint4 (&words)[CodeQuads], uint4 (&steps)[ScaleQuads]) {
        const std::int64_t part = std::int64_t(from) * Warps + warp;
#pragma unroll
        for (int j = 0; j < CodeQuads; ++j) words[j] = __ldcs(codes + (part * CodeQuads + j) * 32 + lane);
#pragma unroll
        for (int j = 0; j < ScaleQuads; ++j) steps[j] = __ldcs(scales + (part * ScaleQuads + j) * 8 + g);
    };
    if (tile < tiles) load(tile, w, s);
    if (!tid) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    for (int i = tid; i < Groups * Columns; i += Warps * 32) {
        const int group = i / 8, column = i % 8;
        const float2 part = column < columns ? parts[column * Groups + group] : make_float2(0, 0);
        auto* to = reinterpret_cast<float*>(&factors[group][column / 2]);
        to[column % 2] = part.x;
        to[2 + column % 2] = part.y;
    }
    unsigned b[GroupsPerWarp][2];
#pragma unroll
    for (int j = 0; j < GroupsPerWarp; ++j) {
        const auto* from = reinterpret_cast<const unsigned*>(x + std::int64_t(g < columns ? g : 0) * H + (warp * GroupsPerWarp + j) * 32);
        b[j][0] = from[t];
        b[j][1] = from[4 + t];
    }
    __syncthreads();
    const int row = tid % 16, column = tid / 16, chunk = max(1, tiles / Maxima);
    int seen = 0;
    float best = low();
    for (; tile < tiles; tile += gridDim.x) {
        const int next = tile + gridDim.x;
        uint4 nw[CodeQuads], ns[ScaleQuads];
        if (next < tiles) load(next, nw, ns);
        float sum[4]{};
#pragma unroll
        for (int j = 0; j < UnitsPerWarp; ++j) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int at = j * 4 + k, own = at * 32 / Span;
                const unsigned word = reinterpret_cast<const unsigned*>(w)[at / 2] >> at % 2 * 4;
                const unsigned a[4] = {word & Mask, word >> 1 & Mask, word >> 2 & Mask, word >> 3 & Mask};
                int c[4];
                mma_s8(c, a, b[at][0], b[at][1]);
                const float4 f = factors[warp * GroupsPerWarp + at][t];
                const float2 step = __half22float2(reinterpret_cast<const __half2*>(s)[own]);
                sum[0] += step.x * fmaf(f.x, float(c[0]), f.z);
                sum[1] += step.x * fmaf(f.y, float(c[1]), f.w);
                sum[2] += step.y * fmaf(f.x, float(c[2]), f.z);
                sum[3] += step.y * fmaf(f.y, float(c[3]), f.w);
            }
        }
        partial[warp][g][2 * t] = sum[0];
        partial[warp][g][2 * t + 1] = sum[1];
        partial[warp][g + 8][2 * t] = sum[2];
        partial[warp][g + 8][2 * t + 1] = sum[3];
        __syncthreads();
        if (column < columns) {
            float v = partial[0][row][column];
#pragma unroll
            for (int o = 1; o < Warps; ++o) v += partial[o][row][column];
            out[std::int64_t(column) * rows + tile * Tile + row] = __float2bfloat16_rn(v);
            best = fmaxf(best, v);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CodeQuads; ++j) w[j] = nw[j];
#pragma unroll
        for (int j = 0; j < ScaleQuads; ++j) s[j] = ns[j];
        if (++seen == chunk) { count_maximum(best, columns, scratch); seen = 0; }
    }
    if (seen) count_maximum(best, columns, scratch);
    __syncthreads();
    if (!tid) {
        __threadfence();
        last = atomicInc(&scratch->finished, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (!tid) scratch->listed = 0;
    for (int c = warp; c < columns; c += Warps) {
        // From the highest bin down: the bin that holds the keep-th maximum.
        int above = 0, bin = -1;
#pragma unroll 1
        for (int from = Bins - 32; from >= 0; from -= 32) {
            const unsigned mine = __ldcg(&scratch->histogram[c][from + lane]);
            scratch->histogram[c][from + lane] = 0;
            unsigned higher = mine;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned other = __shfl_down_sync(~0u, higher, o);
                if (lane + o < 32) higher += other;
            }
            const unsigned enough = __ballot_sync(~0u, above + higher >= unsigned(keep));
            if (bin < 0 && enough) bin = from + 31 - __clz(int(enough));
            above += int(__shfl_sync(~0u, higher, 0));
        }
        if (!lane) scratch->threshold[c] = bin > 0 ? float(bin - Bins / 2) / BinsPerLogit - margin : low();
    }
}

// The rows that any column wants scored again. A score that is not a number counts as wanted.
__global__ void list_rows(const B* scores, int rows, int columns, Scratch* scratch, std::int32_t* list) {
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) * 8, lane = threadIdx.x % 32;
    unsigned wanted = 0;
    if (first < rows)
#pragma unroll 1
        for (int c = 0; c < columns; ++c) {
            const float threshold = scratch->threshold[c];
            const uint4 v = *reinterpret_cast<const uint4*>(scores + std::int64_t(c) * rows + first);
            const unsigned words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(__uint_as_float(words[i / 2] >> i % 2 * 16 << 16) < threshold)) wanted |= 1u << i;
        }
    const int mine = __popc(wanted);
    int sum = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int before = __shfl_up_sync(~0u, sum, o);
        if (lane >= o) sum += before;
    }
    int at = 0;
    if (lane == 31 && sum) at = atomicAdd(&scratch->listed, sum);
    at = __shfl_sync(~0u, at, 31) + sum - mine;
    for (; wanted; wanted &= wanted - 1) list[at++] = first + __ffs(int(wanted)) - 1;
}

// A warp for a column: the first best row of each of the two score sets.
__global__ void audit_rows(const B* exact, const B* screened, int rows, const Scratch* scratch, std::uint64_t* audit) {
    const int column = blockIdx.x, lane = threadIdx.x;
    float best[2] = {low(), low()};
    int at[2] = {rows, rows};
    for (int r = lane; r < rows; r += 32)
        for (int i = 0; i < 2; ++i) {
            const float v = __bfloat162float((i ? screened : exact)[std::int64_t(column) * rows + r]);
            if (v > best[i]) { best[i] = v; at[i] = r; }
        }
    for (int o = 16; o; o >>= 1)
        for (int i = 0; i < 2; ++i) {
            const float v = __shfl_xor_sync(~0u, best[i], o);
            const int r = __shfl_xor_sync(~0u, at[i], o);
            if (v > best[i] || (v == best[i] && r < at[i])) { best[i] = v; at[i] = r; }
        }
    if (lane) return;
    const bool listed = !(__bfloat162float(screened[std::int64_t(column) * rows + at[0]]) != best[0]);
    atomicAdd(reinterpret_cast<unsigned long long*>(audit), 1ull);
    if (listed) atomicAdd(reinterpret_cast<unsigned long long*>(audit) + 1, 1ull);
    if (at[0] == at[1]) atomicAdd(reinterpret_cast<unsigned long long*>(audit) + 2, 1ull);
    if (!column) {
        atomicAdd(reinterpret_cast<unsigned long long*>(audit) + 3, static_cast<unsigned long long>(scratch->listed));
        atomicAdd(reinterpret_cast<unsigned long long*>(audit) + 4, 1ull);
    }
}
int score_blocks(int tiles) {
    int device = 0, processors = 1, each = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, score_rows, Warps * 32, 0);
    return std::min(tiles, std::max(1, processors) * std::max(1, each));
}
std::size_t code_bytes_of(const ScreenedHead& h) { return std::size_t(h.rows) * (H / 8); }
} // namespace

std::size_t ScreenedHead::scratch_bytes(std::size_t rows) { return sizeof(Scratch) + rows * sizeof(std::int32_t); }
const std::int32_t* shortlist_count(const ScreenedHead& head) { return &static_cast<const Scratch*>(head.scratch)->listed; }
const std::int32_t* shortlist_rows(const ScreenedHead& head) { return reinterpret_cast<const std::int32_t*>(static_cast<const Scratch*>(head.scratch) + 1); }

cudaError_t fit_screened_head(const ScreenedHead& head, const void* values, int first, int count, cudaStream_t stream) {
    if (!head.proxy || !values || head.rows % Tile || first < 0 || count <= 0 || first > head.rows - count) return cudaErrorInvalidValue;
    auto* codes = static_cast<unsigned*>(head.proxy);
    auto* scales = reinterpret_cast<__half*>(static_cast<std::uint8_t*>(head.proxy) + code_bytes_of(head));
    fit_rows<<<(count * Scales + 127) / 128, 128, 0, stream>>>(static_cast<const B*>(values), first, count, codes, scales);
    return cudaGetLastError();
}

cudaError_t prepare_screened_head(const float* input, int columns, void* rounded, void* activation, cudaStream_t stream) {
    if (!input || !rounded || !activation || columns < 1 || columns > Columns) return cudaErrorInvalidValue;
    auto* codes = static_cast<std::int8_t*>(activation);
    return pdl::launch_overlapped({columns, 256, 0, stream}, prepare_input, input, static_cast<B*>(rounded), codes,
                                  reinterpret_cast<float2*>(codes + columns * H));
}

cudaError_t screen_head(const ScreenedHead& head, const void* activation, int columns, void* scores, cudaStream_t stream) {
    if (!head.proxy || !head.scratch || !activation || !scores || head.rows % Tile || columns < 1 || columns > Columns || head.keep < 1)
        return cudaErrorInvalidValue;
    const auto* codes = static_cast<const uint4*>(head.proxy);
    const auto* scales = reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(head.proxy) + code_bytes_of(head));
    const auto* x = static_cast<const std::int8_t*>(activation);
    auto* scratch = static_cast<Scratch*>(head.scratch);
    auto status = pdl::launch_overlapped({score_blocks(head.rows / Tile), Warps * 32, 0, stream}, score_rows, codes, scales, x,
                                         reinterpret_cast<const float2*>(x + columns * H), static_cast<B*>(scores), head.rows, columns,
                                         head.keep, head.margin, scratch);
    if (status != cudaSuccess) return status;
    return pdl::launch_overlapped({(head.rows + 2047) / 2048, 256, 0, stream}, list_rows, static_cast<const B*>(scores), head.rows, columns,
                                  scratch, reinterpret_cast<std::int32_t*>(scratch + 1));
}

cudaError_t audit_screened_head(const ScreenedHead& head, const void* exact, const void* screened, int columns, std::uint64_t* audit,
                                cudaStream_t stream) {
    if (!head.scratch || !exact || !screened || !audit) return cudaErrorInvalidValue;
    audit_rows<<<columns, 32, 0, stream>>>(static_cast<const B*>(exact), static_cast<const B*>(screened), head.rows,
                                           static_cast<const Scratch*>(head.scratch), audit);
    return cudaGetLastError();
}

} // namespace shifter_native::ops
