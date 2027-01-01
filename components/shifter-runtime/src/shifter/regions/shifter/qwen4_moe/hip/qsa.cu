#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/softmax_attention/paged_attention.h"
#include "shifter/native/hip_include/shifter_native/ops/kv_cache_append.h"
#include "shifter/native/hip_include/shifter_native/ops/softmax_attention.h"
#include "shifter/kernels/hip/softmax_attention/dense/causal_cache/int8/launch.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/vector_schedule.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/vector_wmma.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/bf16/vector_waves.cuh"
#include "shifter/kernels/hip/softmax_attention/dense/causal_cache/int8/instances.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/template_launch.cuh"
#include "shifter/regions/shifter/qwen4_moe/hip/qsa.h"
#include "shifter/regions/shifter/qwen4_moe/hip/pointwise.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/bf16/tiled_mma.cuh"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/common/host/launch.h"

#include "shifter/regions/shifter/qwen4_moe/hip/partitioned_index.cuh"
#include "shifter/regions/shifter/qwen4_moe/hip/register_select.cuh"
#include "shifter/regions/shifter/qwen4_moe/hip/listed_select.cuh"

#include <algorithm>
#include <hipcub/block/block_radix_sort.hpp>
#include <hipcub/block/block_scan.hpp>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/normalization/rmsnorm/kernel/warp.cuh"
#include "shifter/kernels/hip/rope/kernels/rotate.cuh"

namespace shifter_native::models::qwen4_moe {
namespace {

using B = __hip_bfloat16;
const B* bf(const Tensor& t) { return static_cast<const B*>(t.data); }
B* bf(Tensor& t) { return static_cast<B*>(t.data); }

// One buffer per sequence: column i of a batched step belongs to row i / width.
template <class T> struct PerRow {
    T* rows[kQsaMaxRows]{};
    int width = 1 << 30;
    __host__ __device__ T* at(int column) const { return rows[column / width]; }
};
template <class T> PerRow<T> single(T* pointer) { PerRow<T> r; r.rows[0] = pointer; return r; }
template <class T> PerRow<T> per_row(const QsaRows& rows, void* const (&source)[kQsaMaxRows]) {
    PerRow<T> r; r.width = rows.width;
    for (int i = 0; i < rows.count; ++i) r.rows[i] = static_cast<T*>(source[i]);
    return r;
}

// Raw index keys live in a ring of `ring` positions: only the current pooling block reads them.
__global__ void save_index(const B* input, PerRow<B> keys, B* q, int qwidth, int kdim, int columns, const int* positions, int ring) {
    const auto i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int width = qwidth + kdim;
    if (i >= width * columns) return;
    const int t = i / width, col = i % width;
    if (col < qwidth) q[t * qwidth + col] = input[i];
    else keys.at(t)[(positions[t] % ring) * kdim + col - qwidth] = input[i];
}

// save_index with one block per column and 16-byte vectors: both widths hold whole vectors and every
// row starts 16-byte aligned (can_save_index_vectors).
__global__ void save_index_vectors(const B* input, PerRow<B> keys, B* q, int qwidth, int kdim, const int* positions, int ring) {
    struct alignas(16) Pack { B v[8]; };
    const int t = blockIdx.x, qvectors = qwidth / 8, vectors = qvectors + kdim / 8;
    const auto* row = reinterpret_cast<const Pack*>(input + std::int64_t(t) * (qwidth + kdim));
    auto* query = reinterpret_cast<Pack*>(q + std::int64_t(t) * qwidth);
    auto* key = reinterpret_cast<Pack*>(keys.at(t) + std::int64_t(positions[t] % ring) * kdim);
    for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
        const Pack v = row[i];
        if (i < qvectors) query[i] = v;
        else key[i - qvectors] = v;
    }
}

template <class T> bool can_save_index_vectors(const B* input, const PerRow<T>& keys, int rows, const B* q, int qwidth, int kdim) {
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    bool ok = qwidth % 8 == 0 && kdim % 8 == 0 && aligned(input) && aligned(q);
    for (int i = 0; i < rows; ++i) ok = ok && aligned(keys.rows[i]);
    return ok;
}

// A warp a head: 16 query heads with their gates, two key heads, two value heads (copied).
constexpr int kJoinedWarps = 10;
template<ops::detail::RopeKernelMode Mode>
__global__ __launch_bounds__(32 * kJoinedWarps) void prepare_joined(const B* joined, int stride, const B* q_gain, const B* k_gain,
        const int* positions, int position_rows, B* q, B* gate, B* k, B* v, float epsilon) {
    using B2 = __hip_bfloat162;
    constexpr int Pairs = 128;
    const int token = blockIdx.y, head = blockIdx.x * kJoinedWarps + threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool query = head < 16;
    const auto* row = reinterpret_cast<const B2*>(joined + std::int64_t(token) * stride);
    const auto* from = row + (query ? head * 2 * Pairs : 16 * 2 * Pairs + (head - 16) * Pairs);
    if (head >= 18) {
        if (!v) return;
        auto* to = reinterpret_cast<B2*>(v) + (token * 2 + head - 18) * Pairs;
        #pragma unroll
        for (int i = lane; i < Pairs; i += 32) to[i] = from[i];
        return;
    }
    const auto* gain = reinterpret_cast<const B2*>(query ? q_gain : k_gain);
    B2 values[4], gains[4];
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = from[lane + 32 * i];
        gains[i] = gain[lane + 32 * i];
        if (query) reinterpret_cast<B2*>(gate)[(token * 16 + head) * Pairs + lane + 32 * i] = from[Pairs + lane + 32 * i];
        const float2 x = __bfloat1622float2(values[i]);
        sum += x.x * x.x + x.y * x.y;
    }
    sum = ops::common::warp_reduce_sum(sum);
    float inverse = lane == 0 ? rsqrtf(sum / float(2 * Pairs) + epsilon) : 0.f;
    inverse = __shfl_sync(0xffffffffu, inverse, 0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        using namespace ops::detail::rmsnorm;
        const float2 x = __bfloat1622float2(values[i]), g = __bfloat1622float2(gains[i]);
        values[i] = __floats2bfloat162_rn(apply_epilogue<Epilogue::Offset>(x.x, inverse, g.x, 0.f),
                                          apply_epilogue<Epilogue::Offset>(x.y, inverse, g.y, 0.f));
    }
    // The rotary half: pairs 0 to 15 against pairs 16 to 31, all in the first register.
    const float2 mine = __bfloat1622float2(values[0]);
    const float2 peer = {__shfl_xor_sync(0xffffffffu, mine.x, 16), __shfl_xor_sync(0xffffffffu, mine.y, 16)};
    const bool high = lane & 16;
    const float2 first = high ? peer : mine, second = high ? mine : peer;
    float s0, c0, s1, c1;
    ops::detail::fixed_sincos<Mode>(positions, position_rows, token, 2 * (lane & 15), &s0, &c0);
    ops::detail::fixed_sincos<Mode>(positions, position_rows, token, 2 * (lane & 15) + 1, &s1, &c1);
    // The contractions rope_fixed_kernel compiles to, written out: the other order rounds differently.
    values[0] = high ? __floats2bfloat162_rn(fmaf(first.x, s0, second.x * c0), fmaf(first.y, s1, second.y * c1))
                     : __floats2bfloat162_rn(fmaf(first.x, c0, -(second.x * s0)), fmaf(first.y, c1, -(second.y * s1)));
    auto* to = reinterpret_cast<B2*>(query ? q : k) + (query ? token * 16 + head : token * 2 + head - 16) * Pairs;
    #pragma unroll
    for (int i = 0; i < 4; ++i) to[lane + 32 * i] = values[i];
}

__device__ float represented(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ B rotated_element(float a, float peer, int phase, int pair, int rotary, float theta, bool high) {
    const float angle = phase * powf(theta, -2.f * pair / rotary);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    const float same = represented(a * represented(cosine));
    const float swapped = represented(peer * represented(sine));
    return __float2bfloat16_rn(high ? same + swapped : same - swapped);
}

// Each warp transforms one head. The four registers per lane cover coordinates
// lane, lane+32, lane+64, lane+96. Both operands use normalized H128.
__device__ void rotate_index_head(float (&x)[4], int lane) {
    constexpr unsigned mask = 0xffffffffu;
    for (int step = 1; step < 32; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(mask, x[i], step);
            x[i] = (lane & step) ? peer - x[i] : x[i] + peer;
        }
    }
    for (int step = 1; step <= 2; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (!(i & step)) {
            const float a = x[i], b = x[i + step];
            x[i] = a + b;
            x[i + step] = a - b;
        }
    }
    for (float& v : x) v *= 0.08838834764831844f;
}

template<bool Protect>
__device__ void pack_index_head(float (&x)[4], signed char* packed, __half* key_scale, float* meta) {
    const int lane = threadIdx.x % 32;
    constexpr unsigned mask = 0xffffffffu;
    rotate_index_head(x,lane);
    float peak = 0;
    for (float& v : x) {
        peak = fmaxf(peak, fabsf(v));
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d));
    int index = 128;
    if constexpr (Protect) {
        for (int i = 0; i < 4; ++i) if (fabsf(x[i]) == peak) index = min(index, lane + 32*i);
        for (int d = 16; d; d /= 2) index = min(index, __shfl_xor_sync(mask, index, d));
        peak = 0;
        for (int i = 0; i < 4; ++i) if (lane + 32*i != index) peak = fmaxf(peak, fabsf(x[i]));
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d));
    }
    float scale = peak / 127.f;
    if constexpr (!Protect) {
        const __half stored = __float2half_rn(scale);
        scale = __half2float(stored);
        if (!lane) *key_scale = stored;
    } else if (!lane) { meta[0] = scale; meta[1] = float(index); }
    for (int i = 0; i < 4; ++i) {
        const int coord = lane + 32*i;
        const int code = scale > 0 ? __float2int_rn(fminf(127.f, fmaxf(-127.f, x[i]/scale))) : 0;
        packed[coord] = static_cast<signed char>(code);
        if constexpr (Protect) if (coord == index) meta[2] = x[i] - scale*code;
    }
}

__global__ void pack_queries(const B* input, signed char* output, float* meta, int rows) {
    const int row = blockIdx.x*4 + threadIdx.x/32;
    if (row >= rows) return;
    float x[4];
    for (int i=0; i<4; ++i) x[i] = __bfloat162float(input[row*128 + threadIdx.x%32 + i*32]);
    pack_index_head<true>(x, output+row*128, nullptr, meta+3*row);
}

// Each wave scores its sixteen queries against sixteen pooled keys at a time.
// A native wave32 result holds one key and eight queries per lane. Keep that
// layout through the protected correction and sum heads in their original order.
constexpr int kIndexKeyTile = 128;
// `stride` is the distance between score rows in floats. A row stride that is a multiple of 4 KiB sends every
// row's stores to the same memory channels, which made this kernel 3x slower (see qsa_score_row_stride).
__global__ __launch_bounds__(128, 3) void protected_index_mma(const unsigned* __restrict__ query,
        const signed char* __restrict__ keys, const __half* __restrict__ scales, const float* __restrict__ meta,
        float* __restrict__ scores, int blocks, int rows, int stride) {
    using ops::common::mma_detail::v2i;
    using ops::common::mma_detail::v8i;
    constexpr int Dim = 128, Heads = 4, RowsPerWave = 16, Tile = 16, KSteps = Dim / Tile;
    __shared__ __align__(16) unsigned weights[kIndexKeyTile][36];
    const int key_base = blockIdx.y * kIndexKeyTile;
    for (int packet = threadIdx.x; packet < kIndexKeyTile * (Dim / 16); packet += blockDim.x) {
        const int row = packet / (Dim / 16), col = packet % (Dim / 16);
        auto* dst = reinterpret_cast<uint4*>(weights[row]);
        const int key = key_base + row;
        dst[col] = key < blocks ? reinterpret_cast<const uint4*>(keys)[std::int64_t(key) * (Dim / 16) + col] : uint4{};
    }
    const int lane = threadIdx.x % 32, row_base = 64 * blockIdx.x + RowsPerWave * (threadIdx.x / 32);
    const int column = lane % Tile, half = lane / Tile;
    const int source_row = min(rows - 1, row_base + column);
    uint2 queries[Heads][KSteps];
#pragma unroll
    for (int head = 0; head < Heads; ++head) {
        const auto* fragments = reinterpret_cast<const uint2*>(query) +
            (Heads * source_row + head) * (Dim / 8);
#pragma unroll
        for (int step = 0; step < KSteps; ++step)
            queries[head][step] = fragments[2 * step + half];
    }
    __syncthreads();
    if (row_base >= rows) return;
#pragma unroll 1
    for (int start = 0; start < kIndexKeyTile && key_base + start < blocks; start += Tile) {
        const int key = key_base + start + column;
        const auto* packed = reinterpret_cast<const uint2*>(weights[start + column]);
        const auto* codes = reinterpret_cast<const signed char*>(packed);
        const float scale = __half2float(scales[min(key, blocks - 1)]);
        float total[8]{};
#pragma unroll
        for (int head = 0; head < Heads; ++head) {
            v8i products{};
#pragma unroll
            for (int step = 0; step < KSteps; ++step) {
                const auto key_fragment = packed[2 * step + half];
                const auto query_fragment = queries[head][step];
                products = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, v2i{int(query_fragment.x), int(query_fragment.y)},
                    true, v2i{int(key_fragment.x), int(key_fragment.y)}, products, false);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = min(rows - 1, row_base + 8 * half + i);
                const float* c = meta + 3 * (Heads * row + head);
                const float value = fmaf(float(products[i]), c[0], c[2] * codes[int(c[1])]);
                const float activated = fmaxf(0.f, value * scale);
                total[i] = head ? total[i] + activated : activated;
            }
        }
        if (key < blocks) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = row_base + 8 * half + i;
                if (row < rows) scores[std::int64_t(row) * stride + key] = total[i];
            }
        }
    }
}

// Reuse one tile of rotated keys across the four heads and up to 32 tokens.
// A four-byte pad distributes the outlier gathers across shared memory banks.
template<bool Tiled>
__global__ void restore_scores(const int* dots, const signed char* keys, const __half* scales,
                               const float* meta, float* scores, int blocks, int stride, int rows) {
    constexpr int Width = 32;
    __shared__ int tile[Tiled ? Width : 1][33];
    const int lane = threadIdx.x % 32;
    const int block = blockIdx.x * Width + lane;
    if constexpr (Tiled) {
        for (int i=threadIdx.x; i<Width*32; i+=blockDim.x) {
            const int key = blockIdx.x*Width + i/32;
            if (key < blocks) tile[i/32][i%32] = reinterpret_cast<const int*>(keys)[key*32+i%32];
        }
        __syncthreads();
    }
    if (block >= blocks) return;
    const signed char* values = Tiled ? reinterpret_cast<const signed char*>(tile[lane]) : keys+block*128;
    const float key_scale = __half2float(scales[block]);
    const int first = Tiled ? blockIdx.y*32 + threadIdx.x/32 : blockIdx.y;
    const int end = Tiled ? min(rows,int(blockIdx.y+1)*32) : first+1;
    for (int row=first; row<end; row+=4) {
        float rank = 0.f;
        #pragma unroll
        for (int h=0; h<4; ++h) {
            const int head = 4*row+h;
            const float* m = meta+3*head;
            const float corrected = fmaf(float(dots[head*stride+block]),m[0],m[2]*values[int(m[1])]);
            rank += fmaxf(0.f,corrected*key_scale);
        }
        scores[row*blocks+block] = rank;
    }
}

__global__ void rotate_decode_queries(const B* input,B* output) {
    const int h=threadIdx.x/32,lane=threadIdx.x%32;
    input+=blockIdx.y*512; output+=blockIdx.y*512;
    float x[4];
    for(int i=0;i<4;++i) x[i]=__bfloat162float(input[h*128+32*i+lane]);
    rotate_index_head(x,lane);
    for(int i=0;i<4;++i) output[h*128+32*i+lane]=__float2bfloat16_rn(x[i]);
}

__device__ unsigned key_pair(const signed char* keys,int idx) {
    const auto pair=__halves2bfloat162(__int2bfloat16_rn(keys[idx]),__int2bfloat16_rn(keys[idx+1]));
    return __bfloat16_as_ushort(pair.x) | (unsigned(__bfloat16_as_ushort(pair.y)) << 16);
}

// MMA rows are independent keys. Columns 0..3 are the four index heads.
__global__ void score_bf16_decode_index(PerRow<const signed char> key_rows,PerRow<const __half> scale_rows,
                                        const B* queries,float* scores,int blocks) {
    const auto* keys=key_rows.at(blockIdx.y);
    const auto* scales=scale_rows.at(blockIdx.y);
#if SHIFTER_HIP_CUDA_ARCH >= 800
    const int lane=threadIdx.x%32, group=lane/4, pair=2*(lane%4);
    const int base=(blockIdx.x*8+threadIdx.x/32)*16;
    if(base>=blocks) return;
    // Verification rows score independently: one grid row per query.
    queries+=blockIdx.y*512; scores+=std::int64_t(blockIdx.y)*blocks;
    const int row0=min(base+group,blocks-1), row1=min(base+group+8,blocks-1);
    float d0=0,d1=0,d2=0,d3=0;
    #pragma unroll
    for(int k=0;k<128;k+=16) {
        const int off=k+pair;
        unsigned a0=key_pair(keys,row0*128+off), a1=key_pair(keys,row1*128+off);
        unsigned a2=key_pair(keys,row0*128+off+8), a3=key_pair(keys,row1*128+off+8);
        const auto* q=reinterpret_cast<const unsigned*>(queries+(group%4)*128+off);
        unsigned b0=q[0],b1=q[4];
        shifter_native::ops::common::mma_bf16((d0), (d1), (d2), (d3), (a0), (a1), (a2), (a3), (b0), (b1));
    }
    float top=fmaxf(0.f,d0)+fmaxf(0.f,d1),bottom=fmaxf(0.f,d2)+fmaxf(0.f,d3);
    top+=__shfl_xor_sync(0xffffffffu,top,1);
    bottom+=__shfl_xor_sync(0xffffffffu,bottom,1);
    if(pair==0 && base+group<blocks) scores[row0]=top*__half2float(scales[row0]);
    if(pair==0 && base+group+8<blocks) scores[row1]=bottom*__half2float(scales[row1]);
#endif
}

__global__ void commit_index(PerRow<const B> raw_rows, const int* positions, const B* gain, PerRow<void> pooled_rows,
                             PerRow<__half> scale_rows, int width, int ratio, int rotary, float theta, float epsilon,
                             int ring, const int* axes, int axes_stride) {
    const B* raw = raw_rows.at(blockIdx.x);
    void* pooled = pooled_rows.at(blockIdx.x);
    __half* scales = scale_rows.at(blockIdx.x);
    const int position = positions[blockIdx.x];
    if ((position + 1) % ratio) return;
    const int col = threadIdx.x;
    const int start = position + 1 - ratio;
    float sum = 0;
    if (col < width)
        for (int i = 0; i < ratio; ++i) sum += __bfloat162float(raw[((start + i) % ring) * width + col]);
    const float v = represented(sum / ratio);
    __shared__ float partial[4], inverse, z[128];
    const float square = shifter_native::ops::common::block_reduce_sum<128>(v * v, partial);
    if (!col) inverse = rsqrtf(square / width + epsilon);
    __syncthreads();
    if (col < width) z[col] = represented((v * inverse) * (1.f + __bfloat162float(gain[col])));
    __syncthreads();
    if (col >= width) return;
    B normalized = __float2bfloat16_rn(z[col]);
    if (col < rotary) {
        const int half = rotary / 2;
        const bool high = col >= half;
        const int partner = high ? col - half : col + half;
        const int pair = col % half, phase = axes ? axes[(pair % 3) * axes_stride + blockIdx.x] : start;
        normalized = rotated_element(z[col], z[partner], phase, pair, rotary, theta, high);
    }
    const int block = position / ratio;
    if (!scales) {
        static_cast<B*>(pooled)[block*width+col] = normalized;
        return;
    }
    __syncthreads();
    z[col] = __bfloat162float(normalized);
    __syncthreads();
    if (col < 32) {
        float x[4];
        for (int i=0; i<4; ++i) x[i] = z[col+i*32];
        pack_index_head<false>(x, static_cast<signed char*>(pooled)+block*128, scales+block, nullptr);
    }
}

__global__ void rotary_index(B* x, int first, int step, int dim, int heads, int rotary, float theta,
                            const int* positions, const int* axes, int axes_stride) {
    const int token = blockIdx.x, h = blockIdx.y, pair = threadIdx.x;
    if (pair >= rotary / 2) return;
    const int p = (token * heads + h) * dim + pair;
    const int position = axes ? axes[(pair % 3) * axes_stride + token] : positions ? positions[token] : first + token * step;
    const float a = __bfloat162float(x[p]), b = __bfloat162float(x[p + rotary / 2]);
    x[p] = rotated_element(a, b, position, pair, rotary, theta, false);
    x[p + rotary / 2] = rotated_element(b, a, position, pair, rotary, theta, true);
}

constexpr int kSortThreads = 128;
constexpr int kSortItems = 16;
// The compact decode sorter covers a 16K-token context.
constexpr int kCompactSortItems = 32;

__global__ void select_blocks(const float* scores, int* selected, int blocks, int first,
                              int heads, int ratio, int budget, const int* positions, int block_limit) {
    using Sort = hipcub::BlockRadixSort<float, kSortThreads, kSortItems, int>;
    __shared__ Sort::TempStorage storage;
    const int token = blockIdx.x;
    const int visible = (positions ? positions[token] : first + token) + 1;
    const int complete = visible / ratio;
    const int selected_blocks = min(complete, block_limit ? min(budget / ratio, block_limit) : budget / ratio);
    const int capacity = budget + ratio - 1;
    const int stride = capacity + 1;
    // The final word gives the number of selectable tokens for this row.
    if (threadIdx.x == 0) selected[token * stride + capacity] = selected_blocks * ratio + visible % ratio;
    float rank[kSortItems];
    int logical[kSortItems];
    #pragma unroll
    for (int i = 0; i < kSortItems; ++i) {
        const int block = threadIdx.x * kSortItems + i;
        logical[i] = block;
        float score = -HIP_INF_F;
        if (block < complete && complete > selected_blocks) {
            score = 0;
            for (int head = 0; head < heads; ++head)
                score += fmaxf(0, scores[(token * heads + head) * blocks + block]);
        }
        rank[i] = score;
    }
    if (complete > selected_blocks) Sort(storage).SortDescending(rank, logical);
    for (int i = threadIdx.x; i < capacity; i += kSortThreads) {
        if (i >= selected_blocks * ratio) {
            const int tail = complete * ratio + i - selected_blocks * ratio;
            selected[token * stride + i] = tail < visible ? tail : -1;
        }
    }
    #pragma unroll
    for (int i = 0; i < kSortItems; ++i) {
        const int position = threadIdx.x * kSortItems + i;
        if (position >= selected_blocks) continue;
        for (int j = 0; j < ratio; ++j)
            selected[token * stride + position * ratio + j] = logical[i] * ratio + j;
    }
}

// Emit one ID per four-token block. Stable radix ordering keeps the
// existing ranked order, including ascending block IDs on ties.
template<int Items>
__global__ void select_decode_blocks(const float* scores, int* selected, int first,
                                     const int* positions, int stride) {
    using Sort = hipcub::BlockRadixSort<float, kSortThreads, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    constexpr int Budget = 512;
    const int token = blockIdx.x;
    scores += std::int64_t(token) * stride;
    selected += token * kCompactDecodeStride;
    const int visible = (positions ? positions[token] : first + token) + 1;
    const int complete = visible / 4;
    const int tail = visible % 4;
    float rank[Items];
    int ids[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int block = threadIdx.x * Items + i;
        ids[i] = block;
        rank[i] = block < complete ? fmaxf(0.f, scores[block]) : -HIP_INF_F;
    }
    if (complete > Budget) Sort(storage).SortDescending(rank, ids);
    const int keep = min(complete, Budget);
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int slot = threadIdx.x * Items + i;
        if (slot < keep) selected[slot] = ids[i];
    }
    if (threadIdx.x == 0) {
        selected[keep] = complete;
        selected[kCompactDecodeStride - 1] = keep * 4 + tail;
    }
}

// Score one logical block using the same head order as the short sorter.
__device__ unsigned index_rank(const float* scores, int blocks, int heads, int block) {
    float sum = 0.f;
    for (int head = 0; head < heads; ++head)
        sum += fmaxf(0.f, scores[head * blocks + block]);
    return __float_as_uint(sum);
}

// Coarse FP16 bins preserve FP32 ordering between bins. The final sort
// still compares the original FP32 scores and the logical IDs.
__device__ int coarse_bin(float score) {
    return __half_as_ushort(__float2half_rn(score)) >> 5;
}

constexpr int kHistogramKeys = 4096;
constexpr int kScoreBins = 1024;

__global__ void sum_index_heads(float* scores, unsigned short* histograms, int blocks,
                               int heads, int first, int ratio, const int* positions) {
    __shared__ unsigned histogram[kScoreBins];
    const int lane = threadIdx.x, token = blockIdx.y;
    for (int bin = lane; bin < kScoreBins; bin += blockDim.x) histogram[bin] = 0;
    __syncthreads();
    auto* row = scores + std::int64_t(token) * heads * blocks;
    const int complete = ((positions ? positions[token] : first + token) + 1) / ratio;
    const int begin = blockIdx.x * kHistogramKeys;
    for (int i = begin + lane; i < min(complete, begin + kHistogramKeys); i += blockDim.x) {
        const float score = __uint_as_float(index_rank(row, blocks, heads, i));
        if (heads != 1 || __float_as_uint(row[i]) != __float_as_uint(score)) row[i] = score;
        atomicAdd(histogram + coarse_bin(score), 1u);
    }
    __syncthreads();
    // Each counter covers at most one key tile, including its causal tail.
    auto* dest = histograms + (std::int64_t(token) * gridDim.x + blockIdx.x) * kScoreBins;
    for (int bin = lane; bin < kScoreBins; bin += blockDim.x) dest[bin] = histogram[bin];
}

// Resolve the boundary with a radix histogram, then sort only the retained
// blocks. Low logical IDs win ties, as in the stable short-context sort.
__global__ void select_long_blocks(const float* scores, const unsigned short* histograms, int* selected, int blocks,
                                    int first, int heads, int ratio, int budget,
                                    const int* positions) {
    constexpr int Threads = 256, Items = 2;
    constexpr int MaxBlocks = Threads * Items;
    using Sort = hipcub::BlockRadixSort<unsigned long long, Threads, Items>;
    using Scan = hipcub::BlockScan<int, Threads>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
        int histogram[1024];
    } storage;
    __shared__ unsigned threshold;
    __shared__ int remaining, count_higher, emitted, tie_total;
    __shared__ unsigned long long picked[MaxBlocks];
    const int token = blockIdx.x, lane = threadIdx.x;
    const int visible = (positions ? positions[token] : first + token) + 1;
    const int complete = visible / ratio;
    const int top = min(complete, budget / ratio);
    const int capacity = budget + ratio - 1;
    auto* output = selected + std::int64_t(token) * (capacity + 1);
    if (!lane) output[capacity] = top * ratio + visible % ratio;
    for (int i = lane + top * ratio; i < capacity; i += Threads) {
        const int tail = complete * ratio + i - top * ratio;
        output[i] = tail < visible ? tail : -1;
    }
    if (complete <= top) {
        for (int i = lane; i < top * ratio; i += Threads) output[i] = i;
        return;
    }
    const auto* row = scores + std::int64_t(token) * heads * blocks;
    if (!lane) {
        threshold = 0;
        remaining = top;
        count_higher = 0;
        emitted = 0;
        tie_total = 0;
    }
    __syncthreads();
    const int tiles = (blocks + kHistogramKeys - 1) / kHistogramKeys;
    const auto* hist = histograms + std::int64_t(token) * tiles * kScoreBins;
    for (int bin = lane; bin < kScoreBins; bin += Threads) {
        int population = 0;
        for (int t = 0; t < tiles; ++t) population += hist[t * kScoreBins + bin];
        storage.histogram[bin] = population;
    }
    __syncthreads();
    int populations[4], tile_total = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        populations[j] = storage.histogram[1023 - 4 * lane - j];
        tile_total += populations[j];
    }
    __syncthreads();
    int above;
    Scan(storage.scan).ExclusiveSum(tile_total, above);
    if (above < top && above + tile_total >= top) {
        for (int j = 0; j < 4; ++j) {
            above += populations[j];
            if (above >= top) {
                threshold = 1023 - 4 * lane - j;
                count_higher = above;
                break;
            }
        }
    }
    __syncthreads();
    constexpr int Capacity = 1024;
    if (count_higher <= Capacity) {
        using CoarseSort = hipcub::BlockRadixSort<unsigned long long, Threads, Capacity / Threads>;
        __shared__ typename CoarseSort::TempStorage coarse_sort;
        __shared__ unsigned long long candidates[Capacity];
        for (int i = lane; i < complete; i += Threads) {
            const float value = row[i];
            if (coarse_bin(value) >= threshold) {
                const int dst = atomicAdd(&emitted, 1);
                candidates[dst] = (static_cast<unsigned long long>(__float_as_uint(value)) << 32)
                                  | (0xffffffffu - unsigned(i));
            }
        }
        __syncthreads();
        unsigned long long local[Capacity / Threads];
        #pragma unroll
        for (int j=0; j<Capacity/Threads; ++j) {
            const int slot = lane * (Capacity/Threads) + j;
            local[j] = slot < emitted ? candidates[slot] : 0;
        }
        CoarseSort(coarse_sort).SortDescending(local);
        #pragma unroll
        for (int j=0; j<Capacity/Threads; ++j) {
            const int slot = lane * (Capacity/Threads) + j;
            if (slot < top) {
                const int id = 0xffffffffu - unsigned(local[j]);
                for (int k=0; k<ratio; ++k) output[slot*ratio+k] = id*ratio+k;
            }
        }
        return;
    }
    if (!lane) threshold = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        storage.histogram[lane] = 0;
        __syncthreads();
        const unsigned mask = shift == 24 ? 0 : 0xffffffffu << (shift + 8);
        const unsigned prefix = threshold;
        for (int base = 0; base < complete; base += Threads) {
            const int i = base + lane;
            const unsigned rank = i < complete ? __float_as_uint(row[i]) : 0;
            const bool eligible = i < complete && (rank & mask) == prefix;
            const unsigned active = __ballot_sync(0xffffffffu, eligible);
            if (eligible) {
                const int bin = (rank >> shift) & 255;
                const unsigned peers = __match_any_sync(active, bin);
                if ((lane % 32) == __ffs(peers) - 1)
                    atomicAdd(storage.histogram + bin, __popc(peers));
            }
        }
        __syncthreads();
        if (!lane) {
            int radix = 255;
            while (remaining > storage.histogram[radix]) remaining -= storage.histogram[radix--];
            threshold |= unsigned(radix) << shift;
            tie_total = storage.histogram[radix];
        }
        __syncthreads();
    }

    const bool all_ties = tie_total == remaining;
    const auto save = [&](int i, unsigned rank) {
        const int dest = atomicAdd(&emitted, 1);
        picked[dest] = (static_cast<unsigned long long>(rank) << 32) | (0xffffffffu - unsigned(i));
    };
    // Gather winners first. Most rows have one boundary item, so they need
    // only this pass. Replay an ordered scan for partial boundary ties.
    for (int i = lane; i < complete; i += Threads) {
        const unsigned rank = __float_as_uint(row[i]);
        if (rank > threshold || (all_ties && rank == threshold)) save(i, rank);
    }
    __syncthreads();
    if (!all_ties) {
        if (!lane) count_higher = emitted;
        __syncthreads();
        for (int base = 0; base < complete; base += Threads) {
            const int i = base + lane;
            const int tie = i < complete && __float_as_uint(row[i]) == threshold;
            int rank, total;
            Scan(storage.scan).ExclusiveSum(tie, rank, total);
            const int before = emitted - count_higher;
            if (tie && before + rank < remaining)
                picked[count_higher + before + rank] =
                    (static_cast<unsigned long long>(threshold) << 32) | (0xffffffffu - unsigned(i));
            __syncthreads();
            if (!lane) emitted += min(total, remaining - before);
            __syncthreads();
            if (emitted == top) break;
        }
    }
    unsigned long long keys[Items];
    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int i = lane * Items + item;
        keys[item] = i < top ? picked[i] : 0;
    }
    __syncthreads();
    Sort(storage.sort).SortDescending(keys);
    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int slot = lane * Items + item;
        if (slot < top) {
            const int block = 0xffffffffu - static_cast<unsigned>(keys[item]);
            for (int i = 0; i < ratio; ++i) output[slot * ratio + i] = block * ratio + i;
        }
    }
}

struct IndexedTileMetadata {
    const std::int64_t* pages;
    const unsigned* mask;
    int words;
    __device__ const std::int64_t* block_table() const { return pages; }
    __device__ int valid_tokens(int width) const { return width; }
    __device__ bool selected(int token, int key) const {
        return (mask[std::int64_t(token) * words + key / 32] >> (key % 32)) & 1u;
    }
    // Keys [32 word, 32 word + 32) of the token's selection; words past the visible keys are empty.
    __device__ unsigned selected_word(int token, int word) const {
        return word < words ? mask[std::int64_t(token) * words + word] : 0u;
    }
};

__global__ void selected_bitmap(const int* selected, unsigned* mask, int capacity, int words) {
    const int row = blockIdx.x;
    const auto* indices = selected + std::int64_t(row) * (capacity + 1);
    auto* bits = mask + std::int64_t(row) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    const int valid = indices[capacity];
    for (int i = threadIdx.x * 4; i < valid; i += blockDim.x * 4) {
        const int key = indices[i];
        const unsigned chosen = (1u << min(valid - i, 4)) - 1;
        atomicOr(bits + key / 32, chosen << (key % 32));
    }
}

struct PagePlane {
    const char* base;
    int row_bytes, head_bytes;
};

constexpr int kHeadDim = 256;
constexpr int kPartials = kHeadDim + 2;

__global__ void indexed_attention(const B* query, const int* selected, float* partial,
                                  const std::int64_t* pages, PagePlane k, PagePlane v,
                                  int capacity, int q_heads, int factor) {
    const int token = blockIdx.x, h = blockIdx.y, split = blockIdx.z;
    const int lane = threadIdx.x;
    const int kv_head = h / factor;
    const int partitions = gridDim.z;
    float acc[kHeadDim / 32]{};
    float q[kHeadDim / 32];
    #pragma unroll
    for (int i = 0; i < kHeadDim / 32; ++i)
        q[i] = __bfloat162float(query[(token * q_heads + h) * kHeadDim + i * 32 + lane]);
    float peak = -HIP_INF_F, sum = 0;
    const auto* indices = selected + std::int64_t(token) * (capacity + 1);
    const int stop = min(indices[capacity], (split + 1) * kQsaPartitionWidth);
    for (int i = split * kQsaPartitionWidth; i < stop; ++i) {
        const int column = indices[i];
        if (column < 0) break;
        const auto offset = pages[column / kPagedKVPageSize];
        const int row = column % kPagedKVPageSize;
        const auto* keys = reinterpret_cast<const B*>(k.base + offset + kv_head * k.head_bytes + row * k.row_bytes);
        const auto* values = reinterpret_cast<const __half*>(v.base + offset + kv_head * v.head_bytes + row * v.row_bytes);
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < kHeadDim / 32; ++j)
            dot = fmaf(q[j], __bfloat162float(keys[j * 32 + lane]), dot);
        #pragma unroll
        for (int delta = 16; delta; delta /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, delta);
        dot *= 0.0625f;
        const float next = fmaxf(peak, dot);
        const float scale = expf(peak - next), coeff = expf(dot - next);
        #pragma unroll
        for (int j = 0; j < kHeadDim / 32; ++j)
            acc[j] = acc[j] * scale + coeff * __half2float(values[j * 32 + lane]);
        sum = sum * scale + coeff;
        peak = next;
    }
    auto* dest = partial + ((token * q_heads + h) * partitions + split) * kPartials;
    #pragma unroll
    for (int i = 0; i < kHeadDim / 32; ++i) dest[i * 32 + lane] = acc[i];
    if (!lane) {
        dest[kHeadDim] = peak;
        dest[kHeadDim + 1] = sum;
    }
}

__device__ B apply_output_gate(float value, B gate) {
    const auto rounded = __float2bfloat16_rn(value);
    const auto multiplier = __float2bfloat16_rn(1.0f / (1.0f + expf(-__bfloat162float(gate))));
    return __float2bfloat16_rn(__bfloat162float(rounded) * __bfloat162float(multiplier));
}

__global__ void fresh_attention(const B* q, const B* k, const B* v, const B* gate, B* output,
                                int query_heads, int kv_heads) {
    constexpr int Channels = 256, Warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int query = blockIdx.y, head = blockIdx.x;
    const int kv = head / (query_heads / kv_heads);
    const int begin = (query * query_heads + head) * Channels;
    __shared__ float logits[32];
    float q_values[Channels / 32];
    #pragma unroll
    for (int i = 0; i < Channels / 32; ++i)
        q_values[i] = float(q[begin + lane + 32 * i]);
    for (int token = warp; token <= query; token += Warps) {
        const auto* row = k + (token * kv_heads + kv) * Channels;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < Channels / 32; ++i)
            dot = fmaf(q_values[i], float(row[lane + 32 * i]), dot);
        dot = ops::common::warp_reduce_sum(dot);
        if (!lane) logits[token] = dot * 0.0625f;
    }
    __syncthreads();
    if (warp == 0) {
        const float score = lane <= query ? logits[lane] : -HIP_INF_F;
        float maximum = score;
        for (int offset = 16; offset; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
        const float value = expf(score - maximum);
        const float sum = __shfl_sync(0xffffffffu, ops::common::warp_reduce_sum(value), 0);
        if (lane <= query) logits[lane] = value / sum;
    }
    __syncthreads();
    float result = 0.f;
    for (int token = 0; token <= query; ++token)
        result = fmaf(logits[token], float(v[(token * kv_heads + kv) * Channels + threadIdx.x]), result);
    output[begin + threadIdx.x] = apply_output_gate(result, gate[begin + threadIdx.x]);
}

// The interleaved split-K schedule is the usual one for paged sparse attention. As in common paged
// prefill kernels, each query head group reads the selected KV rows directly from the cache.
template<int Tile, bool Direct>
__global__ void indexed_attention_tensor(const B* query, const int* selected, const B* gate,
                                         B* output, float* partial,
                                         const std::int64_t* pages, PagePlane k, PagePlane v,
                                         int capacity, int q_heads) {
#if SHIFTER_HIP_CUDA_ARCH >= 800
    namespace mma = shifter_native::ops::common;
    constexpr int Group = 8, D = kHeadDim, Stride = D + 8;
    constexpr int Warps = Tile / 16, Threads = Warps * 32;
    constexpr float ScoreScale = 0.0625f * 1.4426950408889634f;
    const int token = blockIdx.x, kvhead = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const auto* selection = selected + std::int64_t(token) * (capacity + 1);
    const int valid = selection[capacity];
    const int tiles = (valid + Tile - 1) / Tile;
    __shared__ __align__(16) B queries[Group][Stride], rows[Tile][Stride], probabilities[Group][Tile];
    __shared__ float scores[Group][Tile];
    __shared__ float max_score[Group], normalizer[Group];
    __shared__ float old_factor[Group];
    __shared__ int indices[Tile];
    __shared__ std::int64_t key_offset[Tile], value_offset[Tile];

    if (tid < Group) {
        max_score[tid] = -HIP_INF_F;
        normalizer[tid] = 0.f;
    }
    for (int i = tid; i < Group * D / 8; i += Threads) {
        const int head = i / (D / 8), col = i % (D / 8) * 8;
        auto* dest = reinterpret_cast<int4*>(&queries[head][col]);
        *dest = *reinterpret_cast<const int4*>(query + (token * q_heads + kvhead * Group + head) * D + col);
    }
    __syncthreads();
    // Keep the FP32 partial output in registers until the split is complete.
    constexpr int OutputTiles = D / 16 / (Threads / 32);
    const int group = lane / 4, within = lane % 4 * 2, tile_id = lane / 8;
    const int panel_row = lane % 8 + (tile_id % 2) * 8;
    float accumulated[OutputTiles][4]{};
    for (int tile = split; tile < tiles; tile += gridDim.z) {
        if (tid < Tile) {
            const int pos = tile * Tile + tid;
            const int index = pos < valid ? selection[pos] : -1;
            indices[tid] = index;
            if (index >= 0) {
                const auto page = pages[index / kPagedKVPageSize];
                const int row = index % kPagedKVPageSize;
                key_offset[tid] = page + kvhead * k.head_bytes + row * k.row_bytes;
                value_offset[tid] = page + kvhead * v.head_bytes + row * v.row_bytes;
            }
        }
        __syncthreads();
        for (int i = tid; i < Tile * (D / 8); i += Threads) {
            const int key = i / (D / 8), col = i % (D / 8) * 8;
            const int index = indices[key];
            auto* dest = reinterpret_cast<int4*>(&rows[key][col]);
            if (index < 0) {
                *dest = make_int4(0, 0, 0, 0);
                continue;
            }
            const auto* base = reinterpret_cast<const B*>(k.base + key_offset[key]);
            *dest = *reinterpret_cast<const int4*>(base + col);
        }
        __syncthreads();

        float dot[4]{};
        for (int col = 0; col < D; col += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            mma::ldmatrix_x4(a0, a1, a2, a3, mma::smem_addr(
                &rows[warp * 16 + panel_row][col + (tile_id / 2) * 8]));
            mma::ldmatrix_x2(b0, b1, mma::smem_addr(
                &queries[lane % 8][col + (tile_id % 2) * 8]));
            mma::mma_bf16(dot[0], dot[1], dot[2], dot[3], a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            scores[within + i % 2][warp * 16 + group + (i / 2) * 8] = dot[i];
        __syncthreads();

        for (int head = warp; head < Group; head += Warps) {
            float logits[Tile / 32];
            float peak = max_score[head];
            #pragma unroll
            for (int i = 0; i < Tile / 32; ++i) {
                const int key = i * 32 + lane;
                logits[i] = indices[key] >= 0 ? scores[head][key] * ScoreScale : -HIP_INF_F;
                peak = fmaxf(peak, logits[i]);
            }
            #pragma unroll
            for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, i));
            float denom = 0;
            #pragma unroll
            for (int i = 0; i < Tile / 32; ++i) {
                const float prob = isfinite(peak) ? exp2f(logits[i] - peak) : 0.0f;
                denom += prob;
                probabilities[head][i * 32 + lane] = __float2bfloat16_rn(prob);
            }
            #pragma unroll
            for (int i = 16; i; i /= 2) denom += __shfl_xor_sync(0xffffffffu, denom, i);
            if (!lane) {
                const float old_peak = max_score[head];
                old_factor[head] = isfinite(old_peak) ? exp2f(old_peak - peak) : 0.0f;
                max_score[head] = peak;
                normalizer[head] = normalizer[head] * old_factor[head] + denom;
            }
        }
        for (int i = tid; i < Tile * (D / 8); i += Threads) {
            const int key = i / (D / 8), col = i % (D / 8) * 8;
            auto* dest = reinterpret_cast<int4*>(&rows[key][col]);
            int4 converted{};
            if (indices[key] >= 0) {
                const auto* base = reinterpret_cast<const __half*>(v.base + value_offset[key]);
                const auto input = *reinterpret_cast<const int4*>(base + col);
                const auto* halves = reinterpret_cast<const __half2*>(&input);
                auto* values = reinterpret_cast<__hip_bfloat162*>(&converted);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair)
                    values[pair] = __float22bfloat162_rn(__half22float2(halves[pair]));
            }
            *dest = converted;
        }
        __syncthreads();

        #pragma unroll
        for (int tile_out = 0; tile_out < OutputTiles; ++tile_out) {
            const int feature = (warp + tile_out * (Threads / 32)) * 16;
            float value[4]{};
            #pragma unroll
            for (int i = 0; i < Tile; i += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                mma::ldmatrix_x4_t(a0, a1, a2, a3, mma::smem_addr(
                    &rows[i + lane % 8 + (tile_id / 2) * 8][feature + (tile_id % 2) * 8]));
                mma::ldmatrix_x2(b0, b1, mma::smem_addr(
                    &probabilities[lane % 8][i + (tile_id % 2) * 8]));
                mma::mma_bf16(value[0], value[1], value[2], value[3], a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int head = within + i % 2;
                accumulated[tile_out][i] = accumulated[tile_out][i] * old_factor[head] + value[i];
            }
        }
        __syncthreads();
    }
    const auto destination = [&](int head) {
        return partial + ((token * q_heads + kvhead * Group + head) * gridDim.z + split) * kPartials;
    };
    #pragma unroll
    for (int tile_out = 0; tile_out < OutputTiles; ++tile_out) {
        const int feature = (warp + tile_out * (Threads / 32)) * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int head = within + i % 2;
            const int dim = feature + group + (i / 2) * 8;
            if constexpr (Direct) {
                const auto index = (std::int64_t(token) * q_heads + kvhead * Group + head) * D + dim;
                const float value = normalizer[head] > 0 ? accumulated[tile_out][i] / normalizer[head] : 0.0f;
                output[index] = apply_output_gate(value, gate[index]);
            } else {
                destination(head)[dim] = accumulated[tile_out][i];
            }
        }
    }
    if (!Direct && tid < Group) {
        destination(tid)[D] = max_score[tid];
        destination(tid)[D + 1] = normalizer[tid];
    }
#endif
}

template<bool Base2>
__global__ void merge_attention(const float* parts, const B* gate, B* output, int partitions, int heads) {
    const int token = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const auto index = std::int64_t(token) * heads + head;
    const auto* data = parts + index * partitions * kPartials;
    float sum = 0, value = 0, peak = -HIP_INF_F;
    for (int split = 0; split < partitions; ++split) peak = fmaxf(peak, data[split * kPartials + kHeadDim]);
    for (int split = 0; split < partitions; ++split) {
        const auto* p = data + split * kPartials;
        if (!p[kHeadDim + 1]) continue;
        const float delta = p[kHeadDim] - peak;
        const float coeff = Base2 ? exp2f(delta) : expf(delta);
        sum += p[kHeadDim + 1] * coeff;
        value += p[lane] * coeff;
    }
    const auto i = index * kHeadDim + lane;
    output[i] = apply_output_gate(sum > 0 ? value / sum : 0.0f, gate[i]);
}

} // namespace

bool supports_joined_attention(const Tensor& joined, const Tensor& positions, int dim, int heads, int kv_heads,
                               int rotary, float theta) {
    return dim == 256 && heads == 16 && kv_heads == 2 && rotary == 64 && theta == 1.0e7f && joined.dtype == DType::BF16 &&
           joined.ne[0] == 36 * 256 && reinterpret_cast<std::uintptr_t>(joined.data) % 4 == 0 &&
           (positions.ne[1] == 1 || positions.ne[1] == 3);
}

void prepare_joined_attention(const Tensor& joined, const Tensor& q_gain, const Tensor& k_gain, const Tensor& positions,
                              float epsilon, Tensor& q, Tensor& gate, Tensor& k, Tensor& v, CudaExecutionView exec) {
    using Mode = ops::detail::RopeKernelMode;
    const auto kernel = positions.ne[1] == 3 ? prepare_joined<Mode::MropeD256R64> : prepare_joined<Mode::D256R64>;
    kernel<<<dim3(2, joined.ne[1]), 32 * kJoinedWarps, 0, exec.stream()>>>(bf(joined), int(joined.nb[1] / sizeof(B)), bf(q_gain),
        bf(k_gain), static_cast<const int*>(positions.data), int(positions.ne[0]), bf(q), bf(gate), bf(k),
        v.data ? bf(v) : nullptr, epsilon);
    CUDA_CHECK(hipGetLastError());
}

void save_index_rows(const Tensor& packed, Tensor& keys, Tensor& queries, const Tensor& positions, int key_dim, CudaExecutionView exec) {
    const auto rows = single(bf(keys));
    const int qwidth = packed.ne[0] - key_dim;
    if (can_save_index_vectors(bf(packed), rows, 1, bf(queries), qwidth, key_dim))
        save_index_vectors<<<packed.ne[1], 128, 0, exec.stream()>>>(
            bf(packed), rows, bf(queries), qwidth, key_dim, static_cast<const int*>(positions.data), keys.ne[1]);
    else
        save_index<<<(packed.numel() + 255) / 256, 256, 0, exec.stream()>>>(
            bf(packed), rows, bf(queries), qwidth, key_dim, packed.ne[1], static_cast<const int*>(positions.data), keys.ne[1]);
    CUDA_CHECK(hipGetLastError());
}

void commit_index_blocks(const Tensor& keys, const Tensor& positions, const Tensor& gain,
                         Tensor& pooled, void* scales, int ratio, int rotary, float theta, float epsilon,
                         CudaExecutionView exec, const Tensor& block_axes) {
    if (keys.ne[0] > 128) throw std::invalid_argument("QSA index head exceeds the pooling binding");
    commit_index<<<positions.numel(), 128, 0, exec.stream()>>>(
        single(bf(keys)), static_cast<const int*>(positions.data), bf(gain), single(pooled.data),
        single(static_cast<__half*>(scales)), keys.ne[0],
        ratio, rotary, theta, epsilon, keys.ne[1], static_cast<const int*>(block_axes.data), int(block_axes.ne[0]));
    CUDA_CHECK(hipGetLastError());
}

void pack_index_queries(const Tensor& queries, Tensor& packed, Tensor& meta, CudaExecutionView exec) {
    const int rows = queries.ne[1];
    pack_queries<<<(rows+3)/4,128,0,exec.stream()>>>(bf(queries),static_cast<signed char*>(packed.data),
        static_cast<float*>(meta.data),rows);
    CUDA_CHECK(hipGetLastError());
}

void bf16_decode_index_scores(const Tensor& queries, const Tensor& keys, const void* scales,
                              Tensor& rotated, Tensor& scores, CudaExecutionView exec) {
    const int rows = queries.ne[1] / 4;
    rotate_decode_queries<<<dim3(1,rows),128,0,exec.stream()>>>(bf(queries),bf(rotated));
    score_bf16_decode_index<<<dim3((keys.ne[1]+127)/128,rows),256,0,exec.stream()>>>(
        single(static_cast<const signed char*>(keys.data)),single(static_cast<const __half*>(scales)),bf(rotated),
        static_cast<float*>(scores.data),keys.ne[1]);
    CUDA_CHECK(hipGetLastError());
}

void protected_index_scores(const Tensor& queries, const Tensor& keys, const void* scales,
                            const Tensor& meta, Tensor& scores, CudaExecutionView exec) {
    const int blocks = keys.ne[1], rows = scores.ne[1];
    const int stride = int(scores.nb[1] / std::int64_t(sizeof(float)));
    protected_index_mma<<<dim3((rows+63)/64, (blocks+kIndexKeyTile-1)/kIndexKeyTile),128,0,exec.stream()>>>(
        reinterpret_cast<const unsigned*>(queries.data), static_cast<const signed char*>(keys.data),
        static_cast<const __half*>(scales), static_cast<const float*>(meta.data),
        static_cast<float*>(scores.data), blocks, rows, stride);
    CUDA_CHECK(hipGetLastError());
}

void restore_index_scores(const Tensor& dots, const Tensor& keys, const void* scales,
                          const Tensor& meta, Tensor& scores, CudaExecutionView exec) {
    const int blocks = keys.ne[1], rows = scores.ne[1];
    const auto launch = [&]<bool Tiled>() {
        const dim3 grid((blocks+31)/32, Tiled ? (rows+31)/32 : rows);
        restore_scores<Tiled><<<grid,Tiled ? 128 : 32,0,exec.stream()>>>(
            static_cast<const int*>(dots.data),static_cast<const signed char*>(keys.data),
            static_cast<const __half*>(scales),static_cast<const float*>(meta.data),static_cast<float*>(scores.data),
            blocks,dots.ne[0],rows);
    };
    if (rows >= 8) launch.template operator()<true>();
    else launch.template operator()<false>();
    CUDA_CHECK(hipGetLastError());
}

void index_rope(Tensor& x, int first, int step, int rotary, float theta, CudaExecutionView exec,
                const int* positions, const Tensor& axes, int axes_offset) {
    const auto* table = static_cast<const int*>(axes.data);
    rotary_index<<<dim3(x.ne[2], x.ne[1]), 128, 0, exec.stream()>>>(
        bf(x), first, step, x.ne[0], x.ne[1], rotary, theta, positions, table ? table + axes_offset : nullptr, int(axes.ne[0]));
    CUDA_CHECK(hipGetLastError());
}

bool supports_compact_decode_batch(const DeviceCapabilities& device, int count, int width, int columns,
                                   int blocks, int compression, int shortlist_tokens,
                                   int attention_dim, int index_heads, int index_dim) {
    return device.capability >= 80 && count >= 2 && count <= kQsaMaxRows &&
           columns == count * width && columns <= 16 && blocks &&
           attention_dim == 256 && index_heads == 4 && index_dim == 128 &&
           can_use_compact_decode(1, blocks, compression, shortlist_tokens);
}

bool supports_protected_index_scores(const DeviceCapabilities& device, int heads, int dim, int blocks, int rows,
                                     bool short_prefill) {
    return device.capability >= 80 && heads == 4 && dim == 128 && blocks >= (short_prefill ? 512 : 4096) && rows >= 128;
}

bool supports_bf16_decode_index_scores(const DeviceCapabilities& device) {
    return device.capability >= 80;
}

bool supports_tiled_selected_attention(const DeviceCapabilities& device, int compression) {
    return device.capability >= 80 && compression == 4;
}

bool can_use_compact_decode(int rows, int blocks, int compression, int shortlist_tokens) {
    return rows >= 1 && rows <= kCompactDecodeRows && blocks <= kSortThreads * kCompactSortItems && compression == 4 &&
           shortlist_tokens == 2048;
}

bool qsa_partitioned_selection(int rows, int blocks, int first, int heads, int ratio, int budget,
                               bool positioned, std::size_t free_bytes) {
    if (heads != 1 || ratio != 4 || budget != 2048 || positioned || rows < 128 ||
        first < 4 * (partitioned_index::kPartitionKeys + 1) || blocks % 4 != 0 || blocks > 65536)
        return false;
    const auto partitions = (blocks + partitioned_index::kPartitionKeys - 1) / partitioned_index::kPartitionKeys;
    const auto bytes = std::size_t(rows) * (partitions * 512 * 8 + 513 * 4);
    return bytes + 4096 <= free_bytes;
}

int qsa_score_row_stride(int blocks) {
    // Rows of 4 KiB-multiple pitch camp on one memory channel. 32 floats (128 bytes) steps every row to a new
    // line slot and keeps each row 128-byte aligned, which also lets the selector read whole lines.
    return blocks + 32;
}

bool supports_register_selection(int blocks, int ratio, int budget) {
    return blocks <= register_select::kMaxBlocks && ratio == register_select::kRatio && budget == register_select::kKeep * register_select::kRatio;
}

int qsa_register_row_stride(int blocks) {
    const int stride = qsa_score_row_stride((blocks + 3) / 4 * 4);
    return stride % 1024 ? stride : stride + 32;        // see qsa_score_row_stride
}

void qsa_select_in_registers(const Tensor& scores, int blocks, Tensor& selected, int first, CudaExecutionView exec) {
    if (selected.ne[0] != register_select::kStride || scores.ne[0] % 4 || scores.ne[0] < blocks) throw std::invalid_argument("register selection of another shape");
    register_select::launch(static_cast<const float*>(scores.data), int(scores.ne[0]), blocks, int(selected.ne[1]), static_cast<int*>(selected.data), first, exec.stream());
    CUDA_CHECK(hipGetLastError());
}

bool qsa_select_listed(const Tensor& packed, const Tensor& meta, const Tensor& keys, const void* scales, Tensor& selected, int first,
                       MemoryArena& work, CudaExecutionView exec) {
    const int blocks = keys.ne[1], rows = selected.ne[1];
    if (blocks < listed_select::kLeastBlocks || blocks > register_select::kMaxBlocks || selected.ne[0] != register_select::kStride) return false;
    const auto scope = work.scope();
    const auto plan = listed_select::plan(blocks, rows, exec.capabilities().multiprocessors, work.capacity() - std::min(work.capacity(), work.used() + 256));
    if (!plan.parts) return false;
    const listed_select::Index index{static_cast<const unsigned*>(packed.data), static_cast<const float*>(meta.data),
                                     static_cast<const signed char*>(keys.data), static_cast<const __half*>(scales), blocks, rows, first};
    listed_select::launch(index, plan, work.alloc_bytes(plan.bytes, 256).data, static_cast<int*>(selected.data), exec.stream());
    CUDA_CHECK(hipGetLastError());
    return true;
}

void qsa_select(Tensor& scores, Tensor& selected, int first, int heads, int ratio,
                int budget, MemoryArena& work, CudaExecutionView exec, const int* positions,
                bool score_ordered, QsaBlockLimits block_limits) {
    const bool padded = scores.ne[1] > 1 && scores.nb[1] != std::int64_t(scores.ne[0]) * std::int64_t(sizeof(float));
    if (!padded && selected.ne[0] == kCompactDecodeStride && heads == 1 &&
        can_use_compact_decode(selected.ne[1], scores.ne[0], ratio, budget)) {
        const auto* input = static_cast<const float*>(scores.data);
        auto* output = static_cast<int*>(selected.data);
        const int rows = selected.ne[1], stride = scores.ne[0];
        if (scores.ne[0] <= 1024)
            select_decode_blocks<8><<<rows, kSortThreads, 0, exec.stream()>>>(input, output, first, positions, stride);
        else if (scores.ne[0] <= 2048)
            select_decode_blocks<16><<<rows, kSortThreads, 0, exec.stream()>>>(input, output, first, positions, stride);
        else
            select_decode_blocks<kCompactSortItems><<<rows, kSortThreads, 0, exec.stream()>>>(input, output, first, positions, stride);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    if (qsa_partitioned_selection(selected.ne[1], scores.ne[0], first, heads, ratio, budget, positions != nullptr,
                                  work.capacity() - work.used())) {
        partitioned_index::select(scores, selected, first, work, exec, score_ordered, block_limits.partitioned);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    // Only the partitioned selector reads a padded score row.
    if (padded) throw std::logic_error("padded QSA scores require the partitioned selection");
    auto* input = static_cast<float*>(scores.data);
    auto* output = static_cast<int*>(selected.data);
    if (scores.ne[0] <= kSortThreads * kSortItems) {
        select_blocks<<<selected.ne[1], kSortThreads, 0, exec.stream()>>>(
            input, output, scores.ne[0], first, heads, ratio, budget, positions, block_limits.short_grouped);
    } else {
        if (budget / ratio > 512)
            throw std::invalid_argument("QSA selection exceeds the long-context shortlist");
        const int tiles = (scores.ne[0] + kHistogramKeys - 1) / kHistogramKeys;
        auto scratch = work.alloc_bytes(std::size_t(kScoreBins) * tiles * selected.ne[1] * sizeof(unsigned short));
        auto* histograms = static_cast<unsigned short*>(scratch.data);
        sum_index_heads<<<dim3(tiles, selected.ne[1]), 256, 0, exec.stream()>>>(
            input, histograms, scores.ne[0], heads, first, ratio, positions);
        select_long_blocks<<<selected.ne[1], 256, 0, exec.stream()>>>(
            input, histograms, output, scores.ne[0], first, heads, ratio, budget, positions);
    }
    CUDA_CHECK(hipGetLastError());
}

namespace {
// Merge nearby queries' selected four-token blocks and retain a per-query mask
// for each token. Sorting by block ID keeps the online softmax order deterministic.
// Two queries retain GQA sharing while avoiding extra keys from a wider union.
constexpr int kUnionQueries = 2;
constexpr int kQueryBlocks = 513;
constexpr int kUnionCapacity = kUnionQueries * kQueryBlocks;
constexpr int kUnionStride = kUnionCapacity + 1;
// The last argument is HIP's minimum waves per execution unit: eight keeps the kernel within 192 VGPRs so that
// two 8-wave CTAs stay resident on each compute unit.
struct DirectValueSchedule : shifter_native::ops::detail::Int8KvGroupedMmaSchedule<kUnionQueries, 8, 32, 8> {
    static constexpr int kArenaBytes = 3 * kKeyRows * 256;
};
struct SharedInt8Read {
    static constexpr bool writes_cache = false;
    const int2* groups;
    int stride;
};

// The short path sees no more than 2,048 logical four-token blocks.
// Compact the union of the two selected lists directly from two bitmaps.
__global__ void build_short_query_block_union(const int* selected, int stride,
                                                int width, int2* descriptors) {
    constexpr int threads = 128, words = 64;
    constexpr int queries = kUnionQueries;
    static_assert(queries == 2 && threads == queries * words);
    using Scan = hipcub::BlockScan<int, threads>;
    __shared__ Scan::TempStorage scan;
    __shared__ unsigned lanes[queries][words];
    __shared__ int lengths[queries], partial_id[queries];
    const int thread = threadIdx.x;
    const int first_query = blockIdx.x * queries;
    lanes[thread / words][thread % words] = 0;
    if (thread < queries) {
        const int query = first_query + thread;
        const auto* list = selected + std::size_t(query) * stride;
        const int length = query < width ? list[stride - 1] : 0;
        lengths[thread] = length;
        partial_id[thread] = length % 4 ? list[(length / 4) * 4] / 4 : -1;
    }
    __syncthreads();
#pragma unroll
    for (int query = 0; query < queries; ++query) {
        const auto* list = selected + std::size_t(first_query + query) * stride;
        const int blocks = (lengths[query] + 3) / 4;
        for (int i = thread; i < blocks; i += threads) {
            const int block = list[4 * i] / 4;
            atomicOr(&lanes[query][block / 32], 1u << (block % 32));
        }
    }
    __syncthreads();
    const unsigned first = thread < words ? lanes[0][thread] : 0;
    const unsigned second = thread < words ? lanes[1][thread] : 0;
    unsigned union_bits = first | second;
    int offset, total;
    Scan(scan).ExclusiveSum(__popc(union_bits), offset, total);
    auto* output = descriptors + std::int64_t(blockIdx.x) * kUnionStride;
    if (thread == 0) output[kUnionCapacity] = make_int2(total, 0);
    while (union_bits) {
        const int bit = __ffs(union_bits) - 1;
        const int block = 32 * thread + bit;
        unsigned mask = 0;
        if ((first >> bit) & 1u) {
            const unsigned valid = block == partial_id[0] ? (1u << (8 * (lengths[0] & 3))) - 1 : ~0u;
            mask |= valid & 0x01010101u;
        }
        if ((second >> bit) & 1u) {
            const unsigned valid = block == partial_id[1] ? (1u << (8 * (lengths[1] & 3))) - 1 : ~0u;
            mask |= valid & 0x02020202u;
        }
        output[offset++] = make_int2(block, static_cast<int>(mask));
        union_bits &= union_bits - 1;
    }
}

__global__ void build_query_block_union(const int* selected, int stride, int width, int2* descriptors) {
    constexpr int Threads = 256;
    constexpr int Items = (kUnionCapacity + Threads - 1) / Threads;
    constexpr int Capacity = Threads * Items;
    constexpr unsigned Missing = ~0u;
    using Sort = hipcub::BlockRadixSort<unsigned, Threads, Items>;
    using Scan = hipcub::BlockScan<int, Threads>;
    __shared__ union {
        Sort::TempStorage sort;
        Scan::TempStorage scan;
    } storage;
    __shared__ unsigned sorted[Capacity];

    const int thread = threadIdx.x;
    const int group = blockIdx.x * kUnionQueries;
    unsigned keys[Items];
    for (int item = 0; item < Items; ++item) {
        const int index = thread * Items + item;
        const int query = index / kQueryBlocks;
        const int block = index % kQueryBlocks;
        keys[item] = Missing;
        if (query >= kUnionQueries || group + query >= width) continue;
        const auto* list = selected + std::size_t(group + query) * stride;
        const int valid = list[stride - 1] - 4 * block;
        if (valid <= 0) continue;
        // Four low bits encode the query and valid length of its final block.
        keys[item] = (unsigned(list[4 * block] / 4) << 4) | unsigned(4 * query + min(4, valid) - 1);
    }
    Sort(storage.sort).Sort(keys, 0, 22);
    for (int item = 0; item < Items; ++item) sorted[thread * Items + item] = keys[item];
    __syncthreads();

    bool first[Items];
    int count = 0;
    for (int item = 0; item < Items; ++item) {
        const int index = thread * Items + item;
        first[item] = keys[item] != Missing &&
            (index == 0 || (sorted[index - 1] >> 4) != (keys[item] >> 4));
        count += first[item];
    }
    int offset, total;
    Scan(storage.scan).ExclusiveSum(count, offset, total);
    auto* output = descriptors + blockIdx.x * kUnionStride;
    if (thread == 0) output[kUnionCapacity] = make_int2(total, 0);
    for (int item = 0; item < Items; ++item) {
        if (!first[item]) continue;
        const int index = thread * Items + item;
        const unsigned id = keys[item] >> 4;
        unsigned mask = 0;
        for (int peer = 0; peer < kUnionQueries && index + peer < Capacity; ++peer) {
            const auto key = sorted[index + peer];
            if ((key >> 4) != id) break;
            const unsigned query = (key & 15) / 4;
            const unsigned length = (key & 3) + 1;
            mask |= (0x01010101u << query) & (~0u >> (8 * (4 - length)));
        }
        output[offset++] = make_int2(id, mask);
    }
}

__global__ void merge_one(const float* numerator,const float* denominator,
                          const __hip_bfloat16* gate,__hip_bfloat16* out,int tokens) {
    using namespace shifter_native::ops::detail;
    using G=CausalD256H16Kv2;
    const int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=tokens*G::QHeads)return;
    const int token=row/G::QHeads,head=row%G::QHeads;
    const float norm=denominator[causal_stat_index<G>(head,token,0,tokens)];
    float values[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int d=lane+32*i;
        const float value=numerator[causal_partial_index<G>(head,d,token,0,tokens)];
        values[i]=norm>0 ? value/norm : 0.f;
    }
    shifter_native::ops::detail::kv::normalized_hadamard_d256_inplace(values,lane);
    #pragma unroll
    for(int i=0;i<8;++i) {
        const auto dst=causal_q_index<G>(head,lane+32*i,token);
        const auto rounded=__float2bfloat16_rn(values[i]);
        const float g=__bfloat162float(gate[dst]);
        const auto multiplier=__float2bfloat16_rn(1.f/(1.f+expf(-g)));
        out[dst]=__float2bfloat16_rn(__bfloat162float(rounded)*__bfloat162float(multiplier));
    }
}
// Merge the per-split numerators in FP32, then perform the same BF16
// rounding, inverse rotation and output gating as the separate launches.
__global__ void merge_decode(const float* numerator, const float* maximum, const float* denominator,
                            const int* selected, shifter_native::ops::detail::CausalKvPartition partition,
                            const B* gate, B* out, int width) {
    using namespace shifter_native::ops::detail;
    using G = CausalD256H16Kv2;
    const int head = blockIdx.x, tid = threadIdx.x, column = blockIdx.y;
    const int splits = partition.active(selected[column * kCompactDecodeStride + kCompactDecodeStride - 1]);
    // A multi-sequence launch stores each sequence's partials as its own block of `width` columns.
    const int batch = column / width, token = column % width, tokens = width;
    const auto stats = std::int64_t(batch) * G::QHeads * width * partition.capacity;
    numerator += stats * 256; maximum += stats; denominator += stats;
    __shared__ float weights[256], warp_sums[8], scalars[2], normalized[256];
    const float norm = causal_merge_natural_statistics<G>(maximum, denominator, head, token, tokens, splits,
                                                          weights, warp_sums, scalars);
    float value = 0.f;
    for (int i = 0; i < splits; ++i)
        if (weights[i] != 0.f)
            value += numerator[causal_partial_index<G>(head, tid, token, i, tokens)] * weights[i];
    normalized[tid] = norm > 0.f ? value / norm : 0.f;
    __syncthreads();
    if (tid >= 32) return;
    float values[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) values[i] = normalized[tid + 32 * i];
    kv::normalized_hadamard_d256_inplace(values, tid);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto dst = causal_q_index<G>(head, tid + 32 * i, column);
        out[dst] = apply_output_gate(values[i], gate[dst]);
    }
}

template<int BlockWidth>
struct IndexedInt8Read {
    static constexpr bool writes_cache = false;
    static constexpr int block_width = BlockWidth;
    const int* selected;
    int stride;
};
}
bool can_share_qsa_blocks(int width, int capacity, int compression, int shortlist_stride,
                          CudaExecutionView exec) {
    return compression == 4 && width >= exec.multiprocessor_count() &&
           shortlist_stride == 4 * kQueryBlocks && capacity <= (1 << 18);
}

void attend_selected_int8(const Tensor& q, const Tensor& selected, const Tensor& gate, Tensor& out,
                          const Tensor& positions, int capacity, PagedKVLayerView cache, MemoryArena& work, CudaExecutionView exec, int compression, bool short_grouped) {
    using namespace shifter_native::ops::detail;
    using G=CausalD256H16Kv2;
    using S=Int8KvGroupedInstance<G,1>::Schedule;
    const auto scope=work.scope();
    const int width=q.ne[2];
    const bool compact_decode = width <= kCompactDecodeRows && selected.ne[0] == kCompactDecodeStride;
    // Compact verification rows keep the one-query partition, so each row reduces exactly as decode.
    const int splits = std::clamp(exec.multiprocessor_count() / (G::KVHeads * (compact_decode ? 1 : width)), 1, 16);
    CausalKvPartition partition{splits,splits,6};
    const bool share_blocks = can_share_qsa_blocks(width, capacity, compression, selected.ne[0], exec) &&
        gate.ne[0] == q.ne[0] * q.ne[1] && splits == 1;
    const auto partial=allocate_causal_partials(work,G::QHeads,width,splits,1);
    const auto batch=single_row_paged_kv_batch_view(ConstPagedKVLayerView(cache));
    const auto planes=make_quantized_causal_cache_view<Int8KvReadView>(batch);
    const auto operands=make_causal_operands(q,positions,out,0.0625f,capacity);
    if (share_blocks) {
        const int groups = (width + kUnionQueries - 1) / kUnionQueries;
        auto storage = work.alloc_bytes(std::size_t(groups) * kUnionStride * sizeof(int2));
        auto* descriptors = static_cast<int2*>(storage.data);
        if (short_grouped)
            build_short_query_block_union<<<groups, 128, 0, exec.stream()>>>(
                static_cast<const int*>(selected.data), selected.ne[0], width, descriptors);
        else
            build_query_block_union<<<groups, 256, 0, exec.stream()>>>(
                static_cast<const int*>(selected.data), selected.ne[0], width, descriptors);
        using SharedSchedule = DirectValueSchedule;
        launch_int8_kv_grouped_mma<G, SharedSchedule, false, false, false, SharedInt8Read, true, true>(
            operands, planes, {descriptors, kUnionStride}, partition, partial.view(), exec.stream(), true);
        const auto scratch = partial.view();
        merge_one<<<(width * G::QHeads + 3) / 4, 128, 0, exec.stream()>>>(
            scratch.acc, scratch.sum, bf(gate), bf(out), width);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    const auto* ids = static_cast<const int*>(selected.data);
    if (compact_decode) {
        using Read = IndexedInt8Read<4>;
        launch_int8_kv_grouped_mma<G,S,false,false,false,Read,true,true>(
            operands, planes, {ids, kCompactDecodeStride}, partition, partial.view(), exec.stream(), true);
        const auto scratch = partial.view();
        merge_decode<<<dim3(G::QHeads, width), 256, 0, exec.stream()>>>(scratch.acc, scratch.maximum, scratch.sum,
                                                           ids, partition, bf(gate), bf(out), width);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    using Read = IndexedInt8Read<1>;
    launch_int8_kv_grouped_mma<G,S,false,false,false,Read,true,true>(
        operands,planes,{ids,static_cast<int>(selected.ne[0])},partition,partial.view(),exec.stream(),true);
    launch_causal_natural_merge<G,Int8KvMergeSchedule<256>,false,false,true>(
        operands,nullptr,partition,partial.view(),exec.stream());
    auto flat=out.view({q.ne[0]*q.ne[1],width});
    scale_sigmoid(flat,gate,exec);
}

namespace {
__global__ void fill_row_ints(int* out, QsaRowInts values, int count) {
    if (int(threadIdx.x) < count) out[threadIdx.x] = values.values[threadIdx.x];
}
}

void upload_row_ints(Tensor& out, const QsaRowInts& values, int count, CudaExecutionView exec) {
    fill_row_ints<<<1, 32, 0, exec.stream()>>>(static_cast<int*>(out.data), values, count);
    CUDA_CHECK(hipGetLastError());
}

void save_index_rows(const Tensor& packed, const QsaRows& rows, Tensor& queries, const Tensor& positions,
                     int key_dim, int ring, CudaExecutionView exec) {
    const auto keys = per_row<B>(rows, rows.ring);
    const int qwidth = packed.ne[0] - key_dim;
    if (can_save_index_vectors(bf(packed), keys, rows.count, bf(queries), qwidth, key_dim))
        save_index_vectors<<<packed.ne[1], 128, 0, exec.stream()>>>(
            bf(packed), keys, bf(queries), qwidth, key_dim, static_cast<const int*>(positions.data), ring);
    else
        save_index<<<(packed.numel() + 255) / 256, 256, 0, exec.stream()>>>(
            bf(packed), keys, bf(queries), qwidth, key_dim, packed.ne[1], static_cast<const int*>(positions.data), ring);
    CUDA_CHECK(hipGetLastError());
}

void commit_index_blocks(const QsaRows& rows, const Tensor& positions, const Tensor& gain, int width, int ring,
                         int ratio, int rotary, float theta, float epsilon, CudaExecutionView exec) {
    commit_index<<<positions.numel(), 128, 0, exec.stream()>>>(
        per_row<const B>(rows, rows.ring), static_cast<const int*>(positions.data), bf(gain),
        per_row<void>(rows, rows.pooled), per_row<__half>(rows, rows.scales), width, ratio, rotary, theta,
        epsilon, ring, nullptr, 0);
    CUDA_CHECK(hipGetLastError());
}

void bf16_decode_index_scores(const Tensor& queries, const QsaRows& rows, int blocks, Tensor& rotated,
                              Tensor& scores, CudaExecutionView exec) {
    const int count = queries.ne[1] / 4;
    rotate_decode_queries<<<dim3(1, count), 128, 0, exec.stream()>>>(bf(queries), bf(rotated));
    score_bf16_decode_index<<<dim3((blocks + 127) / 128, count), 256, 0, exec.stream()>>>(
        per_row<const signed char>(rows, rows.pooled), per_row<const __half>(rows, rows.scales), bf(rotated),
        static_cast<float*>(scores.data), blocks);
    CUDA_CHECK(hipGetLastError());
}

void qsa_select_compact(const Tensor& scores, Tensor& selected, const int* positions, CudaExecutionView exec) {
    const auto* input = static_cast<const float*>(scores.data);
    auto* output = static_cast<int*>(selected.data);
    const int count = selected.ne[1], stride = scores.ne[0];
    if (stride <= 1024)
        select_decode_blocks<8><<<count, kSortThreads, 0, exec.stream()>>>(input, output, 0, positions, stride);
    else if (stride <= 2048)
        select_decode_blocks<16><<<count, kSortThreads, 0, exec.stream()>>>(input, output, 0, positions, stride);
    else if (stride <= kSortThreads * kCompactSortItems)
        select_decode_blocks<kCompactSortItems><<<count, kSortThreads, 0, exec.stream()>>>(input, output, 0, positions, stride);
    else throw std::invalid_argument("QSA compact selection exceeds its context");
    CUDA_CHECK(hipGetLastError());
}

void attend_selected_int8_rows(const Tensor& q, const Tensor& selected, const Tensor& gate, Tensor& out,
                               const Tensor& positions, int capacity, PagedKVBatchLayerView cache,
                               const Tensor& table_rows, MemoryArena& work, CudaExecutionView exec) {
    using namespace shifter_native::ops::detail;
    using G = CausalD256H16Kv2;
    using S = Int8KvGroupedInstance<G, 1>::Schedule;
    const auto scope = work.scope();
    const int width = q.ne[2], batch = q.ne[3];
    if (selected.ne[0] != kCompactDecodeStride || selected.ne[1] != width * batch)
        throw std::invalid_argument("QSA rows: compact selection required");
    // Each column keeps the one-query partition of decode, so every row reduces exactly as before.
    const int splits = std::clamp(exec.multiprocessor_count() / G::KVHeads, 1, 16);
    CausalKvPartition partition{splits, splits, 6};
    const auto partial = allocate_causal_partials(work, G::QHeads, width, splits, batch);
    const auto planes = make_quantized_causal_cache_view<Int8KvReadView>(cache, nullptr, &table_rows);
    const auto operands = make_causal_operands(q, positions, out, 0.0625f, capacity);
    const auto* ids = static_cast<const int*>(selected.data);
    using Read = IndexedInt8Read<4>;
    const auto launch = [&]<bool Multi>() {
        launch_int8_kv_grouped_mma<G, S, Multi, false, false, Read, true, true>(
            operands, planes, {ids, kCompactDecodeStride}, partition, partial.view(), exec.stream(), true);
    };
    if (batch > 1) launch.template operator()<true>();
    else launch.template operator()<false>();
    const auto scratch = partial.view();
    merge_decode<<<dim3(G::QHeads, width * batch), 256, 0, exec.stream()>>>(
        scratch.acc, scratch.maximum, scratch.sum, ids, partition, bf(gate), bf(out), width);
    CUDA_CHECK(hipGetLastError());
}

std::size_t qsa_index_selection_workspace(int blocks, int rows) {
    const auto histogram = std::size_t(kScoreBins) * ((blocks + kHistogramKeys - 1) / kHistogramKeys)
        * rows * sizeof(unsigned short);
    if (blocks > 65536 || rows < 128) return histogram;
    const int partitions = (blocks + partitioned_index::kPartitionKeys - 1) / partitioned_index::kPartitionKeys;
    const auto partitioned = std::size_t(rows) * (partitions * 512 * 8 + 513 * 4) + 4096;
    return std::max(histogram, partitioned);
}

std::size_t qsa_tiled_selection_workspace(int context, int rows) {
    const auto bitmap = std::size_t((std::min(context, kQsaSparseTiledMaxVisible) + 31) / 32)
        * rows * sizeof(int);
    const auto descriptors = std::size_t((rows + kUnionQueries - 1) / kUnionQueries) * kUnionStride * sizeof(int2);
    return std::max(bitmap, descriptors);
}

bool qsa_resolves_sparse_pages(const Tensor& q, const Tensor& selected,
                               const QsaWorkload& workload, ConstPagedKVLayerView cache) {
    return cache.storage == KvCacheStorage::Int8HadamardVector && q.ne[2] <= 8 &&
        (selected.ne[0] == kCompactDecodeStride ||
         (q.ne[2] <= 4 && selected.ne[0] == workload.selection_budget + workload.compression));
}

QsaBinding qsa_dense(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
               const Tensor& positions, const Tensor& row, PagedKVLayerView cache,
               PagedKVBatchLayerView batch_cache, const QsaWorkload& workload,
               MemoryArena& work, Tensor& out, CudaExecutionView exec) {
    const int rows = q.ne[2];
    const bool tuned = use_tuned_qsa(q.ne[0], q.ne[1], cache.num_kv_heads, workload.flexible);
    const bool protected_kv = cache.storage == KvCacheStorage::Int8HadamardVector;
    const auto binding = qsa_binding(false, tuned, protected_kv, rows, workload, false);
    const float scale = 1.f / std::sqrt(float(q.ne[0]));
    if (binding != QsaBinding::Causal) ops::kv_cache_append(k, v, positions, cache, exec);
    if (binding == QsaBinding::Paged) {
        ops::paged_attention(q, positions, nullptr, scale, cache, out, exec);
    } else if (binding == QsaBinding::Fresh) {
        attend_fresh_bf16(q, k, v, gate, out, exec);
        return binding;
    } else if (binding == QsaBinding::CachedVerify) {
        ops::detail::int8_vector_kv_verify_cached(q, positions, scale, cache,
            {1, std::uint32_t(std::min(workload.context_capacity, workload.dense_limit)), true},
            work, out, exec);
    } else if (binding == QsaBinding::ProtectedTiled) {
        attend_protected_tiled(q, nullptr, out, positions, workload.visible, cache, work, exec);
    } else if (binding == QsaBinding::ProtectedWaves || binding == QsaBinding::Bf16Waves) {
        attend_waves(q, nullptr, gate, out, workload.frontier, workload.visible, cache, work, exec);
        return binding;
    } else {
        const auto envelope = workload.stationary
            ? ops::CausalAttentionExecutionEnvelope{1, std::uint32_t(std::min(workload.context_capacity,
                                                                      workload.dense_limit)), protected_kv}
            : ops::CausalAttentionExecutionEnvelope{std::uint32_t(workload.frontier + 1),
                                                    std::uint32_t(workload.visible), protected_kv};
        ops::causal_softmax_attention(q, k, v, positions.view({rows, 1}), {}, row,
            {q.ne[0], q.ne[1], cache.num_kv_heads}, scale, batch_cache, envelope, work, out, exec);
    }
    auto flat = out.view({q.ne[0] * q.ne[1], rows});
    scale_sigmoid(flat, gate, exec);
    return binding;
}

QsaBinding qsa_sparse(const Tensor& q, const Tensor& gate, const Tensor& positions, const Tensor& selected,
                PagedKVLayerView cache, PagedKVLayerView staged, const QsaWorkload& workload,
                MemoryArena& work, Tensor& out, CudaExecutionView exec) {
    const bool tuned = use_tuned_qsa(q.ne[0], q.ne[1], cache.num_kv_heads, workload.flexible);
    const bool protected_kv = cache.storage == KvCacheStorage::Int8HadamardVector;
    const auto binding = qsa_binding(true, tuned, protected_kv, q.ne[2], workload,
        supports_tiled_selected_attention(exec.capabilities(), workload.compression));
    if (binding == QsaBinding::Paged || binding == QsaBinding::ProtectedTiled) {
        if (binding == QsaBinding::ProtectedTiled)
            attend_protected_tiled(q, &selected, out, positions, workload.visible, staged, work, exec);
        else
            ops::paged_attention(q, positions, &selected, 1.f / std::sqrt(float(q.ne[0])),
                                 staged, out, exec);
        auto flat = out.view({q.ne[0] * q.ne[1], q.ne[2]});
        scale_sigmoid(flat, gate, exec);
    } else if (binding == QsaBinding::ProtectedWaves || binding == QsaBinding::Bf16Waves) {
        attend_waves(q, &selected, gate, out, workload.frontier, workload.visible, staged, work, exec);
    } else if (binding == QsaBinding::SelectedInt8) {
        attend_selected_int8(q, selected, gate, out, positions, workload.context_capacity,
                             staged, work, exec, workload.compression, workload.short_grouped);
    } else if (binding == QsaBinding::SelectedTiled) {
        attend_selected_tiled(q, selected, gate, out, positions, workload.visible, cache, work, exec);
    } else {
        attend_selected(q, selected, gate, out, cache, work, exec);
    }
    return binding;
}

void attend_fresh_bf16(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                       Tensor& out, CudaExecutionView exec) {
    fresh_attention<<<dim3(q.ne[1], q.ne[2]), 256, 0, exec.stream()>>>(
        bf(q), bf(k), bf(v), bf(gate), bf(out), q.ne[1], k.ne[1]);
    CUDA_CHECK(hipGetLastError());
}

void attend_protected_tiled(const Tensor& q, const Tensor* selected, Tensor& out,
                            const Tensor& positions, int visible, PagedKVLayerView cache,
                            MemoryArena& work, CudaExecutionView exec) {
    using namespace shifter_native::ops::detail;
    namespace common = shifter_native::ops::common;
    using G = CausalD256H16Kv2;
    using S = Int8VectorWarpSchedule<64,32>;  // gfx12: 64 KiB LDS (SM86 <128,64> stages 97 KiB)
    const auto scope = work.scope();
    const int width = q.ne[2];
    const auto batch = single_row_paged_kv_batch_view(ConstPagedKVLayerView(cache));
    const auto planes = make_quantized_causal_cache_view<Int8KvReadView>(batch);
    const auto run = [&]<typename Metadata>(Metadata metadata) {
        // gfx12: the WMMA form of int8_vector_warp_mma_kernel, bitwise identical (vector_wmma.cuh).
        constexpr auto kernel = int8_vector_wmma_kernel<G,S,Metadata,false,CausalKvPartition,true,2>;
        const auto bytes = common::prepare_shared<S::kSharedBytes,kernel,true>();
        kernel<<<dim3(G::QHeads,common::div_up(width,S::kQueryRows)),2*S::kThreads,bytes,exec.stream()>>>(
            bf(q),planes.keys,planes.values,planes.key_scales,planes.value_scales,metadata,
            static_cast<const int*>(positions.data),0.0625f,bf(out),width,{},{});
    };
    if (selected) {
        const int words = (visible + 31) / 32;
        auto bitmap = work.alloc(DType::I32,{words,width});
        auto* bits = static_cast<unsigned*>(bitmap.data);
        selected_bitmap<<<width,128,0,exec.stream()>>>(static_cast<const int*>(selected->data),
            bits,selected->ne[0]-1,words);
        run(IndexedTileMetadata{planes.tables,bits,words});
    } else {
        run(shifter_native::ops::detail::kv::DirectMetadata{planes.tables});
    }
    CUDA_CHECK(hipGetLastError());
}

void attend_waves(const Tensor& q, const Tensor* selected, const Tensor& gate, Tensor& out,
                       int first, int visible, PagedKVLayerView cache, MemoryArena& work, CudaExecutionView exec) {
    namespace waves = shifter_native::ops::detail::vector_waves;
    const auto scope = work.scope();
    const int tokens = q.ne[2], pairs = (tokens + waves::kTokens - 1) / waves::kTokens;
    const auto batch = single_row_paged_kv_batch_view(ConstPagedKVLayerView(cache));
    const dim3 grid(pairs, waves::kHeads / waves::kGroup);
    const unsigned* groups = nullptr;
    if (selected) {
        auto lists = work.alloc(DType::I32, {waves::kUnionStride, pairs});
        waves::unite_selections<<<pairs, 128, 0, exec.stream()>>>(static_cast<const int*>(selected->data), selected->ne[0], tokens,
            (visible + 3) / 4, static_cast<unsigned*>(lists.data));
        groups = static_cast<const unsigned*>(lists.data);
    }
    if (cache.storage == KvCacheStorage::BFloat16) {
        const auto* keys = static_cast<const B*>(cache.k_pages.data());
        const auto* values = static_cast<const __half*>(cache.v_pages.data());
        const auto* pages = static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data);
        if (selected)
            waves::bf16_wave_attention<true><<<grid, 32, 0, exec.stream()>>>(bf(q), bf(gate), bf(out), keys, values, pages, groups, first, tokens, visible);
        else
            waves::bf16_wave_attention<false><<<grid, 32, 0, exec.stream()>>>(bf(q), bf(gate), bf(out), keys, values, pages, groups, first, tokens, visible);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    const auto planes = shifter_native::ops::detail::make_quantized_causal_cache_view<shifter_native::ops::detail::Int8KvReadView>(batch);
    if (selected) {
        waves::int8_wave_attention<true><<<grid, 32, 0, exec.stream()>>>(bf(q), bf(gate), bf(out), planes.keys, planes.values,
            planes.key_scales, planes.value_scales, planes.tables, groups, first, tokens);
    } else {
        waves::int8_wave_attention<false><<<grid, 32, 0, exec.stream()>>>(bf(q), bf(gate), bf(out), planes.keys, planes.values,
            planes.key_scales, planes.value_scales, planes.tables, nullptr, first, tokens);
    }
    CUDA_CHECK(hipGetLastError());
}

void attend_selected_tiled(const Tensor& q, const Tensor& selected, const Tensor& gate, Tensor& out,
                           const Tensor& positions, int visible, PagedKVLayerView cache,
                           MemoryArena& work, CudaExecutionView exec) {
    namespace detail = shifter_native::ops::detail;
    namespace common = shifter_native::ops::common;
    using Geometry = detail::CausalD256H16Kv2;
    using Schedule = detail::Bf16KvTiledMmaSchedule<64, 32>;  // gfx12: 64 KiB LDS (SM86 <64,64> stages 96 KiB)
    constexpr auto kernel = detail::bf16_kv_tiled_mma_kernel<Geometry, Schedule, IndexedTileMetadata>;
    const auto scope = work.scope();
    const int count = q.ne[2], words = (visible + 31) / 32;
    auto bitmap = work.alloc(DType::I32, {words, count});
    auto* bits = static_cast<unsigned*>(bitmap.data);
    selected_bitmap<<<count, 128, 0, exec.stream()>>>(static_cast<const int*>(selected.data),
        bits, selected.ne[0] - 1, words);
    const auto bytes = common::prepare_shared<detail::bf16_kv_tiled_shared_bytes<Geometry, Schedule>,
                                               kernel, true>();
    const dim3 grid(common::div_up(count, Schedule::kQueryRows), Geometry::QHeads);
    const IndexedTileMetadata meta{
        static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data), bits, words};
    kernel<<<grid, Schedule::kThreads, bytes, exec.stream()>>>(bf(q),
        static_cast<const B*>(cache.k_pages.data()), static_cast<const __half*>(cache.v_pages.data()),
        meta, static_cast<const int*>(positions.data), 0.0625f, bf(out), count);
    CUDA_CHECK(hipGetLastError());
    auto flat = out.view({q.ne[0] * q.ne[1], count});
    scale_sigmoid(flat, gate, exec);
}

void attend_selected(const Tensor& q, const Tensor& selected, const Tensor& gate, Tensor& out,
                     PagedKVLayerView cache, MemoryArena& work, CudaExecutionView exec) {
    const int count = selected.ne[1], capacity = selected.ne[0] - 1, heads = q.ne[1];
    const auto map = [](const PagedPlaneView& plane) {
        return PagePlane{static_cast<const char*>(plane.data()), int(plane.row_stride_bytes()),
                         int(plane.head_stride_bytes())};
    };
    const auto* positions = static_cast<const int*>(selected.data);
    const auto* pages = static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data);
    const auto k = map(cache.k_pages), v = map(cache.v_pages);
    const auto scope = work.scope();

    if (heads == cache.num_kv_heads * 8 && exec.capabilities().capability >= 80) {
        const int groups = count * cache.num_kv_heads;
        const auto launch = [&]<int Tile>(int target_splits) {
            const int splits = std::min(target_splits, (capacity + Tile - 1) / Tile);
            const dim3 grid(count, cache.num_kv_heads, splits);
            if (splits == 1) {
                indexed_attention_tensor<Tile, true><<<grid, Tile * 2, 0, exec.stream()>>>(
                    bf(q), positions, bf(gate), bf(out), nullptr, pages, k, v, capacity, heads);
            } else {
                auto partials = allocate_qsa_partials(work, kHeadDim, heads, splits, count);
                auto* data = static_cast<float*>(partials.data);
                indexed_attention_tensor<Tile, false><<<grid, Tile * 2, 0, exec.stream()>>>(
                    bf(q), positions, bf(gate), bf(out), data, pages, k, v, capacity, heads);
                merge_attention<true><<<dim3(count, heads), kHeadDim, 0, exec.stream()>>>(
                    data, bf(gate), bf(out), splits, heads);
            }
        };
        // Long prefills already have many query groups. Reserve more splits for
        // shorter chunks where parallelizing over the selected keys matters.
        if (count < 16) {
            const int splits = std::clamp((exec.multiprocessor_count() + groups - 1) / groups, 8, 64);
            launch.template operator()<32>(splits);
        } else if (groups > 16 * exec.multiprocessor_count()) {
            launch.template operator()<64>(2);
        } else {
            launch.template operator()<32>(groups > 2 * exec.multiprocessor_count() ? 4 : 8);
        }
    } else {
        const int splits = qsa_scalar_partitions(capacity);
        auto partials = allocate_qsa_partials(work, kHeadDim, heads, splits, count);
        auto* data = static_cast<float*>(partials.data);
        indexed_attention<<<dim3(count, heads, splits), 32, 0, exec.stream()>>>(
            bf(q), positions, data, pages, k, v, capacity, heads, heads / cache.num_kv_heads);
        merge_attention<false><<<dim3(count, heads), kHeadDim, 0, exec.stream()>>>(
            data, bf(gate), bf(out), splits, heads);
    }
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::models::qwen4_moe
