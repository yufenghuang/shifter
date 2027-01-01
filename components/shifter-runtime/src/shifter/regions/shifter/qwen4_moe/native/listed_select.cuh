// SPDX-License-Identifier: Apache-2.0
// Index block selection for deep contexts without a table of scores (the CUDA form of hip/listed_select.cuh). The scores of a sample of
// the blocks give every row a limit that about twice the wanted number of blocks reach. The scoring kernel then lists only the blocks
// that reach it, and the best 512 of a row's list are kept. The scores are the ones of protected_index_mma and the kept blocks the ones
// of qsa_select (of equal ones the lower ids). A row whose list came out too short or too long goes through all of its blocks once more,
// so the sample decides about the time only.
#pragma once

#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/regions/shifter/qwen4_moe/native/partitioned_index.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace shifter_native::models::qwen4_moe::listed_select {
namespace {
using partitioned_index::id_from_order_key;
using partitioned_index::score_id_order_key;

constexpr int kKeep = partitioned_index::kIndexerSelected, kRatio = 4, kStride = (kKeep + 1) * kRatio;
constexpr int kDim = 128, kHeads = 4, kTile = 128, kSub = 32, kWarpRows = 16, kRows = 64;
constexpr int kAimed = 1024;            // blocks that should reach a row's limit
constexpr int kListed = 1536;           // entries of a part of a row's list
constexpr int kTaken = 2048;            // entries of all parts together that the last kernel takes
constexpr int kMostParts = 8;
constexpr int kLeastBlocks = 8192, kMostBlocks = 65536;

struct Index {
    const unsigned* queries;            // INT8 codes, four heads of 128 a row
    const float* meta;                  // of a head: its scale, the column kept out of the codes and what that column lacks
    const signed char* keys;
    const __half* scales;
    int blocks, rows, first;            // row r belongs to the token first + r
    __device__ __forceinline__ int complete(int row) const { return (first + row + 1) / kRatio; }
};

// A tile of keys in shared memory: 32 words of codes, then the key's scale. The pitch spreads the reads of a column over the banks.
using KeyTile = unsigned[kTile][36];

template<class Block>
__device__ __forceinline__ void load_keys(const Index& index, KeyTile& tile, Block block_of) {
#pragma unroll
    for (int packet = threadIdx.x; packet < kTile * 8; packet += 128) {
        const int block = block_of(packet / 8);
        const auto* from = reinterpret_cast<const uint4*>(index.keys) + std::size_t(block) * 8 + packet % 8;
        const unsigned to = static_cast<unsigned>(__cvta_generic_to_shared(reinterpret_cast<uint4*>(tile[packet / 8]) + packet % 8));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(to), "l"(from));
    }
    tile[threadIdx.x][32] = __float_as_uint(__half2float(index.scales[block_of(threadIdx.x)]));
    asm volatile("cp.async.commit_group;\n" ::);
}

// Sixteen queries of a warp. Lane l holds rows l / 4 and 8 + l / 4 and gets their scores of the keys 8n + 2 * (l % 4) + j.
struct Queries {
    unsigned a[2][2][4][4];
    float meta[2][kHeads][2];
    int column[2][kHeads];
    __device__ __forceinline__ void load(const Index& index, int row_base) {
        const int group = threadIdx.x % 32 / 4, member = threadIdx.x % 4;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int row = min(index.rows - 1, row_base + 8 * p + group);
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int s = 0; s < 4; ++s)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned* from = index.queries + std::size_t(kHeads * row + 2 * q + h) * 32 + 8 * s + member;
                        a[p][q][s][h] = from[0];
                        a[p][q][s][2 + h] = from[4];
                    }
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                const float* m = index.meta + 3 * (std::size_t(kHeads) * row + h);
                meta[p][h][0] = m[0];
                meta[p][h][1] = m[2];
                column[p][h] = int(m[1]);
            }
        }
    }
    __device__ __forceinline__ void score(const unsigned (*keys)[36], float (&total)[2][kSub / 8][2]) const {
        const int group = threadIdx.x % 32 / 4, member = threadIdx.x % 4;
        int acc[2][2][kSub / 8][4]{};
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int n = 0; n < kSub / 8; ++n) {
                const auto* b = keys[8 * n + group] + 8 * s + member;
                const unsigned b0 = b[0], b1 = b[4];
#pragma unroll
                for (int p = 0; p < 2; ++p)
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        auto& c = acc[p][q][n];
                        const auto& r = a[p][q][s];
                        ops::common::mma_s8(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b0, b1);
                    }
            }
#pragma unroll
        for (int n = 0; n < kSub / 8; ++n)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto* key = keys[8 * n + 2 * member + j];
                const auto* codes = reinterpret_cast<const signed char*>(key);
                const float key_scale = __uint_as_float(key[32]);
#pragma unroll
                for (int p = 0; p < 2; ++p)
#pragma unroll
                    for (int h = 0; h < kHeads; ++h) {
                        float v = fmaf(float(acc[p][h / 2][n][2 * (h % 2) + j]), meta[p][h][0], meta[p][h][1] * codes[column[p][h]]);
                        v = fmaxf(0.f, v * key_scale);
                        total[p][n][j] = h ? total[p][n][j] + v : v;
                    }
            }
    }
};

// One block at a varying place of every `step`, so that no period of the text falls in with the sample.
__device__ __forceinline__ int sampled(int i, int step) {
    unsigned x = unsigned(i) * 0x9e3779b1u;
    x ^= x >> 15;
    return i * step + int((x * 0x85ebca77u >> 16) & unsigned(step - 1));
}

// The scores of the sampled blocks, -1 for those that a row does not see and past the last. `stride` has room for a whole tile.
__global__ __launch_bounds__(128, 3) void score_sample(const Index index, float* __restrict__ out, int stride, int samples, int step) {
    __shared__ __align__(16) KeyTile keys;
    const int row_base = kRows * blockIdx.x + kWarpRows * (threadIdx.x / 32), group = threadIdx.x % 32 / 4, member = threadIdx.x % 4;
    const int first = kTile * blockIdx.y;
    load_keys(index, keys, [&](int i) { return sampled(min(samples - 1, first + i), step); });
    Queries queries;
    queries.load(index, row_base);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
#pragma unroll 1
    for (int start = 0; start < kTile && first + start < samples; start += kSub) {
        float total[2][kSub / 8][2];
        queries.score(keys + start, total);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int row = row_base + 8 * p + group;
            if (row >= index.rows) continue;
            const int complete = index.complete(row);
#pragma unroll
            for (int n = 0; n < kSub / 8; ++n) {
                const int i = first + start + 8 * n + 2 * member;
                const auto seen = [&](int at, float value) { return at < samples && sampled(at, step) < complete ? value : -1.f; };
                *reinterpret_cast<float2*>(out + std::size_t(row) * stride + i) = make_float2(seen(i, total[p][n][0]), seen(i + 1, total[p][n][1]));
            }
        }
    }
}

// A row's limit: the `wanted`-th best of its samples, rounded down a little, and at least the smallest score above 0.
template<int Slices>
__global__ __launch_bounds__(32) void set_limits(const float* __restrict__ scores, int stride, int samples, int wanted, float* __restrict__ limits) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const auto* quads = reinterpret_cast<const int4*>(scores + std::size_t(row) * stride);
    int4 keys[Slices];
#pragma unroll
    for (int s = 0; s < Slices; ++s) keys[s] = 4 * (32 * s + lane) < samples ? quads[32 * s + lane] : make_int4(-1, -1, -1, -1);
    int limit = 0;
    for (int bit = 30; bit >= 14; --bit) {
        const int next = limit | 1 << bit;
        int reached = 0;
#pragma unroll
        for (int s = 0; s < Slices; ++s) reached += (keys[s].x >= next) + (keys[s].y >= next) + (keys[s].z >= next) + (keys[s].w >= next);
        if (__reduce_add_sync(~0u, reached) >= wanted) limit = next;
    }
    if (lane == 0) limits[row] = __int_as_float(max(limit, 1));
}

// Lists the blocks of a part of the index that reach the rows' limits. A warp owns sixteen rows, so their lists need no atomic counters.
// counts[row * parts + part] is how many there were, listed or not.
__global__ __launch_bounds__(128, 3) void list_blocks(const Index index, const float* __restrict__ limits, std::uint64_t* __restrict__ lists,
                                                      int* __restrict__ counts, int parts) {
    __shared__ __align__(16) KeyTile keys[2];
    const int part = blockIdx.y, row_base = kRows * blockIdx.x + kWarpRows * (threadIdx.x / 32), group = threadIdx.x % 32 / 4, member = threadIdx.x % 4;
    const int tiles = (index.blocks + kTile - 1) / kTile, end = tiles * (part + 1) / parts;
    const auto load = [&](int tile) { load_keys(index, keys[tile & 1], [&](int i) { return min(index.blocks - 1, tile * kTile + i); }); };
    int tile = tiles * part / parts;
    if (tile < end) load(tile);
    Queries queries;
    queries.load(index, row_base);
    float limit[2];
    int complete[2], used[2]{};
    std::uint64_t* list[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int row = row_base + 8 * p + group, own = min(row, index.rows - 1);
        limit[p] = limits[own];
        complete[p] = row < index.rows ? index.complete(row) : 0;       // a row past the last one sees nothing
        list[p] = lists + (std::size_t(own) * parts + part) * kListed;
    }
    for (; tile < end; ++tile) {
        if (tile + 1 < end) {
            load(tile + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_all;\n" ::);
        }
        __syncthreads();
        if (row_base < index.rows) {
#pragma unroll 1
            for (int start = 0; start < kTile; start += kSub) {
                float total[2][kSub / 8][2];
                queries.score(keys[tile & 1] + start, total);
                const int first = tile * kTile + start + 2 * member;
                unsigned hits = 0;
#pragma unroll
                for (int p = 0; p < 2; ++p)
#pragma unroll
                    for (int n = 0; n < kSub / 8; ++n)
#pragma unroll
                        for (int j = 0; j < 2; ++j)
                            hits |= unsigned(total[p][n][j] >= limit[p] && first + 8 * n + j < complete[p]) << (16 * p + 2 * n + j);
                // The four lanes of a row put their entries one after the other.
                const unsigned mine = unsigned(__popc(hits & 0xffffu)) | unsigned(__popc(hits >> 16)) << 16;
                unsigned before = 0, all = 0;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const unsigned theirs = __shfl_sync(~0u, mine, m, 4);
                    if (m < member) before += theirs;
                    all += theirs;
                }
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int at = used[p] + int(before >> (16 * p) & 0xffffu);
                    used[p] += int(all >> (16 * p) & 0xffffu);
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (hits >> (16 * p + e) & 1u) {
                            if (at < kListed) list[p][at] = score_id_order_key(total[p][e / 2][e % 2], first + 8 * (e / 2) + e % 2);
                            ++at;
                        }
                }
            }
        }
        __syncthreads();
    }
    if (member == 0)
#pragma unroll
        for (int p = 0; p < 2; ++p)
            if (const int row = row_base + 8 * p + group; row < index.rows) counts[std::size_t(row) * parts + part] = used[p];
}

struct StoreBlocks {
    int4* out;
    __device__ __forceinline__ void operator()(int rank, std::uint64_t key) const {
        const int token = id_from_order_key(key) * kRatio;
        out[rank] = make_int4(token, token + 1, token + 2, token + 3);
    }
};

// The score of a block for a row, as Queries::score has it. For the rows whose lists cannot be used.
__device__ __forceinline__ float score_alone(const Index& index, const signed char* query, int row, int block) {
    const auto* packets = reinterpret_cast<const int4*>(index.keys) + std::size_t(block) * 8;
    int4 key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = packets[i];
    const auto* codes = reinterpret_cast<const signed char*>(key);
    const float key_scale = __half2float(index.scales[block]);
    float total = 0.f;
    for (int h = 0; h < kHeads; ++h) {
        const float* m = index.meta + 3 * (std::size_t(kHeads) * row + h);
        int dot = 0;
        for (int i = 0; i < kDim; ++i) dot += int(query[h * kDim + i]) * codes[i];
        const float v = fmaxf(0.f, fmaf(float(dot), m[0], m[2] * codes[int(m[1])]) * key_scale);
        total = h ? total + v : v;
    }
    return total;
}

// One row a workgroup: the best 512 of its listed blocks.
__global__ __launch_bounds__(256) void keep_best(const Index index, const float* __restrict__ limits, std::uint64_t* __restrict__ lists,
                                                 const int* __restrict__ counts, int parts, int* __restrict__ selected) {
    constexpr int Items = kTaken / 256;
    using partitioned_index::Top512Scan;
    __shared__ partitioned_index::Top512Storage<8, 2> storage;
    __shared__ unsigned query[kHeads * kDim / 4], listed[kKeep / 32];
    const int row = blockIdx.x, thread = threadIdx.x, visible = index.first + row + 1, complete = visible / kRatio, tail = visible % kRatio;
    int* const out = selected + std::size_t(row) * kStride;
    if (thread < kRatio - 1) out[kKeep * kRatio + thread] = thread < tail ? visible - tail + thread : -1;
    if (thread == 0) out[kStride - 1] = kKeep * kRatio + tail;
    const StoreBlocks store{reinterpret_cast<int4*>(out)};

    std::uint64_t* const list = lists + std::size_t(row) * parts * kListed;
    int begin[kMostParts], total = 0;
    bool usable = true;
#pragma unroll
    for (int p = 0; p < kMostParts; ++p) {
        const int length = p < parts ? counts[std::size_t(row) * parts + p] : 0;
        begin[p] = total;
        total += length;
        usable = usable && length <= kListed;
    }
    usable = usable && total <= kTaken && (total >= kKeep || __float_as_int(limits[row]) == 1);
    std::uint64_t keys[Items];
    if (usable) {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int i = 256 * j + thread;
            int at = i;
#pragma unroll
            for (int p = 1; p < kMostParts; ++p) if (p < parts && i >= begin[p]) at = p * kListed + i - begin[p];
            keys[j] = i < total ? list[at] : 0;
        }
        if (total >= kKeep) {
            partitioned_index::indexer_select_top512(keys, total, storage, store);
            return;
        }
        // Fewer blocks than wanted score above 0. The lowest ids of the others fill up; they are all below 512.
        if (thread < kKeep / 32) listed[thread] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (keys[j]) {
                store(256 * j + thread, keys[j]);
                if (const int block = id_from_order_key(keys[j]); block < kKeep) atomicOr(&listed[block / 32], 1u << (block % 32));
            }
        __syncthreads();
        const unsigned free = ~(listed[thread / 16] >> (2 * (thread % 16))) & 3u;
        int place;
        Top512Scan(storage.temp.scan).ExclusiveSum(__popc(free), place);
        place += total;
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (free >> j & 1u) {
                if (place < kKeep) store(place, score_id_order_key(0.f, 2 * thread + j));
                ++place;
            }
        return;
    }
    // Every block in turn beside the best 512 so far, which wait in the list's memory.
    if (thread < kHeads * kDim / 4) query[thread] = index.queries[std::size_t(row) * (kHeads * kDim / 4) + thread];
    __syncthreads();
    constexpr int Fresh = Items - 2;
#pragma unroll
    for (int j = 0; j < Items; ++j) keys[j] = 0;
    for (int base = 0; base < complete; base += 256 * Fresh) {
        // The entries in use come first, as the selection expects them.
        const int held = base ? kKeep : 0;
#pragma unroll 1
        for (int j = 0; j < Items; ++j) {
            const int i = 256 * j + thread, block = base + i - held;
            keys[j] = i < held ? list[i] : block < complete && block < base + 256 * Fresh
                ? score_id_order_key(score_alone(index, reinterpret_cast<const signed char*>(query), row, block), block) : 0;
        }
        const int count = held + min(256 * Fresh, complete - base);
        __syncthreads();
        if (base + 256 * Fresh >= complete) partitioned_index::select_top512(keys, count, storage, store);
        else partitioned_index::select_top512(keys, count, storage, partitioned_index::Top512StoreKeys{list});
        __syncthreads();
    }
}

// How a window of rows is split: parts of the index a row (0: `most` bytes are too few), a sample of one block in `step`, and where all of it lies.
struct Plan {
    int parts, step, samples, sample_stride;
    std::size_t counts_at, limits_at, lists_at, bytes;
};

Plan plan(int blocks, int rows, int multiprocessors, std::size_t most) {
    const auto aligned = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    Plan p{};
    p.step = blocks > 32768 ? 16 : blocks > 16384 ? 8 : 4;
    p.samples = blocks / p.step;
    p.sample_stride = (p.samples + kSub - 1) / kSub * kSub;
    // Three workgroups of the scoring kernel run on a multiprocessor at a time.
    for (p.parts = std::clamp(3 * multiprocessors / ((rows + kRows - 1) / kRows), 1, kMostParts); p.parts; --p.parts) {
        p.counts_at = aligned(std::size_t(rows) * p.sample_stride * sizeof(float));
        p.limits_at = p.counts_at + aligned(std::size_t(rows) * p.parts * sizeof(int));
        p.lists_at = p.limits_at + aligned(std::size_t(rows) * sizeof(float));
        p.bytes = p.lists_at + std::size_t(rows) * p.parts * kListed * sizeof(std::uint64_t);
        if (p.bytes <= most) break;
    }
    return p;
}

void launch(const Index& index, const Plan& p, void* scratch, int* selected, cudaStream_t stream) {
    auto* bytes = static_cast<std::uint8_t*>(scratch);
    auto* sample = reinterpret_cast<float*>(bytes);
    auto* counts = reinterpret_cast<int*>(bytes + p.counts_at);
    auto* limits = reinterpret_cast<float*>(bytes + p.limits_at);
    auto* lists = reinterpret_cast<std::uint64_t*>(bytes + p.lists_at);
    const int groups = (index.rows + kRows - 1) / kRows, wanted = kAimed / p.step;
    score_sample<<<dim3(groups, (p.samples + kTile - 1) / kTile), 128, 0, stream>>>(index, sample, p.sample_stride, p.samples, p.step);
    if (p.samples <= 2048) set_limits<16><<<index.rows, 32, 0, stream>>>(sample, p.sample_stride, p.samples, wanted, limits);
    else set_limits<32><<<index.rows, 32, 0, stream>>>(sample, p.sample_stride, p.samples, wanted, limits);
    list_blocks<<<dim3(groups, p.parts), 128, 0, stream>>>(index, limits, lists, counts, p.parts);
    keep_best<<<index.rows, 256, 0, stream>>>(index, limits, lists, counts, p.parts, selected);
}
} // namespace
} // namespace shifter_native::models::qwen4_moe::listed_select
