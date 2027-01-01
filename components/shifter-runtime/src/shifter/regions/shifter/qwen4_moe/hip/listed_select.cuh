// SPDX-License-Identifier: Apache-2.0
// Index block selection for deep contexts without a table of scores. The scores of a sample of the blocks give every row a limit that
// about twice the wanted number of blocks reach. The scoring kernel then lists only the blocks that reach it, and the best 512 of a
// row's list are kept. The scores are the ones of protected_index_mma and the kept blocks the ones of qsa_select (of equal ones the
// lower ids). A row whose list came out too short or too long goes through all of its blocks once more, so the sample decides about
// the time only.
#pragma once

#include "shifter/regions/shifter/qwen4_moe/hip/register_select.cuh"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace shifter_native::models::qwen4_moe::listed_select {
namespace {
using register_select::count;
using register_select::kKeep;
using register_select::kRatio;
using register_select::kStride;
using register_select::lanes;
using register_select::uniform;
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int kDim = 128, kHeads = 4, kTile = 128, kWaves = 8, kWaveRows = 16;
constexpr int kAimed = 1024;        // blocks that should reach a row's limit
constexpr int kListed = 1536;       // entries of a part of a row's list
constexpr int kTaken = 1536;        // entries of all parts together that the last kernel takes
constexpr int kMostParts = 8;
constexpr int kLeastBlocks = 8192;  // with fewer the table of scores is faster

struct Entry { int score, block; };  // the bits of a score above 0

struct Index {
    const unsigned* queries;        // INT8 codes, four heads of 128 a row
    const float* meta;              // of a head: its scale, the column kept out of the codes and what that column lacks
    const signed char* keys;
    const __half* scales;
    int blocks, rows, first;        // row r belongs to the token first + r
    __device__ __forceinline__ int complete(int row) const { return (first + row + 1) / kRatio; }
};

// A tile of keys in shared memory: 32 words of codes, then the key's scale. The pitch spreads the reads of a column over the banks.
constexpr int kPitch = 36;
using KeyTile = unsigned[kTile][kPitch];

// Sixteen queries of a wave as the matrix unit takes them. Lane l has row l % 16 and gets its scores of eight keys, those of its half.
struct Queries {
    v2i codes[kHeads][8];
    float scale[kHeads], rest[kHeads];
    unsigned column[kHeads];
    __device__ __forceinline__ void load(const Index& index, int row) {
        const int half = threadIdx.x % 32 / 16;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const auto* fragments = reinterpret_cast<const uint2*>(index.queries) + std::size_t(kHeads * row + h) * (kDim / 8);
#pragma unroll
            for (int s = 0; s < 8; ++s) codes[h][s] = v2i{int(fragments[2 * s + half].x), int(fragments[2 * s + half].y)};
            const float* m = index.meta + 3 * (std::size_t(kHeads) * row + h);
            scale[h] = m[0];
            column[h] = unsigned(int(m[1]));
            rest[h] = m[2];
        }
    }
    // The scores of sixteen keys, as protected_index_mma has them: of keys[8 * (lane / 16) + e] in total[e].
    __device__ __forceinline__ void score(const unsigned (*keys)[kPitch], float (&total)[8]) const {
        const int lane = threadIdx.x % 32, half = lane / 16;
        const auto* own = reinterpret_cast<const uint2*>(keys[lane % 16]) + half;
        v8i sums[kHeads]{};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 k = own[2 * s];
#pragma unroll
            for (int h = 0; h < kHeads; ++h)
                sums[h] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i{int(k.x), int(k.y)}, true, codes[h][s], sums[h], false);
        }
        const unsigned (*eight)[kPitch] = keys + 8 * half;
        float key_scale[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) key_scale[e] = __uint_as_float(eight[e][32]);
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const auto* codes_at = reinterpret_cast<const signed char*>(eight) + column[h];
            int code[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) code[e] = codes_at[4 * kPitch * e];
            // All eight reads are issued before the first is waited for.
            asm volatile("" : "+v"(code[0]), "+v"(code[1]), "+v"(code[2]), "+v"(code[3]), "+v"(code[4]), "+v"(code[5]), "+v"(code[6]), "+v"(code[7]));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float value = fmaf(float(sums[h][e]), scale[h], rest[h] * code[e]);
                const float activated = fmaxf(0.f, value * key_scale[e]);
                total[e] = h ? total[e] + activated : activated;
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

// The scores (their bits) of the sampled blocks, -1 for those that a row does not see and past the last. `stride`: ints between the
// rows of `out`, a multiple of four, with room for a whole tile.
__global__ __launch_bounds__(128, 8) void score_sample(const Index index, int* __restrict__ out, int stride, int samples, int step) {
    __shared__ __align__(16) KeyTile keys;
    const int thread = threadIdx.x, lane = thread % 32, half = lane / 16, row = 64 * blockIdx.x + kWaveRows * (thread / 32) + lane % 16;
#pragma unroll
    for (int packet = thread; packet < kTile * 8; packet += 128) {
        const int i = min(samples - 1, kTile * int(blockIdx.y) + packet / 8), column = packet % 8, block = sampled(i, step);
        reinterpret_cast<uint4*>(keys[packet / 8])[column] = reinterpret_cast<const uint4*>(index.keys)[std::size_t(block) * 8 + column];
        if (column == 0) keys[packet / 8][32] = __float_as_uint(__half2float(index.scales[block]));
    }
    Queries queries;
    queries.load(index, min(row, index.rows - 1));
    __syncthreads();
    const int complete = index.complete(row);
#pragma unroll 1
    for (int start = 0; start < kTile && kTile * int(blockIdx.y) + start < samples; start += 16) {
        float total[8];
        queries.score(keys + start, total);
        const int first = kTile * blockIdx.y + start + 8 * half;
        int bits[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) bits[e] = first + e < samples && sampled(first + e, step) < complete ? __float_as_int(total[e]) : -1;
        if (row >= index.rows) continue;
        auto* to = reinterpret_cast<int4*>(out + std::size_t(row) * stride + first);
        to[0] = make_int4(bits[0], bits[1], bits[2], bits[3]);
        to[1] = make_int4(bits[4], bits[5], bits[6], bits[7]);
    }
}

// A row's limit: the `wanted`-th best of its samples, rounded down a little, and at least the smallest score above 0.
template<int Slices>
__global__ __launch_bounds__(32) void set_limits(const int* __restrict__ scores, int stride, int samples, int wanted, int* __restrict__ limits) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const auto* quads = reinterpret_cast<const int4*>(scores + std::size_t(row) * stride);
    int4 keys[Slices];
#pragma unroll
    for (int s = 0; s < Slices; ++s) keys[s] = 4 * (32 * s + lane) < samples ? quads[32 * s + lane] : make_int4(-1, -1, -1, -1);
    int limit = 0;
    for (int bit = 30; bit >= 14; --bit) {
        const int next = limit | 1 << bit;
        unsigned reached = 0;
#pragma unroll
        for (int s = 0; s < Slices; ++s) reached += count(keys[s].x >= next) + count(keys[s].y >= next) + count(keys[s].z >= next) + count(keys[s].w >= next);
        if (reached >= unsigned(wanted)) limit = next;
    }
    if (lane == 0) limits[row] = max(limit, 1);
}

// Lists the blocks of a part of the index that reach the rows' limits, in the order of their ids. A wave owns sixteen rows, so their
// lists need no atomic counters. counts[row * parts + part] is how many there were, listed or not.
__global__ __launch_bounds__(32 * kWaves, 8) void list_blocks(const Index index, const int* __restrict__ limits, Entry* __restrict__ lists,
                                                              int* __restrict__ counts, int parts) {
    constexpr int Threads = 32 * kWaves, Loads = kTile * 8 / Threads;
    __shared__ __align__(16) KeyTile keys;
    const int thread = threadIdx.x, lane = thread % 32, half = lane / 16, part = blockIdx.y;
    const int row_base = kWaveRows * (kWaves * blockIdx.x + thread / 32), row = row_base + lane % 16, own = min(row, index.rows - 1);
    const int tiles = (index.blocks + kTile - 1) / kTile, end = tiles * (part + 1) / parts, complete = index.complete(row);
    Queries queries;
    queries.load(index, own);
    const int limit = row < index.rows ? limits[row] : INT_MAX;
    Entry* const list = lists + (std::size_t(own) * parts + part) * kListed;
    unsigned used = 0;
    static_assert(Loads == 4);
    uint4 next0{}, next1{}, next2{}, next3{};
    float next_scale = 0.f;
    const auto packet_of = [&](int tile, int j) {
        const int packet = thread + j * Threads, block = min(index.blocks - 1, tile * kTile + packet / 8);
        return reinterpret_cast<const uint4*>(index.keys)[std::size_t(block) * 8 + packet % 8];
    };
    const auto load = [&](int tile) {
        next0 = packet_of(tile, 0);
        next1 = packet_of(tile, 1);
        next2 = packet_of(tile, 2);
        next3 = packet_of(tile, 3);
        if (thread < kTile) next_scale = __half2float(index.scales[min(index.blocks - 1, tile * kTile + thread)]);
    };
    const auto store = [&](int j, const uint4& packet) { reinterpret_cast<uint4*>(keys[(thread + j * Threads) / 8])[thread % 8] = packet; };
    int tile = tiles * part / parts;
    if (tile < end) load(tile);
    for (; tile < end; ++tile) {
        __syncthreads();
        store(0, next0);
        store(1, next1);
        store(2, next2);
        store(3, next3);
        if (thread < kTile) keys[thread][32] = __float_as_uint(next_scale);
        if (tile + 1 < end) load(tile + 1);
        __syncthreads();
        if (row_base >= index.rows) continue;
        const bool all_visible = (tile + 1) * kTile <= index.complete(0);
#pragma unroll 1
        for (int start = 0; start < kTile; start += 16) {
            const int first = tile * kTile + start + 8 * half;
            float total[8];
            queries.score(keys + start, total);
            if (!all_visible) {
#pragma unroll
                for (int e = 0; e < 8; ++e) if (first + e >= complete) total[e] = -1.f;
            }
            bool listed[8];
            unsigned here = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) here += listed[e] = __float_as_int(total[e]) >= limit;
            // The other half of the wave has the row's other eight keys; the lower ones come first.
            const unsigned other = __builtin_amdgcn_permlanex16(here, here, 0x76543210u, 0xfedcba98u, true, false);
            unsigned at = used + (half ? other : 0u);
            used += here + other;
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (listed[e]) {
                    if (at < unsigned(kListed)) list[at] = Entry{__float_as_int(total[e]), first + e};
                    ++at;
                }
        }
    }
    if (lane < 16 && row < index.rows) counts[row * parts + part] = int(used);
}

constexpr int kSlices = kTaken / 32;

// How many of a wave's `slices` times 32 scores reach `least`.
__device__ __forceinline__ unsigned reached(const int (&score)[kSlices], int slices, int least) {
    unsigned n = 0;
#pragma unroll
    for (int g = 0; g < kSlices; g += 16)
        if (slices > g)
#pragma unroll
            for (int s = g; s < g + 16; ++s) n += count(score[s] >= least);     // 0 in the slices that are not in use
    return n;
}
// The score of the entry that ranks `keep`-th, and in `of_equal` how many of the entries with that very score are kept.
__device__ __forceinline__ int last_kept(const int (&score)[kSlices], int slices, int keep, unsigned& of_equal) {
    int last = 0;
    for (int bit = 30; bit >= 0; --bit) {
        const int next = last | 1 << bit;
        if (reached(score, slices, next) >= unsigned(keep)) last = next;
    }
    of_equal = unsigned(keep) - reached(score, slices, last + 1);
    return last;
}
// Calls take(place, s) for every entry above `least` and for the first `of_equal` that equal it, in their order; s is the slice.
template<class Take>
__device__ __forceinline__ void each_kept(const int (&score)[kSlices], int slices, int least, unsigned of_equal, Take take) {
    unsigned place = 0, equal = 0;
#pragma unroll
    for (int s = 0; s < kSlices; ++s) {
            if (s % 8 == 0 && s >= slices) return;
            const unsigned same = lanes(score[s] == least);
            const bool mine = score[s] > least || (score[s] == least && equal + __builtin_amdgcn_mbcnt_lo(same, 0u) < of_equal);
            equal += __popc(same);
            const unsigned taken = lanes(mine);
            if (mine) take(place + __builtin_amdgcn_mbcnt_lo(taken, 0u), s);
            place += __popc(taken);
        }
}

// One row a wave: the best 512 of its listed blocks.
__global__ __launch_bounds__(32) void keep_best(const Index index, const int* __restrict__ limits, Entry* __restrict__ lists, const int* __restrict__ counts,
                                                int parts, int* __restrict__ selected) {
    const int row = blockIdx.x, lane = threadIdx.x, visible = index.first + row + 1, complete = visible / kRatio, keep = min(complete, kKeep);
    int* const out = selected + std::size_t(row) * kStride;
    if (lane < kRatio - 1) out[keep * kRatio + lane] = lane < visible % kRatio ? complete * kRatio + lane : -1;
    if (lane == 0) out[kStride - 1] = keep * kRatio + visible % kRatio;
    for (int i = keep * kRatio + kRatio - 1 + lane; i < kStride - 1; i += 32) out[i] = -1;

    Entry* const list = lists + std::size_t(row) * parts * kListed;
    // Lane p reads the length of part p; every lane then has them all.
    const int limit = int(uniform(unsigned(limits[row]))), length = lane < parts ? counts[row * parts + lane] : 0;
    int begin[kMostParts], total = 0;
    bool usable = lanes(length > kListed) == 0;
#pragma unroll
    for (int p = 0; p < kMostParts; ++p) {
        begin[p] = total;
        total += int(__builtin_amdgcn_readlane(unsigned(length), p));
    }
    usable = usable && total <= kTaken && (total >= keep || limit == 1);
    const auto place_of = [&](int s) {
        const int i = 32 * s + lane;
        int at = i;
#pragma unroll
        for (int p = 1; p < kMostParts; ++p) if (p < parts && i >= begin[p]) at = p * kListed + i - begin[p];
        return at;
    };
    int score[kSlices];
    int slices = (total + 31) / 32;
#pragma unroll
    for (int s = 0; s < kSlices; ++s) score[s] = usable && 32 * s + lane < total ? list[place_of(s)].score : 0;

    if (!usable) {
        // Every block in turn, with the 512th best so far as the limit. The list is one piece here.
        __shared__ unsigned query[kHeads * kDim / 4];
#pragma unroll
        for (int i = 0; i < 4; ++i) query[32 * i + lane] = index.queries[std::size_t(row) * 128 + 32 * i + lane];
        float scale[kHeads], rest[kHeads];
        int column[kHeads];
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float* m = index.meta + 3 * (std::size_t(kHeads) * row + h);
            scale[h] = m[0];
            column[h] = int(m[1]);
            rest[h] = m[2];
        }
#pragma unroll
        for (int p = 0; p < kMostParts; ++p) begin[p] = p ? INT_MAX : 0;
        const auto fetch = [&] {
            __threadfence();
            slices = (total + 31) / 32;
#pragma unroll
            for (int s = 0; s < kSlices; ++s) score[s] = 32 * s + lane < total ? list[32 * s + lane].score : 0;
        };
        int least = 1;
        total = 0;
        for (int base = 0; base < complete; base += 32) {
            const int block = min(base + lane, complete - 1);
            const auto* key = index.keys + std::size_t(block) * kDim;
            const float key_scale = __half2float(index.scales[block]);
            float sum = 0.f;
#pragma unroll 1
            for (int h = 0; h < kHeads; ++h) {
                int dot = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 k = reinterpret_cast<const uint4*>(key)[i], q = reinterpret_cast<const uint4*>(query)[8 * h + i];
                    dot = __builtin_amdgcn_sudot4(true, k.x, true, q.x, dot, false);
                    dot = __builtin_amdgcn_sudot4(true, k.y, true, q.y, dot, false);
                    dot = __builtin_amdgcn_sudot4(true, k.z, true, q.z, dot, false);
                    dot = __builtin_amdgcn_sudot4(true, k.w, true, q.w, dot, false);
                }
                const float value = fmaf(float(dot), scale[h], rest[h] * int(key[column[h]]));
                const float activated = fmaxf(0.f, value * key_scale);
                sum = h ? sum + activated : activated;
            }
            const bool listed = base + lane < complete && __float_as_int(sum) >= least;
            const unsigned mine = lanes(listed);
            if (listed) list[total + __builtin_amdgcn_mbcnt_lo(mine, 0u)] = Entry{__float_as_int(sum), block};
            total += __popc(mine);
            if (total > kTaken - 32) {
                fetch();
                unsigned of_equal;
                const int last = last_kept(score, slices, kKeep, of_equal);
                int blocks[kSlices];
#pragma unroll
                for (int s = 0; s < kSlices; ++s) blocks[s] = 32 * s + lane < total ? list[32 * s + lane].block : 0;
                __threadfence();
                each_kept(score, slices, last, of_equal, [&](unsigned place, int s) { list[place] = Entry{score[s], blocks[s]}; });
                total = kKeep;
                least = last + 1;
            }
        }
        fetch();
    }

    const auto write = [&](unsigned place, int block) {
        const int token = block * kRatio;
        reinterpret_cast<int4*>(out)[place] = make_int4(token, token + 1, token + 2, token + 3);
    };
    unsigned of_equal = 0;
    const int last = total >= keep ? last_kept(score, slices, keep, of_equal) : 0;
    each_kept(score, slices, last, of_equal, [&](unsigned place, int s) { write(place, list[place_of(s)].block); });
    if (total >= keep) return;
    // Fewer blocks than wanted score above 0. The lowest ids of the others fill up; they are all below `keep`.
    __shared__ unsigned listed[kKeep / 32];
    if (lane < kKeep / 32) listed[lane] = 0;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    for (int s = 0; s < slices; ++s) {
        const int block = 32 * s + lane < total ? list[place_of(s)].block : kKeep;
        if (block < kKeep) atomicOr(&listed[block / 32], 1u << (block % 32));
    }
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    unsigned place = unsigned(total);
    for (int w = 0; w < kKeep / 32; ++w) {
        const int block = 32 * w + lane;
        const bool free = block < complete && !(listed[w] >> lane & 1u);
        const unsigned mine = lanes(free), at = place + __builtin_amdgcn_mbcnt_lo(mine, 0u);
        if (free && at < unsigned(keep)) write(at, block);
        place += __popc(mine);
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
    p.sample_stride = (p.samples + 15) / 16 * 16 + 32;
    if (p.sample_stride % 1024 == 0) p.sample_stride += 32;     // see qsa_score_row_stride
    // Four workgroups of the scoring kernel run on a WGP at a time.
    const int groups = (rows + kWaveRows * kWaves - 1) / (kWaveRows * kWaves);
    for (p.parts = std::clamp(4 * multiprocessors / groups, 1, kMostParts); p.parts; --p.parts) {
        p.counts_at = aligned(std::size_t(rows) * p.sample_stride * sizeof(int));
        p.limits_at = p.counts_at + aligned(std::size_t(rows) * p.parts * sizeof(int));
        p.lists_at = p.limits_at + aligned(std::size_t(rows) * sizeof(int));
        p.bytes = p.lists_at + std::size_t(rows) * p.parts * kListed * sizeof(Entry);
        if (p.bytes <= most) break;
    }
    return p;
}

void launch(const Index& index, const Plan& p, void* scratch, int* selected, hipStream_t stream) {
    auto* bytes = static_cast<std::uint8_t*>(scratch);
    auto* sample = reinterpret_cast<int*>(bytes);
    auto* counts = reinterpret_cast<int*>(bytes + p.counts_at);
    auto* limits = reinterpret_cast<int*>(bytes + p.limits_at);
    auto* lists = reinterpret_cast<Entry*>(bytes + p.lists_at);
    score_sample<<<dim3((index.rows + 63) / 64, (p.samples + kTile - 1) / kTile), 128, 0, stream>>>(index, sample, p.sample_stride, p.samples, p.step);
    const int wanted = kAimed / p.step;
    if (p.samples <= 2048) set_limits<16><<<index.rows, 32, 0, stream>>>(sample, p.sample_stride, p.samples, wanted, limits);
    else set_limits<32><<<index.rows, 32, 0, stream>>>(sample, p.sample_stride, p.samples, wanted, limits);
    constexpr int GroupRows = kWaveRows * kWaves;
    list_blocks<<<dim3((index.rows + GroupRows - 1) / GroupRows, p.parts), 32 * kWaves, 0, stream>>>(index, limits, lists, counts, p.parts);
    keep_best<<<index.rows, 32, 0, stream>>>(index, limits, lists, counts, p.parts, selected);
}
} // namespace
} // namespace shifter_native::models::qwen4_moe::listed_select
