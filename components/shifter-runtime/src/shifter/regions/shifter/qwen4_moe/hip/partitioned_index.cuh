#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Partitioned top-K radix selection adapted from NInfer (85ccbb8).
#pragma once

#include <hipcub/block/block_radix_sort.hpp>
#include <hipcub/block/block_scan.hpp>
#include <climits>
#include <cstdint>

namespace shifter_native::models::qwen4_moe::partitioned_index {
namespace {
constexpr int kIndexerSelected = 512;
constexpr int kPartitionKeys = 4096;

__device__ __forceinline__ std::uint32_t ordered_score_bits(float value) {
    if (value == 0.0f) { value = 0.0f; }
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ std::uint64_t score_id_order_key(float value, std::int32_t id) {
    if (id == INT_MAX) { return 0; }
    return (static_cast<std::uint64_t>(ordered_score_bits(value)) << 32) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

__device__ __forceinline__ std::int32_t id_from_order_key(std::uint64_t key) {
    if (key == 0) { return INT_MAX; }
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

using Top512Scan = hipcub::BlockScan<int, 256>;

template <int Bits, int Copies>
struct Top512Storage {
    static constexpr int bins = 1 << Bits;

    union {
        int histogram[Copies][bins];
        unsigned differences[16];
        Top512Scan::TempStorage scan;
    } temp;

    std::uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
};

struct Top512StoreKeys {
    std::uint64_t* out;

    __device__ void operator()(int rank, std::uint64_t key) const { out[rank] = key; }
};

// Full radix selection over a unique score/id total order. Prefix refinement stops only
// when exactly the requested number of keys are at or above the prefix.
// The first count keys are valid; remaining entries are zero padding.
template <int Selected, int Items, int Bits, int Copies, class Store>
__device__ void select_top_keys(std::uint64_t (&keys)[Items], int count,
                              Top512Storage<Bits, Copies>& s, Store store) {
    constexpr int Bins = 1 << Bits;
    const int tid      = threadIdx.x;
    if (count <= Selected) {
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (j * 256 + tid < count) store(j * 256 + tid, keys[j]);
        return;
    }
    if (tid == 0) s.anchor = keys[0];
    __syncthreads();
    const auto anchor        = s.anchor;
    std::uint64_t difference = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) difference |= keys[j] ^ anchor;
    // OR of differences from any valid anchor gives the exact common prefix.
    const unsigned low  = __reduce_or_sync(0xffffffffu, unsigned(difference));
    const unsigned high = __reduce_or_sync(0xffffffffu, unsigned(difference >> 32));
    if (tid % 32 == 0) {
        s.temp.differences[tid / 32]     = low;
        s.temp.differences[8 + tid / 32] = high;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned lo = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
        const unsigned hi =
            __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[8 + tid] : 0u);
        if (tid == 0) {
            s.shift     = ((hi ? 63 - __clz(hi) : 31 - __clz(lo)) / Bits) * Bits;
            s.mask      = s.shift >= 64 - Bits ? 0 : (~std::uint64_t(0) << (s.shift + Bits));
            s.prefix    = anchor & s.mask;
            s.remaining = Selected;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= Bits) {
        for (int i = tid; i < Copies * Bins; i += 256) (&s.temp.histogram[0][0])[i] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const auto key = keys[j];
            const int bin =
                key && (key & s.mask) == s.prefix ? int((key >> shift) & (Bins - 1)) : Bins;
            // Unit increments compile to the hardware's combined shared-memory count.
            if (bin < Bins) atomicAdd(&s.temp.histogram[tid / 32 % Copies][bin], 1);
        }
        __syncthreads();
        int histogram = 0;
#pragma unroll
        for (int copy = 0; copy < Copies; ++copy) {
            if constexpr (Bins == 256)
                histogram += s.temp.histogram[copy][tid];
            else if (tid < Bins)
                histogram += s.temp.histogram[copy][tid];
        }
        __syncthreads();
        int below, total;
        Top512Scan(s.temp.scan).ExclusiveSum(histogram, below, total);
        const int above     = total - below - histogram;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + histogram >= remaining) {
            s.prefix |= std::uint64_t(tid) << shift;
            s.mask |= std::uint64_t(Bins - 1) << shift;
            s.remaining      = remaining - above;
            s.selected_count = histogram;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const auto threshold = s.prefix;
    int kept             = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += keys[j] >= threshold;
    int rank;
    Top512Scan(s.temp.scan).ExclusiveSum(kept, rank);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] >= threshold) store(rank++, keys[j]);
}
// Upper score words are ordered FP32 encodings. Cover the top four exponent
// intervals with 256 monotone bins, then rank the complete boundary bin by
// score and ID. Wide boundary bins use the general exact radix selection.
template <int Selected, int Items, int Bits, int Copies, class Store>
__device__ void select_partition_keys(std::uint64_t (&keys)[Items], int count,
                                      Top512Storage<Bits, Copies>& s, Store store) {
    static_assert(Items <= 16 && Bits == 8);
    if (count <= Selected) {
        select_top_keys<Selected>(keys, count, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, unsigned(keys[j] >> 32));
    highest = __reduce_max_sync(~0u, highest);
    if (lane == 0) s.temp.differences[tid / 32] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(~0u, tid < 8 ? s.temp.differences[tid] : 0);
        if (tid == 0) s.anchor = highest - (4u << 23);
    }
    __syncthreads();
    const auto base    = unsigned(s.anchor);
    const auto bin_for = [&](std::uint64_t key) {
        const unsigned score = unsigned(key >> 32);
        return min(255u, (max(base, score) - base) >> 17);
    };
    for (int i = tid; i < Copies * 256; i += 256) s.temp.histogram[i / 256][i % 256] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid / 32) % Copies][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < Copies; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int below;
    Top512Scan(s.temp.scan).ExclusiveSum(n, below);
    const int above = count - below - n;
    if (above < Selected && above + n >= Selected) {
        s.shift          = tid;
        s.remaining      = Selected - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    if (boundary > 128 && keep != boundary) {
        select_top_keys<Selected>(keys, count, s, store);
        return;
    }
    unsigned in = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const auto bin = bin_for(keys[j]);
        if (keys[j] && (bin > cutoff || (keep == boundary && bin == cutoff))) in |= 1u << j;
        if (keys[j] && bin == cutoff && keep != boundary) equal |= 1u << j;
    }
    int rank;
    // A partition has at most 4096 entries, so the two prefix counts fit
    // independently in the high and low halfwords of an integer scan.
    Top512Scan(s.temp.scan).ExclusiveSum((__popc(in) << 16) + __popc(equal), rank);
    __syncthreads();
    auto* ties = reinterpret_cast<std::uint64_t*>(s.temp.histogram);
    int i = rank >> 16, t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in & (1u << j)) store(i++, keys[j]);
        if (equal & (1u << j)) ties[t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const auto key = ties[tid];
        int better     = 0;
        for (int p = 0; p < boundary; ++p) better += ties[p] > key;
        if (better < keep) store(Selected - keep + better, key);
    }
}
// A 64-partition row carries up to 32768 candidates. Refine one 32-bit word
// per thread at a time. The low word breaks ties at the selected score.
struct IndexerMergeRadix {
    unsigned hist[8][256];
    hipcub::BlockScan<int, 1024>::TempStorage output_scan;
    unsigned prefix;
    int remaining, boundary_count;
};

template <int Items>
__device__ bool indexer_merge_cutoff(unsigned (&word)[Items], IndexerMergeRadix& s) {
    const int tid = threadIdx.x;
    unsigned mask = 0;
    if (tid == 0) s.prefix = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = tid; j < 2048; j += 1024) s.hist[j / 256][j % 256] = 0;
        __syncthreads();
        const unsigned prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const unsigned x = word[j];
            if (x && (x & mask) == prefix) atomicAdd(&s.hist[tid / 32 % 8][(x >> shift) & 255], 1u);
        }
        __syncthreads();
        int bin = 0;
        if (tid < 256) {
#pragma unroll
            for (int copy = 0; copy < 8; ++copy) bin += s.hist[copy][tid];
        }
        const int remaining = s.remaining;
        int below, total;
        hipcub::BlockScan<int, 1024>(s.output_scan).ExclusiveSum(bin, below, total);
        const int above = total - below - bin;
        __syncthreads();
        if (above < remaining && remaining <= above + bin) {
            s.prefix         = prefix | unsigned(tid) << shift;
            s.remaining      = remaining - above;
            s.boundary_count = bin;
        }
        __syncthreads();
        mask |= 255u << shift;
        if (s.boundary_count == s.remaining) return true;
    }
    return false;
}

template <int MaxParts, int LocalSelection, int Partition = kPartitionKeys, class Arguments>
__global__ __launch_bounds__(1024) void indexer_merge_large(const __grid_constant__ Arguments a) {
    constexpr int Items = MaxParts * LocalSelection / 1024;
    __shared__ IndexerMergeRadix radix;
    const int slot = blockIdx.x, visible = a.visible(slot);
    if (visible <= kIndexerSelected) {
        return;
    }
    if (visible <= Partition) return;
    const int last_part = (visible - 1) / Partition;
    const int valid =
        last_part * LocalSelection + min(LocalSelection, visible - last_part * Partition);
    const auto* input = a.candidates + std::int64_t(slot) * a.partitions * LocalSelection;
    unsigned word[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * 1024 + threadIdx.x;
        word[j]     = i < valid ? unsigned(input[i] >> 32) : 0;
    }
    const int budget = a.max_blocks;
    if (threadIdx.x == 0) radix.remaining = budget;
    const bool done      = indexer_merge_cutoff(word, radix);
    const unsigned score = radix.prefix;
    unsigned id_cutoff   = 0;
    if (!done) {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int i = j * 1024 + threadIdx.x;
            word[j]     = word[j] == score ? unsigned(input[i]) : 0;
        }
        __syncthreads();
        indexer_merge_cutoff(word, radix);
        id_cutoff = radix.prefix;
    }
    const auto threshold = (std::uint64_t(score) << 32) | id_cutoff;
    unsigned keep        = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * 1024 + threadIdx.x;
        if (i < valid && input[i] >= threshold) keep |= 1u << j;
    }
    int rank;
    hipcub::BlockScan<int, 1024>(radix.output_scan).ExclusiveSum(__popc(keep), rank);
    const auto column = a.column(slot);
    constexpr int block_width = 4;
    const int token_budget = budget * block_width;
    auto* selected = a.selected ? a.selected + std::int64_t(column) * a.selected_stride : nullptr;
    auto* ids = a.ids ? a.ids + std::int64_t(column) * kIndexerSelected : nullptr;
    if (selected && threadIdx.x < block_width - 1) {
        const int tail = a.tail(slot);
        selected[token_budget + threadIdx.x] = threadIdx.x < tail ? visible * block_width + threadIdx.x : -1;
        if (!threadIdx.x) selected[a.selected_stride - 1] = token_budget + tail;
    }
    while (keep) {
        const int j = __ffs(keep) - 1;
        const int id = id_from_order_key(input[j * 1024 + threadIdx.x]);
        if (selected) {
            const int first = id * block_width;
            reinterpret_cast<int4*>(selected)[rank] = make_int4(first, first + 1, first + 2, first + 3);
        } else ids[rank] = id;
        ++rank;
        keep &= keep - 1;
    }
}
template <int Partition>
__device__ __forceinline__ void indexer_load_score_keys(std::uint64_t (&keys)[Partition / 256],
                                                        const float* scores, int first, int count) {
    // The short-partition store consumes the first count entries in striped order.
    // For radix selection, key membership is independent of register ordering.
    if (count > kIndexerSelected) {
#pragma unroll
        for (int j = 0; j < Partition / 256; j += 4) {
            const int i = 256 * j + 4 * threadIdx.x;
            float4 values{};
            if (i + 4 <= count) values = reinterpret_cast<const float4*>(scores)[i / 4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float value = i + 4 <= count  ? (&values.x)[k]
                                    : i + k < count ? scores[i + k]
                                                    : 0;
                keys[j + k] = i + k < count ? score_id_order_key(value, first + i + k) : 0;
            }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < Partition / 256; ++j) {
        const int i = j * 256 + threadIdx.x;
        keys[j]     = i < count ? score_id_order_key(scores[i], first + i) : 0;
    }
}
struct SelectionWindow {
    std::uint64_t* candidates;
    int* ids;
    int* selected;
    int selected_stride;
    int first_position;
    int partitions;
    int max_blocks;

    __device__ int visible(int row) const { return (first_position + row + 1) / 4; }
    __device__ int tail(int row) const { return (first_position + row + 1) % 4; }
    __device__ int column(int row) const { return row; }
};

template <int LocalSelection>
__global__ void select_partition(const float* scores, int stride, SelectionWindow window) {
    __shared__ Top512Storage<8, 2> storage;
    const int row = blockIdx.y, partition = blockIdx.x;
    const int offset = partition * kPartitionKeys;
    const int count = min(kPartitionKeys, window.visible(row) - offset);
    if (count <= 0) return;
    std::uint64_t keys[kPartitionKeys / 256];
    indexer_load_score_keys<kPartitionKeys>(keys, scores + std::size_t(row) * stride + offset,
                                          offset, count);
    auto* output = window.candidates +
        (std::size_t(row) * window.partitions + partition) * LocalSelection;
    select_partition_keys<LocalSelection>(keys, count, storage, Top512StoreKeys{output});
}

// The shortlist's score ordering is part of Shifter's attention input.
__global__ void publish_ordered_selection(const float* scores, int score_stride, const int* ids,
                                          int* output, int stride, int first) {
    using Sort = hipcub::BlockRadixSort<std::uint64_t, 256, 2>;
    __shared__ Sort::TempStorage storage;
    constexpr int kBlockWidth = 4;
    constexpr int kTokenBudget = kIndexerSelected * kBlockWidth;
    const int row = blockIdx.x, lane = threadIdx.x;
    std::uint64_t keys[2];
    for (int i = 0; i < 2; ++i) {
        const int id = ids[row * kIndexerSelected + 2 * lane + i];
        keys[i] = score_id_order_key(scores[std::size_t(row) * score_stride + id], id);
    }
    Sort(storage).SortDescending(keys);
    int* destination = output + std::size_t(row) * stride;
    for (int i = 0; i < 2; ++i) {
        const int id = id_from_order_key(keys[i]);
        const int offset = kBlockWidth * (2 * lane + i);
        for (int token = 0; token < kBlockWidth; ++token)
            destination[offset + token] = id * kBlockWidth + token;
    }
    const int visible = first + row + 1;
    const int tail = visible % kBlockWidth;
    if (lane < kBlockWidth - 1)
        destination[kTokenBudget + lane] = lane < tail ? visible - tail + lane : -1;
    if (lane == 0) destination[stride - 1] = kTokenBudget + tail;
}

void select(Tensor& scores, Tensor& output, int first, MemoryArena& work, CudaExecutionView exec,
            bool score_ordered, int block_limit) {
    const int max_blocks = !score_ordered && (block_limit == 160 || block_limit == 256)
        ? block_limit : kIndexerSelected;
    const int blocks = scores.ne[0], rows = output.ne[1];
    const int score_stride = int(scores.nb[1] / std::int64_t(sizeof(float)));
    const int partitions = (blocks + kPartitionKeys - 1) / kPartitionKeys;
    const auto scope = work.scope();
    const int local_selection = max_blocks <= 256 ? 256 : kIndexerSelected;
    auto candidates = work.alloc_bytes(std::size_t(rows) * partitions * local_selection *
                                       sizeof(std::uint64_t));
    Tensor ids;
    if (score_ordered) ids = work.alloc(DType::I32, {kIndexerSelected, rows});
    const SelectionWindow window{static_cast<std::uint64_t*>(candidates.data),
                                 score_ordered ? static_cast<int*>(ids.data) : nullptr,
                                 score_ordered ? nullptr : static_cast<int*>(output.data), int(output.ne[0]),
                                 first, partitions, max_blocks};
    const auto stream = exec.stream();
    const auto* input = static_cast<const float*>(scores.data);
    const auto select_local = [&]<int Limit>() {
        select_partition<Limit><<<dim3(partitions, rows), 256, 0, stream>>>(input, score_stride, window);
        if (partitions <= 8) indexer_merge_large<8, Limit><<<rows, 1024, 0, stream>>>(window);
        else indexer_merge_large<16, Limit><<<rows, 1024, 0, stream>>>(window);
    };
    if (local_selection == 256) select_local.template operator()<256>();
    else select_local.template operator()<kIndexerSelected>();
    if (score_ordered)
        publish_ordered_selection<<<rows, 256, 0, stream>>>(
            input, score_stride, static_cast<const int*>(ids.data), static_cast<int*>(output.data),
            output.ne[0], first);
}

} // namespace
} // namespace shifter_native::models::qwen4_moe::partitioned_index
