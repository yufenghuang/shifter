#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/softmax_attention/dense/causal_cache/int8/plan.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/operands.h"
#include <algorithm>
#include <stdexcept>

namespace shifter_native::ops::detail {
namespace {
// Complete groups of independent query tiles should fill at least 90% of the SMs.
// Each dtype chooses whether a shortfall warrants a larger CTA budget.
inline constexpr bool causal_query_tiles_underfill_sms(int independent_tiles,
                                                       int multiprocessor_count) {
    const std::int64_t filled =
        (multiprocessor_count / independent_tiles) * static_cast<std::int64_t>(independent_tiles);
    return filled < static_cast<std::int64_t>(multiprocessor_count) * 9 / 10;
}

constexpr int kGroupedPrefillMaxWidth = 256;
} // namespace

Int8KvCausalPlan select_int8_kv_causal_plan(int heads, int width, int batch,
                                            CausalAttentionExecutionEnvelope envelope,
                                            int multiprocessor_count) {
    if (multiprocessor_count <= 0 || (heads != 24 && heads != 16) || width < 1 || batch < 1 ||
        batch > 8 || (batch > 1 && width > 16) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys)
        throw std::invalid_argument("INT8 attention: invalid plan inputs");
    constexpr int grouped_limit = Int8KvCausalPlan::kTokenTile;
    const auto family           = width <= grouped_limit             ? Int8KvFamily::Grouped
                                  : width <= kGroupedPrefillMaxWidth ? Int8KvFamily::ParallelGrouped
                                                                     : Int8KvFamily::Tiled;
    const int tiles =
        family == Int8KvFamily::ParallelGrouped ? (width + grouped_limit - 1) / grouped_limit : 1;
    const int independent_tiles = batch * (heads == 24 ? 4 : 2) * tiles;
    const std::int64_t sms      = multiprocessor_count;
    const auto budget =
        heads == 24 || width <= 4 ||
                causal_query_tiles_underfill_sms(independent_tiles, multiprocessor_count)
            ? 2 * sms
            : sms;
    CausalKvPartition partition{1, causal_partition_target(budget, independent_tiles)};
    // Bound partial traffic by keeping enough KV work in each split.
    partition.key_shift = (width == 1 ? 7 : 8) - (heads == 16 ? 1 : 0);
    partition.capacity  = partition.active(envelope.max_visible_keys);
    return {family, heads, width, batch, envelope, partition};
}

std::size_t int8_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count) {
    std::size_t maximum = 0;
    for (int width = min_width; width <= std::min(max_width, kGroupedPrefillMaxWidth); ++width) {
        const auto plan =
            select_int8_kv_causal_plan(heads, width, batch, envelope, multiprocessor_count);
        if (plan.family == Int8KvFamily::Tiled) continue;
        const int splits = plan.partition.capacity;
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, splits, batch);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

Int8VectorKvPartition select_int8_vector_tiled_partition(int heads, int width,
    int visible_capacity, int multiprocessor_count) {
    int selected = 1;
    int compact_selected = 1;
    if (int8_vector_uses_warp(width, heads, multiprocessor_count)) {
        // Complete-wave planning follows the selected row-owning schedule:
        // compact Q64/K32 admits two CTAs/SM; Q128/K64 admits one.
        const int rows = width >= 512 ? 128 : 64;
        const std::int64_t ctas = ((std::int64_t(width)+rows-1)/rows)*heads;
        const std::int64_t slots = (width >= 512 ? 1 : 2)*std::int64_t(multiprocessor_count);
        const auto wave_count = [=](int splits) { return (ctas*splits+slots-1)/slots; };
        auto waves = wave_count(1);
        int compact_target = selected;
        auto compact_waves = waves;
        for (int splits=2; splits<=16; ++splits) {
            const auto next = wave_count(splits);
            if (next*selected < waves*splits) { selected=splits; waves=next; }
            if (splits == 8) { compact_target = selected; compact_waves = waves; }
        }
        // Extra partial traffic needs a meaningful wave-utilization benefit.
        // Otherwise retain the best compact (up to eight-way) partitioning.
        if (waves*compact_target*100 > compact_waves*selected*98) {
            selected = compact_target;
            waves = compact_waves;
        }
        // Once an unsplit grid fills the available slots, small gains in
        // modeled wave utilization can cost hundreds of MiB in partials.
        // Prefer the smallest split count within 5% of each budget's best.
        if (ctas >= slots) {
            const auto prefer_fewer_splits = [&](int best, std::int64_t best_waves) {
                for (int splits = 1; splits < best; ++splits) {
                    if (100 * wave_count(splits) * best <= 105 * best_waves * splits)
                        return splits;
                }
                return best;
            };
            selected = prefer_fewer_splits(selected, waves);
            compact_target = prefer_fewer_splits(compact_target, compact_waves);
        }
        compact_selected = compact_target;
    }
    Int8VectorKvPartition partition{1, selected, 9, compact_selected};
    partition.capacity=partition.active(visible_capacity);
    return partition;
}

std::size_t int8_vector_kv_workspace_bytes(int heads, int batch, int min_width,
    int max_width, CausalAttentionExecutionEnvelope envelope, int multiprocessor_count) {
    auto maximum=int8_kv_workspace_bytes(heads,batch,min_width,max_width,envelope,multiprocessor_count);
    // A fixed-schedule tile interval has one grid/target; its final width maximizes storage;
    // max_width alone can miss a larger allocation before a target-count decrease.
    for (std::int64_t begin=std::max(min_width,kGroupedPrefillMaxWidth+1); begin<=max_width;) {
        const int rows = begin >= 512 ? 128 : 64;
        const auto boundary = begin >= 512 ? std::int64_t(max_width) : std::int64_t(511);
        const int end = int(std::min({std::int64_t(max_width), boundary,
                                     ((begin+rows-1)/rows)*rows}));
        const auto partition=select_int8_vector_tiled_partition(heads,end,
            envelope.max_visible_keys,multiprocessor_count);
        if (partition.capacity>1) {
            WorkspaceLayoutBuilder layout;
            (void)allocate_causal_partials(layout,heads,end,partition.capacity,1);
            maximum=std::max(maximum,layout.peak_bytes(1));
        }
        begin=std::int64_t(end)+1;
    }
    return maximum;
}

kv::PagedWriteInstance select_int8_kv_write(int heads, int width, int batch) {
    using Instance = kv::PagedWriteInstance;
    if (batch > 1) return Instance::BatchRows256;
    return width >= 128 && heads == 2 ? Instance::Page8x256 : Instance::WarpRows256;
}

} // namespace shifter_native::ops::detail
