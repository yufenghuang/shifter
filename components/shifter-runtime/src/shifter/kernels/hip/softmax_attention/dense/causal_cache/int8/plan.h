#pragma once

#include "shifter/kernels/hip/kv_cache/kernels/write.h"
#include "shifter/native/hip_include/shifter_native/ops/softmax_attention.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/partition.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/vector_partition.h"

namespace shifter_native::ops::detail {

// Prefer the larger Q tile only when it does not reduce complete-grid SM-wave
// utilization. This is a geometry/resource rule, independent of prompt content.
[[nodiscard]] inline bool prefer_int8_vector_wide_tile(int width, int heads, int sms) {
    if (width < 1 || sms < 1) return false;
    const std::int64_t narrow = ((std::int64_t(width)+63)/64)*heads;
    const std::int64_t wide = ((std::int64_t(width)+127)/128)*heads;
    const auto narrow_waves = (narrow+sms-1)/sms;
    const auto wide_waves = (wide+sms-1)/sms;
    return wide*narrow_waves >= narrow*wide_waves;
}


[[nodiscard]] inline bool int8_vector_uses_warp(int width, int heads, int sms) {
    return ((std::int64_t(width)+63)/64)*heads >= sms;
}
Int8VectorKvPartition select_int8_vector_tiled_partition(int heads, int width,
    int visible_capacity, int multiprocessor_count);
std::size_t int8_vector_kv_workspace_bytes(int heads, int batch, int min_width,
    int max_width, CausalAttentionExecutionEnvelope envelope, int multiprocessor_count);

enum class Int8KvFamily { Grouped, ParallelGrouped, Tiled };

struct Int8KvCausalPlan {
    static constexpr int kTokenTile = 8;
    Int8KvFamily family;
    int query_heads, width, batch;
    CausalAttentionExecutionEnvelope envelope;
    CausalKvPartition partition;
};

Int8KvCausalPlan select_int8_kv_causal_plan(int heads, int width, int batch,
                                            CausalAttentionExecutionEnvelope envelope,
                                            int multiprocessor_count);
std::size_t int8_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count);

kv::PagedWriteInstance select_int8_kv_write(int heads, int width, int batch);

} // namespace shifter_native::ops::detail
