#include "hip/hip_runtime.h"
#pragma once

#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/launch.h"

#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include <algorithm>

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {

inline constexpr int kAssignmentTile = 64;

template <class Arena>
GroupedStorage allocate_grouping(Arena& arena, int tokens, int columns) {
    using S = SwiGLUH2048I512E256K8;
    GroupedStorage out;
    const int assignments = S::top_k * tokens;
    const int tiles       = (assignments + kAssignmentTile - 1) / kAssignmentTile;
    const auto integers   = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
    };
    out.local_ranks = integers(assignments);
    out.tile_counts = integers(S::experts * tiles);
    out.tile_bases  = integers(S::experts * tiles);
    out.offsets     = integers(S::experts + 1);
    const int jobs  = assignments / columns + S::experts;
    out.job_experts = integers(jobs);
    out.job_columns = integers(jobs);
    // Count/scan has finished before index construction. Its dead counters hold both maps.
    static_assert(S::experts >= 2 * kAssignmentTile);
    out.inverse = out.tile_counts;
    out.tokens  = out.tile_counts ? out.tile_counts + assignments : nullptr;
    out.info    = static_cast<GroupedInfo*>(arena.alloc_bytes(sizeof(GroupedInfo)).data);
    return out;
}

template <class Arena>
ExpertStorage allocate_token(Arena& arena, int tokens, bool shared, bool routed = true,
                             bool channel = false, bool expert_reuse = true, bool channel_a16 = false) {
    using S = SwiGLUH2048I512E256K8;
    ExpertStorage out;
    if (channel && shared && routed) {
        out.channel_token_inputs = arena.alloc_bytes(std::size_t(tokens)*10*(2048+264),256).data;
        out.channel_token_down_inputs = arena.alloc_bytes(std::size_t(tokens)*9*(512+264),256).data;
        if (expert_reuse) {
            // Keep the short-batch scratch bound monotonic across intervals.
            constexpr int paths = S::top_k + 1;
            out.channel_token_groups = static_cast<int4*>(arena.alloc_bytes(
                sizeof(int4) * paths * kGroupedExpertTokenLimit, alignof(int4)).data);
            out.channel_token_partials = static_cast<float*>(arena.alloc(
                DType::FP32, {S::hidden, paths * std::min(tokens, kGroupedExpertTokenLimit)}).data);
        }
    }
    if (channel_a16) {
        const int paths = int(routed) * S::top_k + int(shared);
        const int columns = std::max(2 * S::hidden, paths * S::intermediate);
        out.channel_a16_input = static_cast<float*>(arena.alloc(DType::FP32, {columns, tokens}).data);
    }
    out.token_activation = static_cast<float*>(
        arena.alloc(DType::FP32, {S::intermediate, (int(routed) * S::top_k + int(shared)) * tokens})
            .data);
    return out;
}

template <class Arena>
ExpertStorage allocate_grouped(Arena& arena, int tokens, const GroupedPlan& plan, bool shared) {
    using S = SwiGLUH2048I512E256K8;
    ExpertStorage out;
    out.groups     = allocate_grouping(arena, tokens, plan.columns);
    out.grouped_io = arena.alloc(DType::BF16, {S::hidden, S::top_k * tokens}).data;
    // Down consumes both activation planes before reduction overwrites them with the FP32 sum.
    const auto activation_bytes =
        std::size_t(S::intermediate) * S::top_k * tokens * (plan.channel ? 4 : 2);
    const auto sum_bytes   = shared ? std::size_t(S::hidden) * tokens * 4 : 0;
    out.grouped_activation = arena.alloc_bytes(std::max(activation_bytes, sum_bytes)).data;
    out.routed_sum         = shared ? static_cast<float*>(out.grouped_activation) : nullptr;
    out.token_activation   = static_cast<float*>(out.grouped_io);
    if(plan.channel)out.channel_down=arena.alloc_bytes(std::size_t(S::top_k)*tokens*(S::intermediate+264),256).data;
    if(plan.channel && shared) {
        out.channel_shared_result=arena.alloc(DType::BF16,{S::hidden,tokens}).data;
        const auto gu=pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,2*S::intermediate,S::hidden,1,tokens);
        const auto dn=pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,S::hidden,S::intermediate,1,tokens);
        out.channel_shared_work=arena.alloc_bytes(std::max(gu,dn),256);
    }
    if (shared) {
        out.shared_activation = arena.alloc(DType::BF16, {S::intermediate, tokens, 2}).data;
    }
    return out;
}

template <class Arena>
ExpertStorage allocate_shared(Arena& arena, int tokens) {
    using S = SwiGLUH2048I512E256K8;
    ExpertStorage out;
    // SIMT keeps FP32 values; MMA keeps BF16 high/low planes in the same-sized storage.
    const auto buffer     = arena.alloc(DType::FP32, {S::intermediate, tokens});
    out.token_activation  = static_cast<float*>(buffer.data);
    out.shared_activation = buffer.data;
    return out;
}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int
