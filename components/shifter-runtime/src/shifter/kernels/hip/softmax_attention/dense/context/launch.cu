#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/softmax_attention/dense/context/launch.h"

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/softmax_attention/kernels/context_query/paged.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace shifter_native::ops::detail {
namespace {

template <int Tokens, class Launch>
void dispatch_token_case(Launch&& launch) {
    constexpr int Warps = (Tokens + 3) / 4;
    launch.template operator()<Tokens, Warps>();
}

template <class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(TOKENS)                                                \
    case TOKENS:                                                                                   \
        dispatch_token_case<TOKENS>(launch);                                                       \
        return
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(1);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(2);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(3);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(4);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(5);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(6);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(7);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(8);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(9);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(10);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(11);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(12);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(13);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(14);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(15);
        SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE(16);
#undef SHIFTER_NATIVE_CONTEXT_ATTENTION_TOKEN_CASE
    default:
        throw std::invalid_argument("context_softmax_attention: unsupported T");
    }
}

} // namespace

void launch_context_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& context_lengths, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale,
                              const ConstPagedKVBatchLayerView& context,
                              const ContextAttentionPlan& plan, Tensor& partial_acc,
                              Tensor& partial_m, Tensor& partial_l, Tensor& out,
                              hipStream_t stream) {
    dispatch_tokens(plan.tokens, [&]<int Tokens, int Warps>() {
        const bool direct = plan.route == ContextAttentionRoute::Direct;
        if (plan.warps != Warps || plan.split_capacity < 1 ||
            plan.split_capacity > kContextQueryMaxSplit) {
            throw std::invalid_argument("context_softmax_attention: inconsistent plan");
        }
        if (direct) {
            if (plan.key_block != 32 || plan.split_capacity != 1) {
                throw std::invalid_argument("context_softmax_attention: inconsistent plan");
            }
            constexpr int KeyBlock = 32;
            constexpr std::size_t SmemBytes =
                2u * KeyBlock * kContextQueryHeadDim * sizeof(__hip_bfloat16);
            const dim3 direct_grid(kContextQueryKVHeads, 1, q.ne[3]);
            context_attention_split_partial_kernel<Tokens, Warps, KeyBlock, true>
                <<<direct_grid, Warps * 32, SmemBytes, stream>>>(
                    static_cast<const __hip_bfloat16*>(q.data),
                    static_cast<const __hip_bfloat16*>(query_k.data),
                    static_cast<const __hip_bfloat16*>(query_v.data),
                    static_cast<const std::int32_t*>(context_lengths.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(table_rows.data),
                    static_cast<const __hip_bfloat16*>(context.k_pages.data()),
                    static_cast<const __half*>(context.v_pages.data()),
                    static_cast<const std::int64_t*>(context.k_pages.records.page_offsets.data),
                    context.k_pages.records.page_offsets.ne[0],
                    context.k_pages.records.page_offsets.ne[0] * kPagedKVPageSize, 1, scale,
                    static_cast<__hip_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    static_cast<__hip_bfloat16*>(out.data));
            CUDA_CHECK(hipGetLastError());
            return;
        }

        if (plan.route != ContextAttentionRoute::SplitKv) {
            throw std::invalid_argument("context_softmax_attention: inconsistent plan");
        }

        const auto launch_split = [&]<int KeyBlock>() {
            constexpr std::size_t SmemBytes =
                2u * KeyBlock * kContextQueryHeadDim * sizeof(__hip_bfloat16);
            const dim3 partial_grid(kContextQueryKVHeads, plan.split_capacity, q.ne[3]);
            context_attention_split_partial_kernel<Tokens, Warps, KeyBlock, false>
                <<<partial_grid, Warps * 32, SmemBytes, stream>>>(
                    static_cast<const __hip_bfloat16*>(q.data),
                    static_cast<const __hip_bfloat16*>(query_k.data),
                    static_cast<const __hip_bfloat16*>(query_v.data),
                    static_cast<const std::int32_t*>(context_lengths.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(table_rows.data),
                    static_cast<const __hip_bfloat16*>(context.k_pages.data()),
                    static_cast<const __half*>(context.v_pages.data()),
                    static_cast<const std::int64_t*>(context.k_pages.records.page_offsets.data),
                    context.k_pages.records.page_offsets.ne[0],
                    context.k_pages.records.page_offsets.ne[0] * kPagedKVPageSize,
                    plan.split_capacity, scale, static_cast<__hip_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    static_cast<__hip_bfloat16*>(out.data));
            CUDA_CHECK(hipGetLastError());
            const dim3 reduce_grid(kContextQueryQHeads, Tokens, q.ne[3]);
            context_attention_reduce_kernel<Tokens, KeyBlock><<<reduce_grid, 128, 0, stream>>>(
                static_cast<const __hip_bfloat16*>(partial_acc.data),
                static_cast<const float*>(partial_m.data),
                static_cast<const float*>(partial_l.data),
                static_cast<const std::int32_t*>(context_lengths.data),
                static_cast<const std::int32_t*>(valid_columns.data),
                context.k_pages.records.page_offsets.ne[0] * kPagedKVPageSize, plan.split_capacity,
                static_cast<__hip_bfloat16*>(out.data));
            CUDA_CHECK(hipGetLastError());
        };
        if (plan.key_block == 32) {
            launch_split.template operator()<32>();
            return;
        }
        if constexpr (Tokens > 8) {
            if (plan.key_block == 64) {
                launch_split.template operator()<64>();
                return;
            }
        }
        throw std::invalid_argument("context_softmax_attention: inconsistent plan");
    });
}

} // namespace shifter_native::ops::detail
