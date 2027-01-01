#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/topk/pquant/sliced.cuh"
#include <algorithm>
#include "shifter/kernels/hip/linear/pquant/a8.h"

namespace shifter_native::ops::detail {
namespace {

template <int Capacity>
void launch_tile(const Tensor& hidden, const Weight& head, const Tensor*,
                 const LinearTopKWorkspace& workspace, hipStream_t stream) {
    constexpr int valid_rows = kLinearTopKFullValidRows;
    using Schedule           = A16SlicedKMmaSchedule<8, Capacity, 2>;
    if (head.head_int8_activations) {
        quantize_pquant_a8(hidden,head,nullptr,{static_cast<signed char*>(workspace.head_codes.data),static_cast<float*>(workspace.head_scales.data)},stream);
        for(int first=0;first<hidden.ne[1];first+=24) {
            const int columns=std::min(24,hidden.ne[1]-first);
            pquant_grouped_ksplit_topk_kernel<Capacity,Schedule,true><<<workspace.producer_groups,Schedule::kThreads,0,stream>>>(
                nullptr,static_cast<const std::uint8_t*>(head.qdata),static_cast<const __hip_bfloat16*>(head.scales),valid_rows,
                static_cast<std::uint64_t*>(workspace.partial_keys.data)+std::int64_t(first)*workspace.producer_groups*kLinearTopK,workspace.producer_groups,columns,
                static_cast<const signed char*>(workspace.head_codes.data)+std::int64_t(first)*head.k,static_cast<const float*>(workspace.head_scales.data)+first);
        }
        CUDA_CHECK(hipGetLastError());return;
    }
    for(int first=0; first<hidden.ne[1]; first+=24) {
    const int columns=std::min(24,hidden.ne[1]-first);
    pquant_grouped_ksplit_topk_kernel<Capacity, Schedule>
        <<<workspace.producer_groups, Schedule::kThreads, 0, stream>>>(
            static_cast<const __hip_bfloat16*>(hidden.data)+std::int64_t(first)*head.k,
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const __hip_bfloat16*>(head.scales), valid_rows,
            static_cast<std::uint64_t*>(workspace.partial_keys.data)+std::int64_t(first)*workspace.producer_groups*kLinearTopK, workspace.producer_groups,
            columns);
    }
    CUDA_CHECK(hipGetLastError());
}

template <std::size_t... Indices>
constexpr auto make_launchers(std::index_sequence<Indices...>) {
    return std::array<LinearTopKProducer, sizeof...(Indices)>{&launch_tile<8 * (1 + Indices)>...};
}

constexpr auto kLaunchers = make_launchers(std::make_index_sequence<3>{});

} // namespace

LinearTopKProducer select_topk_pquant_n248320_k5120_sliced(int columns) {
    return kLaunchers[(std::min(columns,24) - 1) / 8];
}
} // namespace shifter_native::ops::detail
