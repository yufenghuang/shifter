#include "hip/hip_runtime.h"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/channel_grouped.cuh"
#include <algorithm>

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
namespace {

template <class Shape, class Output>
__global__ void reduce_assignments(const __hip_bfloat16* values, const int* inverse,
                                   const float* coefficients, Output output,
                                   const GroupedInfo* info) {
    if (info->direct) { return; }
    __shared__ int columns[Shape::top_k];
    __shared__ float weights[Shape::top_k];
    const int token = blockIdx.x, tid = threadIdx.x;
    if (tid < Shape::top_k) {
        columns[tid] = inverse[token * Shape::top_k + tid];
        weights[tid] = coefficients[token * Shape::top_k + tid];
    }
    __syncthreads();
    constexpr int Items = Shape::hidden / 256;
    float sum[Items]    = {};
#pragma unroll
    for (int route = 0; route < Shape::top_k; ++route) {
        const int column = columns[route];
        if (column >= 0) {
            common::Bf16x8Bits packed;
            packed.raw = common::load_vec<uint4>(values + std::int64_t(column) * Shape::hidden +
                                                 tid * Items);
#pragma unroll
            for (int pair = 0; pair < Items / 2; ++pair) {
                const float2 decoded = __bfloat1622float2(packed.pair[pair]);
                sum[pair * 2] += weights[route] * decoded.x;
                sum[pair * 2 + 1] += weights[route] * decoded.y;
            }
        }
    }
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const auto index = std::int64_t(token) * Shape::hidden + tid * Items + item;
        output.store(index, output.initial(index) + sum[item]);
    }
}

} // namespace

void launch_grouped_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                           const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                           const ScaledSwiGLUTerm* shared, MoeEpilogue epilogue,
                           Tensor& destination, const GroupedPlan& plan,
                           const ExpertStorage& storage, CudaExecutionView execution) {
    using S               = SwiGLUH2048I512E256K8;
    const auto stream     = execution.stream();
    const auto& group     = storage.groups;
    auto* values = static_cast<__hip_bfloat16*>(storage.grouped_io);
    if(shifted_channel(profile.ffn.gate_up_type)) {
        channel_group_products(x,profile,experts,storage,execution);
        const auto reduce=[&](auto output){reduce_assignments<S><<<x.ne[1],256,0,stream>>>(values,group.inverse,static_cast<const float*>(routes.coefficients.data),output,group.info);};
        if(shared) {
            reduce(FloatContribution{storage.routed_sum});
            channel_group_shared(x,*shared,epilogue,destination,storage,execution);
        } else with_output(destination,epilogue,reduce);
        CUDA_CHECK(hipGetLastError());return;
    }
    throw std::invalid_argument("grouped SwiGLU requires channel integer weights");
}

void launch_shared_swiglu(const Tensor& x, const ScaledSwiGLUTerm& shared, MoeEpilogue epilogue,
                          Tensor& destination, const ExpertStorage& storage, const SharedPlan& plan,
                          CudaExecutionView execution) {
    launch_token_swiglu(x, {}, {}, {}, {ExpertSubsetKind::None, {}}, &shared, epilogue,
                        destination, plan.token, storage, {}, execution);

}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int
