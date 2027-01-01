#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/channel.cuh"
#include <algorithm>
#include <type_traits>

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
void launch_token_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                         const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                         ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue epilogue,
                         Tensor& destination, const TokenPlan& plan, const ExpertStorage& storage,
                         const MoeExecutionHints& hints, CudaExecutionView execution,
                         bool adaptive) {
    if (shifted_channel(profile.ffn.gate_up_type) ||
        profile.ffn.gate_up_type == QType::PQ_INT8_CHANNEL_BF16 || (subset.kind==ExpertSubsetKind::None && shared && shared->weights.gate_up.weight.qtype==QType::PQ_INT8_CHANNEL_BF16)) {
        launch_channel(x,profile,experts,routes,subset,shared,epilogue,destination,storage,execution,hints);
        return;
    }
    throw std::invalid_argument("token SwiGLU requires channel integer weights");
}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int
