#include "shifter/native/hip_include/shifter_native/ops/activation_policy.h"
#include "shifter/regions/shared/hip/moe/routed_swiglu/cuda/dispatch.h"
#include "shifter/regions/shared/hip/moe/operands.h"
#include "shifter/recipes/types/hip/native/core/platform.h"

namespace shifter_native::ops::detail::moe_routed {

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile) {
    validate_expert_profile(profile);
    if (profile.ffn.gate_up_type == QType::PQ_INT8_CHANNEL_BF16) {
        static const ShapePolicy policy{
            .select = [](const SwiGLUProfile&, int, int) { return Plan{}; },
        };
        return policy;
    }
    if((profile.ffn.gate_up_type==QType::PQ_INT4_G8_INT2_BF16 || profile.ffn.gate_up_type==QType::PQ_INT4_G8_A1S1_BF16 || profile.ffn.gate_up_type==QType::PQ_INT4_G16_A2S2_MSB_BF16)) {
        static const int boundaries[]={16,1024};
        static const ShapePolicy policy{.select=[](const SwiGLUProfile& f,int tokens,int){Plan p;
            p.integer.token.channel=true;p.integer.grouped =
                select_projection_activation(f.gate_up_policy, tokens, 16) == ProjectionActivation::A8 &&
                select_projection_activation(f.down_policy, tokens, 16) == ProjectionActivation::A8;
            p.integer.group.channel=true;p.integer.group.columns=moe_cuda::groupwise_int::channel_group_columns(tokens);return p;},.allocation_boundaries=boundaries};
        return policy;
    }
    throw std::invalid_argument("unsupported MoE expert format");

}

} // namespace shifter_native::ops::detail::moe_routed
