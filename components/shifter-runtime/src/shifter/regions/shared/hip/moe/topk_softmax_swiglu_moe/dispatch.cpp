#include "shifter/native/hip_include/shifter_native/ops/activation_policy.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/regions/shared/hip/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "shifter/regions/shared/hip/moe/operands.h"

namespace shifter_native::ops::detail::moe_complete {

const ShapePolicy& shape_dispatch(const MoeProfile& profile) {
    validate_moe_profile(profile);
    if (profile.routed.ffn.gate_up_type == QType::PQ_INT8_CHANNEL_BF16) {
        static constexpr int boundaries[] = {2, 47};
        static const ShapePolicy policy{
            .select = [](int tokens, int, ExpertSubsetKind) {
                Plan plan;
                plan.router.algorithm = tokens == 1 ? RouterAlgorithm::Vector :
                    tokens >= 47 ? RouterAlgorithm::Mma : RouterAlgorithm::TokenTile;
                return plan;
            },
            .allocation_boundaries = boundaries,
        };
        return policy;
    }
    if((profile.routed.ffn.gate_up_type==QType::PQ_INT4_G8_INT2_BF16 || profile.routed.ffn.gate_up_type==QType::PQ_INT4_G8_A1S1_BF16 || profile.routed.ffn.gate_up_type==QType::PQ_INT4_G16_A2S2_MSB_BF16)) {
        static constexpr int kGroupedFirst = 16;
        static constexpr int kRouterMmaFirst = 47;
        static const int boundaries[]={2,kGroupedFirst,kRouterMmaFirst,1024};
        static const ShapePolicy reference{.select=[](int tokens,int,ExpertSubsetKind){Plan p;p.router.algorithm=tokens==1?RouterAlgorithm::Vector:tokens>=kRouterMmaFirst?RouterAlgorithm::Mma:RouterAlgorithm::TokenTile;return p;},.allocation_boundaries=boundaries};
        static const ShapePolicy integer{.select=[](int tokens,int,ExpertSubsetKind){
            Plan p;p.router.algorithm=tokens==1?RouterAlgorithm::Vector:tokens>=kRouterMmaFirst?RouterAlgorithm::Mma:RouterAlgorithm::TokenTile;
            p.integer.token.channel=true;p.integer.grouped=tokens>=kGroupedFirst;p.router.programmatic=!p.integer.grouped;p.integer.group.channel=true;p.integer.group.columns=moe_cuda::groupwise_int::channel_group_columns(tokens);
            return p;},.allocation_boundaries=boundaries};
        const auto& f = profile.routed.ffn;
        const bool integer_token_binding =
            select_projection_activation(f.gate_up_policy, 1, 1) == ProjectionActivation::A8 &&
            select_projection_activation(f.down_policy, 1, 1) == ProjectionActivation::A8;
        return integer_token_binding ? integer : reference;
    }
    throw std::invalid_argument("unsupported MoE expert format");

}
} // namespace shifter_native::ops::detail::moe_complete
