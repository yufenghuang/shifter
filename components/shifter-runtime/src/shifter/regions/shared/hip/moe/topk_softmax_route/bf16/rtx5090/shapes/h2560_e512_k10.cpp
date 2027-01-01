#include "shifter/regions/shared/hip/moe/topk_softmax_route/dispatch.h"

namespace shifter_native::ops::detail::moe_route {
RouterPlan select_h2560_e512_k10(int tokens) {
    return {tokens == 1 ? RouterAlgorithm::Vector : RouterAlgorithm::Mma};
}
} // namespace shifter_native::ops::detail::moe_route
