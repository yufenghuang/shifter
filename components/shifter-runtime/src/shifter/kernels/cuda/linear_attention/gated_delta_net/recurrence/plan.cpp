#include "shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/plan.h"

namespace shifter_native::ops::detail::gated_delta_net {
chunked::WorkspaceLayout recurrence_workspace_layout(int qk_heads, int value_heads, int tokens) {
    return select_recurrence_route(qk_heads, value_heads, tokens) == RecurrenceRoute::Recurrent
               ? chunked::WorkspaceLayout{}
               : chunked::workspace_layout(qk_heads, value_heads, tokens);
}

RecurrencePlan select_recurrence_plan(int qk_heads, int value_heads, int tokens,
                                      const DeviceCapabilities& device) {
    // The chunk recurrence needs BF16/TF32 MMA, cp.async and CTA mbarriers (SM80).
    if (device.capability < 80 || select_recurrence_route(qk_heads, value_heads, tokens) == RecurrenceRoute::Recurrent)
        return {RecurrenceRoute::Recurrent, 0, {}};
    return {RecurrenceRoute::Chunked,
            select_value_tile(qk_heads, value_heads, tokens, device.multiprocessors),
            chunked::workspace_layout(qk_heads, value_heads, tokens)};
}
} // namespace shifter_native::ops::detail::gated_delta_net
