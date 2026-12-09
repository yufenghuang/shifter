#pragma once

#include "shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/chunked/workspace.h"
#include "shifter/recipes/types/cuda/native/core/device_capabilities.h"

namespace shifter_native::ops::detail::gated_delta_net {
constexpr bool supports_tuned_recurrence(int key_dim, int value_dim) {
    return key_dim == kStateDim && value_dim == kStateDim;
}

enum class RecurrenceRoute { Recurrent, Chunked };

struct RecurrencePlan {
    RecurrenceRoute route;
    int value_tile;
    chunked::WorkspaceLayout workspace;
};

RecurrenceRoute select_recurrence_route(int qk_heads, int value_heads, int tokens);
int select_value_tile(int qk_heads, int value_heads, int tokens, int multiprocessor_count);
chunked::WorkspaceLayout recurrence_workspace_layout(int qk_heads, int value_heads, int tokens);
RecurrencePlan select_recurrence_plan(int qk_heads, int value_heads, int tokens, const DeviceCapabilities&);
} // namespace shifter_native::ops::detail::gated_delta_net
