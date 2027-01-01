#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/workspace.h"

namespace shifter_native::ops::detail::gated_delta_net::chunked {
void launch_gdn64_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                          bool normalize_qk, hipStream_t stream);
void launch_gdn64_recurrence(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                             bool normalize_qk, hipStream_t stream);
void launch_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                    bool normalize_qk, hipStream_t stream);
void launch_recurrence(const RecurrenceOperands& args, const QkChunk* qk,
                       const ControlChunk* control, int value_tile, hipStream_t stream);
} // namespace shifter_native::ops::detail::gated_delta_net::chunked
