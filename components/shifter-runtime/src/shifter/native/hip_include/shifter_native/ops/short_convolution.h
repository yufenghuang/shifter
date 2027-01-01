#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"

namespace shifter_native::ops {

// One contiguous sequence chunk in BF16 [channel, token]. History contains
// tap_count-1 input rows in chronological order, initially all zero, and is
// advanced using this chunk. Each visit and stream has independent history.
// Static taps are BF16 [tap, channel] in chronological order. When dynamic
// deltas are supplied, taps are BF16 [channel, lag] and deltas are BF16
// [tap, head, token], both current-first. Channels are contiguous within a head.
// Computes the normalized sum of the convolution and current input in FP32,
// optionally adds the existing output and an addend in FP32, then rounds to
// BF16. Output and history must be disjoint from input and addend.
void short_convolution(const Tensor& input, const Tensor& taps, const Tensor* deltas,
                       Tensor& history, Tensor& output, CudaExecutionView execution,
                       const Tensor* addend = nullptr, bool add_existing = false,
                       Tensor* staged_input = nullptr);

// Publish an accepted input prefix to the live history after a deferred convolution.
struct ShortConvolutionHistory {
    const void* staged_input;
    void* live_history;
    int channels;
    int history_rows;
};

// The device list contains disjoint BF16 input and history pairs, with at
// most max_channels channels in any pair.
void advance_short_convolutions(MemorySpan histories, int count, int max_channels,
                                int accepted_rows, CudaExecutionView execution);

} // namespace shifter_native::ops
