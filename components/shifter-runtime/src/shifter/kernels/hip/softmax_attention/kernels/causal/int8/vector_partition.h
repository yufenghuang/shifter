// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/hip/softmax_attention/kernels/causal/partition.h"

namespace shifter_native::ops::detail {
// Capture reserves the expanded budget. Live prefixes use the compact schedule
// until the additional partitions each have enough KV work to amortize partial
// output traffic. Producer and merge consume this same device-side policy.
struct Int8VectorKvPartition {
    static constexpr int kMinimumExpandedKeysPerSplit = 8192;
    int capacity = 1;
    int target = 1;
    int key_shift = 9;
    int compact_target = 1;

    __host__ __device__ int active(int visible) const {
        const int selected = visible < target * kMinimumExpandedKeysPerSplit
                                 ? compact_target : target;
        const int count = (visible + (1 << key_shift) - 1) >> key_shift;
        return count < selected ? count : selected;
    }
};
}
