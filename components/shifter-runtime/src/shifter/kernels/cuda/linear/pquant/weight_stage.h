#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace shifter_native::ops {

// Weights a coming pass reads first, asked into L2 while the card has little else to read.
struct WeightStage {
    static constexpr int kRanges = 8;
    const void* codes[kRanges]{};
    std::size_t bytes[kRanges]{};
    int count = 0;
    std::size_t total = 0;
    // Takes the range while it fits under `budget`; false once it does not.
    bool add(const void* data, std::size_t size, std::size_t budget) {
        if (!data || !size) return true;
        if (count == kRanges || total + size > budget) return false;
        codes[count] = data;
        bytes[count++] = size;
        total += size;
        return true;
    }
};

// Bulk L2 prefetch of the ranges in whole 32 KB chunks: each of `blocks` blocks asks one chunk per `pace` ns, the
// blocks' turns spread over the first interval.  Asks made faster than the memory serves them are dropped.
cudaError_t stage_weights(const WeightStage& ranges, unsigned blocks, unsigned pace, cudaStream_t stream);

}  // namespace shifter_native::ops
