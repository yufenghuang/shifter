// SPDX-License-Identifier: Apache-2.0
// What a caller reads of the rows the target processes, besides the logits. The target fills these outputs with whatever prefill, decode or
// verification kernels run; it does not know who reads them. A speculative method states its needs here once and owns all that follows.
// Shared by the CUDA and HIP programs, whose Tensor types differ.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace shifter_native::models::qwen4_moe {

template<class Tensor> struct FeatureOutputs {
    static constexpr int kPositions = 4096;      // rows a ring keeps of each layer

    // The rows entering the token mixers of these layers, by position: BF16 [sequence][layer][kPositions][width]. Null: not wanted.
    std::vector<int> layers;
    std::byte* ring = nullptr;
    std::size_t ring_bytes = 0;                  // of one sequence

    // The residual streams after the last layer, of every row of a chunk; `queued` runs once they are queued, with the chunk's input
    // embeddings. It may queue further work on the same stream: neither the chunk's results nor the next chunk wait for it.
    bool final_rows = false;
    std::function<void(const Tensor& embedding, int start)> queued;

    int index(int layer) const {
        if (ring)
            for (std::size_t i = 0; i < layers.size(); ++i)
                if (layers[i] == layer) return int(i);
        return -1;
    }
    std::byte* rows_of(int sequence) const { return ring + std::size_t(sequence) * ring_bytes; }
};

}  // namespace shifter_native::models::qwen4_moe
