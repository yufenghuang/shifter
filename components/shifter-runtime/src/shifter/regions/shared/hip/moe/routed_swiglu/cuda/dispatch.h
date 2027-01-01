#pragma once

#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/launch.h"

#include <span>

namespace shifter_native::ops::detail::moe_routed {

namespace kernel = moe_cuda;


struct Plan {
    kernel::groupwise_int::Plan integer;
};

struct ShapePolicy {
    // A zero shared width denotes an absent shared term.
    Plan (*select)(const SwiGLUProfile&, int tokens, int shared_intermediate);
    std::span<const int> allocation_boundaries;
    int all_slice_tokens    = 4096;
    int masked_slice_tokens = 4096;

    int slice_tokens(ExpertSubsetKind subset) const {
        return subset == ExpertSubsetKind::MaskOnes || subset == ExpertSubsetKind::MaskZeros
                   ? masked_slice_tokens
                   : all_slice_tokens;
    }

    bool scaled_shared = true;
    bool accumulate    = true;
};

const ShapePolicy& shape_dispatch(const RoutedSwiGLUProfile& profile);

} // namespace shifter_native::ops::detail::moe_routed
