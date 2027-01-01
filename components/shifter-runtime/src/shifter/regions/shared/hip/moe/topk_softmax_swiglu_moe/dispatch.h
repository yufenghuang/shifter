#pragma once

#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/launch.h"
#include "shifter/regions/shared/hip/moe/kernels/cuda/routing/launch.h"

#include <span>

namespace shifter_native::ops::detail::moe_complete {

namespace kernel = moe_cuda;
using kernel::routing::RouterAlgorithm;

struct Plan {
    kernel::routing::RouterPlan router;
    kernel::groupwise_int::Plan integer;
};

struct ShapePolicy {
    Plan (*select)(int tokens, int shared_intermediate, ExpertSubsetKind subset);
    std::span<const int> allocation_boundaries;
    int masked_slice_tokens = 4096;

    int slice_tokens(ExpertSubsetKind subset) const {
        return subset == ExpertSubsetKind::MaskOnes || subset == ExpertSubsetKind::MaskZeros
                   ? masked_slice_tokens
                   : 4096;
    }
};

const ShapePolicy& shape_dispatch(const MoeProfile& profile);

} // namespace shifter_native::ops::detail::moe_complete
