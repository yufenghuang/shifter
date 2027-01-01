#pragma once

// TMA pipeline schedule and row policy shared by the E0M3 kernels. E0M3 is INT4 arithmetic on
// SM120a: the SASS-specialized block-scaled MMA reads 4-bit sign/magnitude integers and forms
// exact integer products (see common::mma_e0m3).

#include "shifter_quant/hip/e0m3_tma.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/kernels/hip/common/cuda/memory.cuh"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/host/launch.h"
#include "shifter/kernels/hip/common/numeric/math.h"
#include "shifter/kernels/hip/linear/common/epilogue.cuh"
#include "shifter/kernels/hip/linear/common/output.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace shifter_native::ops::detail {
template <int BlockTokens, int Stages, int MinBlocksPerSm,
          CUtensorMapL2promotion WeightCodePromotion = CU_TENSOR_MAP_L2_PROMOTION_NONE>
struct E0m3TmaMmaSchedule {
    static constexpr int kStaticK = 0;
    // Each scale tile serves two consecutive K stages. Before a slot is reused,
    // the producer must have waited for the second consumer of the old pair.
    static constexpr int kScaleSlots = (Stages + 2) / 2;
    static_assert(BlockTokens == 128 || BlockTokens == 256);
    static_assert(Stages >= 2 && Stages <= 4);
    static_assert(MinBlocksPerSm > 0);

    static constexpr auto kWeightCodePromotion = WeightCodePromotion;

    static constexpr int kBlockTokens      = BlockTokens;
    static constexpr int kBlockRows        = 128;
    static constexpr int kBlockK           = 128;
    static constexpr int kStages           = Stages;
    static constexpr int kWarpsTokens      = 4;
    static constexpr int kWarpsRows        = 2;
    static constexpr int kConsumerWarps    = kWarpsTokens * kWarpsRows;
    static constexpr int kConsumerThreads  = kConsumerWarps * 32;
    static constexpr int kProducerThreads  = BlockTokens == 256 ? 128 : 32;
    static constexpr int kThreads          = kConsumerThreads + kProducerThreads;
    static constexpr int kWarpTokens       = kBlockTokens / kWarpsTokens;
    static constexpr int kWarpRows         = kBlockRows / kWarpsRows;
    static constexpr int kMmaTokens        = kWarpTokens / 16;
    static constexpr int kMmaRows          = kWarpRows / 8;
    static constexpr int kK64PerStage      = 2;
    static constexpr int kScaleWordsPerRow = 4;
    static constexpr int kCodeRowBytes     = 64;
    static constexpr int kMinBlocksPerSm   = MinBlocksPerSm;

    // One scale tile is one shared-memory row per token of sixteen K16 groups, and it spans two
    // K tiles - which is why the producer fetches it on even k-tiles only.
    static constexpr int kScaleTileGroups = 16;
    static_assert(kScaleWordsPerRow * 4 == kScaleTileGroups);
    static_assert((kBlockK / 16) * 2 == kScaleTileGroups);
};

struct E0m3IdentityRows {
    static constexpr bool kPaired     = false;
    static constexpr bool kContiguous = true;

    __device__ __forceinline__ int weight_row(int begin, int row, int) const { return begin + row; }
};
} // namespace shifter_native::ops::detail
