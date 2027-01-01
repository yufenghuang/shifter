#include "hip/hip_runtime.h"
#pragma once

// Tile schedule for the SQ native G16 INT4 projection (g16_native_q4_mma.cuh). Weight codes are
// staged in 64-element groups of 32 bytes; scales are staged per group or as 32-bit pairs.

#include "shifter/kernels/hip/common/cuda/memory.cuh"

#include <hip/hip_bf16.h>

namespace shifter_native::ops::detail {

struct Int4G64Storage {
    static constexpr int kGroupK             = 64;
    static constexpr int kCodeBytesPerGroup  = 32;
    static constexpr int kScaleBytesPerGroup = 2;
};

enum class Int4MmaFragmentPipeline {
    Serial,
    PingPong,
};

enum class Int4ScaleLoad {
    Scalar16,
    Pair32,
};

template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens, int Stages,
          int MinBlocksPerSm, Int4MmaFragmentPipeline FragmentPipeline, Cache WeightCache,
          Cache ActivationCache, Int4ScaleLoad ScaleLoadMode, int ActivationStages = Stages>
struct Int4A16MmaSchedule {
    static constexpr int kBlockRows   = BlockRows;
    static constexpr int kBlockTokens = BlockTokens;
    static constexpr int kBlockK      = BlockK;
    static constexpr int kWarpRows    = WarpRows;
    static constexpr int kWarpTokens  = WarpTokens;

    static constexpr int kStages                             = Stages;
    static constexpr int kMinBlocksPerSm                     = MinBlocksPerSm;
    static constexpr Int4MmaFragmentPipeline kFragmentPipeline = FragmentPipeline;
    static constexpr Cache kWeightCache                      = WeightCache;
    static constexpr Cache kActivationCache                  = ActivationCache;
    static constexpr Int4ScaleLoad kScaleLoadMode              = ScaleLoadMode;
    static constexpr int kActivationStages                   = ActivationStages;

    static constexpr int kWarpGridRows   = kBlockRows / kWarpRows;
    static constexpr int kWarpGridTokens = kBlockTokens / kWarpTokens;
    static constexpr int kWarps          = kWarpGridRows * kWarpGridTokens;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kMmaRows        = kWarpRows / 16;
    static constexpr int kMmaTokens      = kWarpTokens / 8;
    static constexpr int kMmaKSteps      = kBlockK / 16;
    static constexpr int kGroupsPerK     = kBlockK / Int4G64Storage::kGroupK;
    static constexpr int kScaleBytes =
        kScaleLoadMode == Int4ScaleLoad::Pair32 ? 4 : Int4G64Storage::kScaleBytesPerGroup;

    static constexpr int kSharedBytes =
        kBlockRows * kBlockK * static_cast<int>(sizeof(__hip_bfloat16)) +
        kActivationStages * kBlockTokens * kBlockK * static_cast<int>(sizeof(__hip_bfloat16)) +
        kStages * kBlockRows * kGroupsPerK * Int4G64Storage::kCodeBytesPerGroup +
        kStages * kBlockRows * kGroupsPerK * kScaleBytes;

    static_assert(kBlockRows > 0 && kBlockTokens > 0 && kBlockK > 0);
    static_assert(kBlockK % Int4G64Storage::kGroupK == 0,
                  "INT4 MMA K tile must contain complete quant groups");
    static_assert(kBlockRows % kWarpRows == 0 && kBlockTokens % kWarpTokens == 0,
                  "INT4 MMA block tile must divide into warp tiles");
    static_assert(kWarpRows % 16 == 0 && kWarpTokens % 8 == 0,
                  "INT4 MMA warp tile must be composed of m16n8 MMA tiles");
    static_assert(kStages >= 1 && kStages <= 8,
                  "INT4 MMA cp.async pipeline depth must fit common::cp_wait");
    static_assert(kActivationStages == 1 || kActivationStages == kStages,
                  "INT4 MMA activation staging is single-buffered or follows the quant pipeline");
    static_assert(kActivationStages == kStages || kStages < 8,
                  "INT4 single-buffered activations need a separate async group");
    static_assert(kMinBlocksPerSm >= 1);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 48 * 1024,
                  "INT4 MMA staged shared memory exceeds the static 48 KiB budget");
};

// XOR swizzle for a [rows][64] BF16 tile. The eight 16-byte column groups are
// permuted by the low row bits so ldmatrix reads do not repeatedly hit the same
// shared-memory bank group.
__device__ __forceinline__ int int4_mma_swizzle_k64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

namespace int4_instances {
using MmaR64T80K64Wr16Wt40S2A2B1 =
    Int4A16MmaSchedule<64, 80, 64, 16, 40, 2, 1, Int4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                       Int4ScaleLoad::Pair32>;
using MmaR64T96K64Wr32Wt16S2A2B1 =
    Int4A16MmaSchedule<64, 96, 64, 32, 16, 2, 1, Int4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                       Int4ScaleLoad::Pair32>;
using MmaR64T128K64Wr64Wt32S2A2B1 =
    Int4A16MmaSchedule<64, 128, 64, 64, 32, 2, 1, Int4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                       Int4ScaleLoad::Pair32>;
} // namespace int4_instances
} // namespace shifter_native::ops::detail
