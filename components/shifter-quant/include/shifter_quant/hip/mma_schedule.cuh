#pragma once

// Tile schedules shared by the INT8 (A8) tensor-core and BF16-widened (A16) projection kernels.

#include "shifter_quant/hip/memory.cuh"
#include <cstddef>
#include <hip/hip_bf16.h>

namespace shifter_native::ops::detail {
enum class MmaFragmentPipeline : std::uint8_t {
    Serial,
    PingPong,
};

enum class MmaRaster : std::uint8_t {
    RowFast,
    TokenFast,
    Grouped,
};

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages,
          int MinBlocksPerSm, Cache WeightCache, Cache ActivationCache,
          MmaFragmentPipeline FragmentPipeline, MmaRaster Raster, int RasterGroupRows = 1>
struct A8MmaSchedule {
    static constexpr bool kTmaSwizzle                         = false;
    static constexpr int kStaticK                             = 0;
    static constexpr int kBlockTokens                         = BlockTokens;
    static constexpr int kBlockRows                           = BlockRows;
    static constexpr int kBlockK                              = BlockK;
    static constexpr int kWarpsTokens                         = WarpsTokens;
    static constexpr int kWarpsRows                           = WarpsRows;
    static constexpr int kStages                              = Stages;
    static constexpr int kMinBlocksPerSm                      = MinBlocksPerSm;
    static constexpr Cache kWeightCache                       = WeightCache;
    static constexpr Cache kActivationCache                   = ActivationCache;
    static constexpr MmaFragmentPipeline kFragmentPipeline = FragmentPipeline;
    static constexpr MmaRaster kRaster                     = Raster;
    static constexpr int kRasterGroupRows                     = RasterGroupRows;

    static constexpr int kWarps          = kWarpsTokens * kWarpsRows;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kWarpTokens     = kBlockTokens / kWarpsTokens;
    static constexpr int kWarpRows       = kBlockRows / kWarpsRows;
    static constexpr int kMmaTokens      = kWarpTokens / 16;
    static constexpr int kMmaRows        = kWarpRows / 8;
    static constexpr int kMmaK           = kBlockK / 32;
    static constexpr int kSegmentsPerRow = kBlockK / 16;
    static constexpr int kSharedBytes =
        (kStages * (kBlockTokens + kBlockRows) * kBlockK > kBlockTokens * (kBlockRows + 8) * 2
             ? kStages * (kBlockTokens + kBlockRows) * kBlockK
             : kBlockTokens * (kBlockRows + 8) * 2);

    static_assert(kBlockTokens > 0 && kBlockRows > 0 && kBlockK > 0);
    static_assert((kBlockTokens % kWarpsTokens) == 0 && (kBlockRows % kWarpsRows) == 0);
    static_assert((kWarpTokens % 16) == 0 && (kWarpRows % 8) == 0);
    static_assert((kBlockK % 32) == 0);
    static_assert((kSegmentsPerRow & (kSegmentsPerRow - 1)) == 0);
    static_assert(kStages >= 2 && kStages <= 8);
    static_assert(kMinBlocksPerSm >= 1);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 99 * 1024);
    static_assert(kRaster != MmaRaster::Grouped || kRasterGroupRows > 0);
};

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages,
          int MinBlocksPerSm, MmaRaster Raster = MmaRaster::TokenFast,
          int RasterGroupRows = 1>
struct A8TmaMmaSchedule
    : A8MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages,
                    MinBlocksPerSm, Cache::cg, Cache::cg, MmaFragmentPipeline::PingPong,
                    Raster, RasterGroupRows> {
    using Base = A8MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages,
                               MinBlocksPerSm, Cache::cg, Cache::cg,
                               MmaFragmentPipeline::PingPong, Raster, RasterGroupRows>;
    static constexpr bool kTmaSwizzle     = true;
    static constexpr int kProducerThreads = 32;
    static constexpr int kConsumerWarps   = Base::kWarps;
    static constexpr int kThreads         = kProducerThreads + Base::kThreads;
    static constexpr int kStorageBytes    = Base::kSharedBytes;
    static constexpr int kBarrierBytes    = Stages * 2 * sizeof(std::uint64_t);
    static constexpr int kSharedBytes     = kStorageBytes + kBarrierBytes;
    static constexpr int kSplitWaveCtas   = 0;
    static constexpr int kReductionBlocks = 1;
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockTokens <= 256 && BlockRows <= 256);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

enum class SlicedActivationStage : std::uint8_t { ActiveOnly, PaddedZero };

template <int KWarps, int TileTokens, int MinBlocksPerSm, Cache ActivationCache = Cache::ca,
          Cache WeightCache                  = Cache::cg,
          SlicedActivationStage ActivationStage = SlicedActivationStage::ActiveOnly, int Stages = 1>
struct A16SlicedKMmaSchedule {
    static_assert(KWarps == 2 || KWarps == 4 || KWarps == 8 || KWarps == 16);
    static_assert(TileTokens > 0 && TileTokens % 8 == 0);
    static_assert(Stages == 1 || Stages == 2);
    static_assert(MinBlocksPerSm > 0);
    static constexpr int kStaticK           = 0;
    static constexpr int kTokenCapacity     = TileTokens;
    static constexpr bool kExactTokens      = false;
    static constexpr int kKWarps            = KWarps;
    static constexpr int kBlockTokens       = TileTokens;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr auto kActivationCache  = ActivationCache;
    static constexpr auto kWeightCache      = WeightCache;
    static constexpr auto kActivationStage  = ActivationStage;
    // HIP copies a stage synchronously (pipeline_detail::copy), so a second LDS stage overlaps
    // nothing; it only doubles the LDS a block holds. One stage lets two 8-warp blocks share a
    // CU's 64 KiB instead of one. The order of every product is unchanged.
    static constexpr int kStages            = 1;
    static constexpr int kThreads           = KWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kBlockK            = KWarps * kTileKPerWarp;
    static constexpr int kBlockRows         = 16;
    static constexpr int kRowsPerLoaderWarp = 16 / KWarps;
    static constexpr int kStagingBytes = kStages * (16 * kBlockK + KWarps * TileTokens * 64 * 2);
    static constexpr int kPartialBytes = KWarps * (TileTokens / 8) * 32 * 4 * 4;
    static constexpr int kSharedBytes =
        kStagingBytes > kPartialBytes ? kStagingBytes : kPartialBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

// Shape instances retain measured compile-time K and token extents; the templates also
// accept dynamic dimensions when no specialization is selected.
template <class Schedule, int K, int Capacity = 0, bool ExactTokens = false>
struct ScheduleInstance : Schedule {
    static_assert(K > 0 && K % 32 == 0);
    static constexpr int kStaticK       = K;
    static constexpr int kTokenCapacity = Capacity;
    static constexpr bool kExactTokens  = ExactTokens;
};

struct IdentityRows {
    static constexpr bool kPaired          = false;
    static constexpr bool kContiguousPairs = true;

    __device__ __forceinline__ int weight_row(int begin, int row, int) const { return begin + row; }
};
} // namespace shifter_native::ops::detail
