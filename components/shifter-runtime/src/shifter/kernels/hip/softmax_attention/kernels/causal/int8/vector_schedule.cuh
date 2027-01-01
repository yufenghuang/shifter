// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace shifter_native::ops::detail {
// Scales span complete D256 rows. Tile geometry is independent of scale metadata.
template <int QueryTile = 64, int MaxRegisters = 128, int KeyTile = 64, int Consumers = 4>
struct Int8VectorTiledSchedule {
    static_assert(QueryTile == 16 || QueryTile == 32 || QueryTile == 64 || QueryTile == 128);
    static_assert(KeyTile == 32 || KeyTile == 64);
    static constexpr bool kWarpOwned = false;
    static constexpr int kQueryRows = QueryTile;
    static constexpr int kKeyRows = KeyTile;
    static constexpr int kRowTiles = QueryTile / 16;
    static_assert(Consumers == 2 || Consumers == 4);
    static constexpr int kDConsumers = Consumers;
    static constexpr int kWarps = kRowTiles * kDConsumers;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kMaxRegisters = MaxRegisters;
    static constexpr int kQBytes = QueryTile * 256;
    static constexpr int kQScaleBytes = QueryTile * int(sizeof(float));
    static constexpr int kKBytes = KeyTile * 256;
    static constexpr int kVBytes = KeyTile * 256;
    static constexpr int kVStageBytes = KeyTile * 256 * int(sizeof(short));
    static constexpr int kPBytes = QueryTile * KeyTile * int(sizeof(short));
    static constexpr int kScaleBytes = 2 * KeyTile * int(sizeof(short));
    static constexpr int kStatsBytes = 2 * QueryTile * int(sizeof(float));
    static constexpr int kSharedBytes = kQBytes + kQScaleBytes + kKBytes + kVBytes +
        kVStageBytes + kPBytes + kScaleBytes + kStatsBytes;
    static_assert(kSharedBytes <= 99*1024);
};

// Whole-row ownership keeps P in MMA fragments and eliminates its shared tile.
template <int QueryTile = 64, int KeyTile = 32, int MaxRegisters = 255>
struct Int8VectorWarpSchedule {
    static_assert(QueryTile == 64 || QueryTile == 128);
    static_assert(KeyTile == 32 || KeyTile == 64);
    static constexpr bool kWarpOwned = true;
    static constexpr int kQueryRows = QueryTile;
    static constexpr int kKeyRows = KeyTile;
    static constexpr int kWarps = QueryTile/16;
    static constexpr int kThreads = kWarps*32;
    static constexpr int kMaxRegisters = MaxRegisters;
    static constexpr int kQBytes = QueryTile*256;
    static constexpr int kQScaleBytes = QueryTile*int(sizeof(float));
    static constexpr int kKBytes = KeyTile*256;
    static constexpr int kVBytes = KeyTile*256;
    static constexpr int kVStageBytes = KeyTile*256*int(sizeof(short));
    static constexpr int kScaleBytes = 2*KeyTile*int(sizeof(short));
    static constexpr int kSharedBytes = kQBytes+kQScaleBytes+kKBytes+kVBytes+kVStageBytes+kScaleBytes;
    static_assert(kSharedBytes<=99*1024);
};
}
