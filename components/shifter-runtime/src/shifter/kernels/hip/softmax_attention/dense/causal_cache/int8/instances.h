#pragma once

#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/schedule.cuh"

namespace shifter_native::ops::detail {

template <class G, int Tokens>
struct Int8KvGroupedInstance {
    static_assert(Tokens > 0 && Tokens * G::GroupSize <= 64);
    static constexpr int kRowTiles  = (Tokens * G::GroupSize + 15) / 16;
    // gfx12: the 64-key arena (64 KiB) plus the kernel's ~25 KiB of static LDS exceeds a work-group's
    // 64 KiB, so every group size uses the 32-key tile (32 KiB arena).
    static constexpr bool kWideKeys = false;
    using Schedule                  = Int8KvGroupedMmaSchedule<Tokens,
                                              kWideKeys        ? 4 * kRowTiles
                                                               : kRowTiles <= 2 ? 8
                                                                                : 2 * kRowTiles,
                                              kWideKeys ? 64 : 32, kWideKeys ? 1 : 2>;
    using Merge                     = Int8KvMergeSchedule<G::QHeads == 24 ? 256 : 64>;
};

// gfx12: 64 KiB LDS. <64, 64> stages 90 KiB; 32-row key tiles stage 54 KiB.
using Int8KvTiledInstance = Int8KvTiledMmaSchedule<64, 32, 128>;

} // namespace shifter_native::ops::detail
