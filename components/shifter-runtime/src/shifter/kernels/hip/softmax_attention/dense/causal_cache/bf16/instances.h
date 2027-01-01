#pragma once

#include "shifter/kernels/hip/softmax_attention/kernels/causal/bf16/schedule.cuh"

namespace shifter_native::ops::detail {

enum class Bf16KvInstance { Grouped32, Grouped64, Tiled64, Tiled128, GroupedDecode };

struct Bf16KvInstanceDescription {
    int query_rows;
    int key_rows;
    bool grouped;
};

template <Bf16KvInstance>
struct Bf16KvInstanceTraits;
#define SHIFTER_NATIVE_BF16_KV_INSTANCE(ID, GROUPED, ...)                                                  \
    template <>                                                                                    \
    struct Bf16KvInstanceTraits<Bf16KvInstance::ID> {                                              \
        using Schedule = __VA_ARGS__;                                                              \
        static constexpr Bf16KvInstanceDescription description{Schedule::kQueryRows,               \
                                                               Schedule::kKeyRows, GROUPED};       \
    }
SHIFTER_NATIVE_BF16_KV_INSTANCE(Grouped32, true, Bf16KvGroupedMmaSchedule<32, 32>);
SHIFTER_NATIVE_BF16_KV_INSTANCE(Grouped64, true, Bf16KvGroupedMmaSchedule<64, 32>);
// gfx12: 64 KiB LDS. At head dim 256 the SM86 tiles <64, 64> and <128, 32> stage 96 KiB;
// these stage 64 KiB with the same query/key proportions.
SHIFTER_NATIVE_BF16_KV_INSTANCE(Tiled64, false, Bf16KvTiledMmaSchedule<64, 32>);
SHIFTER_NATIVE_BF16_KV_INSTANCE(Tiled128, false, Bf16KvTiledMmaSchedule<64, 32>);
SHIFTER_NATIVE_BF16_KV_INSTANCE(GroupedDecode, true, Bf16KvGroupedMmaSchedule<16, 32, 2, 2, 1>);
#undef SHIFTER_NATIVE_BF16_KV_INSTANCE

constexpr Bf16KvInstanceDescription bf16_kv_instance_description(Bf16KvInstance id) {
    switch (id) {
#define SHIFTER_NATIVE_BF16_KV_DESCRIBE(ID)                                                                \
    case Bf16KvInstance::ID:                                                                       \
        return Bf16KvInstanceTraits<Bf16KvInstance::ID>::description
        SHIFTER_NATIVE_BF16_KV_DESCRIBE(GroupedDecode);
        SHIFTER_NATIVE_BF16_KV_DESCRIBE(Grouped32);
        SHIFTER_NATIVE_BF16_KV_DESCRIBE(Grouped64);
        SHIFTER_NATIVE_BF16_KV_DESCRIBE(Tiled64);
        SHIFTER_NATIVE_BF16_KV_DESCRIBE(Tiled128);
#undef SHIFTER_NATIVE_BF16_KV_DESCRIBE
    }
    return {};
}

} // namespace shifter_native::ops::detail
