#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/common/lds.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace shifter_native::ops::common {

// A non-negative value computed once for each GPU, on the current device. Kernel attributes and
// occupancy belong to a device, so a process-wide static would leave every GPU after the first
// unconfigured. Each call site's lambda type owns its own cache.
template <class Compute>
int per_device(Compute compute) {
    static std::array<std::atomic<int>, 64> cache{};       // value + 1; 0 is not computed yet
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    if (device < 0 || device >= int(cache.size())) return compute();
    auto& entry = cache[std::size_t(device)];
    int value   = entry.load(std::memory_order_acquire);
    if (!value) {
        value = compute() + 1;                             // racing threads compute the same value
        entry.store(value, std::memory_order_release);
    }
    return value - 1;
}

// AlwaysDynamic is for kernels that declare extern shared storage at every size.
// Their static shared storage also counts against the default limit, so explicitly
// admit the requested dynamic capacity even when it alone fits within 48 KiB.
template <int Bytes, auto Kernel, bool AlwaysDynamic = false>
int prepare_shared() {
    static_assert(Bytes >= 0 && Bytes <= kMaxWorkgroupSharedBytes,
                  "gfx12 work-groups address at most 64 KiB of LDS");
    if constexpr (Bytes > 48 * 1024 || (AlwaysDynamic && Bytes > 0)) {
        return per_device([] {
            CUDA_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(Kernel), hipFuncAttributeMaxDynamicSharedMemorySize, Bytes));
            return Bytes;
        });
    } else {
        return AlwaysDynamic ? Bytes : 0;
    }
}

// Slice only when the selected kernel would exceed grid.y; this is not model chunking.
inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    if (tokens <= 0 || columns_per_block <= 0) {
        throw std::invalid_argument("token slicing requires positive dimensions");
    }
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset         = 0;
    while (offset < tokens) {
        const std::int32_t count = static_cast<std::int32_t>(
            std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

} // namespace shifter_native::ops::common
