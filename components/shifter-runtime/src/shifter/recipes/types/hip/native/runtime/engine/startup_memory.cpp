#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/allocation_budget.h"
#include "shifter/recipes/types/hip/native/runtime/engine/startup_memory.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <stdexcept>

namespace shifter_native::runtime {

StartupMemoryBudget::StartupMemoryBudget(DeviceMemorySnapshot initial, std::size_t limit,
                                         std::size_t headroom, std::size_t host_reservation)
    : initial_(initial), limit_(std::min(initial.available_bytes(), limit)), headroom_(headroom),
      host_reservation_(host_reservation) {
    if (limit_ <= headroom_ ||
        (initial_.shared_physical_memory && host_reservation_ >= limit_ - headroom_))
        throw std::invalid_argument("Device budget is smaller than runtime headroom");
    if (host_reservation_ > initial_.system_available_bytes)
        throw std::invalid_argument("Host reservation exceeds available RAM");
}

StartupMemoryBudget StartupMemoryBudget::observe(Device device, std::size_t headroom,
                                                  std::size_t host_reservation) {
    const auto initial = device_memory_snapshot(device);
    return {initial, std::min(initial.available_bytes(), device_available()), headroom,
            host_reservation};
}

std::size_t StartupMemoryBudget::allocation_available(Device device) const {
    return allocation_available(device_memory_snapshot(device));
}

std::size_t StartupMemoryBudget::planning_available(DeviceMemorySnapshot current) const noexcept {
    const auto available = allocation_available(current);
    return available > headroom_ ? available - headroom_ : 0;
}

std::size_t StartupMemoryBudget::allocation_available(DeviceMemorySnapshot current) const noexcept {
    const auto consumed = static_cast<std::size_t>(
        std::max<std::int64_t>(0, device_memory_growth(initial_, current)));
    const auto remaining =
        std::min(current.available_bytes(), consumed < limit_ ? limit_ - consumed : 0);
    const auto reserve = initial_.shared_physical_memory ? host_reservation_ : 0;
    return remaining > reserve ? remaining - reserve : 0;
}

bool StartupMemoryBudget::fits(DeviceMemorySnapshot current) const noexcept {
    return shortfall(current) == 0;
}

std::size_t StartupMemoryBudget::shortfall(DeviceMemorySnapshot current) const noexcept {
    const auto consumed       = device_memory_growth(initial_, current);
    const auto device_reserve = initial_.shared_physical_memory ? host_reservation_ : 0;
    const auto device_shortfall =
        std::max<std::int64_t>(0, consumed - static_cast<std::int64_t>(limit_ - device_reserve));
    const auto host_shortfall = current.system_available_bytes < host_reservation_
                                    ? host_reservation_ - current.system_available_bytes
                                    : 0;
    return std::max(static_cast<std::size_t>(device_shortfall), host_shortfall);
}

std::size_t StartupMemoryBudget::available_host(DeviceMemorySnapshot current) const noexcept {
    return current.system_available_bytes > host_reservation_
               ? current.system_available_bytes - host_reservation_
               : 0;
}

std::size_t StartupMemoryBudget::corrected_runtime_limit(DeviceMemorySnapshot current,
                                                         std::size_t previous_runtime_bytes) const {
    if (!initial_.shared_physical_memory && current.system_available_bytes < host_reservation_)
        throw std::runtime_error("runtime preparation leaves " +
                                 std::to_string(current.system_available_bytes) +
                                 " bytes of Host RAM, below the reserved " +
                                 std::to_string(host_reservation_) + " bytes");
    const auto deficit = shortfall(current);
    return previous_runtime_bytes > deficit ? previous_runtime_bytes - deficit : 0;
}

std::int64_t StartupMemoryBudget::retained(DeviceMemorySnapshot current,
                                           std::size_t owned_bytes) const {
    return device_memory_growth(initial_, current) - static_cast<std::int64_t>(owned_bytes);
}

} // namespace shifter_native::runtime
