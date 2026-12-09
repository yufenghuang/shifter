#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"

#include "shifter/recipes/types/cuda/native/core/serving_memory.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <fstream>
#include <string>

namespace shifter_native {
namespace {
void read_system_memory(DeviceMemorySnapshot& snapshot) {
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") snapshot.system_available_bytes = kib * 1024;
        if (key == "MemTotal:") snapshot.system_total_bytes = kib * 1024;
        if (snapshot.system_available_bytes && snapshot.system_total_bytes) return;
    }
    throw std::runtime_error("cannot read system memory availability");
}
} // namespace

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = SHIFTER_NATIVE_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

std::shared_ptr<SharedHostBudget> runtime::make_host_ledger(std::size_t limit) {
    auto ledger = std::make_shared<SharedHostBudget>();
    ledger->limit = limit;
    return ledger;
}

std::shared_ptr<SharedDeviceBudget> runtime::make_device_ledger(int device, std::size_t ceiling) {
    auto ledger = std::make_shared<SharedDeviceBudget>();
    ledger->device = device;
    ledger->ceiling = ceiling;
    return ledger;
}

std::shared_ptr<AllocationBudget> runtime::make_budget(std::size_t device_limit, std::size_t host_limit,
                                                       bool host_offload, bool file_offload,
                                                       std::shared_ptr<SharedDeviceBudget> device,
                                                       std::shared_ptr<SharedHostBudget> host) {
    auto budget = std::make_shared<AllocationBudget>();
    budget->device_limit = budget->device_target = device_limit;
    budget->host_limit = budget->host_target = host_limit;
    budget->host_offload = host_offload;
    budget->file_offload = file_offload;
    budget->shared_device = std::move(device);
    budget->shared_host = std::move(host);
    return budget;
}

// Budget arithmetic. These are the only device free-memory reads outside the engine ledger.
namespace {
struct DeviceObservation {
    std::size_t free = 0, used = 0;
};

DeviceObservation observe() {
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return {free, total - free};
}

std::size_t usage_of(const AllocationBudget& budget, const DeviceObservation& now) {
    if (budget.preparing.load()) {
        const auto origin = budget.preparation_origin.load();
        return std::max(budget.device_used.load(), now.used > origin ? now.used - origin : 0);
    }
    return budget.device_used.load() + budget.overhead.load();
}

std::size_t available_to(const AllocationBudget* budget, const DeviceObservation& now) {
    if (!budget) return now.free;
    auto room = now.free;
    if (const auto& gpu = budget->shared_device)
        room = std::min(room, gpu->ceiling > now.used ? gpu->ceiling - now.used : 0);
    const auto limit = budget->device_limit.load(), used = usage_of(*budget, now);
    return std::min(room, limit > used ? limit - used : 0);
}

std::size_t shortfall_of(const AllocationBudget* budget, const DeviceObservation& now) {
    if (!budget) return 0;
    const auto limit = budget->device_limit.load(), used = usage_of(*budget, now);
    std::size_t missing = used > limit ? used - limit : 0;
    if (const auto& gpu = budget->shared_device)
        missing = std::max(missing, now.used > gpu->ceiling ? now.used - gpu->ceiling : 0);
    return missing;
}
} // namespace

std::size_t measured_device_usage() { return observe().used; }

std::size_t device_available() { return available_to(active_allocation_budget().get(), observe()); }

std::size_t device_shortfall() {
    const auto& budget = active_allocation_budget();
    return budget ? shortfall_of(budget.get(), observe()) : 0;
}

std::size_t device_usage() {
    const auto& budget = active_allocation_budget();
    return budget ? usage_of(*budget, observe()) : 0;
}

void begin_preparation(AllocationBudget& budget) {
    CudaDeviceScope scope(Device::cuda(budget.shared_device ? budget.shared_device->device : 0));
    CUDA_CHECK(cudaFree(nullptr));
    budget.preparation_origin = observe().used;
    budget.preparing = true;
}

void end_preparation(AllocationBudget& budget) {
    CudaDeviceScope scope(Device::cuda(budget.shared_device ? budget.shared_device->device : 0));
    const auto now = observe();
    const auto origin = budget.preparation_origin.load(), charged = budget.device_used.load();
    const auto growth = now.used > origin ? now.used - origin : 0;
    budget.overhead = growth > charged ? growth - charged : 0;
    budget.preparing = false;
}

void DeviceReservation::grow(std::size_t bytes) {
    if (!bytes) return;
    if (budget_) {
        if (bytes > available_to(budget_.get(), observe()))
            throw DeviceAllocationError("device memory budget", bytes);
        budget_->device_used += bytes;
    }
    bytes_ += bytes;
}

DeviceReservation DeviceReservation::measured(std::size_t bytes) {
    DeviceReservation reservation;
    reservation.budget_ = active_allocation_budget();
    reservation.adopt(bytes);
    if (reservation.budget_ && shortfall_of(reservation.budget_.get(), observe()))
        throw DeviceAllocationError("device memory budget", bytes);
    return reservation;
}
} // namespace shifter_native
