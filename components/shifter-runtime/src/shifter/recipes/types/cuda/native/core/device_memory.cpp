#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"

#include "shifter/recipes/types/cuda/native/core/serving_memory.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <fstream>
#include <string>
#include <thread>
#include <utility>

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

std::shared_ptr<ProcessDeviceAccount> process_device_account(int device) {
    static std::mutex mutex;
    static std::map<int, std::shared_ptr<ProcessDeviceAccount>> accounts;  // one for each GPU
    std::scoped_lock lock(mutex);
    auto& account = accounts[device];
    if (!account) account = std::make_shared<ProcessDeviceAccount>();
    return account;
}

std::shared_ptr<SharedDeviceBudget> runtime::make_device_ledger(int device, std::size_t ceiling) {
    auto ledger = std::make_shared<SharedDeviceBudget>();
    ledger->device = device;
    ledger->ceiling = ceiling;
    ledger->process = process_device_account(device);
    ledger->foreign_at_open = ledger->process->charged.load();
    ledger->opened = ++ledger->process->opened;
    ledger->closed = ledger->process->closed.load();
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
    budget->regions = budget->shared_device ? budget->shared_device->regions : std::make_shared<RegionLedger>();
    budget->loan = budget->region("loan");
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

// An observation during which no memory changed hands, with the bytes charged at that moment. A change can last as long
// as the GPU work it synchronizes with, so after a while the latest observation has to do.
DeviceObservation settled(int device, std::int64_t* charged = nullptr) {
    const auto account = process_device_account(device);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    for (;;) {
        const auto before = account->changed.load();
        const bool quiet = !account->changing.load();
        const auto now = observe();
        const auto bytes = account->charged.load();
        if ((quiet && !account->changing.load() && account->changed.load() == before) ||
            std::chrono::steady_clock::now() > deadline) {
            if (charged) *charged = bytes;
            return now;
        }
        std::this_thread::yield();
    }
}

// `used` without `foreign` bytes that belong to other owners.
std::size_t without(std::size_t used, std::int64_t foreign) {
    return static_cast<std::size_t>(std::max<std::int64_t>(static_cast<std::int64_t>(used) - foreign, 0));
}

std::size_t preparation_growth(const AllocationBudget& budget, const DeviceObservation& now) {
    const auto used = without(now.used, budget.foreign() - budget.preparation_foreign.load());
    const auto origin = budget.preparation_origin.load();
    return used > origin ? used - origin : 0;
}

std::size_t usage_of(const AllocationBudget& budget, const DeviceObservation& now) {
    if (budget.preparing.load())
        return std::max(budget.device_used.load(), preparation_growth(budget, now));
    return budget.device_used.load() + budget.overhead.load();
}

// What the program may still take under its own limit, and what the card has left for all programs.
struct DeviceRoom { std::size_t own, card; };
DeviceRoom room_of(const AllocationBudget* budget, const DeviceObservation& now) {
    if (!budget) return {now.free, now.free};
    auto card = now.free;
    if (const auto& gpu = budget->shared_device) {
        if (gpu->alone()) {
            const auto used = without(now.used, gpu->foreign_growth());
            card = std::min(card, gpu->ceiling > used ? gpu->ceiling - used : 0);
        }
        if (gpu->shared_account) card = std::min(card, gpu->shared_account->available());
    }
    const auto limit = budget->device_limit.load(), used = usage_of(*budget, now);
    return {limit > used ? limit - used : 0, card};
}

std::size_t available_to(const AllocationBudget* budget, const DeviceObservation& now) {
    const auto room = room_of(budget, now);
    return std::min(room.own, room.card);
}

std::size_t available_to(const AllocationBudget* budget, RegionLedger::Id region, const DeviceObservation& now) {
    const auto room = room_of(budget, now);
    return budget && budget->regions ? budget->regions->room(region, budget, room.own, room.card) : std::min(room.own, room.card);
}

std::size_t shortfall_of(const AllocationBudget* budget, const DeviceObservation& now) {
    if (!budget) return 0;
    const auto limit = budget->device_limit.load(), used = usage_of(*budget, now);
    std::size_t missing = used > limit ? used - limit : 0;
    if (const auto& gpu = budget->shared_device) {
        if (gpu->alone()) {
            const auto measured = without(now.used, gpu->foreign_growth());
            missing = std::max(missing, measured > gpu->ceiling ? measured - gpu->ceiling : 0);
        }
        if (const auto& account = gpu->shared_account) {
            const auto used = account->used.load();
            missing = std::max(missing, used > account->limit ? used - account->limit : 0);
        }
    }
    return missing;
}

int device_of(const AllocationBudget& budget) { return budget.shared_device ? budget.shared_device->device : 0; }

std::string refusal(const AllocationBudget& budget, const DeviceObservation& now, std::size_t bytes) {
    const auto mib = [](std::size_t value) { return std::to_string(value >> 20) + " MiB"; };
    auto text = "device memory budget (" + mib(bytes) + " more; this model uses " + mib(usage_of(budget, now)) + " of " +
                mib(budget.device_limit.load()) + "; the GPU has " + mib(now.free) + " free";
    if (const auto& gpu = budget.shared_device) {
        const auto used = without(now.used, gpu->foreign_growth());
        text += gpu->alone() ? " and " + mib(used) + " of " + mib(gpu->ceiling) + " in use" : ", shared with another model";
    }
    text += ")";
    if (budget.regions && bytes <= available_to(&budget, now)) text += "; the rest is promised: " + budget.regions->describe(&budget);
    return text;
}
} // namespace

// This thread's recordings on each card. A second lock of the same mutex could wait for a waiting writer, and so for itself.
static thread_local std::map<const ProcessDeviceAccount*, int> recordings_here;

DeviceCaptureScope::DeviceCaptureScope(int device) : account_(process_device_account(device)) {
    if (recordings_here[account_.get()]++ == 0) account_->capturing.lock_shared();
}

DeviceCaptureScope::~DeviceCaptureScope() {
    if (--recordings_here[account_.get()] == 0) account_->capturing.unlock_shared();
}

cudaError_t synchronize_device() noexcept {
    int device = 0;
    if (const auto error = cudaGetDevice(&device); error != cudaSuccess) return error;
    const auto account = process_device_account(device);
    if (const auto own = recordings_here.find(account.get()); own != recordings_here.end() && own->second)
        return cudaErrorStreamCaptureUnsupported;
    const std::unique_lock alone(account->capturing);
    return cudaDeviceSynchronize();
}

std::int64_t uncharged_device_memory() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::int64_t charged = 0;
    const auto now = settled(device, &charged);
    return static_cast<std::int64_t>(now.used) - charged;
}

std::size_t device_available() { return available_to(active_allocation_budget().get(), observe()); }

MemoryRegion open_region(std::string name, bool elastic, int order) {
    const auto& budget = active_allocation_budget();
    return budget ? budget->region(std::move(name), elastic, order) : MemoryRegion();
}

void set_device_headroom(std::size_t bytes) {
    if (const auto& budget = active_allocation_budget(); budget && budget->regions) budget->regions->set_headroom(budget.get(), bytes);
}

namespace {
template <class Ask, class Free>
auto ask_ledger(Ask&& ask, Free&& without) {
    const auto& budget = active_allocation_budget();
    const auto room = room_of(budget.get(), observe());
    return budget && budget->regions ? ask(*budget->regions, budget.get(), room) : without(std::min(room.own, room.card));
}
} // namespace

std::size_t device_room(RegionLedger::Id region) { return available_to(active_allocation_budget().get(), region, observe()); }

std::size_t device_grant(RegionLedger::Id region) {
    return ask_ledger([&](const RegionLedger& ledger, const void* owner, DeviceRoom room) { return ledger.grant(region, owner, room.own, room.card); },
                      [](std::size_t free) { return free; });
}

std::int64_t device_uncommitted(RegionLedger::Id region) {
    return ask_ledger([&](const RegionLedger& ledger, const void* owner, DeviceRoom room) { return ledger.uncommitted(region, owner, room.own, room.card); },
                      [](std::size_t free) { return std::int64_t(free); });
}

std::int64_t device_attainable(RegionLedger::Id region) {
    return ask_ledger([&](const RegionLedger& ledger, const void* owner, DeviceRoom room) { return ledger.attainable(region, owner, room.own, room.card); },
                      [](std::size_t free) { return std::int64_t(free); });
}

void claim_device(RegionLedger::Id region, std::size_t bytes, bool keep_headroom) {
    const auto& budget = active_allocation_budget();
    if (!budget || !budget->regions) {
        if (const auto free = device_available(); bytes > free) throw RegionShortfall("GPU memory", bytes - free);
        return;
    }
    budget->regions->claim(region, budget.get(), bytes, [&] {
        const auto room = room_of(budget.get(), observe());
        return std::pair(room.own, room.card);
    }, keep_headroom);
}

std::size_t region_shortfall() {
    const auto& budget = active_allocation_budget();
    if (!budget || !budget->regions) return 0;
    const auto room = room_of(budget.get(), observe());
    return budget->regions->shortfall(budget.get(), room.own, room.card);
}

std::string region_promises() {
    const auto& budget = active_allocation_budget();
    return budget && budget->regions ? budget->regions->describe(budget.get()) : "";
}

std::size_t device_shortfall() {
    const auto& budget = active_allocation_budget();
    return budget ? shortfall_of(budget.get(), observe()) : 0;
}

std::size_t device_usage() {
    const auto& budget = active_allocation_budget();
    return budget ? usage_of(*budget, observe()) : 0;
}

void begin_preparation(AllocationBudget& budget) {
    // Whatever an earlier attempt of the recipe declared is void.
    if (budget.regions) {
        budget.regions->close_owner(&budget);
        budget.loan = budget.region("loan");
        budget.loan.declare_loan(budget.borrowed.load());
    }
    CudaDeviceScope scope(Device::cuda(budget.shared_device ? budget.shared_device->device : 0));
    CUDA_CHECK(cudaFree(nullptr));
    const std::scoped_lock lock(process_device_account(device_of(budget))->measuring);
    const auto now = settled(device_of(budget));
    budget.preparation_origin = now.used;
    budget.preparation_foreign = budget.foreign();
    budget.preparing = true;
}

void end_preparation(AllocationBudget& budget) {
    CudaDeviceScope scope(Device::cuda(budget.shared_device ? budget.shared_device->device : 0));
    const std::scoped_lock lock(process_device_account(device_of(budget))->measuring);
    const auto now = settled(device_of(budget));
    const auto growth = preparation_growth(budget, now), charged = budget.device_used.load();
    budget.set_overhead(growth > charged ? growth - charged : 0);
    budget.preparing = false;
}

void DeviceReservation::grow(std::size_t bytes) {
    if (!bytes) return;
    std::unique_lock<std::mutex> admission;
    if (budget_ && budget_->regions) admission = std::unique_lock(budget_->regions->admission());
    if (budget_) {
        if (const auto now = observe(); bytes > available_to(budget_.get(), region_, now))
            throw DeviceAllocationError(refusal(*budget_, now, bytes), bytes);
        if (budget_->shared_device && budget_->shared_device->shared_account &&
            !budget_->shared_device->shared_account->try_charge(bytes))
            throw DeviceAllocationError("shared device memory budget", bytes);
        budget_->charge_device(static_cast<std::int64_t>(bytes), region_);
    }
    bytes_ += bytes;
}

DeviceReservation DeviceReservation::measured(std::size_t bytes) {
    DeviceReservation reservation;
    reservation.budget_ = active_allocation_budget();
    reservation.adopt(bytes);
    if (reservation.budget_) {
        const auto now = observe();
        if (shortfall_of(reservation.budget_.get(), now))
            throw DeviceAllocationError(refusal(*reservation.budget_, now, 0), bytes);
    }
    return reservation;
}
} // namespace shifter_native
