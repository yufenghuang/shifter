#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/platform.h"

#include "shifter/recipes/types/hip/native/core/serving_memory.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <fstream>
#include <string>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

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

// The driver's own counters. HIP's figure leaves out the save area of every queue (29 MiB on an R9700), page tables and all graphics
// programs: about 500 MiB of a loaded model. amdgpu counts everything on a card; KFD counts what this process holds of it.
class DriverCounters {
public:
    explicit DriverCounters(int device) {
        char id[32]{};
        unsigned domain = 0, bus = 0, slot = 0, function = 0;
        std::size_t total = 0;
        if (hipDeviceGetPCIBusId(id, sizeof id, device) != hipSuccess || hipDeviceTotalMem(&total, device) != hipSuccess ||
            std::sscanf(id, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4) return;
        std::snprintf(id, sizeof id, "%04x:%02x:%02x.%x", domain, bus, slot, function);
        const auto card = "/sys/bus/pci/devices/" + std::string(id) + "/mem_info_vram_";
        const int size = open(card + "total");
        const bool whole = read(size) == static_cast<std::int64_t>(total);   // not so on an APU, where HIP also counts system memory
        if (size >= 0) ::close(size);
        if (!whole) return;
        card_ = open(card + "used");
        // KFD lists processes by host PID, which one in a PID namespace of its own does not know (the first namespace has this inode).
        struct stat space{};
        if (::stat("/proc/self/ns/pid", &space) || space.st_ino != 0xeffffffcU) return;
        std::error_code error;
        for (const auto& node : std::filesystem::directory_iterator("/sys/class/kfd/kfd/topology/nodes", error)) {
            std::ifstream properties(node.path() / "properties");
            std::map<std::string, std::uint64_t> values;
            std::string name;
            for (std::uint64_t value; properties >> name >> value;) values[name] = value;
            if (values["simd_count"] && values["domain"] == domain && values["location_id"] == (bus << 8 | slot << 3 | function))
                std::getline(std::ifstream(node.path() / "gpu_id") >> std::ws, gpu_);
        }
    }
    DriverCounters(const DriverCounters&) = delete;

    [[nodiscard]] std::int64_t card() const { return read(card_); }     // all processes; -1 if unknown
    [[nodiscard]] std::int64_t process() {                              // this one; -1 if unknown
        if (process_ < 0 && !gpu_.empty()) {        // the file appears with the process's first use of the card
            const std::scoped_lock lock(opening_);
            if (process_ < 0) process_ = open("/sys/class/kfd/kfd/proc/" + std::to_string(::getpid()) + "/vram_" + gpu_);
        }
        return read(process_);
    }

private:
    static int open(const std::string& path) { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }
    static std::int64_t read(int file) {        // a read at offset 0 makes the attribute anew
        char text[32];
        const auto n = file < 0 ? -1 : ::pread(file, text, sizeof text - 1, 0);
        if (n <= 0) return -1;
        text[n] = 0;
        return std::strtoll(text, nullptr, 10);
    }
    int card_ = -1;
    std::atomic<int> process_{-1};
    std::string gpu_;       // KFD's number of the card
    std::mutex opening_;
};

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(hipMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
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
    if (!account) {
        account = std::make_shared<ProcessDeviceAccount>();
        account->counters = std::make_shared<DriverCounters>(device);
    }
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
    std::size_t free = 0;       // on the card, for anyone
    std::size_t used = 0;       // held by this process, or by everyone where the driver does not tell processes apart
    std::size_t returning = 0;  // freed by this process, but not wiped yet: neither free nor held
    bool own = false;           // `used` is this process's alone
};

DeviceObservation observe() {
    std::size_t free = 0, total = 0;
    int device = 0;
    CUDA_CHECK(hipMemGetInfo(&free, &total));
    CUDA_CHECK(hipGetDevice(&device));
    const auto account = process_device_account(device);
    const auto changed = account->changed.load();
    const bool quiet = !account->changing.load();
    auto held = account->counters->process();
    const auto card = account->counters->card();
    if (card < 0) return {free, total - free};
    if (held >= 0) held += account->external.load();
    // Freed memory leaves KFD's and HIP's figures at once and amdgpu's when it is wiped, so the difference shows what is on its way.
    const auto beside = std::max<std::int64_t>(card - (held < 0 ? static_cast<std::int64_t>(total - free) : held), 0);
    auto others = account->others.load();
    if (others < 0 || (beside < others && quiet && !account->changing.load() && account->changed.load() == changed))
        account->others = others = beside;
    const auto returning = std::max<std::int64_t>(beside - others, 0);
    free = std::min(free, total - std::min(total, static_cast<std::size_t>(card)));
    return {free, static_cast<std::size_t>(held < 0 ? card - returning : held), static_cast<std::size_t>(returning), held >= 0};
}

// An observation after what this process freed has left the card (the driver wipes about 90 GiB/s), but for `rest` bytes: a desktop
// moves some all the time. What stays is another process's.
DeviceObservation returned(std::size_t rest = std::size_t(8) << 20) {
    auto now = observe();
    if (now.returning <= rest) return now;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20 + now.returning / (20u << 20));
    while (now.returning > rest) {
        if (std::chrono::steady_clock::now() > deadline) {
            int device = 0;
            CUDA_CHECK(hipGetDevice(&device));
            process_device_account(device)->others += static_cast<std::int64_t>(now.returning);
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
        now = observe();
    }
    return now;
}

// An observation during which no memory changed hands, with the bytes charged at that moment. A change can last as long
// as the GPU work it synchronizes with, so after a while the latest observation has to do.
DeviceObservation settled(int device, std::int64_t* charged = nullptr) {
    const auto account = process_device_account(device);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    for (;;) {
        const auto before = account->changed.load();
        const bool quiet = !account->changing.load();
        const auto now = returned();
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
        text += gpu->alone() ? std::string(now.own ? " and this process holds " : " and ") + mib(used) + " of " + mib(gpu->ceiling) +
                                   (now.own ? "" : " in use") : ", shared with another model";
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

hipError_t synchronize_device() noexcept {
    int device = 0;
    if (const auto error = hipGetDevice(&device); error != hipSuccess) return error;
    const auto account = process_device_account(device);
    if (const auto own = recordings_here.find(account.get()); own != recordings_here.end() && own->second)
        return hipErrorStreamCaptureUnsupported;
    const std::unique_lock alone(account->capturing);
    return hipDeviceSynchronize();
}

std::int64_t uncharged_device_memory() {
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    std::int64_t charged = 0;
    const auto now = settled(device, &charged);
    return static_cast<std::int64_t>(now.used) - charged;
}

DeviceHoldings device_holdings(Device device) {
    CudaDeviceScope scope(device);
    const auto now = returned();
    const auto charged = static_cast<std::size_t>(std::max<std::int64_t>(process_device_account(device.index())->charged.load(), 0));
    return {now.free, now.used, now.own && now.used > charged ? now.used - charged : 0};
}

std::size_t device_available() { return available_to(active_allocation_budget().get(), returned()); }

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
    const auto room = room_of(budget.get(), returned());
    return budget->regions->shortfall(budget.get(), room.own, room.card);
}

std::string region_promises() {
    const auto& budget = active_allocation_budget();
    return budget && budget->regions ? budget->regions->describe(budget.get()) : "";
}

std::size_t device_shortfall() {
    const auto& budget = active_allocation_budget();
    return budget ? shortfall_of(budget.get(), returned()) : 0;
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
    CUDA_CHECK(hipFree(nullptr));
    const std::scoped_lock lock(process_device_account(device_of(budget))->measuring);
    const auto now = settled(device_of(budget));
    budget.preparation_origin = now.used;
    budget.preparation_foreign = budget.foreign();
    budget.loading_peak = 0;
    budget.preparing = true;
}

void end_preparation(AllocationBudget& budget) {
    CudaDeviceScope scope(Device::cuda(budget.shared_device ? budget.shared_device->device : 0));
    const std::scoped_lock lock(process_device_account(device_of(budget))->measuring);
    const auto now = settled(device_of(budget));
    const auto growth = preparation_growth(budget, now), charged = budget.device_used.load();
    AllocationBudget::raise(budget.loading_peak, growth);
    budget.set_overhead(growth > charged ? growth - charged : 0);
    budget.preparing = false;
}

void DeviceReservation::grow(std::size_t bytes) {
    if (!bytes) return;
    std::unique_lock<std::mutex> admission;
    if (budget_ && budget_->regions) admission = std::unique_lock(budget_->regions->admission());
    if (budget_) {
        constexpr std::size_t block = std::size_t(2) << 20;         // the driver hands out whole blocks, also to a small buffer
        const auto taken = (bytes + block - 1) / block * block;
        auto now = observe();
        if (taken + now.returning > available_to(budget_.get(), region_, now)) now = returned(0);    // the card itself stays within the limit
        if (taken > available_to(budget_.get(), region_, now)) throw DeviceAllocationError(refusal(*budget_, now, bytes), bytes);
        if (budget_->shared_device && budget_->shared_device->shared_account &&
            !budget_->shared_device->shared_account->try_charge(bytes))
            throw DeviceAllocationError("shared device memory budget", bytes);
        budget_->charge_device(static_cast<std::int64_t>(bytes), region_);
        // With what the driver has not wiped yet.
        if (budget_->preparing.load())
            AllocationBudget::raise(budget_->loading_peak, preparation_growth(*budget_, now) + now.returning + bytes);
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
