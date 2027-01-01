#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/shared/hip/common/byte_budget.h"
#include "shifter/recipes/shared/hip/common/region_ledger.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>

namespace shifter_native {

struct Device;
class DriverCounters;

class HostAllocationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The engine ledger's view of one GPU: the total usage the GPU may reach, which is its usage
// when the ledger opened it plus the capacity Shifter may use (memory.vram_limit_gib or the free
// memory at that time).
// Device bytes every budget in this process holds on one physical GPU, across independent ledgers. The
// driver only reports the whole card or the whole process, so this tells one ledger what the others allocated.
struct ProcessDeviceAccount {
    std::atomic<std::int64_t> charged{0};
    std::atomic<std::int64_t> external{0};  // of these, what ExternalDeviceMemory stands for: KFD does not count it
    std::atomic<int> opened{0}, closed{0};  // ledgers on this GPU since the process began
    // Memory being taken or returned right now, whose bytes and charge may disagree, and how many such changes ended.
    std::atomic<int> changing{0};
    std::atomic<std::uint64_t> changed{0};
    std::shared_mutex capturing;    // shared: recording a graph; alone: waiting for the whole card (see synchronize_device)
    std::mutex measuring;  // one measurement of uncharged memory at a time: two would count each other's
    std::atomic<std::int64_t> others{-1};   // on the card beside what this process holds, when nothing it freed was on its way back
    std::shared_ptr<DriverCounters> counters;       // the driver's counters of this GPU (device_memory.cpp)
    std::atomic<std::uint64_t> unmapped{0};  // ranges unmapped, and how many of them the card's translations were flushed behind (tiered.cu)
    std::uint64_t flushed = 0;
    std::mutex flushing;
};

[[nodiscard]] std::shared_ptr<ProcessDeviceAccount> process_device_account(int device);

// Marks that memory of one GPU is being taken or returned together with its charge. Never waits: the driver may
// synchronize with GPU work inside such a change.
class DeviceMemoryChange {
public:
    explicit DeviceMemoryChange(int device) : account_(process_device_account(device)) { ++account_->changing; }
    ~DeviceMemoryChange() { ++account_->changed; --account_->changing; }
    DeviceMemoryChange(const DeviceMemoryChange&) = delete;
    DeviceMemoryChange& operator=(const DeviceMemoryChange&) = delete;
private:
    std::shared_ptr<ProcessDeviceAccount> account_;
};

// Memory of the current GPU that no budget of this process is charged for. Waits a bounded time for a moment without
// a DeviceMemoryChange. Hold `measuring` between two calls whose difference is charged.
[[nodiscard]] std::int64_t uncharged_device_memory();

// One card now: free for anyone; held by this process, with what no budget is charged for (0 where the driver does not tell processes apart).
struct DeviceHoldings { std::size_t free = 0, held = 0, uncharged = 0; };
[[nodiscard]] DeviceHoldings device_holdings(Device device);

// Memory this process holds on a CUDA card through another API, for example a drafter of another runtime beside a CUDA stage. The
// driver reports it as used; while this object lives, no ledger takes it for its own growth.
class ExternalDeviceMemory {
public:
    ExternalDeviceMemory(int device, std::size_t bytes)
        : account_(process_device_account(device)), bytes_(static_cast<std::int64_t>(bytes)) { account_->external += bytes_, account_->charged += bytes_; }
    ~ExternalDeviceMemory() { account_->charged -= bytes_, account_->external -= bytes_; }
    ExternalDeviceMemory(const ExternalDeviceMemory&) = delete;
    ExternalDeviceMemory& operator=(const ExternalDeviceMemory&) = delete;
private:
    std::shared_ptr<ProcessDeviceAccount> account_;
    std::int64_t bytes_;
};

struct SharedDeviceBudget {
    int device = 0;
    std::atomic<std::size_t> ceiling{0};
    std::shared_ptr<ProcessDeviceAccount> process;
    std::atomic<std::int64_t> own{0};
    std::int64_t foreign_at_open = 0;  // other ledgers' bytes already inside `ceiling`
    int opened = 0, closed = 0;        // the account's counts just after this ledger opened

    SharedDeviceBudget() = default;
    SharedDeviceBudget(const SharedDeviceBudget&) = delete;
    ~SharedDeviceBudget() { if (process) ++process->closed; }
    // No other ledger has been on this GPU since this one opened. Only then are uncharged bytes on the card this
    // ledger's own, so only then does `ceiling` bind; otherwise the limits on what each budget charged hold alone.
    [[nodiscard]] bool alone() const noexcept {
        return opened - closed == 1 && process->opened.load() == opened && process->closed.load() == closed;
    }
    void charge(std::int64_t bytes) noexcept {
        own += bytes;
        process->charged += bytes;
    }
    // Bytes other ledgers took (or returned, if negative) since this one opened.
    [[nodiscard]] std::int64_t foreign_growth() const noexcept {
        return process->charged.load() - own.load() - foreign_at_open;
    }
    std::shared_ptr<SharedByteBudget> shared_account;
    std::shared_ptr<RegionLedger> regions = std::make_shared<RegionLedger>();   // of every program on this card
};

// What the engine gives one instance on one device, plus a host share. The engine writes the
// limits, targets and permissions before preparation; arenas write the usage counters.
struct AllocationBudget {
    std::atomic<std::size_t> device_limit{0}, device_target{0};
    std::atomic<std::size_t> borrowed{0};   // part of device_limit that the caches must be able to give back
    std::atomic<std::size_t> host_limit{0}, host_target{0};
    bool host_offload = false;  // large resources may live in RAM
    bool file_offload = false;  // resources may be backed by the prepared file
    std::atomic<std::size_t> device_used{0}, host_used{0};
    std::atomic<std::size_t> device_peak{0};    // the most device_used has been
    std::atomic<std::size_t> loading_peak{0};   // the most the driver counted for the instance while it prepared
    // Device memory no arena charged (lazy module loads, library handles, allocator slack),
    // measured when preparation ends.
    std::atomic<std::size_t> overhead{0};
    std::shared_ptr<SharedDeviceBudget> shared_device;
    std::shared_ptr<SharedHostBudget> shared_host;
    std::shared_ptr<RegionLedger> regions;      // the card's; this budget is the owner of its program's regions
    MemoryRegion home;                          // of a reservation: everything it holds
    MemoryRegion loan;                          // what `extend` lent: nothing is held here, and the caches must be able to return it
    // While the instance prepares, its usage is the measured device growth since preparation
    // began (the engine prepares one instance at a time), so memory no arena sees still counts.
    std::atomic<bool> preparing{false};
    std::atomic<std::size_t> preparation_origin{0};
    std::atomic<std::int64_t> preparation_foreign{0};  // other budgets' bytes on the GPU at that moment

    // Bytes charged on the GPU by every other budget of the process.
    [[nodiscard]] std::int64_t foreign() const noexcept {
        return shared_device ? shared_device->process->charged.load() -
                                   static_cast<std::int64_t>(device_used.load() + overhead.load()) : 0;
    }
    // The only way that device bytes are counted: for the program, its region and the card together.
    void charge_device(std::int64_t bytes, RegionLedger::Id region) noexcept {
        if (regions) regions->charge(region, bytes);
        raise(device_peak, device_used += static_cast<std::size_t>(bytes));
        if (shared_device) shared_device->charge(bytes);
    }
    static void raise(std::atomic<std::size_t>& most, std::size_t value) noexcept {
        for (auto peak = most.load(); value > peak && !most.compare_exchange_weak(peak, value);) {}
    }
    void set_overhead(std::size_t bytes) noexcept {
        const auto previous = overhead.exchange(bytes);
        if (shared_device) shared_device->charge(static_cast<std::int64_t>(bytes) - static_cast<std::int64_t>(previous));
    }
    // Lend the caches bytes that something else on this GPU leaves unused, or (negative) take them back.
    void extend(std::int64_t bytes) noexcept {
        const auto change = static_cast<std::size_t>(bytes);
        borrowed += change;
        loan.declare_loan(borrowed.load());
        raise_limits(bytes);
    }
    // Set bytes aside for one component (or, negative, take them back): this whole budget is then one region, which is owed them until
    // it has taken them. No scope of another program changes that.
    void reserve(std::int64_t bytes) {
        if (!home.id()) home = region("reservation");
        home.declare(home.row().minimum + static_cast<std::size_t>(bytes));
        raise_limits(bytes);
    }
    // The region that this thread allocates in.
    [[nodiscard]] RegionLedger::Id region_here() const noexcept { return home.id() ? home.id() : current_region(); }
    void raise_limits(std::int64_t bytes) noexcept {
        const auto change = static_cast<std::size_t>(bytes);
        device_limit += change;
        device_target += change;
        if (shared_device) {
            shared_device->ceiling += change;
            if (const auto& account = shared_device->shared_account) account->extend(bytes);
        }
    }
    AllocationBudget() = default;
    AllocationBudget(const AllocationBudget&) = delete;
    ~AllocationBudget() {
        set_overhead(0);
        if (regions) regions->close_owner(this);
    }
    [[nodiscard]] RegionLedger::Owner owner() const noexcept { return this; }
    // A region of this program. Declare it before anything of the program is loaded that could take its memory.
    [[nodiscard]] MemoryRegion region(std::string name, bool elastic = false, int order = 0) {
        return MemoryRegion(regions, this, std::move(name), elastic, order);
    }
};

// The budget allocations on this thread are charged to, for the scope's lifetime.
struct AllocationBudgetScope {
    explicit AllocationBudgetScope(std::shared_ptr<AllocationBudget> budget);
    ~AllocationBudgetScope();
    AllocationBudgetScope(const AllocationBudgetScope&) = delete;
private:
    std::shared_ptr<AllocationBudget> previous_;
};

[[nodiscard]] const std::shared_ptr<AllocationBudget>& active_allocation_budget();
// The region that an allocation of this thread belongs to: that of the reservation it is charged to, else that of the RegionScope.
[[nodiscard]] inline RegionLedger::Id allocation_region() {
    const auto& budget = active_allocation_budget();
    return budget ? budget->region_here() : current_region();
}

// Host bytes charged to the budget in scope at construction; released on destruction.
class HostReservation {
public:
    HostReservation() = default;
    explicit HostReservation(std::size_t bytes);
    ~HostReservation();
    HostReservation(HostReservation&& other) noexcept;
    HostReservation& operator=(HostReservation&& other) noexcept;
private:
    std::shared_ptr<AllocationBudget> budget_;
    std::size_t bytes_ = 0;
};

// Device bytes charged to the budget in scope at construction. Growing checks the budget's
// device_available() and throws DeviceAllocationError when the bytes do not fit; the reservation
// remembers its budget, so a release on another thread credits the right one. Without a budget
// in scope it only counts its bytes.
class DeviceReservation {
public:
    DeviceReservation() = default;
    explicit DeviceReservation(std::size_t bytes);
    // Charges device memory that is already allocated (graph instantiation), then throws if the
    // budget is exceeded.
    static DeviceReservation measured(std::size_t bytes);
    ~DeviceReservation();
    DeviceReservation(DeviceReservation&& other) noexcept;
    DeviceReservation& operator=(DeviceReservation&& other) noexcept;

    void grow(std::size_t bytes);           // checked
    void adopt(std::size_t bytes) noexcept;  // unchecked: memory moving between arenas of one budget
    void shrink(std::size_t bytes) noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
    std::shared_ptr<AllocationBudget> budget_;
    RegionLedger::Id region_ = allocation_region();    // of the scope it was made in, for as long as it lives
    std::size_t bytes_ = 0;
};

// What the instance in scope may still allocate. Without a budget in scope: free device memory,
// and no host limit.
//   device: min(device_limit - usage, free memory under the GPU's ceiling)
//   host:   min(host_limit - host_used, room in the process host ledger)
// Usage is device_used + overhead, or the measured growth while preparing. Both measurements leave out
// what other ledgers of this process charged: they have their own limits. They are the driver's count of
// what this process holds, with queues and page tables, and never what HIP reports. The free-memory
// term catches memory nobody charged (another process, the residual between measurements); once two
// ledgers have shared the GPU that memory cannot be attributed, and only the first term and the
// card's free memory remain. Memory that was freed is free once the driver has wiped it: the calls wait for that.
[[nodiscard]] std::size_t device_available();
// The questions of region_ledger.h for the program in scope. Without a budget all of them mean free memory.
[[nodiscard]] MemoryRegion open_region(std::string name, bool elastic = false, int order = 0);
void set_device_headroom(std::size_t bytes);
[[nodiscard]] std::size_t device_room(RegionLedger::Id region = allocation_region());
[[nodiscard]] std::size_t device_grant(RegionLedger::Id region = allocation_region());
[[nodiscard]] std::int64_t device_uncommitted(RegionLedger::Id region = allocation_region());
[[nodiscard]] std::int64_t device_attainable(RegionLedger::Id region = allocation_region());
// Makes room for `bytes` of mandatory memory: the program's elastic regions give way. Throws RegionShortfall.
void claim_device(RegionLedger::Id region, std::size_t bytes, bool keep_headroom = false);
// What the program in scope lacks to keep every promise it made (RegionLedger::shortfall), and those promises as text.
[[nodiscard]] std::size_t region_shortfall();
[[nodiscard]] std::string region_promises();
[[nodiscard]] std::size_t host_available();
[[nodiscard]] std::size_t pinned_host_available(Device device);
// Device bytes the instance in scope uses beyond its limit or the GPU's ceiling (0 if within).
[[nodiscard]] std::size_t device_shortfall();
// Device bytes the instance in scope uses: charged plus overhead, or measured while preparing.
[[nodiscard]] std::size_t device_usage();

// The engine brackets each instance's preparation. The end measures the residual no arena
// charged and records it as the budget's overhead.
void begin_preparation(AllocationBudget& budget);
void end_preparation(AllocationBudget& budget);

} // namespace shifter_native
