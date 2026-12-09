#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace shifter_native {

struct Device;

class HostAllocationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The process host ledger: every budget's host charges also count here.
struct SharedHostBudget {
    std::size_t limit;
    std::atomic<std::size_t> used{0};
};

// The engine ledger's view of one GPU: the total usage the GPU may reach, which is its usage
// when the ledger opened it plus the capacity Shifter may use (memory.vram_limit_gib or the free
// memory at that time).
struct SharedDeviceBudget {
    int device = 0;
    std::size_t ceiling = 0;
};

// What the engine gives one instance on one device, plus a host share. The engine writes the
// limits, targets and permissions before preparation; arenas write the usage counters.
struct AllocationBudget {
    std::atomic<std::size_t> device_limit{0}, device_target{0};
    std::atomic<std::size_t> host_limit{0}, host_target{0};
    bool host_offload = false;  // large resources may live in RAM
    bool file_offload = false;  // resources may be backed by the prepared file
    std::atomic<std::size_t> device_used{0}, host_used{0};
    // Device memory no arena charged (lazy module loads, library handles, allocator slack),
    // measured when preparation ends.
    std::atomic<std::size_t> overhead{0};
    std::shared_ptr<SharedDeviceBudget> shared_device;
    std::shared_ptr<SharedHostBudget> shared_host;
    // While the instance prepares, its usage is the measured device growth since preparation
    // began (the engine prepares one instance at a time), so memory no arena sees still counts.
    std::atomic<bool> preparing{false};
    std::atomic<std::size_t> preparation_origin{0};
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
    std::size_t bytes_ = 0;
};

// What the instance in scope may still allocate. Without a budget in scope: free device memory,
// and no host limit.
//   device: min(device_limit - usage, free memory under the GPU's ceiling)
//   host:   min(host_limit - host_used, room in the process host ledger)
// Usage is device_used + overhead, or the measured growth while preparing. The free-memory
// term catches memory nobody charged (another process, the residual between measurements).
[[nodiscard]] std::size_t device_available();
[[nodiscard]] std::size_t host_available();
[[nodiscard]] std::size_t pinned_host_available(Device device);
// Device bytes the instance in scope uses beyond its limit or the GPU's ceiling (0 if within).
[[nodiscard]] std::size_t device_shortfall();
// Device bytes the instance in scope uses: charged plus overhead, or measured while preparing.
[[nodiscard]] std::size_t device_usage();
// Backend core only (graph instantiation): device memory in use on the current device.
[[nodiscard]] std::size_t measured_device_usage();

// The engine brackets each instance's preparation. The end measures the residual no arena
// charged and records it as the budget's overhead.
void begin_preparation(AllocationBudget& budget);
void end_preparation(AllocationBudget& budget);

} // namespace shifter_native
