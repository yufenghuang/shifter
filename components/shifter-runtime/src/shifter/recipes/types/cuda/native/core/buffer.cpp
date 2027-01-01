#include "shifter/recipes/types/cuda/native/core/buffer.h"

#include "shifter/recipes/types/cuda/native/core/device.h"

#include <sys/mman.h>

#include <algorithm>
#include <new>
#include <limits>
#include <string>
#include <stdexcept>
#include <utility>

namespace shifter_native {
namespace {
thread_local std::shared_ptr<AllocationBudget> active_budget;
}

AllocationBudgetScope::AllocationBudgetScope(std::shared_ptr<AllocationBudget> budget)
    : previous_(std::exchange(active_budget, std::move(budget))) {}

AllocationBudgetScope::~AllocationBudgetScope() { active_budget = std::move(previous_); }

const std::shared_ptr<AllocationBudget>& active_allocation_budget() { return active_budget; }

RegionLedger::Id& current_region() noexcept {
    thread_local RegionLedger::Id id = 0;
    return id;
}

std::size_t host_available() {
    if (!active_budget) return std::numeric_limits<std::size_t>::max();
    const auto limit = active_budget->host_limit.load(), used = active_budget->host_used.load();
    const auto local = limit > used ? limit - used : 0;
    const auto& shared = active_budget->shared_host;
    if (!shared) return local;
    const auto shared_used = shared->used.load();
    return std::min(local, shared->limit > shared_used ? shared->limit - shared_used : 0);
}

std::size_t pinned_host_available(Device device) {
    return std::min(device_memory_snapshot(device).system_available_bytes, host_available());
}

namespace {
void charge_host(std::atomic<std::size_t>& ledger, std::size_t limit, std::size_t bytes) {
    auto used = ledger.load();
    do {
        const auto free = limit > used ? limit - used : 0;
        if (bytes > free)
            throw HostAllocationError("Host memory budget needs " +
                std::to_string((bytes - free + 1048575) / 1048576) +
                " MiB more. Check memory.ram_limit_gib and the authorized offload tiers.");
    } while (!ledger.compare_exchange_weak(used, used + bytes));
}

void release_host(const AllocationBudget& budget, std::size_t bytes) {
    if (budget.shared_host) budget.shared_host->release(bytes);
}
}

HostReservation::HostReservation(std::size_t bytes) : budget_(active_budget) {
    if (!budget_ || !bytes) return;
    charge_host(budget_->host_used, budget_->host_limit.load(), bytes);
    try {
        if (const auto& shared = budget_->shared_host; shared && !shared->try_charge(bytes))
            throw HostAllocationError("The process host memory budget cannot fit this allocation");
    } catch (...) {
        budget_->host_used -= bytes;
        throw;
    }
    bytes_ = bytes;
}

HostReservation::~HostReservation() {
    if (budget_) {
        release_host(*budget_, bytes_);
        budget_->host_used -= bytes_;
    }
}

HostReservation::HostReservation(HostReservation&& other) noexcept
    : budget_(std::move(other.budget_)), bytes_(std::exchange(other.bytes_, 0)) {}

HostReservation& HostReservation::operator=(HostReservation&& other) noexcept {
    if (this != &other) {
        if (budget_) {
            release_host(*budget_, bytes_);
            budget_->host_used -= bytes_;
        }
        budget_ = std::move(other.budget_);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

// The checks that read device memory live in device_memory.cpp.
DeviceReservation::DeviceReservation(std::size_t bytes) : budget_(active_budget) { grow(bytes); }

DeviceReservation::~DeviceReservation() { shrink(bytes_); }

DeviceReservation::DeviceReservation(DeviceReservation&& other) noexcept
    : budget_(std::move(other.budget_)), region_(other.region_), bytes_(std::exchange(other.bytes_, 0)) {}

DeviceReservation& DeviceReservation::operator=(DeviceReservation&& other) noexcept {
    if (this != &other) {
        shrink(bytes_);
        budget_ = std::move(other.budget_);
        region_ = other.region_;
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

void DeviceReservation::adopt(std::size_t bytes) noexcept {
    if (budget_) {
        budget_->charge_device(static_cast<std::int64_t>(bytes), region_);
        if (budget_->shared_device && budget_->shared_device->shared_account)
            budget_->shared_device->shared_account->used += bytes;
    }
    bytes_ += bytes;
}

void DeviceReservation::shrink(std::size_t bytes) noexcept {
    bytes = std::min(bytes, bytes_);
    if (budget_) {
        budget_->charge_device(-static_cast<std::int64_t>(bytes), region_);
        if (budget_->shared_device && budget_->shared_device->shared_account)
            budget_->shared_device->shared_account->release(bytes);
    }
    bytes_ -= bytes;
}


HostBuffer::HostBuffer(std::size_t bytes, std::size_t alignment, Use use)
    : bytes_(bytes), alignment_(alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("host alignment must be a nonzero power of two");
    }
    alignment_ = std::max(alignment, alignof(std::max_align_t));
    if (bytes == 0) return;
    // Large tables are read at random: huge pages keep each lookup to one cache miss instead of a
    // page walk and a miss. They come from the reserved hugetlb pool when it has room: those pages
    // exist already, so faulting them in costs nothing. Transparent huge pages (MADV_HUGEPAGE) are
    // not used: on a host whose memory is fragmented, every 2 MiB fault compacts memory
    // synchronously and mostly fails (2,367 stalls in 30 s of loading an artifact).
    constexpr std::size_t huge_page = std::size_t(2) << 20;
    if (bytes >= huge_page && alignment_ <= huge_page) {
        const std::size_t length = (bytes + huge_page - 1) / huge_page * huge_page;
        reservation_ = HostReservation(length);
        void* mapped = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (mapped != MAP_FAILED) {
            data_ = mapped;
            mapped_ = length;
            return;
        }
    }
    // Whole pages: CUDA can pin any buffer without sharing a page with another allocation.
    constexpr std::size_t page = 4096;
    if (use == Use::Table && bytes >= huge_page && alignment_ <= page) {
        const auto length = (bytes + page - 1) / page * page;
        reservation_ = {};
        reservation_ = HostReservation(length);
        void* mapped = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (mapped != MAP_FAILED) {
            data_ = mapped;
            mapped_ = length;
            shared_ = true;
            return;
        }
    }
    alignment_ = std::max(alignment_, page);
    const auto length = (bytes + page - 1) / page * page;
    reservation_ = {};
    reservation_ = HostReservation(length);
    data_ = ::operator new(length, std::align_val_t{alignment_});
}

HostBuffer::~HostBuffer() { release(); }

void HostBuffer::seal() noexcept {
    // A hugetlb mapping is never sampled, and private pages cannot be read-only file-backed.
    if (shared_ && !sealed_) sealed_ = ::mprotect(data_, mapped_, PROT_READ) == 0;
}

void HostBuffer::release() noexcept {
    if (!data_) return;
    if (mapped_) ::munmap(data_, mapped_);
    else ::operator delete(data_, std::align_val_t{alignment_});
    data_ = nullptr;
    mapped_ = 0;
    shared_ = sealed_ = false;
}

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      alignment_(other.alignment_), reservation_(std::move(other.reservation_)), mapped_(std::exchange(other.mapped_, 0)),
      shared_(std::exchange(other.shared_, false)), sealed_(std::exchange(other.sealed_, false)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_      = std::exchange(other.data_, nullptr);
        bytes_     = std::exchange(other.bytes_, 0);
        alignment_ = other.alignment_;
        reservation_ = std::move(other.reservation_);
        mapped_    = std::exchange(other.mapped_, 0);
        shared_    = std::exchange(other.shared_, false);
        sealed_    = std::exchange(other.sealed_, false);
    }
    return *this;
}

} // namespace shifter_native
