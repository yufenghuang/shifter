#pragma once

#include "shifter/recipes/types/cuda/native/core/memory.h"

#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"

#include <cstddef>

namespace shifter_native {

class HostBuffer {
public:
    // A Table is written once, then sealed and only read (see seal).
    enum class Use { Mutable, Table };

    HostBuffer() noexcept = default;
    explicit HostBuffer(std::size_t bytes, std::size_t alignment = 256, Use use = Use::Mutable);
    ~HostBuffer();
    HostBuffer(const HostBuffer&)            = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    HostBuffer(HostBuffer&& other) noexcept;
    HostBuffer& operator=(HostBuffer&& other) noexcept;

    [[nodiscard]] void* data() noexcept { return data_; }

    [[nodiscard]] const void* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

    [[nodiscard]] Device device() const noexcept { return Device::cpu(); }

    [[nodiscard]] MemorySpan span() noexcept { return {data_, bytes_, device()}; }

    [[nodiscard]] ConstMemorySpan span() const noexcept { return {data_, bytes_, device()}; }

    // Ends a Table's writes. A large Table is a shared mapping whose pages then become read-only,
    // and automatic NUMA balancing skips read-only file-backed mappings. Elsewhere it unmaps pages of
    // the process to sample their accesses: a table read at random then faults them back in on the
    // reads after a quiet spell.
    void seal() noexcept;

    // Whether the pages are read-only: a CUDA registration must then be read-only too.
    [[nodiscard]] bool sealed() const noexcept { return sealed_; }

private:
    void release() noexcept;

    void* data_            = nullptr;
    std::size_t bytes_     = 0;
    std::size_t alignment_ = 256;
    HostReservation reservation_;
    std::size_t mapped_    = 0;   // length of a hugetlb or shared mapping; 0 for an operator new allocation
    bool shared_           = false;
    bool sealed_           = false;
};

// Owns CUDA registration, not the Host allocation. The caller finishes all uses
// before unregistering and keeps the original Host backing alive until then.
class CudaHostRegistration {
public:
    CudaHostRegistration() noexcept = default;
    // Read-only pages (HostBuffer::seal) need `read_only`. A card without read-only registration gets them opened meanwhile.
    CudaHostRegistration(ConstMemorySpan host, Device cuda_device, bool read_only = false);
    ~CudaHostRegistration();
    CudaHostRegistration(const CudaHostRegistration&)            = delete;
    CudaHostRegistration& operator=(const CudaHostRegistration&) = delete;
    CudaHostRegistration(CudaHostRegistration&& other) noexcept;
    CudaHostRegistration& operator=(CudaHostRegistration&& other) noexcept;

    [[nodiscard]] CudaHostView view() const noexcept { return view_; }

private:
    CudaHostView view_;
};

class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    DeviceBuffer(Device device, std::size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    [[nodiscard]] void* data() noexcept { return data_; }

    [[nodiscard]] const void* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

    [[nodiscard]] Device device() const noexcept { return device_; }

    [[nodiscard]] MemorySpan span() noexcept { return {data_, bytes_, device_}; }

    [[nodiscard]] ConstMemorySpan span() const noexcept { return {data_, bytes_, device_}; }

    // Synchronous initialization/readback. The caller orders prior accesses first.
    void fill(int byte_value = 0);
    void copy_from_host(const void* source, std::size_t count, std::size_t offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t offset = 0) const;

private:
    void* data_        = nullptr;
    std::size_t bytes_ = 0;
    Device device_;
    DeviceReservation reservation_;
};

class PinnedHostBuffer {
public:
    PinnedHostBuffer() noexcept = default;
    explicit PinnedHostBuffer(std::size_t bytes);
    ~PinnedHostBuffer();
    PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    [[nodiscard]] void* data() noexcept { return data_; }

    [[nodiscard]] const void* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

    [[nodiscard]] Device device() const noexcept { return Device::cpu(); }

    [[nodiscard]] MemorySpan span() noexcept { return {data_, bytes_, device(), true}; }

    [[nodiscard]] ConstMemorySpan span() const noexcept { return {data_, bytes_, device(), true}; }

    // Establish once at the owning resource's initialization boundary.
    [[nodiscard]] CudaHostView cuda_view(Device cuda_device) const;

private:
    HostReservation reservation_;
    void* data_        = nullptr;
    std::size_t bytes_ = 0;
};

} // namespace shifter_native
