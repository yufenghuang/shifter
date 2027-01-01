#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"

#include "shifter/recipes/types/hip/native/core/allocation_budget.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shifter_native {

// CUDA device addresses (CUdeviceptr) are integers; HIP's VMM API takes pointers and
// opaque handle pointers. These overloads keep the CUDA tiering logic unchanged.
using DeviceAddress = std::uintptr_t;
namespace vmm {
inline hipError_t hipMemAddressReserve(DeviceAddress* address, std::size_t size, std::size_t alignment, int, int) {
    void* pointer = nullptr;
    const auto result = ::hipMemAddressReserve(&pointer, size, alignment, nullptr, 0);
    *address = reinterpret_cast<DeviceAddress>(pointer);
    return result;
}
inline hipError_t hipMemAddressFree(DeviceAddress address, std::size_t size) {
    return ::hipMemAddressFree(reinterpret_cast<void*>(address), size);
}
inline hipError_t hipMemMap(DeviceAddress address, std::size_t size, std::size_t offset, std::uint64_t handle,
                            unsigned long long flags) {
    return ::hipMemMap(reinterpret_cast<void*>(address), size, offset,
                       reinterpret_cast<hipMemGenericAllocationHandle_t>(handle), flags);
}
inline hipError_t hipMemUnmap(DeviceAddress address, std::size_t size) {
    return ::hipMemUnmap(reinterpret_cast<void*>(address), size);
}
inline hipError_t hipMemCreate(std::uint64_t* handle, std::size_t size, const hipMemAllocationProp* properties,
                               unsigned long long flags) {
    hipMemGenericAllocationHandle_t created{};
    const auto result = ::hipMemCreate(&created, size, properties, flags);
    *handle = reinterpret_cast<std::uint64_t>(created);
    return result;
}
inline hipError_t hipMemRelease(std::uint64_t handle) {
    return ::hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(handle));
}
inline hipError_t hipMemSetAccess(DeviceAddress address, std::size_t size, const hipMemAccessDesc* access,
                                  std::size_t count) {
    return ::hipMemSetAccess(reinterpret_cast<void*>(address), size, access, count);
}
} // namespace vmm
using namespace vmm;

// hipMemcpy2DAsync into or out of a range mapped in chunks. HIP lets a plain copy cross from one chunk to the next, but refuses a 2D copy whose
// last row ends more than one chunk behind its first byte (ROCm 7.2, validateMemoryObject). On HIP's own streams each row is a plain copy.
hipError_t copy_rows(void* to, std::size_t to_pitch, const void* from, std::size_t from_pitch, std::size_t width, std::size_t rows,
                     hipStream_t stream);

// A device address range backed chunk by chunk by host or device memory (HIP virtual memory).
// Every chunk keeps a pinned host copy, the authoritative one; a chunk placed on the device also
// has device memory, and the range maps whichever copy is active. Kernels read the range through
// one fixed address, so a placement change is a remap: captured graphs stay valid. Host chunks are
// read by the device in place over the bus.
class TieredBuffer {
public:
    static constexpr std::size_t kChunk = std::size_t(2) << 20;

    TieredBuffer() noexcept = default;
    // Starts with every chunk on the host.
    // `host_backed` false: no pinned host copy at all (the bounded RAM pool of the expert store holds the experts);
    // the range is only ever mapped to device staging memory by stage().
    TieredBuffer(Device device, std::size_t bytes, bool host_backed = true);
    ~TieredBuffer();
    TieredBuffer(const TieredBuffer&) = delete;
    TieredBuffer& operator=(const TieredBuffer&) = delete;
    TieredBuffer(TieredBuffer&& other) noexcept;
    TieredBuffer& operator=(TieredBuffer&& other) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return base_ != 0; }
    [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t chunks() const noexcept { return host_.size(); }
    [[nodiscard]] bool host_backed() const noexcept { return !unbacked_; }
    [[nodiscard]] bool on_device(std::size_t chunk) const { return device_[chunk] != 0; }
    // The pinned host allocation of a chunk (its authoritative copy), for mapping into a ChunkWindow.
    [[nodiscard]] std::uint64_t host_handle(std::size_t chunk) const { return host_[chunk]; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return resident_ * kChunk; }
    // The host copy, readable by the CPU.
    [[nodiscard]] void* host_view() noexcept { return reinterpret_cast<void*>(host_view_); }
    [[nodiscard]] const void* host_view() const noexcept { return reinterpret_cast<const void*>(host_view_); }

    // Transfer ownership of the immutable host backing to the prepared recipe.
    std::shared_ptr<void> take_host_backing();

    // Synchronous; the caller orders device work on the range first.
    void copy_from_host(const void* source, std::size_t count, std::size_t offset = 0);
    void write_back(std::size_t offset, std::size_t count, hipStream_t stream);
    // Moves a chunk to the device (copying its host copy) or back to the host (writing the device
    // copy back first). A chunk moved back maps its host memory until it is staged again.
    // Synchronous. Returns false when device memory is exhausted.
    bool place(std::size_t chunk, bool device);
    // Maps a host chunk of the device range to device staging memory (a handle the caller owns).
    // The range then reads only device memory; a staged chunk holds valid bytes only after the
    // caller copies them from the host view.
    void stage(std::size_t chunk, std::uint64_t handle);
    // Maps a staged host chunk back to its host memory, so the staging memory can be freed.
    void unstage(std::size_t chunk);
    // For read-only contents (device copy equal to the host copy). Gives up a device chunk's memory
    // without writing it back: `staging` (a staging handle the caller owns) is mapped in its place,
    // and the device handle is returned for adopt(). The caller orders device work on the chunk first.
    std::uint64_t surrender(std::size_t chunk, std::uint64_t staging);
    // Makes a host chunk device-resident in `handle` (one chunk of device memory, which the buffer
    // then owns): maps it in place of the chunk's staging and queues the copy of the host bytes on
    // `stream`. The caller orders device work on the chunk first and synchronizes `stream` before use.
    void adopt(std::size_t chunk, std::uint64_t handle, hipStream_t stream);

private:
    void release() noexcept;
    void map(std::size_t chunk, std::uint64_t handle);

    std::uintptr_t base_ = 0, host_view_ = 0, scratch_ = 0;
    std::size_t bytes_ = 0, reserved_ = 0, resident_ = 0;
    Device device_index_;
    std::vector<std::uint64_t> host_, device_;
    std::vector<unsigned char> mapped_;   // unbacked only: which chunks of the range are mapped
    bool unbacked_ = false, borrowed_host_ = false;
    HostReservation host_reservation_;
    DeviceReservation device_reservation_;
};

// A fixed device address range of 2 MiB slots, each mapping any chunk handle (device or pinned
// host memory). Remapping keeps the address, so captured copies through it stay valid.
class ChunkWindow {
public:
    ChunkWindow() noexcept = default;
    ChunkWindow(Device device, std::size_t slots);
    ~ChunkWindow();
    ChunkWindow(const ChunkWindow&) = delete;
    ChunkWindow& operator=(const ChunkWindow&) = delete;
    ChunkWindow(ChunkWindow&& other) noexcept;
    ChunkWindow& operator=(ChunkWindow&& other) noexcept;
    [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t slots() const noexcept { return mapped_.size(); }
    // Replaces what the slot maps. The caller orders device work on the slot first.
    void map(std::size_t slot, std::uint64_t handle);
    void clear() noexcept;

private:
    std::uintptr_t base_ = 0;
    std::vector<unsigned char> mapped_;
    Device device_;
};

// A stable virtual address with device storage committed on demand. The caller orders all users
// before dropping pages. Growing may happen before graph capture or between replays.
class DemandDeviceBuffer {
public:
    DemandDeviceBuffer() noexcept = default;
    DemandDeviceBuffer(Device device, std::size_t bytes, std::size_t block = 0);
    ~DemandDeviceBuffer();
    DemandDeviceBuffer(const DemandDeviceBuffer&) = delete;
    DemandDeviceBuffer& operator=(const DemandDeviceBuffer&) = delete;
    DemandDeviceBuffer(DemandDeviceBuffer&&) noexcept;
    DemandDeviceBuffer& operator=(DemandDeviceBuffer&&) noexcept;

    [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] MemorySpan span() const noexcept { return {data(), bytes_, device_}; }
    [[nodiscard]] std::size_t committed_bytes() const noexcept { return mapped_; }
    [[nodiscard]] std::size_t mapped_bytes_for(std::size_t bytes) const;
    [[nodiscard]] std::size_t growth(std::size_t bytes) const;
    void ensure(std::size_t bytes, hipStream_t stream);
    void trim(std::size_t bytes);
    void clear() { trim(0); }
    // Maps chunks of memory that another object owns behind the committed pages, so that the range is longer while the owner
    // does not use them. They count for nothing here. The caller drops them before the size changes, and orders all work.
    [[nodiscard]] std::size_t page_bytes() const noexcept { return granularity_; }
    [[nodiscard]] bool can_borrow() const noexcept { return granularity_ == TieredBuffer::kChunk; }
    void borrow(std::span<const std::uint64_t> chunks);
    void drop_borrowed();

private:
    void release() noexcept;
    std::uintptr_t base_ = 0;
    std::size_t bytes_ = 0, granularity_ = 0, mapped_ = 0, borrowed_ = 0;
    Device device_;
    DeviceReservation reservation_;
};

// Device memory chunks for staging, mapped by TieredBuffer::stage into any number of ranges.
class DeviceChunks {
public:
    DeviceChunks() noexcept = default;
    DeviceChunks(Device device, std::size_t count);
    ~DeviceChunks();
    DeviceChunks(const DeviceChunks&) = delete;
    DeviceChunks& operator=(const DeviceChunks&) = delete;
    DeviceChunks(DeviceChunks&& other) noexcept
        : handles_(std::move(other.handles_)), reservation_(std::move(other.reservation_)), device_(other.device_) {}
    DeviceChunks& operator=(DeviceChunks&& other) noexcept;
    [[nodiscard]] std::size_t size() const noexcept { return handles_.size(); }
    [[nodiscard]] std::uint64_t operator[](std::size_t i) const { return handles_[i]; }

private:
    std::vector<std::uint64_t> handles_;
    DeviceReservation reservation_;
    int device_ = 0;
};

} // namespace shifter_native
