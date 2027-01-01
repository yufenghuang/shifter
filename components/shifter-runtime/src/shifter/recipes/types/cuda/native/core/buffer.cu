#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace shifter_native {
namespace {

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

void release_device(void* data, Device device, DeviceReservation& reservation) noexcept {
    if (data == nullptr) { return; }
    try {
        CudaDeviceScope scope(device);
        const DeviceMemoryChange change(device.index());
        check(cudaFree(data), "cudaFree");
        reservation.shrink(reservation.bytes());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA allocation cleanup failed: %s\n", error.what());
    }
}

void release_pinned(void* data) noexcept {
    if (data == nullptr) { return; }
    const auto error = cudaFreeHost(data);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "cudaFreeHost failed: %s\n", cudaGetErrorString(error));
    }
}

CudaHostView map_host(ConstMemorySpan host, Device device) {
    CudaDeviceScope scope(device);
    void* mapped = nullptr;
    if (host.bytes) {
        check(cudaHostGetDevicePointer(&mapped, const_cast<void*>(host.data), 0),
              "cudaHostGetDevicePointer");
    }
    return {{host.data, host.bytes, Device::cpu(), true}, mapped, device};
}

void release_registration(CudaHostView view) noexcept {
    if (!view.host.bytes) { return; }
    try {
        CudaDeviceScope scope(view.cuda_device);
        check(cudaHostUnregister(const_cast<void*>(view.host.data)), "cudaHostUnregister");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA registration cleanup failed: %s\n", error.what());
    }
}

} // namespace

CudaHostRegistration::CudaHostRegistration(ConstMemorySpan host, Device cuda_device, bool read_only) {
    validate_memory(host);
    if (host.device != Device::cpu() || host.host_pinned) {
        throw std::invalid_argument("CUDA registration requires ordinary Host backing");
    }
    CudaDeviceScope scope(cuda_device);
    if (host.bytes) {
        int registers_read_only = 0;
        check(cudaDeviceGetAttribute(&registers_read_only, cudaDevAttrHostRegisterReadOnlySupported, cuda_device.index()),
              "cudaDeviceGetAttribute");
        if (read_only && !registers_read_only) {
            // Without read-only registration the pages have to be writable while the driver pins them. Nothing writes to them.
            const auto page = std::uintptr_t(::sysconf(_SC_PAGESIZE));
            const auto first = reinterpret_cast<std::uintptr_t>(host.data) / page * page;
            const auto length = (reinterpret_cast<std::uintptr_t>(host.data) + host.bytes + page - 1) / page * page - first;
            auto* pages = reinterpret_cast<void*>(first);
            if (::mprotect(pages, length, PROT_READ | PROT_WRITE)) throw std::runtime_error("cannot open host pages for registration");
            const auto status = cudaHostRegister(const_cast<void*>(host.data), host.bytes, cudaHostRegisterDefault);
            ::mprotect(pages, length, PROT_READ);
            check(status, "cudaHostRegister");
        } else {
            check(cudaHostRegister(const_cast<void*>(host.data), host.bytes,
                                   read_only ? cudaHostRegisterReadOnly : cudaHostRegisterDefault),
                  "cudaHostRegister");
        }
    }
    try {
        view_ = map_host(host, cuda_device);
    } catch (...) {
        release_registration({host, nullptr, cuda_device});
        throw;
    }
}

CudaHostRegistration::~CudaHostRegistration() { release_registration(view_); }

CudaHostRegistration::CudaHostRegistration(CudaHostRegistration&& other) noexcept
    : view_(std::exchange(other.view_, {})) {}

CudaHostRegistration& CudaHostRegistration::operator=(CudaHostRegistration&& other) noexcept {
    if (this != &other) {
        release_registration(view_);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

DeviceBuffer::DeviceBuffer(Device device, std::size_t bytes) : bytes_(bytes), device_(device) {
    CudaDeviceScope scope(device);
    if (bytes != 0) {
        const DeviceMemoryChange change(device.index());
        reservation_ = DeviceReservation(bytes);
        const auto error = cudaMalloc(&data_, bytes);
        if (error == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw DeviceAllocationError("cudaMalloc", bytes);
        }
        check(error, "cudaMalloc");
    }
}

DeviceBuffer::~DeviceBuffer() { release_device(data_, device_, reservation_); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      device_(std::exchange(other.device_, {})), reservation_(std::move(other.reservation_)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        release_device(data_, device_, reservation_);
        data_   = std::exchange(other.data_, nullptr);
        bytes_  = std::exchange(other.bytes_, 0);
        device_ = std::exchange(other.device_, {});
        reservation_ = std::move(other.reservation_);
    }
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes_ == 0) { return; }
    CudaDeviceScope scope(device_);
    check(cudaMemset(data_, byte_value, bytes_), "cudaMemset");
    check(cudaStreamSynchronize(nullptr), "buffer initialization synchronization");
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t offset) {
    const auto destination = span().subspan(offset, count);
    if (count == 0) { return; }
    if (source == nullptr) { throw std::invalid_argument("upload source is null"); }
    CudaDeviceScope scope(device_);
    check(cudaMemcpy(destination.data, source, count, cudaMemcpyHostToDevice), "buffer upload");
    // Pageable H2D can return before DMA completes; settle it before a nonblocking-stream consumer.
    check(cudaStreamSynchronize(nullptr), "buffer upload synchronization");
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count, std::size_t offset) const {
    const auto source = span().subspan(offset, count);
    if (count == 0) { return; }
    if (destination == nullptr) { throw std::invalid_argument("readback destination is null"); }
    CudaDeviceScope scope(device_);
    check(cudaMemcpy(destination, source.data, count, cudaMemcpyDeviceToHost), "buffer readback");
}

PinnedHostBuffer::PinnedHostBuffer(std::size_t bytes) : reservation_((bytes + 4095) / 4096 * 4096), bytes_(bytes) {
    if (bytes != 0) { check(cudaMallocHost(&data_, bytes), "cudaMallocHost"); }
}

PinnedHostBuffer::~PinnedHostBuffer() { release_pinned(data_); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : reservation_(std::move(other.reservation_)), data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
        release_pinned(data_);
        reservation_ = std::move(other.reservation_);
        data_  = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

CudaHostView PinnedHostBuffer::cuda_view(Device cuda_device) const {
    return map_host(span(), cuda_device);
}

} // namespace shifter_native
