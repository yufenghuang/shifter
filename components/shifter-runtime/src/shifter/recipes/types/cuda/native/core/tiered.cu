#include "shifter/recipes/types/cuda/native/core/tiered.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace shifter_native {
namespace {

void check(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return;
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "unknown CUDA driver error"));
}

void check(cudaError_t result, const char* what) {
    if (result != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(result));
}

CUmemAllocationProp properties(bool device, int ordinal) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = device ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST;
    p.location.id = device ? ordinal : 0;
    return p;
}

void grant(CUdeviceptr address, std::size_t bytes, int ordinal, bool host) {
    CUmemAccessDesc access[2]{};
    access[0].location = {CU_MEM_LOCATION_TYPE_DEVICE, ordinal};
    access[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access[1].location = {CU_MEM_LOCATION_TYPE_HOST, 0};
    access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(cuMemSetAccess(address, bytes, access, host ? 2 : 1), "cuMemSetAccess");
}

} // namespace

TieredBuffer::TieredBuffer(Device device, std::size_t bytes, bool host_backed)
    : bytes_(bytes), device_index_(device), unbacked_(!host_backed), device_reservation_(0) {
    if (!bytes) return;
    CudaDeviceScope scope(device);
    check(cudaFree(nullptr), "CUDA context");
    const std::size_t count = (bytes + kChunk - 1) / kChunk;
    reserved_ = count * kChunk;
    if (unbacked_) {
        CUdeviceptr base = 0, scratch = 0;
        try {
            check(cuMemAddressReserve(&base, reserved_, kChunk, 0, 0), "cuMemAddressReserve");
            base_ = base;
            check(cuMemAddressReserve(&scratch, kChunk, kChunk, 0, 0), "cuMemAddressReserve");
            scratch_ = scratch;
            host_.assign(count, 0);
            device_.assign(count, 0);
            mapped_.assign(count, 0);
        } catch (...) {
            release();
            throw;
        }
        return;
    }
    host_reservation_ = HostReservation(reserved_);
    CUdeviceptr base = 0, view = 0, scratch = 0;
    try {
        check(cuMemAddressReserve(&base, reserved_, kChunk, 0, 0), "cuMemAddressReserve");
        base_ = base;
        check(cuMemAddressReserve(&view, reserved_, kChunk, 0, 0), "cuMemAddressReserve");
        host_view_ = view;
        check(cuMemAddressReserve(&scratch, kChunk, kChunk, 0, 0), "cuMemAddressReserve");
        scratch_ = scratch;
        host_.assign(count, 0);
        device_.assign(count, 0);
        const auto host = properties(false, device.index());
        for (std::size_t i = 0; i < count; ++i) {
            CUmemGenericAllocationHandle handle = 0;
            check(cuMemCreate(&handle, kChunk, &host, 0), "cuMemCreate (host)");
            host_[i] = handle;
            check(cuMemMap(view + i * kChunk, kChunk, 0, handle, 0), "cuMemMap");
            check(cuMemMap(base + i * kChunk, kChunk, 0, handle, 0), "cuMemMap");
        }
        grant(view, reserved_, device.index(), true);
        grant(base, reserved_, device.index(), false);
    } catch (...) {
        release();
        throw;
    }
}

TieredBuffer::~TieredBuffer() { release(); }

std::shared_ptr<void> TieredBuffer::take_host_backing() {
    if (unbacked_ || borrowed_host_ || !host_view_)
        throw std::logic_error("invalid ownership transfer of CUDA host backing");
    struct Backing {
        std::uintptr_t address = 0;
        std::size_t reserved = 0;
        std::vector<std::uint64_t> handles;
        HostReservation reservation;
        ~Backing() {
            if (!address) return;
            for (std::size_t i = 0; i < handles.size(); ++i) {
                cuMemUnmap(address + i * kChunk, kChunk);
                cuMemRelease(handles[i]);
            }
            cuMemAddressFree(address, reserved);
        }
    };
    auto owner = std::make_shared<Backing>();
    owner->handles = host_;  // the stage still needs the handles for its device-side remaps
    owner->address = host_view_;
    owner->reserved = reserved_;
    owner->reservation = std::move(host_reservation_);
    borrowed_host_ = true;
    return owner;
}

TieredBuffer::TieredBuffer(TieredBuffer&& other) noexcept
    : base_(std::exchange(other.base_, 0)), host_view_(std::exchange(other.host_view_, 0)),
      scratch_(std::exchange(other.scratch_, 0)), bytes_(std::exchange(other.bytes_, 0)),
      reserved_(std::exchange(other.reserved_, 0)), resident_(std::exchange(other.resident_, 0)),
      device_index_(other.device_index_), host_(std::move(other.host_)), device_(std::move(other.device_)),
      mapped_(std::move(other.mapped_)), unbacked_(other.unbacked_), borrowed_host_(other.borrowed_host_),
      host_reservation_(std::move(other.host_reservation_)),
      device_reservation_(std::move(other.device_reservation_)) {}

TieredBuffer& TieredBuffer::operator=(TieredBuffer&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, 0);
        host_view_ = std::exchange(other.host_view_, 0);
        scratch_ = std::exchange(other.scratch_, 0);
        bytes_ = std::exchange(other.bytes_, 0);
        reserved_ = std::exchange(other.reserved_, 0);
        resident_ = std::exchange(other.resident_, 0);
        device_index_ = other.device_index_;
        host_ = std::move(other.host_);
        device_ = std::move(other.device_);
        mapped_ = std::move(other.mapped_);
        unbacked_ = other.unbacked_;
        borrowed_host_ = other.borrowed_host_;
        host_reservation_ = std::move(other.host_reservation_);
        device_reservation_ = std::move(other.device_reservation_);
    }
    return *this;
}

void TieredBuffer::release() noexcept {
    if (!base_ && !host_view_) return;
    (void)synchronize_device();
    const DeviceMemoryChange change(device_index_.index());
    for (std::size_t i = 0; i < host_.size(); ++i) {
        if (base_) cuMemUnmap(base_ + i * kChunk, kChunk);
        if (!borrowed_host_ && host_view_ && host_[i]) cuMemUnmap(host_view_ + i * kChunk, kChunk);
        if (!borrowed_host_ && host_[i]) cuMemRelease(host_[i]);
        if (device_[i]) cuMemRelease(device_[i]);
    }
    if (base_) cuMemAddressFree(base_, reserved_);
    if (!borrowed_host_ && host_view_) cuMemAddressFree(host_view_, reserved_);
    if (scratch_) cuMemAddressFree(scratch_, kChunk);
    base_ = host_view_ = scratch_ = 0;
    host_.clear();
    device_.clear();
    mapped_.clear();
    resident_ = 0;
    device_reservation_.shrink(device_reservation_.bytes());
}

void TieredBuffer::map(std::size_t chunk, std::uint64_t handle) {
    const CUdeviceptr at = base_ + chunk * kChunk;
    if (!unbacked_ || mapped_[chunk]) check(cuMemUnmap(at, kChunk), "cuMemUnmap");
    if (unbacked_) mapped_[chunk] = 1;
    check(cuMemMap(at, kChunk, 0, handle, 0), "cuMemMap");
    grant(at, kChunk, device_index_.index(), false);
}

void TieredBuffer::copy_from_host(const void* source, std::size_t count, std::size_t offset) {
    if (!count) return;
    if (unbacked_) throw std::logic_error("a pool-backed expert plane has no host copy");
    if (!source || offset > bytes_ || count > bytes_ - offset) throw std::invalid_argument("tiered upload out of range");
    CudaDeviceScope scope(device_index_);
    check(synchronize_device(), "tiered upload ordering");
    std::memcpy(reinterpret_cast<std::byte*>(host_view_) + offset, source, count);
    // Device copies of the touched chunks follow the host copy.
    for (std::size_t c = offset / kChunk; c <= (offset + count - 1) / kChunk; ++c)
        if (device_[c])
            check(cudaMemcpy(reinterpret_cast<void*>(base_ + c * kChunk), reinterpret_cast<void*>(host_view_ + c * kChunk),
                             kChunk, cudaMemcpyDefault), "tiered upload");
}

void TieredBuffer::stage(std::size_t chunk, std::uint64_t handle) {
    if (chunk >= host_.size() || device_[chunk]) throw std::invalid_argument("only host chunks are staged");
    CudaDeviceScope scope(device_index_);
    map(chunk, handle);
}

void TieredBuffer::write_back(std::size_t offset, std::size_t count, cudaStream_t stream) {
    if (offset > bytes_ || count > bytes_ - offset) throw std::out_of_range("tiered write-back out of range");
    const auto end = offset + count;
    for (auto first = offset; first < end;) {
        const auto chunk = first / kChunk;
        const auto last = std::min(end, (chunk + 1) * kChunk);
        if (device_[chunk])
            check(cudaMemcpyAsync(reinterpret_cast<void*>(host_view_ + first),
                                  reinterpret_cast<const void*>(base_ + first), last - first,
                                  cudaMemcpyDefault, stream), "tiered page write-back");
        first = last;
    }
}

void TieredBuffer::unstage(std::size_t chunk) {
    if (unbacked_ || chunk >= host_.size() || device_[chunk]) return;   // no host copy to map back
    CudaDeviceScope scope(device_index_);
    map(chunk, host_[chunk]);
}

std::uint64_t TieredBuffer::surrender(std::size_t chunk, std::uint64_t staging) {
    if (chunk >= host_.size() || !device_[chunk]) throw std::invalid_argument("only device chunks are surrendered");
    CudaDeviceScope scope(device_index_);
    map(chunk, staging);
    const auto handle = device_[chunk];
    device_[chunk] = 0;
    --resident_;
    device_reservation_.shrink(kChunk);  // the caller's arena takes the chunk over
    return handle;
}

void TieredBuffer::adopt(std::size_t chunk, std::uint64_t handle, cudaStream_t stream) {
    if (chunk >= host_.size() || device_[chunk]) throw std::invalid_argument("only host chunks adopt device memory");
    CudaDeviceScope scope(device_index_);
    map(chunk, handle);
    device_[chunk] = handle;
    ++resident_;
    device_reservation_.adopt(kChunk);
    check(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + chunk * kChunk), reinterpret_cast<void*>(host_view_ + chunk * kChunk),
                          kChunk, cudaMemcpyDefault, stream), "tiered adoption");
}

bool TieredBuffer::place(std::size_t chunk, bool device) {
    if (chunk >= host_.size()) throw std::out_of_range("tiered chunk");
    if (unbacked_) throw std::logic_error("a pool-backed expert plane cannot be placed by chunk");
    if (device == bool(device_[chunk])) return true;
    CudaDeviceScope scope(device_index_);
    check(synchronize_device(), "tiered placement ordering");
    void* at = reinterpret_cast<void*>(base_ + chunk * kChunk);
    void* host = reinterpret_cast<void*>(host_view_ + chunk * kChunk);
    if (!device) {
        // Write device-side changes back before the host copy becomes the active one.
        check(cudaMemcpy(host, at, kChunk, cudaMemcpyDefault), "tiered write-back");
        const DeviceMemoryChange change(device_index_.index());
        map(chunk, host_[chunk]);
        check(cuMemRelease(device_[chunk]), "cuMemRelease");
        device_[chunk] = 0;
        --resident_;
        device_reservation_.shrink(kChunk);
        return true;
    }
    CUmemGenericAllocationHandle handle = 0;
    const auto props = properties(true, device_index_.index());
    const DeviceMemoryChange change(device_index_.index());
    try {
        device_reservation_.grow(kChunk);
    } catch (const DeviceAllocationError&) {
        return false;
    }
    if (const auto result = cuMemCreate(&handle, kChunk, &props, 0); result != CUDA_SUCCESS) {
        device_reservation_.shrink(kChunk);
        if (result == CUDA_ERROR_OUT_OF_MEMORY) return false;
        check(result, "cuMemCreate (device)");
    }
    try {
        check(cuMemMap(scratch_, kChunk, 0, handle, 0), "cuMemMap");
        grant(scratch_, kChunk, device_index_.index(), false);
        check(cudaMemcpy(reinterpret_cast<void*>(scratch_), host, kChunk, cudaMemcpyDefault), "tiered promotion");
        check(cuMemUnmap(scratch_, kChunk), "cuMemUnmap");
        map(chunk, handle);
    } catch (...) {
        cuMemUnmap(scratch_, kChunk);
        cuMemRelease(handle);
        device_reservation_.shrink(kChunk);
        throw;
    }
    device_[chunk] = handle;
    ++resident_;
    return true;
}

ChunkWindow::ChunkWindow(Device device, std::size_t slots) : mapped_(slots, 0), device_(device) {
    if (!slots) return;
    CudaDeviceScope scope(device);
    CUdeviceptr base = 0;
    check(cuMemAddressReserve(&base, slots * TieredBuffer::kChunk, TieredBuffer::kChunk, 0, 0), "cuMemAddressReserve");
    base_ = base;
}

ChunkWindow::~ChunkWindow() {
    clear();
    if (base_) cuMemAddressFree(base_, mapped_.size() * TieredBuffer::kChunk);
}

ChunkWindow::ChunkWindow(ChunkWindow&& other) noexcept
    : base_(std::exchange(other.base_, 0)), mapped_(std::move(other.mapped_)), device_(other.device_) {}

ChunkWindow& ChunkWindow::operator=(ChunkWindow&& other) noexcept {
    if (this != &other) {
        clear();
        if (base_) cuMemAddressFree(base_, mapped_.size() * TieredBuffer::kChunk);
        base_ = std::exchange(other.base_, 0);
        mapped_ = std::move(other.mapped_);
        device_ = other.device_;
    }
    return *this;
}

void ChunkWindow::map(std::size_t slot, std::uint64_t handle) {
    if (slot >= mapped_.size()) throw std::out_of_range("chunk window slot");
    CudaDeviceScope scope(device_);
    const CUdeviceptr at = base_ + slot * TieredBuffer::kChunk;
    if (mapped_[slot]) check(cuMemUnmap(at, TieredBuffer::kChunk), "cuMemUnmap");
    mapped_[slot] = 0;
    check(cuMemMap(at, TieredBuffer::kChunk, 0, handle, 0), "cuMemMap");
    mapped_[slot] = 1;
    grant(at, TieredBuffer::kChunk, device_.index(), false);
}

void ChunkWindow::clear() noexcept {
    for (std::size_t i = 0; i < mapped_.size(); ++i)
        if (mapped_[i]) { cuMemUnmap(base_ + i * TieredBuffer::kChunk, TieredBuffer::kChunk); mapped_[i] = 0; }
}

DemandDeviceBuffer::DemandDeviceBuffer(Device device, std::size_t bytes, std::size_t block)
    : bytes_(bytes), device_(device), reservation_(0) {
    if (!bytes) return;
    CudaDeviceScope scope(device);
    const auto props = properties(true, device.index());
    check(cuMemGetAllocationGranularity(&granularity_, &props, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "query device page size");
    granularity_ = std::max(granularity_, block);
    CUdeviceptr base = 0;
    check(cuMemAddressReserve(&base, growth(bytes), granularity_, 0, 0), "reserve device pages");
    base_ = base;
}

DemandDeviceBuffer::~DemandDeviceBuffer() { release(); }

DemandDeviceBuffer::DemandDeviceBuffer(DemandDeviceBuffer&& other) noexcept
    : base_(std::exchange(other.base_, 0)), bytes_(std::exchange(other.bytes_, 0)),
      granularity_(std::exchange(other.granularity_, 0)), mapped_(std::exchange(other.mapped_, 0)), borrowed_(std::exchange(other.borrowed_, 0)),
      device_(other.device_), reservation_(std::move(other.reservation_)) {}

DemandDeviceBuffer& DemandDeviceBuffer::operator=(DemandDeviceBuffer&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, 0);
        bytes_ = std::exchange(other.bytes_, 0);
        granularity_ = std::exchange(other.granularity_, 0);
        mapped_ = std::exchange(other.mapped_, 0);
        borrowed_ = std::exchange(other.borrowed_, 0);
        device_ = other.device_;
        reservation_ = std::move(other.reservation_);
    }
    return *this;
}

std::size_t DemandDeviceBuffer::mapped_bytes_for(std::size_t bytes) const {
    if (bytes > bytes_) throw std::out_of_range("device page extent");
    if (!bytes) return 0;
    return (bytes + granularity_ - 1) / granularity_ * granularity_;
}

std::size_t DemandDeviceBuffer::growth(std::size_t bytes) const {
    const auto rounded = mapped_bytes_for(bytes);
    return rounded > mapped_ ? rounded - mapped_ : 0;
}

void DemandDeviceBuffer::ensure(std::size_t bytes, cudaStream_t stream) {
    const auto additional = growth(bytes);
    if (!additional) return;
    if (borrowed_) throw std::logic_error("a device range grows over borrowed pages");
    CudaDeviceScope scope(device_);
    const auto props = properties(true, device_.index());
    const auto start = mapped_;
    const DeviceMemoryChange change(device_.index());
    try {
        while (mapped_ < start + additional) {
            CUmemGenericAllocationHandle handle{};
            reservation_.grow(granularity_);
            const auto at = base_ + mapped_;
            auto result = cuMemCreate(&handle, granularity_, &props, 0);
            if (result == CUDA_SUCCESS) {
                result = cuMemMap(at, granularity_, 0, handle, 0);
                cuMemRelease(handle);  // The mapping owns the allocation after a successful map.
            }
            if (result != CUDA_SUCCESS) {
                reservation_.shrink(granularity_);
                check(result, "allocate and map device page");
            }
            mapped_ += granularity_;
        }
        grant(base_ + start, additional, device_.index(), false);     // once: it costs as much as mapping a page
        check(cudaMemsetAsync(reinterpret_cast<void*>(base_ + start), 0, additional, stream),
              "initialize device pages");
    } catch (...) {
        while (mapped_ > start) {
            mapped_ -= granularity_;
            cuMemUnmap(base_ + mapped_, granularity_);
            reservation_.shrink(granularity_);
        }
        throw;
    }
}

void DemandDeviceBuffer::trim(std::size_t bytes) {
    if (bytes > bytes_) throw std::out_of_range("device page extent");
    if (!mapped_) return;
    const auto retained = (bytes + granularity_ - 1) / granularity_ * granularity_;
    if (borrowed_ && retained < mapped_) throw std::logic_error("a device range shrinks under borrowed pages");
    CudaDeviceScope scope(device_);
    const DeviceMemoryChange change(device_.index());
    while (mapped_ > retained) {
        const auto offset = mapped_ - granularity_;
        check(cuMemUnmap(base_ + offset, granularity_), "release device page");
        mapped_ = offset;
        reservation_.shrink(granularity_);
    }
}

void DemandDeviceBuffer::borrow(std::span<const std::uint64_t> chunks) {
    if (chunks.empty()) return;
    const auto first = mapped_ + borrowed_, bytes = chunks.size() * granularity_;
    if (!can_borrow() || first + bytes > mapped_bytes_for(bytes_)) throw std::logic_error("no room for borrowed pages");
    CudaDeviceScope scope(device_);
    for (const auto chunk : chunks) {
        check(cuMemMap(base_ + mapped_ + borrowed_, granularity_, 0, chunk, 0), "map borrowed device page");
        borrowed_ += granularity_;
    }
    grant(base_ + first, bytes, device_.index(), false);
}

void DemandDeviceBuffer::drop_borrowed() {
    CudaDeviceScope scope(device_);
    for (; borrowed_; borrowed_ -= granularity_)
        check(cuMemUnmap(base_ + mapped_ + borrowed_ - granularity_, granularity_), "unmap borrowed device page");
}

void DemandDeviceBuffer::release() noexcept {
    if (!base_) return;
    const DeviceMemoryChange change(device_.index());
    for (std::size_t offset = 0; offset < mapped_ + borrowed_; offset += granularity_)
        cuMemUnmap(base_ + offset, granularity_);
    cuMemAddressFree(base_, (bytes_ + granularity_ - 1) / granularity_ * granularity_);
    reservation_.shrink(reservation_.bytes());
}

DeviceChunks::DeviceChunks(Device device, std::size_t count) : device_(device.index()) {
    CudaDeviceScope scope(device);
    const auto props = properties(true, device.index());
    const DeviceMemoryChange change(device.index());
    reservation_ = DeviceReservation(count * TieredBuffer::kChunk);
    handles_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        CUmemGenericAllocationHandle handle = 0;
        const auto result = cuMemCreate(&handle, TieredBuffer::kChunk, &props, 0);
        if (result != CUDA_SUCCESS) {
            for (auto h : handles_) cuMemRelease(h);
            handles_.clear();
            check(result, "cuMemCreate (staging)");
        }
        handles_.push_back(handle);
    }
}

DeviceChunks::~DeviceChunks() {
    if (handles_.empty()) return;
    const DeviceMemoryChange change(device_);
    for (auto h : handles_) cuMemRelease(h);   // mapped chunks are freed once unmapped
    reservation_.shrink(reservation_.bytes());
}

DeviceChunks& DeviceChunks::operator=(DeviceChunks&& other) noexcept {
    if (this != &other) {
        const DeviceMemoryChange change(device_);
        for (auto h : handles_) cuMemRelease(h);
        reservation_.shrink(reservation_.bytes());
        device_ = other.device_;
        handles_ = std::move(other.handles_);
        reservation_ = std::move(other.reservation_);
    }
    return *this;
}

} // namespace shifter_native
