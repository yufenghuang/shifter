#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/tiered.h"

#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"

#include <hip/hip_runtime.h>

#include <drm/amdgpu_drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace shifter_native {
namespace {

void check(hipError_t result, const char* what) {
    if (result == hipSuccess) return;
    const char* text = nullptr;
    hipDrvGetErrorString(result, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "unknown CUDA driver error"));
}

hipMemAllocationProp properties(int ordinal) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location = {hipMemLocationTypeDevice, ordinal};
    return p;
}

// Host memory that can take a card chunk's place at an address. ROCm 7.2 puts every hipMemCreate on the card, also one for a location on
// the host, so the card's render node makes the memory and HIP imports it. The driver gives out at most half of the machine's memory.
class RenderNode {
public:
    explicit RenderNode(int ordinal) {
        char bus[32]{};
        check(hipDeviceGetPCIBusId(bus, sizeof(bus), ordinal), "hipDeviceGetPCIBusId");
        std::error_code missing;
        for (const auto& entry : std::filesystem::directory_iterator(std::string("/sys/bus/pci/devices/") + bus + "/drm", missing))
            if (const auto name = entry.path().filename().string(); name.starts_with("renderD"))
                file_ = ::open(("/dev/dri/" + name).c_str(), O_RDWR | O_CLOEXEC);
        if (file_ < 0) throw std::runtime_error("host memory for the card: no render node of " + std::string(bus) + " can be opened");
    }
    ~RenderNode() { ::close(file_); }
    RenderNode(const RenderNode&) = delete;
    RenderNode& operator=(const RenderNode&) = delete;

    std::uint64_t make(std::size_t bytes) const {
        drm_amdgpu_gem_create buffer{};
        buffer.in.bo_size = buffer.in.alignment = bytes;
        buffer.in.domains = AMDGPU_GEM_DOMAIN_GTT;
        buffer.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
        if (::ioctl(file_, DRM_IOCTL_AMDGPU_GEM_CREATE, &buffer))
            throw HostAllocationError(std::string("the driver has no more host memory for the card (it gives out half of the machine's): ") +
                                      std::strerror(errno));
        // Once imported, the memory lives as long as HIP's handle.
        drm_gem_close done{};
        done.handle = buffer.out.handle;
        drm_prime_handle shared{};
        shared.handle = done.handle;
        shared.flags = DRM_CLOEXEC | DRM_RDWR;
        shared.fd = -1;
        hipMemGenericAllocationHandle_t handle{};
        auto status = hipErrorInvalidHandle;
        if (!::ioctl(file_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &shared)) {
            status = hipMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(std::intptr_t(shared.fd)), hipMemHandleTypePosixFileDescriptor);
            ::close(shared.fd);
        }
        ::ioctl(file_, DRM_IOCTL_GEM_CLOSE, &done);
        check(status, "hipMemImportFromShareableHandle (host memory)");
        return reinterpret_cast<std::uint64_t>(handle);
    }

private:
    int file_ = -1;
};

void grant(DeviceAddress address, std::size_t bytes, int ordinal, bool host) {
    hipMemAccessDesc access[2]{};
    access[0].location = {hipMemLocationTypeDevice, ordinal};
    access[0].flags = hipMemAccessFlagsProtReadWrite;
    access[1].location = {hipMemLocationTypeHost, 0};
    access[1].flags = hipMemAccessFlagsProtReadWrite;
    check(hipMemSetAccess(address, bytes, access, host ? 2 : 1), "hipMemSetAccess");
    flush_translations(ordinal);
}

// HIP takes imported host memory for memory of the card, and a copy between two places on the card returns before it is done.
void copy_chunk(DeviceAddress to, DeviceAddress from, const char* what) {
    check(hipMemcpy(reinterpret_cast<void*>(to), reinterpret_cast<const void*>(from), TieredBuffer::kChunk, hipMemcpyDefault), what);
    check(synchronize_device(), what);
}

} // namespace

// A map or an unmap changes the page tables, but the card drops the translations it holds only when the driver next maps or frees an
// allocation (Linux 7.0, ROCm 7.2, under either submission). Until then an address that was unmapped and mapped again can still lead to
// its old page, which may be another buffer's by now. So the first map behind any unmap makes a small allocation.
hipError_t unmap_pages(DeviceAddress address, std::size_t bytes, int device) {
    const auto status = hipMemUnmap(address, bytes);
    ++process_device_account(device)->unmapped;    // behind the unmap: a flush that another thread makes in between must not count for it
    // ROCm keeps the page behind an inaccessible host mapping of the address until the address is mapped again or freed. An empty
    // mapping in its place, as a new reservation has, gives the memory back now.
    if (status == hipSuccess)
        mmap(reinterpret_cast<void*>(address), bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    return status;
}

void flush_translations(int device) {
    const auto account = process_device_account(device);
    const std::scoped_lock lock(account->flushing);
    const auto unmapped = account->unmapped.load();
    if (account->flushed == unmapped) return;
    void* page = nullptr;
    check(hipHostMalloc(&page, 4096, 0), "hipHostMalloc (flush translations)");
    check(hipHostFree(page), "hipHostFree (flush translations)");
    account->flushed = unmapped;
}

hipError_t copy_rows(void* to, std::size_t to_pitch, const void* from, std::size_t from_pitch, std::size_t width, std::size_t rows,
                     hipStream_t stream) {
    if (aql::owns(stream))
        return hipMemcpy2DAsync(to, to_pitch, from, from_pitch, width, rows, hipMemcpyDefault, stream);
    for (std::size_t row = 0; row < rows; ++row)
        if (const auto status = hipMemcpyAsync(static_cast<std::byte*>(to) + row * to_pitch, static_cast<const std::byte*>(from) + row * from_pitch,
                                               width, hipMemcpyDefault, stream); status != hipSuccess)
            return status;
    return hipSuccess;
}

TieredBuffer::TieredBuffer(Device device, std::size_t bytes, bool host_backed)
    : bytes_(bytes), device_index_(device), unbacked_(!host_backed), device_reservation_(0) {
    if (!bytes) return;
    CudaDeviceScope scope(device);
    check(hipFree(nullptr), "CUDA context");
    const std::size_t count = (bytes + kChunk - 1) / kChunk;
    reserved_ = count * kChunk;
    if (unbacked_) {
        DeviceAddress base = 0, scratch = 0;
        try {
            check(hipMemAddressReserve(&base, reserved_, kChunk, 0, 0), "hipMemAddressReserve");
            base_ = base;
            check(hipMemAddressReserve(&scratch, kChunk, kChunk, 0, 0), "hipMemAddressReserve");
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
    DeviceAddress base = 0, view = 0, scratch = 0;
    try {
        check(hipMemAddressReserve(&base, reserved_, kChunk, 0, 0), "hipMemAddressReserve");
        base_ = base;
        check(hipMemAddressReserve(&view, reserved_, kChunk, 0, 0), "hipMemAddressReserve");
        host_view_ = view;
        check(hipMemAddressReserve(&scratch, kChunk, kChunk, 0, 0), "hipMemAddressReserve");
        scratch_ = scratch;
        host_.assign(count, 0);
        device_.assign(count, 0);
        const RenderNode node(device.index());
        gather_free_blocks(reserved_);
        for (auto& handle : host_) handle = node.make(kChunk);
        for (std::size_t i = 0; i < count; ++i) {
            const auto handle = host_[i];
            check(hipMemMap(view + i * kChunk, kChunk, 0, handle, 0), "hipMemMap");
            check(hipMemMap(base + i * kChunk, kChunk, 0, handle, 0), "hipMemMap");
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
        int device = 0;
        std::uintptr_t address = 0;
        std::size_t reserved = 0;
        std::vector<std::uint64_t> handles;
        HostReservation reservation;
        ~Backing() {
            if (!address) return;
            for (std::size_t i = 0; i < handles.size(); ++i) {
                unmap_pages(address + i * kChunk, kChunk, device);
                hipMemRelease(handles[i]);
            }
            hipMemAddressFree(address, reserved);
        }
    };
    auto owner = std::make_shared<Backing>();
    owner->device = device_index_.index();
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
        if (base_) unmap_pages(base_ + i * kChunk, kChunk, device_index_.index());
        if (!borrowed_host_ && host_view_ && host_[i]) unmap_pages(host_view_ + i * kChunk, kChunk, device_index_.index());
        if (!borrowed_host_ && host_[i]) hipMemRelease(host_[i]);
        if (device_[i]) hipMemRelease(device_[i]);
    }
    if (base_) hipMemAddressFree(base_, reserved_);
    if (!borrowed_host_ && host_view_) hipMemAddressFree(host_view_, reserved_);
    if (scratch_) hipMemAddressFree(scratch_, kChunk);
    base_ = host_view_ = scratch_ = 0;
    host_.clear();
    device_.clear();
    mapped_.clear();
    resident_ = 0;
    device_reservation_.shrink(device_reservation_.bytes());
}

void TieredBuffer::map(std::size_t chunk, std::uint64_t handle) {
    const DeviceAddress at = base_ + chunk * kChunk;
    if (!unbacked_ || mapped_[chunk]) check(unmap_pages(at, kChunk, device_index_.index()), "hipMemUnmap");
    if (unbacked_) mapped_[chunk] = 1;
    check(hipMemMap(at, kChunk, 0, handle, 0), "hipMemMap");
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
        if (device_[c]) copy_chunk(base_ + c * kChunk, host_view_ + c * kChunk, "tiered upload");
}

void TieredBuffer::stage(std::size_t chunk, std::uint64_t handle) {
    if (chunk >= host_.size() || device_[chunk]) throw std::invalid_argument("only host chunks are staged");
    CudaDeviceScope scope(device_index_);
    map(chunk, handle);
}

void TieredBuffer::write_back(std::size_t offset, std::size_t count, hipStream_t stream) {
    if (offset > bytes_ || count > bytes_ - offset) throw std::out_of_range("tiered write-back out of range");
    const auto end = offset + count;
    for (auto first = offset; first < end;) {
        const auto chunk = first / kChunk;
        const auto last = std::min(end, (chunk + 1) * kChunk);
        if (device_[chunk])
            check(hipMemcpyAsync(reinterpret_cast<void*>(host_view_ + first),
                                  reinterpret_cast<const void*>(base_ + first), last - first,
                                  hipMemcpyDefault, stream), "tiered page write-back");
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

void TieredBuffer::adopt(std::size_t chunk, std::uint64_t handle, hipStream_t stream) {
    if (chunk >= host_.size() || device_[chunk]) throw std::invalid_argument("only host chunks adopt device memory");
    CudaDeviceScope scope(device_index_);
    map(chunk, handle);
    device_[chunk] = handle;
    ++resident_;
    device_reservation_.adopt(kChunk);
    check(hipMemcpyAsync(reinterpret_cast<void*>(base_ + chunk * kChunk), reinterpret_cast<void*>(host_view_ + chunk * kChunk),
                          kChunk, hipMemcpyDefault, stream), "tiered adoption");
}

bool TieredBuffer::place(std::size_t chunk, bool device) {
    if (chunk >= host_.size()) throw std::out_of_range("tiered chunk");
    if (unbacked_) throw std::logic_error("a pool-backed expert plane cannot be placed by chunk");
    if (device == bool(device_[chunk])) return true;
    CudaDeviceScope scope(device_index_);
    check(synchronize_device(), "tiered placement ordering");
    const auto host = host_view_ + chunk * kChunk;
    if (!device) {
        // Write device-side changes back before the host copy becomes the active one.
        copy_chunk(host, base_ + chunk * kChunk, "tiered write-back");
        const DeviceMemoryChange change(device_index_.index());
        map(chunk, host_[chunk]);
        check(hipMemRelease(device_[chunk]), "hipMemRelease");
        device_[chunk] = 0;
        --resident_;
        device_reservation_.shrink(kChunk);
        return true;
    }
    std::uint64_t handle = 0;
    const auto props = properties(device_index_.index());
    const DeviceMemoryChange change(device_index_.index());
    try {
        device_reservation_.grow(kChunk);
    } catch (const DeviceAllocationError&) {
        return false;
    }
    if (const auto result = hipMemCreate(&handle, kChunk, &props, 0); result != hipSuccess) {
        device_reservation_.shrink(kChunk);
        if (result == hipErrorOutOfMemory) return false;
        check(result, "hipMemCreate (device)");
    }
    try {
        check(hipMemMap(scratch_, kChunk, 0, handle, 0), "hipMemMap");
        grant(scratch_, kChunk, device_index_.index(), false);
        copy_chunk(scratch_, host, "tiered promotion");
        check(unmap_pages(scratch_, kChunk, device_index_.index()), "hipMemUnmap");
        map(chunk, handle);
    } catch (...) {
        unmap_pages(scratch_, kChunk, device_index_.index());
        hipMemRelease(handle);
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
    DeviceAddress base = 0;
    check(hipMemAddressReserve(&base, slots * TieredBuffer::kChunk, TieredBuffer::kChunk, 0, 0), "hipMemAddressReserve");
    base_ = base;
}

ChunkWindow::~ChunkWindow() {
    clear();
    if (base_) hipMemAddressFree(base_, mapped_.size() * TieredBuffer::kChunk);
}

ChunkWindow::ChunkWindow(ChunkWindow&& other) noexcept
    : base_(std::exchange(other.base_, 0)), mapped_(std::move(other.mapped_)), device_(other.device_) {}

ChunkWindow& ChunkWindow::operator=(ChunkWindow&& other) noexcept {
    if (this != &other) {
        clear();
        if (base_) hipMemAddressFree(base_, mapped_.size() * TieredBuffer::kChunk);
        base_ = std::exchange(other.base_, 0);
        mapped_ = std::move(other.mapped_);
        device_ = other.device_;
    }
    return *this;
}

void ChunkWindow::map(std::size_t slot, std::uint64_t handle) {
    if (slot >= mapped_.size()) throw std::out_of_range("chunk window slot");
    CudaDeviceScope scope(device_);
    const DeviceAddress at = base_ + slot * TieredBuffer::kChunk;
    if (mapped_[slot]) check(unmap_pages(at, TieredBuffer::kChunk, device_.index()), "hipMemUnmap");
    mapped_[slot] = 0;
    check(hipMemMap(at, TieredBuffer::kChunk, 0, handle, 0), "hipMemMap");
    mapped_[slot] = 1;
    grant(at, TieredBuffer::kChunk, device_.index(), false);
}

void ChunkWindow::clear() noexcept {
    for (std::size_t i = 0; i < mapped_.size(); ++i)
        if (mapped_[i]) { unmap_pages(base_ + i * TieredBuffer::kChunk, TieredBuffer::kChunk, device_.index()); mapped_[i] = 0; }
}

DemandDeviceBuffer::DemandDeviceBuffer(Device device, std::size_t bytes, std::size_t block)
    : bytes_(bytes), device_(device), reservation_(0) {
    if (!bytes) return;
    CudaDeviceScope scope(device);
    const auto props = properties(device.index());
    check(hipMemGetAllocationGranularity(&granularity_, &props, hipMemAllocationGranularityMinimum),
          "query device page size");
    // ROCm reports a 4 KiB minimum but backs every hipMemCreate with at least 2 MiB of VRAM (ROCm 7.2).
    // Pages of 2 MiB, the CUDA minimum, keep the mapped size equal to the memory taken: 1,400 index
    // pages of 4 KiB took 3 GB.
    constexpr std::size_t kBackedPage = std::size_t(2) << 20;
    granularity_ = std::max({granularity_, block, kBackedPage});
    DeviceAddress base = 0;
    check(hipMemAddressReserve(&base, growth(bytes), granularity_, 0, 0), "reserve device pages");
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

void DemandDeviceBuffer::ensure(std::size_t bytes, hipStream_t stream) {
    const auto additional = growth(bytes);
    if (!additional) return;
    if (borrowed_) throw std::logic_error("a device range grows over borrowed pages");
    CudaDeviceScope scope(device_);
    const auto props = properties(device_.index());
    const auto start = mapped_;
    const DeviceMemoryChange change(device_.index());
    try {
        while (mapped_ < start + additional) {
            std::uint64_t handle{};
            reservation_.grow(granularity_);
            const auto at = base_ + mapped_;
            auto result = hipMemCreate(&handle, granularity_, &props, 0);
            if (result == hipSuccess) {
                result = hipMemMap(at, granularity_, 0, handle, 0);
                hipMemRelease(handle);  // The mapping owns the allocation after a successful map.
            }
            if (result != hipSuccess) {
                reservation_.shrink(granularity_);
                check(result, "allocate and map device page");
            }
            mapped_ += granularity_;
        }
        grant(base_ + start, additional, device_.index(), false);     // once: it costs as much as mapping a page
        check(hipMemsetAsync(reinterpret_cast<void*>(base_ + start), 0, additional, stream),
              "initialize device pages");
    } catch (...) {
        while (mapped_ > start) {
            mapped_ -= granularity_;
            unmap_pages(base_ + mapped_, granularity_, device_.index());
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
        check(unmap_pages(base_ + offset, granularity_, device_.index()), "release device page");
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
        check(hipMemMap(base_ + mapped_ + borrowed_, granularity_, 0, chunk, 0), "map borrowed device page");
        borrowed_ += granularity_;
    }
    grant(base_ + first, bytes, device_.index(), false);
}

void DemandDeviceBuffer::drop_borrowed() {
    CudaDeviceScope scope(device_);
    for (; borrowed_; borrowed_ -= granularity_)
        check(unmap_pages(base_ + mapped_ + borrowed_ - granularity_, granularity_, device_.index()), "unmap borrowed device page");
}

void DemandDeviceBuffer::release() noexcept {
    if (!base_) return;
    const DeviceMemoryChange change(device_.index());
    for (std::size_t offset = 0; offset < mapped_ + borrowed_; offset += granularity_)
        unmap_pages(base_ + offset, granularity_, device_.index());
    hipMemAddressFree(base_, (bytes_ + granularity_ - 1) / granularity_ * granularity_);
    reservation_.shrink(reservation_.bytes());
}

DeviceChunks::DeviceChunks(Device device, std::size_t count) : device_(device.index()) {
    CudaDeviceScope scope(device);
    const auto props = properties(device.index());
    const DeviceMemoryChange change(device.index());
    reservation_ = DeviceReservation(count * TieredBuffer::kChunk);
    handles_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t handle = 0;
        const auto result = hipMemCreate(&handle, TieredBuffer::kChunk, &props, 0);
        if (result != hipSuccess) {
            for (auto h : handles_) hipMemRelease(h);
            handles_.clear();
            check(result, "hipMemCreate (staging)");
        }
        handles_.push_back(handle);
    }
}

DeviceChunks::~DeviceChunks() {
    if (handles_.empty()) return;
    const DeviceMemoryChange change(device_);
    for (auto h : handles_) hipMemRelease(h);   // mapped chunks are freed once unmapped
    reservation_.shrink(reservation_.bytes());
}

DeviceChunks& DeviceChunks::operator=(DeviceChunks&& other) noexcept {
    if (this != &other) {
        const DeviceMemoryChange change(device_);
        for (auto h : handles_) hipMemRelease(h);
        reservation_.shrink(reservation_.bytes());
        device_ = other.device_;
        handles_ = std::move(other.handles_);
        reservation_ = std::move(other.reservation_);
    }
    return *this;
}

} // namespace shifter_native
