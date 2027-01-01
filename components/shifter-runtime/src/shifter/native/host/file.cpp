#include "shifter/native/host/file.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace shifter_native::io {
namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation,
                       int error = errno) {
    throw std::system_error(error, std::generic_category(), path.string() + ": " + operation);
}

#ifdef _WIN32
using FileOffset = std::int64_t;
using FileStat = struct _stat64;
constexpr auto close_file = ::_close;
constexpr auto stat_file = ::_fstat64;
#else
using FileOffset = off_t;
using FileStat = struct stat;
constexpr auto close_file = ::close;
constexpr auto stat_file = ::fstat;
#endif

FileOffset position(std::uint64_t value) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<FileOffset>::max()))
        throw std::invalid_argument("file offset exceeds host range");
    return static_cast<FileOffset>(value);
}

#ifdef __linux__
bool unavailable_direct_io(int error) {
    return error == EINVAL || error == EOPNOTSUPP || error == ENOSYS;
}
#endif

} // namespace

ReadOnlyFile::ReadOnlyFile(const std::filesystem::path& path, ReadMode mode) : path_(path) {
    if (mode != ReadMode::Buffered && mode != ReadMode::PreferDirect)
        throw std::invalid_argument("invalid file read mode");
#if defined(__linux__)
    if (mode == ReadMode::PreferDirect) {
        descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (descriptor_ >= 0) view_.mode = ReadMode::PreferDirect;
        else if (!unavailable_direct_io(errno)) fail(path, "open direct");
    }
    if (descriptor_ < 0) descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#elif defined(_WIN32)
    descriptor_ = ::_wopen(path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
#else
    descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
    if (descriptor_ < 0) fail(path, "open");
    try {
        FileStat status{};
        if (stat_file(descriptor_, &status)) fail(path, "stat");
#ifdef _WIN32
        const bool regular = (status.st_mode & _S_IFMT) == _S_IFREG;
#else
        const bool regular = S_ISREG(status.st_mode);
#endif
        if (status.st_size < 0 || !regular) fail(path, "expected regular file", EINVAL);
        view_.bytes = static_cast<std::uint64_t>(status.st_size);
#if defined(__linux__)
        if (view_.mode == ReadMode::PreferDirect) {
            try {
                bool reported = false;
#ifdef STATX_DIOALIGN
                struct statx alignment{};
                reported = ::statx(descriptor_, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC,
                                   STATX_DIOALIGN, &alignment) == 0 &&
                           (alignment.stx_mask & STATX_DIOALIGN);
                if (reported) {
                    view_.memory_alignment = alignment.stx_dio_mem_align;
                    view_.offset_alignment = alignment.stx_dio_offset_align;
                }
#endif
                if (!reported) view_.memory_alignment = view_.offset_alignment = 4096;
                if (!std::has_single_bit(view_.memory_alignment) ||
                    !std::has_single_bit(view_.offset_alignment))
                    fail(path, "unsupported direct I/O alignment", EOPNOTSUPP);
                if (!reported && view_.bytes) {
                    std::unique_ptr<void, decltype(&std::free)> probe(std::aligned_alloc(4096, 4096),
                                                                      &std::free);
                    if (!probe) throw std::bad_alloc();
                    (void)read_window(0, {static_cast<std::byte*>(probe.get()), 4096});
                }
            } catch (const std::system_error& error) {
                if (!unavailable_direct_io(error.code().value())) throw;
                // Preserve identical range and content validation on filesystems
                // that cannot provide direct reads.
                *this = ReadOnlyFile(path, ReadMode::Buffered);
            }
        }
#endif
    } catch (...) {
        close_file(descriptor_);
        descriptor_ = -1;
        throw;
    }
}

ReadOnlyFile::~ReadOnlyFile() {
    if (descriptor_ >= 0) close_file(descriptor_);
}

ReadOnlyFile::ReadOnlyFile(ReadOnlyFile&& other) noexcept
    : path_(std::move(other.path_)), view_(std::exchange(other.view_, {})),
      descriptor_(std::exchange(other.descriptor_, -1)) {}

ReadOnlyFile& ReadOnlyFile::operator=(ReadOnlyFile&& other) noexcept {
    if (this != &other) {
        if (descriptor_ >= 0) close_file(descriptor_);
        path_ = std::move(other.path_);
        view_ = std::exchange(other.view_, {});
        descriptor_ = std::exchange(other.descriptor_, -1);
    }
    return *this;
}

std::size_t ReadOnlyFile::read_at(std::uint64_t offset, std::span<std::byte> destination) const {
#ifdef _WIN32
    std::lock_guard lock(cursor_);
    if (::_lseeki64(descriptor_, position(offset), SEEK_SET) < 0) fail(path_, "seek");
    const auto count = static_cast<unsigned int>(destination.size());
    const auto n = ::_read(descriptor_, destination.data(), count);
#else
    ssize_t n;
    do {
        n = ::pread(descriptor_, destination.data(), destination.size(), position(offset));
    } while (n < 0 && errno == EINTR);
    if (n < 0 && errno == EFAULT) {
        // A destination the kernel may not write while user space may: SYCL shared (USM) memory the GPU runtime has migrated to
        // the device is access-protected and moves back on a user-space fault, which a read() inside the kernel never raises.
        // Read through a bounce buffer and copy in user space.
        constexpr std::size_t bounce_bytes = 1u << 20;
        const auto bytes = std::min(destination.size(), bounce_bytes);
        std::unique_ptr<std::byte[]> bounce(new std::byte[bytes]);
        do {
            n = ::pread(descriptor_, bounce.get(), bytes, position(offset));
        } while (n < 0 && errno == EINTR);
        if (n > 0) std::memcpy(destination.data(), bounce.get(), std::size_t(n));
    }
#endif
    if (n < 0) {
        const int error = errno;
        char where[96];
        std::snprintf(where, sizeof(where), "read %zu bytes at %llu into %p", destination.size(), (unsigned long long)offset,
                      static_cast<void*>(destination.data()));
        errno = error;
        fail(path_, where);
    }
    return static_cast<std::size_t>(n);
}

void ReadOnlyFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (view_.mode != ReadMode::Buffered || descriptor_ < 0)
        throw std::invalid_argument("read_exact requires a buffered file");
    if (offset > view_.bytes || destination.size() > view_.bytes - offset)
        fail(path_, "read exceeds file length", EIO);
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        const auto n = read_at(offset, destination.first(count));
        if (!n) fail(path_, "unexpected EOF", EIO);
        offset += n;
        destination = destination.subspan(n);
    }
}

void ReadOnlyFile::expect(std::uint64_t offset, std::size_t bytes) const noexcept {
#ifdef __linux__
    if (view_.mode == ReadMode::Buffered && descriptor_ >= 0)
        ::posix_fadvise(descriptor_, static_cast<off_t>(offset), static_cast<off_t>(bytes), POSIX_FADV_WILLNEED);
#else
    (void)offset, (void)bytes;
#endif
}

std::size_t ReadOnlyFile::read_window(std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    if (descriptor_ < 0 || offset % view_.offset_alignment ||
        destination.size() % view_.offset_alignment ||
        reinterpret_cast<std::uintptr_t>(destination.data()) % view_.memory_alignment)
        throw std::invalid_argument("invalid read range or alignment");
    if (destination.empty()) return 0;
    if (view_.mode == ReadMode::PreferDirect) return read_at(offset, destination);
    if (offset >= view_.bytes) return 0;
    const auto count = std::min<std::uint64_t>(destination.size(), view_.bytes - offset);
    read_exact(offset, destination.first(static_cast<std::size_t>(count)));
    return static_cast<std::size_t>(count);
}

ReadWindow read_window_for(FileView file, std::uint64_t offset, std::size_t bytes) {
    if (!bytes ||
        !std::has_single_bit(file.offset_alignment) || offset > file.bytes ||
        bytes > file.bytes - offset)
        throw std::invalid_argument("invalid read window");
    const auto alignment = file.offset_alignment;
    const auto prefix    = offset % alignment;
    if (bytes > std::numeric_limits<std::size_t>::max() - prefix - (alignment - 1))
        throw std::overflow_error("read window size overflow");
    const auto required = bytes + prefix;
    const auto count    = (required + alignment - 1) / alignment * alignment;
    (void)position(offset - prefix);
    return {offset - prefix, count, prefix, required};
}

} // namespace shifter_native::io
