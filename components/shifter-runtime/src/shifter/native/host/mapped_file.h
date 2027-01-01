#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace shifter_native::io {

// A read-only view of a file for many small reads of its tables: a row costs a copy, not a system call. The pages are the page cache's;
// nothing is copied into memory of this process. `mapped()` is false where the platform has no view, and the caller reads the file.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path) {
#ifndef _WIN32
        const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) return;
        struct stat status {};
        if (::fstat(descriptor, &status) == 0 && S_ISREG(status.st_mode) && status.st_size > 0) {
            void* view = ::mmap(nullptr, std::size_t(status.st_size), PROT_READ, MAP_SHARED, descriptor, 0);
            if (view != MAP_FAILED) { data_ = static_cast<const std::byte*>(view); bytes_ = std::size_t(status.st_size); }
        }
        ::close(descriptor);
#else
        (void)path;
#endif
    }
    ~MappedFile() {
#ifndef _WIN32
        if (data_) ::munmap(const_cast<std::byte*>(data_), bytes_);
#endif
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    [[nodiscard]] bool mapped() const noexcept { return data_ != nullptr; }

    void read_exact(std::uint64_t offset, std::span<std::byte> out) const {
        if (offset > bytes_ || out.size() > bytes_ - offset) throw std::out_of_range("read behind the end of a mapped file");
        std::memcpy(out.data(), data_ + offset, out.size());
    }

    // Map the pages of a range now, so that its first reads take no page faults. A hint: failure costs only time.
    void populate(std::uint64_t offset, std::size_t bytes) const {
#if !defined(_WIN32) && defined(MADV_POPULATE_READ)
        if (!data_ || offset >= bytes_) return;
        const auto page = std::uint64_t(::sysconf(_SC_PAGESIZE)), begin = offset / page * page;
        const auto end = offset + (bytes < bytes_ - offset ? bytes : bytes_ - offset);
        (void)::madvise(const_cast<std::byte*>(data_) + begin, std::size_t(end - begin), MADV_POPULATE_READ);
#else
        (void)offset; (void)bytes;
#endif
    }

private:
    const std::byte* data_ = nullptr;
    std::size_t bytes_ = 0;
};

} // namespace shifter_native::io
