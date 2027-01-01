#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#ifdef _WIN32
#include <mutex>
#endif

namespace shifter_native::io {

enum class ReadMode { Buffered, PreferDirect };

struct FileView {
    std::uint64_t bytes          = 0;
    ReadMode mode                = ReadMode::Buffered;
    std::size_t memory_alignment = 1;
    std::size_t offset_alignment = 1;
};

// One immutable regular-file handle. I/O completes before the owner moves or closes.
class ReadOnlyFile {
public:
    ReadOnlyFile(const std::filesystem::path& path, ReadMode mode = ReadMode::Buffered);
    ~ReadOnlyFile();
    ReadOnlyFile(ReadOnlyFile&&) noexcept;
    ReadOnlyFile& operator=(ReadOnlyFile&&) noexcept;
    ReadOnlyFile(const ReadOnlyFile&)            = delete;
    ReadOnlyFile& operator=(const ReadOnlyFile&) = delete;

    [[nodiscard]] FileView view() const noexcept { return view_; }

    [[nodiscard]] std::uint64_t bytes() const noexcept { return view_.bytes; }

    // Buffered exact read. A missing required byte is an error.
    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    // Starts reading a range into the page cache and does not wait. Only a hint; a direct file ignores it.
    void expect(std::uint64_t offset, std::size_t bytes) const noexcept;
    // Read an aligned window, including a possible short final block.
    [[nodiscard]] std::size_t read_window(std::uint64_t offset,
                                          std::span<std::byte> destination) const;

private:
    std::filesystem::path path_;
    FileView view_;
    int descriptor_ = -1;
#ifdef _WIN32
    mutable std::mutex cursor_;
#endif
    [[nodiscard]] std::size_t read_at(std::uint64_t offset, std::span<std::byte> destination) const;
};

struct ReadWindow {
    std::uint64_t offset;
    std::size_t bytes;
    std::size_t prefix;   // Requested bytes start here within the aligned buffer.
    std::size_t required; // Minimum returned byte count covering the requested range.
};

// Maps a nonempty in-file range to one enclosing aligned read. Its end may exceed EOF.
[[nodiscard]] ReadWindow read_window_for(FileView file, std::uint64_t offset,
                                       std::size_t bytes);

} // namespace shifter_native::io
