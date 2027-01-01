#include "lanes.h"

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>

namespace shifter_sycl::gpu {
namespace {

std::uintptr_t address(const std::byte* at) { return reinterpret_cast<std::uintptr_t>(at); }
std::uint32_t block_bytes(LaneFormat format) { return shifter_lanes::block_bytes(format.bits, format.columns); }

// The constants of the kernels in moefuse_lanes_convert.cpp (CopyArgs there)
struct LaneRegion {
    std::byte* bank;
    const std::byte* source;
    const std::byte* book;
    std::uint32_t first, end;                                       // blocks of the launch
};
constexpr std::size_t kLaneRegions = 24;
struct LaneCopyArgs {
    std::uint32_t regions, total;
    LaneRegion region[kLaneRegions];
};

void convert(sycl::queue& queue, const char* name, LaneFormat format, const LaneCopyArgs& args) {
    const auto kernel = find(shifter_lanes::kernel(name, format.bits, format.columns));
    const std::array<View, 12> none{};
    kernel(queue, Dispatch{none.data(), &args, sizeof(args), {std::min(args.total, 4096u), (args.total + 4095) / 4096, 1}});
}

}  // namespace

bool LaneBanks::inside(std::uintptr_t at) const {
    auto next = ranges_.upper_bound(at);                            // the bank that begins last at or before the address
    if (next == ranges_.begin()) return false;
    return at < std::prev(next)->second;
}

void LaneBanks::add(const std::byte* at, std::uint64_t bytes) {
    const std::lock_guard lock(mutex_);
    auto& end = ranges_[address(at)];
    end = std::max(end, address(at) + std::uintptr_t(bytes));
}

void LaneBanks::add_slots(const std::byte* at, std::uint64_t bytes, LaneFormat format, const std::byte* book) {
    if (!shifter_lanes::known(format.bits) || (format.columns != 512 && format.columns != 2048)) throw std::invalid_argument("lane slots of an unknown format");
    if (shifter_lanes::signed_book(format.bits) && !book) throw std::invalid_argument("SIQ300 and SIQ350 lane slots need the book");
    add(at, bytes);
    const std::lock_guard lock(mutex_);
    writes_[address(at)] = {address(at) + std::uintptr_t(bytes), format, book};
}

void LaneBanks::remove(const std::byte* at, std::uint64_t bytes) {
    const std::lock_guard lock(mutex_);
    const auto begin = address(at), end = begin + std::uintptr_t(bytes);
    ranges_.erase(ranges_.lower_bound(begin), ranges_.lower_bound(end));
    writes_.erase(writes_.lower_bound(begin), writes_.lower_bound(end));
}

bool LaneBanks::holds(const std::byte* at) {
    const std::lock_guard lock(mutex_);
    return inside(address(at));
}

bool LaneBanks::touches(const std::byte* to, const std::byte* from) {
    const std::lock_guard lock(mutex_);
    return inside(address(to)) || inside(address(from));
}

bool LaneBanks::converts(const std::byte* to, const std::byte* from, std::uint64_t bytes, LaneWrite& write) {
    std::uintptr_t begin = 0;
    {
        const std::lock_guard lock(mutex_);
        auto next = writes_.upper_bound(address(to));
        if (next == writes_.begin()) return false;
        --next;
        if (address(to) >= next->second.end || inside(address(from))) return false;
        begin = next->first;
        write = next->second;
    }
    const std::uint32_t block = block_bytes(write.format);
    if (bytes % block || (address(to) - begin) % block || address(to) + bytes > write.end || address(from) % 16)
        throw std::runtime_error("a copy into a lane slot bank must be whole 16-row blocks at a block boundary");
    return true;
}

LaneFormat LaneBanks::converts_back(const std::byte* to, const std::byte* from, std::uint64_t bytes) {
    const std::lock_guard lock(mutex_);
    auto next = writes_.upper_bound(address(from));
    if (next == writes_.begin()) return {};
    --next;
    if (address(from) >= next->second.end || inside(address(to))) return {};
    const std::uint32_t block = block_bytes(next->second.format);
    if (bytes % block || (address(from) - next->first) % block || address(from) + bytes > next->second.end || address(to) % 4)
        throw std::runtime_error("a copy out of a lane slot bank must be whole 16-row blocks at a block boundary");
    return next->second.format;
}

void LaneCopies::launch(sycl::queue& queue) {
    std::set<LaneFormat> formats;
    for (const auto& copy : copies_) formats.insert(copy.write.format);
    for (const auto format : formats) {
        LaneCopyArgs args{};
        const auto convert_all = [&] {
            if (args.regions) convert(queue, "moefuse_copy", format, args);
            args = {};
        };
        for (const auto& copy : copies_) {
            if (copy.write.format != format) continue;
            if (args.regions == kLaneRegions) convert_all();
            const auto blocks = std::uint32_t(copy.bytes / block_bytes(format));
            args.region[args.regions++] = {copy.to, copy.from, copy.write.book, args.total, args.total + blocks};
            args.total += blocks;
        }
        convert_all();
    }
    copies_.clear();
}

void copy_rows_back(sycl::queue& queue, std::byte* to, const std::byte* from, std::uint64_t bytes, LaneFormat format) {
    const auto blocks = std::uint32_t(bytes / block_bytes(format));
    LaneCopyArgs args{};
    args.regions = 1;
    args.total = blocks;
    args.region[0] = {to, from, nullptr, 0, blocks};
    convert(queue, "moefuse_read", format, args);
}

}  // namespace shifter_sycl::gpu
