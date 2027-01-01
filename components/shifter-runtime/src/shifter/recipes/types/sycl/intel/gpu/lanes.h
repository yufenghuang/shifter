#pragma once
// Expert banks in the lane layout (expert_lanes.h): where they are, and the copies that convert into and out of them.
#include "../expert_lanes.h"
#include "../kernel.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace shifter_sycl::gpu {

struct LaneFormat {
    std::uint32_t bits = 0, columns = 0;
    auto operator<=>(const LaneFormat&) const = default;
    explicit operator bool() const { return bits != 0; }
};
struct LaneWrite { std::uintptr_t end = 0; LaneFormat format; const std::byte* book = nullptr; };

// The banks of one card. A launch or copy asks for the bank its address lies in.
class LaneBanks {
public:
    void add(const std::byte* at, std::uint64_t bytes);
    void add_slots(const std::byte* at, std::uint64_t bytes, LaneFormat format, const std::byte* book);
    void remove(const std::byte* at, std::uint64_t bytes);          // all that begin in it: its address may be handed out again
    bool holds(const std::byte* at);
    // A copy of rows into a slot bank: true, and how it converts. A copy from one lane bank to another is a plain copy.
    bool converts(const std::byte* to, const std::byte* from, std::uint64_t bytes, LaneWrite& write);
    LaneFormat converts_back(const std::byte* to, const std::byte* from, std::uint64_t bytes);     // out of a slot bank to other memory; else no format
    bool touches(const std::byte* to, const std::byte* from);

private:
    bool inside(std::uintptr_t address) const;                      // under mutex_
    std::mutex mutex_;
    std::map<std::uintptr_t, std::uintptr_t> ranges_;               // begin -> end; a layer under a memory limit has three banks
    std::map<std::uintptr_t, LaneWrite> writes_;                    // begin -> slot bank
};

// The copies into slot banks that wait for their launch: those of one run (the cold experts of a layer) become one launch a format.
class LaneCopies {
public:
    bool empty() const { return copies_.empty(); }
    void add(std::byte* to, const std::byte* from, std::uint64_t bytes, const LaneWrite& write) { copies_.push_back({to, from, bytes, write}); }
    void launch(sycl::queue& queue);

private:
    struct Copy { std::byte* to; const std::byte* from; std::uint64_t bytes; LaneWrite write; };
    std::vector<Copy> copies_;
};
void copy_rows_back(sycl::queue& queue, std::byte* to, const std::byte* from, std::uint64_t bytes, LaneFormat format);

}  // namespace shifter_sycl::gpu
