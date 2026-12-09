#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

// Host-side mechanisms for device slot caches whose misses are filled from host or file storage.
// They know keys, slots and byte runs; what a key's bytes mean stays with the consuming binding.
namespace shifter_native::slots {

// One layer's slot directory: which key each device slot holds and when it was last used.
struct SlotDirectory {
    std::vector<int> owners;               // slot -> key, -1 when free
    std::vector<std::uint64_t> last_used;  // slot -> step epoch
};

struct SlotAssignment {
    int hits = 0;
    int misses = 0;
};

// Mark which of `keys` the step needs from its routes; rejects keys outside [0, keys).
inline void mark_needed(std::span<const int> routes, std::span<bool> needed) {
    for (const int key : routes) {
        if (key < 0 || std::size_t(key) >= needed.size()) throw std::runtime_error("invalid slot key");
        needed[key] = true;
    }
}

// Assign slots to the keys a step needs, each key once. A hit refreshes its slot. A miss takes a
// free slot, else the least recently used slot whose key this step does not need; with no such
// slot the miss is served from staging without a slot. Writes the new key -> slot map and owners
// into `next_forward` and `owners` (copies of the current state) so the caller can publish them
// only after the miss data has arrived: a failed transfer leaves the old map valid.
inline SlotAssignment assign_slots(SlotDirectory& directory, std::span<const int> forward,
                                   std::span<int> next_forward, std::span<int> owners,
                                   std::span<const bool> needed, std::span<bool> misses, int quota,
                                   std::uint64_t epoch) {
    SlotAssignment result;
    for (std::size_t key = 0; key < needed.size(); ++key) {
        if (!needed[key]) continue;
        if (const int slot = forward[key]; slot >= 0) {
            directory.last_used[slot] = epoch;
            ++result.hits;
            continue;
        }
        misses[key] = true;
        ++result.misses;
        int victim = -1;
        for (int slot = 0; slot < quota; ++slot) {
            const int owner = owners[slot];
            if (owner < 0) { victim = slot; break; }
            if (!needed[owner] && (victim < 0 || directory.last_used[slot] < directory.last_used[victim]))
                victim = slot;
        }
        if (victim < 0) continue;
        if (const int owner = owners[victim]; owner >= 0) next_forward[owner] = -1;
        owners[victim] = int(key);
        next_forward[key] = victim;
        directory.last_used[victim] = epoch;
    }
    return result;
}

// Visit maximal runs [first, last) of keys for which `include` holds, split where
// `same(first, key)` fails. Contiguous runs become single range reads and copies.
template <class Include, class Same, class Visit>
void for_each_run(int keys, Include&& include, Same&& same, Visit&& visit) {
    for (int first = 0; first < keys;) {
        if (!include(first)) { ++first; continue; }
        int last = first + 1;
        while (last < keys && include(last) && same(first, last)) ++last;
        visit(first, last);
        first = last;
    }
}

template <class Include, class Visit>
void for_each_run(int keys, Include&& include, Visit&& visit) {
    for_each_run(keys, include, [](int, int) { return true; }, visit);
}

// Bounded pinned staging: hands out consecutive byte ranges of one buffer for a step and refuses
// to overrun it. Reset after the stream has consumed the previous step's ranges.
class StagingCursor {
public:
    StagingCursor(std::byte* base, std::size_t capacity) : base_(base), capacity_(capacity) {}
    std::byte* take(std::size_t bytes) {
        if (bytes > capacity_ - used_) throw std::logic_error("slot staging exhausted");
        auto* range = base_ + used_;
        used_ += bytes;
        return range;
    }
    [[nodiscard]] std::byte* next() const { return base_ + used_; }
    [[nodiscard]] std::size_t used() const { return used_; }
private:
    std::byte* base_;
    std::size_t capacity_;
    std::size_t used_ = 0;
};

} // namespace shifter_native::slots
