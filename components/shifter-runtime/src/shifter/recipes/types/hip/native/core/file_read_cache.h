#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/native/host/file.h"

#include <algorithm>
#include <cstring>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shifter_native::file_cache {

template <typename Stats>
void read_file_range(const io::ReadOnlyFile& file, std::uint64_t offset, std::span<std::byte> output,
                                  PinnedHostBuffer& scratch, Stats& stats) {
    const auto bytes = output.size();
    const auto view = file.view();
    if (view.mode == io::ReadMode::Buffered) {
        file.read_exact(offset, output);
        stats.read_bytes += bytes;
    } else {
        auto* raw = static_cast<std::byte*>(scratch.data());
        const auto skipped = (0 - reinterpret_cast<std::uintptr_t>(raw)) & (view.memory_alignment - 1);
        if (skipped >= scratch.size()) throw std::runtime_error("unsupported direct-I/O buffer alignment");
        auto* aligned = raw + skipped;
        const auto capacity = (scratch.size() - skipped) / view.offset_alignment * view.offset_alignment;
        if (capacity <= view.offset_alignment) throw std::runtime_error("direct-I/O buffer is too small");
        while (!output.empty()) {
            const auto count = std::min(output.size(), capacity - std::size_t(offset % view.offset_alignment));
            const auto window = io::read_window_for(view, offset, count);
            const auto read = file.read_window(window.offset, {aligned, window.bytes});
            if (read < window.required) throw std::runtime_error("short direct read for resource");
            stats.read_bytes += read;
            std::memcpy(output.data(), aligned + window.prefix, count);
            output = output.subspan(count);
            offset += count;
        }
    }
    stats.bytes += bytes;
}

// Clients supply a range reader and retain leases until asynchronous consumers retire.
template <typename Stats>
struct FileReadCache {
    struct Entry {
        int key = -1;
        std::size_t stamp = 0;
        unsigned leases = 0;
        bool loading = false, prefetched = false;
    };
    struct Lease {
        std::byte* data = nullptr;
        int slot = -1;
        bool hit = false, prefetched = false;
    };

    using Read = std::function<void(int, std::byte*, PinnedHostBuffer&, Stats&)>;

    FileReadCache(std::size_t keys, std::size_t stride, std::size_t slots, bool prefetch,
                  std::size_t scratch_bytes, Read read)
        : read(std::move(read)), stride(stride), storage(stride * slots), entries(slots),
          frequency(keys), scratch(prefetch ? scratch_bytes : 0) {
        if (prefetch && slots) worker = std::jthread([this](std::stop_token stop) { run(stop); });
    }

    ~FileReadCache() {
        if (worker.joinable()) {
            {
                std::lock_guard lock(mutex);
                worker.request_stop();
            }
            changed.notify_all();
            worker.join();
        }
    }

    Lease acquire(int key, bool background, PinnedHostBuffer& bounce, Stats& stats) {
        std::unique_lock lock(mutex);
        if (!background) {
            if ((++observations & 4095) == 0)
                for (auto& estimate : frequency) estimate /= 2;
            if (frequency[key] < 255) ++frequency[key];
        }
        for (;;) {
            const auto found = index.find(key);
            if (found == index.end()) break;
            if (background) return {};
            const auto slot = found->second;
            auto& entry = entries[slot];
            if (!entry.loading) {
                ++entry.leases;
                entry.stamp = ++clock;
                return {address(slot), slot, true, std::exchange(entry.prefetched, false)};
            }
            changed.wait(lock);
        }

        int victim = -1;
        for (int slot = 0; slot < int(entries.size()); ++slot) {
            const auto& entry = entries[slot];
            if (entry.key < 0) { victim = slot; break; }
            if (!entry.loading && !entry.leases &&
                (victim < 0 || std::pair{frequency[entry.key], entry.stamp} <
                    std::pair{frequency[entries[victim].key], entries[victim].stamp}))
                victim = slot;
        }
        if (victim < 0) return {};
        // The same access can miss in VRAM many rounds later. Retain repeated
        // file misses across the intervening stream of single-use experts.
        const int evicted = entries[victim].key;
        if (evicted >= 0 && frequency[key] < frequency[evicted]) return {};
        auto& entry = entries[victim];
        if (entry.key >= 0) index.erase(entry.key);
        index.emplace(key, victim);
        entry = {key, ++clock, 0, true, background};
        lock.unlock();
        try {
            read(key, address(victim), bounce, stats);
        } catch (...) {
            lock.lock();
            index.erase(key);
            entry = {};
            lock.unlock();
            changed.notify_all();
            throw;
        }
        lock.lock();
        entry.loading = false;
        entry.leases = !background;
        lock.unlock();
        changed.notify_all();
        return {address(victim), victim, false, false};
    }

    void release() {
        std::lock_guard lock(mutex);
        for (int slot : leased) --entries[slot].leases;
        leased.clear();
    }

    void suggest(std::span<const int> keys) {
        if (!worker.joinable()) return;
        {
            std::lock_guard lock(mutex);
            queue.clear();
            int best = -1;
            for (int key : keys)
                if (!index.contains(key) && frequency[key] >= 2 &&
                    (best < 0 || frequency[key] > frequency[best])) best = key;
            if (best >= 0) queue.push_back(best);
        }
        changed.notify_all();
    }

    Stats take_prefetch_stats(bool reset) {
        std::lock_guard lock(mutex);
        return reset ? std::exchange(prefetch_stats, {}) : prefetch_stats;
    }

    std::size_t pinned_bytes() const { return storage.size() + scratch.size(); }
    std::vector<int> leased;

private:
    std::byte* address(int slot) { return static_cast<std::byte*>(storage.data()) + slot * stride; }

    void run(std::stop_token stop) {
        for (;;) {
            int key;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return stop.stop_requested() || !queue.empty(); });
                if (stop.stop_requested()) return;
                key = queue.front();
                queue.pop_front();
            }
            Stats stats;
            try {
                acquire(key, true, scratch, stats);
            } catch (const std::exception&) {
                // Demand retries the read and reports any persistent I/O error.
            }
            std::lock_guard lock(mutex);
            prefetch_stats.bytes += stats.bytes;
            prefetch_stats.read_bytes += stats.read_bytes;
        }
    }

    Read read;
    std::size_t stride, clock = 0, observations = 0;
    PinnedHostBuffer storage;
    std::vector<Entry> entries;
    std::vector<std::uint8_t> frequency;
    std::unordered_map<int, int> index;
    PinnedHostBuffer scratch;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<int> queue;
    Stats prefetch_stats;
    std::jthread worker;
};

} // namespace shifter_native::file_cache
