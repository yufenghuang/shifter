#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/file_read_cache.h"
#include "shifter/recipes/shared/hip/common/expert_flags.h"
#include "shifter/recipes/shared/hip/common/slot_directory.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <span>
#include <vector>

namespace shifter_native::slots {

// Wide file calls coalesce reads across the whole layer. RAM slots use the
// routed resolver up to its launch capacity.
constexpr bool use_file_expert_slots(int routes, int experts) { return routes < experts * 2; }
constexpr bool use_ram_expert_slots(int routes) { return routes <= 512; }

struct FileExpertPlaneView {
    const io::ReadOnlyFile* file;
    const std::byte* resident;
    std::byte* fallback;
    std::byte* slots;
    std::size_t stride;
    std::size_t cache_offset;
};

struct FileExpertStaging {
    PinnedHostBuffer& routes;
    PinnedHostBuffer& host_map;
    DeviceBuffer& device_map;
    PinnedHostBuffer& weights;
    PinnedHostBuffer& direct_read;
};

// Layer owns the slot directory, its opaque plane records, and recent IDs.
// The caller selects the layers and assigns storage. This routine owns route
// handoff, cache leases, file I/O and ordered publication of device addresses.
template<class Layer, class Stats, class PlaneView, class Read>
void stage_file_expert_slots(int layer, const std::int32_t* routes, int count, int experts,
                             hipStream_t stream, std::span<Layer> layers,
                             int quota, std::uint64_t& clock, FileExpertStaging staging,
                             file_cache::FileReadCache<Stats>* ram, Stats& stats,
                             PlaneView plane_view, Read read_file) {
    auto* ids = static_cast<int*>(staging.routes.data());
    CUDA_CHECK(hipMemcpyAsync(ids, routes, count * sizeof(int), hipMemcpyDeviceToHost, stream));
    // Previous layers have joined their projection streams before this point.
    // This also releases the pinned space used by the previous upload.
    CUDA_CHECK(hipStreamSynchronize(stream));
    if (ram) ram->release();
    const auto keys = std::size_t(experts);
    ExpertFlags needed(keys), misses(keys);
    try {
        mark_needed(std::span<const int>(ids, count), needed);
    } catch (const std::runtime_error&) {
        throw std::runtime_error("invalid file-backed expert route");
    }

    auto& cache = layers[layer];
    auto* forward = static_cast<int*>(staging.host_map.data()) + layer * experts;
    std::vector<int> next_forward(keys), owners(keys);
    std::copy_n(forward, experts, next_forward.begin());
    std::copy_n(cache.owners.begin(), experts, owners.begin());
    // Misses without a slot read through the layer's file staging view.
    const auto assigned = assign_slots(cache, std::span<const int>(forward, experts),
        next_forward, owners, needed, misses, quota, ++clock);
    stats.gpu_hits += assigned.hits;
    stats.gpu_misses += assigned.misses;
    if (ram) {
        std::erase_if(cache.recent, [&](int key) { return needed[key]; });
        for (int key = 0; key < experts; ++key) if (needed[key]) cache.recent.push_back(key);
        const int next = (layer + 1) % int(layers.size());
        const auto* next_map = static_cast<int*>(staging.host_map.data()) + next * experts;
        std::vector<int> candidates(keys);
        std::size_t count = 0;
        const auto& recent = layers[next].recent;
        for (auto it = recent.rbegin(); it != recent.rend(); ++it)
            if (next_map[*it] < 0) candidates[count++] = next * experts + *it;
        ram->suggest(std::span(candidates).first(count));
    }
    if (std::ranges::none_of(std::span<const bool>(misses), std::identity{})) return;

    std::vector<const std::byte*> cached(keys);
    for (int key = 0; key < experts && ram; ++key) {
        if (!misses[key]) continue;
        const auto start = std::chrono::steady_clock::now();
        const auto lease = ram->acquire(layer * experts + key, false, staging.direct_read, stats);
        if (!lease.hit) ++stats.ram_misses;
        if (lease.hit) ++stats.ram_hits;
        if (lease.prefetched) ++stats.prefetched_hits;
        if (lease.data) ram->leased.push_back(lease.slot);
        cached[key] = lease.data;
        stats.blocked_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
    }

    struct Copy {
        void* dest;
        const void* source;
        std::size_t bytes;
        hipMemcpyKind kind;
    };
    std::vector<Copy> copies;
    StagingCursor staging_cursor(static_cast<std::byte*>(staging.weights.data()), staging.weights.size());
    for (const auto& record : cache.planes) {
        const auto binding = plane_view(record);
        const auto stride = binding.stride;
        const auto* base = binding.resident;
        auto* slot_data = binding.slots;
        for_each_run(experts, [&](int key) { return misses[key]; },
            [&](int first, int key) { return bool(cached[first]) == bool(cached[key]); },
            [&](int first, int last) {
            const auto bytes = std::size_t(last - first) * stride;
            const bool read = binding.file && !cached[first];
            std::byte* host = staging_cursor.next();
            if (read) {
                host = staging_cursor.take(bytes);
                const auto start = std::chrono::steady_clock::now();
                read_file(record, std::size_t(first) * stride, {host, bytes}, staging.direct_read, stats);
                stats.blocked_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count();
            }
            for (int key = first; key < last; ++key) {
                const int slot = next_forward[key];
                if (!binding.file && slot < 0) continue; // Small resident planes are already available.
                auto* destination = slot >= 0 ? slot_data + std::size_t(slot) * stride
                    : binding.fallback + std::size_t(key) * stride;
                const auto* source = binding.file
                    ? (cached[key] ? cached[key] + binding.cache_offset : host + std::size_t(key - first) * stride)
                    : base + std::size_t(key) * stride;
                copies.push_back({destination, source, stride, binding.file ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice});
            }
        });
    }
    // Complete the file reads before overwriting any resident slot. An I/O
    // failure leaves the old map and its packed weights valid.
    for (const auto& copy : copies)
        CUDA_CHECK(hipMemcpyAsync(copy.dest, copy.source, copy.bytes, copy.kind, stream));
    if (!std::equal(next_forward.begin(), next_forward.begin() + experts, forward)) {
        std::copy_n(owners.begin(), experts, cache.owners.begin());
        std::copy_n(next_forward.begin(), experts, forward);
        auto* dest = static_cast<int*>(staging.device_map.data()) + layer * experts;
        CUDA_CHECK(hipMemcpyAsync(dest, forward, experts * sizeof(int), hipMemcpyHostToDevice, stream));
    }
}

} // namespace shifter_native::slots
