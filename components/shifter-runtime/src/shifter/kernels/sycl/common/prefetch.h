#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>

#include <cstddef>
#include <cstdint>

namespace shifter_native::ops::sycl_backend {

// L2 prefetch work carried by an earlier latency-bound kernel for the weights of a later bandwidth-bound one. The
// DRAM is idle while the small kernels around a projection wait on their own dependent loads, and a prefetch issued
// there leaves the lines in L2, so the projection that follows reads them at cache speed.
//
// A job is the slice [first, last) of a byte stream that is the concatenation of up to six device ranges. The carrier
// launches `groups(local_size)` extra work-groups after its own; every work-item of an extra group prefetches one
// 256-byte chunk and exits (extra groups must return before any barrier of the carrier). Prefetching from separate
// kernels does not overlap on this device, so the extra groups have to ride in a kernel that is running anyway.
struct PrefetchJob {
    static constexpr int max_ranges = 6;
    static constexpr std::uint32_t chunk = 256;
    const std::uint8_t* base[max_ranges] = {};
    std::uint32_t end[max_ranges] = {};  // cumulative end offset of each range in the stream
    std::uint32_t first = 0, last = 0;
    bool empty() const { return last <= first; }
    std::uint32_t chunks() const { return empty() ? 0 : (last - first) / chunk; }
    std::size_t groups(std::size_t local_size) const { return (chunks() + local_size - 1) / local_size; }
};

inline void issue_prefetch(const PrefetchJob& job, std::size_t index) {
    const std::uint32_t offset = job.first + std::uint32_t(index) * PrefetchJob::chunk;
    if (offset >= job.last) return;
    int range = 0;
    while (range < PrefetchJob::max_ranges - 1 && offset >= job.end[range]) ++range;
    const std::uint32_t begin = range ? job.end[range - 1] : 0;
    sycl::ext::oneapi::experimental::prefetch(job.base[range] + (offset - begin), std::size_t(PrefetchJob::chunk),
        sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L2});
}

}  // namespace shifter_native::ops::sycl_backend
