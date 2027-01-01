#include "copies.h"

namespace shifter_sycl::gpu {

void copy_by_kernel(sycl::queue& queue, std::byte* destination, const std::byte* source, std::uint64_t bytes) {
    const auto at = alignment_of(destination, source, bytes);
    if ((at & 15) == 0) {
        auto* to = reinterpret_cast<sycl::uint4*>(destination);
        const auto* from = reinterpret_cast<const sycl::uint4*>(source);
        queue.parallel_for(sycl::range<1>(bytes / 16), [=](sycl::id<1> i) { to[i] = from[i]; });
    } else if ((at & 3) == 0) {
        auto* to = reinterpret_cast<std::uint32_t*>(destination);
        const auto* from = reinterpret_cast<const std::uint32_t*>(source);
        queue.parallel_for(sycl::range<1>(bytes / 4), [=](sycl::id<1> i) { to[i] = from[i]; });
    } else {
        auto* to = reinterpret_cast<unsigned char*>(destination);
        const auto* from = reinterpret_cast<const unsigned char*>(source);
        queue.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> i) { to[i] = from[i]; });
    }
}

void fill_by_kernel(sycl::queue& queue, std::byte* destination, std::uint64_t bytes, std::uint32_t word) {
    auto* to = reinterpret_cast<std::uint32_t*>(destination);
    queue.parallel_for(sycl::range<1>(bytes / 4), [=](sycl::id<1> i) { to[i] = word; });
}

// Work-group c of the launch copies 2 KiB of the copy k it falls in; `end` holds the cumulative counts.
void copy_batch(sycl::queue& queue, const CopyItem* items, std::size_t count) {
    struct Table {
        sycl::uint4* to[kBatch];
        const sycl::uint4* from[kBatch];
        std::uint32_t end[kBatch];
        std::uint32_t vectors[kBatch];                              // of 16 bytes
    } t{};
    std::uint32_t chunks = 0;
    for (std::size_t k = 0; k < count; ++k) {
        t.to[k] = reinterpret_cast<sycl::uint4*>(items[k].to);
        t.from[k] = reinterpret_cast<const sycl::uint4*>(items[k].from);
        t.vectors[k] = std::uint32_t(items[k].bytes / 16);
        chunks += (t.vectors[k] + 127) / 128;
        t.end[k] = chunks;
    }
    const auto n = std::uint32_t(count);
    queue.parallel_for(sycl::nd_range<1>(std::size_t(chunks) * 128, 128), [=](sycl::nd_item<1> it) {
        const auto chunk = std::uint32_t(it.get_group(0));
        std::uint32_t k = 0;
        while (k + 1 < n && chunk >= t.end[k]) ++k;
        const std::uint32_t v = (chunk - (k ? t.end[k - 1] : 0u)) * 128 + std::uint32_t(it.get_local_id(0));
        if (v < t.vectors[k]) t.to[k][v] = t.from[k][v];
    });
}

sycl::event copy_table(sycl::queue& queue, const GatherEntry* table, std::size_t count, const std::vector<sycl::event>& after) {
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(after);
        h.parallel_for(sycl::nd_range<1>(count * 64, 64), [=](sycl::nd_item<1> it) {
            const GatherEntry e = table[it.get_group(0)];
            const auto lane = std::uint32_t(it.get_local_id(0));
            auto* to = reinterpret_cast<unsigned char*>(e.destination);
            const auto* from = reinterpret_cast<const unsigned char*>(e.source);
            const std::uint64_t align = e.source | e.destination | e.bytes;
            if ((align & 15) == 0) {
                for (std::uint32_t o = lane * 16; o < e.bytes; o += 64 * 16) *reinterpret_cast<sycl::uint4*>(to + o) = *reinterpret_cast<const sycl::uint4*>(from + o);
            } else if ((align & 3) == 0) {
                for (std::uint32_t o = lane * 4; o < e.bytes; o += 64 * 4) *reinterpret_cast<std::uint32_t*>(to + o) = *reinterpret_cast<const std::uint32_t*>(from + o);
            } else {
                for (std::uint32_t o = lane; o < e.bytes; o += 64) to[o] = from[o];
            }
        });
    });
}

}  // namespace shifter_sycl::gpu
