#pragma once
// Copies as kernels on the compute engine. queue.memcpy sends host<->device copies to the copy engine, where a copy of the compute queue waits for the
// kernels before it and holds back every copy behind it: one 64-byte write a layer kept the prefill's uploads in step with its kernels (105.5 ms
// against 56.8 ms over 40 layers).
#include "work.h"

namespace shifter_sycl::gpu {

inline std::uintptr_t alignment_of(const void* a, const void* b, std::uint64_t bytes) {
    return reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b) | std::uintptr_t(bytes);
}
void copy_by_kernel(sycl::queue& queue, std::byte* to, const std::byte* from, std::uint64_t bytes);
void fill_by_kernel(sycl::queue& queue, std::byte* to, std::uint64_t bytes, std::uint32_t word);

// Copies with no order() between them do not depend on each other: up to kBatch small ones are one launch.
constexpr std::size_t kBatch = 32;
struct CopyItem { std::byte* to; const std::byte* from; std::uint64_t bytes; };
inline bool batchable(const CopyItem& c) { return c.bytes && c.bytes <= (1u << 20) && (alignment_of(c.to, c.from, c.bytes) & 15) == 0; }
void copy_batch(sycl::queue& queue, const CopyItem* items, std::size_t count);

// `count` copies of at most 16 KiB each, behind `after`; the table stays as it is until the event is complete.
sycl::event copy_table(sycl::queue& queue, const GatherEntry* table, std::size_t count, const std::vector<sycl::event>& after);

}  // namespace shifter_sycl::gpu
