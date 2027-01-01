#pragma once
// The paced weight reader of stream_ahead.cpp.
#include <sycl/sycl.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace shifter_sycl {

struct StreamAhead {
    static constexpr std::uint32_t kSpans = 6, kChunk = 512, kMaxChunks = (16u << 20) / kChunk;
    // Address; chunks up to and including this span; 2^blocks_log2 blocks of `block` bytes, first chunk of all blocks first (0, 0: in a row).
    struct Span { std::uint64_t first; std::uint32_t end, blocks_log2, block; };
    std::array<Span, kSpans> spans{};
    std::uint32_t count = 0;
    // S2's table (notes-chain-pace.md): 1,088 threads with one 256 B load each read 547 GB/s and leave a signal beside them at 0.67 us
    std::uint32_t threads = 1088, depth = 1, group = 1;           // depth: loads in flight a thread (1, 2 or 4)
    std::uint32_t chunk = 256;                                    // bytes a load, 256 or 512
    std::uint32_t delay = 0, limit = 0;                           // clocks from a thread's start: begin after, send nothing later (0: no limit)
    // For stamps, else null: 4 words a thread, written at its end: its first clock, its clock when every load had arrived, loads sent, 0.
    std::uint64_t* log = nullptr;
    std::uint32_t total() const { return count ? spans[count - 1].end : 0; }
    // Whole chunks of [first, first + bytes), which must stay readable until the reader's queue is drained. Left out: a 7th span, an address
    // that is not a multiple of 64, what goes beyond 16 MB in all.
    void add(const std::byte* first, std::uint64_t bytes);
    // The first `each` bytes of every one of `blocks` blocks (a consumer's work-groups each read a block of their own), the first chunk of
    // all blocks before the second. blocks a power of two up to 1,024, each a multiple of kChunk and at most block; else nothing is added.
    void add_blocks(const std::byte* first, std::uint32_t blocks, std::uint32_t block, std::uint32_t each);
};

// Instead of spans: items of a bank whose numbers a finished launch has written (the distinct experts of a router record). The reader's launch must
// come behind that launch. Whatever the record holds, no address leaves the bank: the count is capped at 64, an item number out of range reads item 0.
struct StreamItems {
    const std::byte* bank = nullptr;         // items x stride bytes, all resident
    std::uint32_t items = 0, stride = 0;     // stride: a multiple of kChunk
    const std::uint32_t *count = nullptr, *list = nullptr;      // one word; 64 words
    std::uint32_t skip = 0, chunks = 0;      // of the items' bytes in list order, in chunks: leave out the first, read at most so many
};

// Submits one reader launch; without spans an empty one. sink: 4 bytes of device memory that are never written.
void stream_ahead(sycl::queue& queue, StreamAhead s, std::uint32_t* sink);
void stream_items_ahead(sycl::queue& queue, StreamAhead shape, const StreamItems& items, std::uint32_t* sink);

}  // namespace shifter_sycl
