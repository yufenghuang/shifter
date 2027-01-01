// Weights of coming launches read into the L2 by a small launch beside the main queue's kernels, with a bounded number of bytes in flight
// (the R9700's stream-ahead.hip). It writes nothing (but its clocks, if asked to), signals nothing and waits for no other launch, and nothing waits for it.
//   - Every loop ends: the reading loop by the number of chunks (at most kMaxChunks), the start delay by kDelayPolls looks at the clock.
//   - A thread keeps Depth loads of Bytes bytes in flight: the address of a load contains a zero made from the load that used its registers
//     before, so the load is not sent until that one has arrived (xe::wait does not pace loads; a data dependency does).
//   - Every load has arrived before the thread ends: all slots (and the list) go into the condition of a store that never happens (`mask` is 0).
//   - The main launches must not wait for a reader. On ONE in-order queue they do: the second launch after a reader's submission gets a plain stall, which
//     waits for every running kernel. Launches that take turns on two queues, each with an event edge on the one before, never get it (aheadkernel stall).
//     `limit` (no new loads later than that many clocks after a thread's start) bounds what a reader can cost where that is not possible.
#include "stream_ahead.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>

namespace shifter_sycl {
namespace {
namespace es = sycl::ext::intel::esimd;
volatile std::uint32_t g_zero = 0;                                      // read on the host, never written
constexpr std::uint32_t kDelayPolls = 4096, kDelayTicks = 60'000;       // both bound the start delay: under 50 us at any clock

constexpr auto L2 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<8>};

constexpr auto WRITTEN = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};

// What a launch reads: the spans, or the items a record names.
struct Source {
    StreamAhead::Span spans[StreamAhead::kSpans];
    std::uint32_t total;                                        // chunks of the spans
    StreamItems items;
    std::uint32_t each = 1, inverse = 0;        // chunks an item; ceil(2^32 / each)
};

template <int Depth, int Bytes, bool ITEMS>
void launch(sycl::queue& queue, const StreamAhead& s, const Source& source, std::uint32_t* sink) {
    const std::uint32_t threads = s.threads, delay = std::min(s.delay, kDelayTicks), limit = s.limit;
    std::uint64_t* const log = s.log;
    const std::uint64_t mask = g_zero;                          // the compiler cannot know it, so it cannot drop what depends on it
    queue.parallel_for(sycl::nd_range<1>(threads, s.group), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const std::uint32_t thread = std::uint32_t(it.get_global_id(0));
        const std::uint64_t start = es::rdtsc();
        if (delay)
            for (std::uint32_t i = 0; i < kDelayPolls && es::rdtsc() - start < delay; ++i) {}
        constexpr std::uint32_t PARTS = StreamAhead::kChunk / Bytes;       // loads a chunk
        const std::uint32_t each = source.each;
        es::simd<std::uint32_t, 64> list;
        std::uint32_t chunks = source.total;
        if constexpr (ITEMS) {
            // Past the L1: another launch wrote them, and nothing here empties this core's L1 in between.
            const std::uint32_t count = es::block_load<std::uint32_t, 1>(source.items.count, WRITTEN)[0];
            list = es::block_load<std::uint32_t, 64>(source.items.list, WRITTEN);
            // Places [skip, end) of the items' chunks. No "all > skip ? all - skip : 0": a saturating subtraction does not compile in ESIMD here.
            const std::uint32_t all = (count < 64u ? count : 64u) * each, end = source.items.skip + source.items.chunks;
            chunks = all < end ? all : end;
        }
        const std::uint32_t loads = chunks * PARTS, begin = ITEMS ? source.items.skip * PARTS : 0u;
        es::simd<std::uint64_t, Bytes / 8> slot[Depth];
#pragma unroll
        for (int f = 0; f < Depth; ++f) slot[f] = 0;
        std::uint32_t sent = 0;
        for (std::uint32_t first = begin + thread; first < loads; first += threads * Depth) {
            if (limit && es::rdtsc() - start >= limit) break;
            sent += Depth;
#pragma unroll
            for (int f = 0; f < Depth; ++f) {
                const std::uint32_t ask = first + std::uint32_t(f) * threads, load = ask < loads ? ask : first, c = load / PARTS;      // past the end: a load again
                std::uint64_t at;
                if constexpr (ITEMS) {
                    const std::uint32_t place = c;                                                // below 64 * each, at most 64 MB / kChunk: the quotient is exact
                    const std::uint32_t number = std::uint32_t((std::uint64_t(place) * source.inverse) >> 32) & 63u, item = list[number];
                    at = reinterpret_cast<std::uint64_t>(source.items.bank) + std::uint64_t(item < source.items.items ? item : 0u) * source.items.stride +
                         std::uint64_t(place - number * each) * StreamAhead::kChunk;
                } else {
                    std::uint64_t base = source.spans[0].first;
                    std::uint32_t before = 0, log2 = source.spans[0].blocks_log2, block = source.spans[0].block;
#pragma unroll
                    for (std::uint32_t k = 1; k < StreamAhead::kSpans; ++k) {
                        const bool past = c >= source.spans[k - 1].end;
                        base = past ? source.spans[k].first : base;
                        before = past ? source.spans[k - 1].end : before;
                        log2 = past ? source.spans[k].blocks_log2 : log2;
                        block = past ? source.spans[k].block : block;
                    }
                    const std::uint32_t n = c - before;
                    at = base + std::uint64_t(n & ((1u << log2) - 1u)) * block + std::uint64_t(n >> log2) * StreamAhead::kChunk;
                }
                const std::uint64_t arrived = slot[f][0];
                slot[f] = es::block_load<std::uint64_t, Bytes / 8>(reinterpret_cast<const std::uint64_t*>(at + load % PARTS * Bytes + (arrived & mask)), L2);
            }
        }
        std::uint64_t all = 0;
        if constexpr (ITEMS) all = std::uint64_t(list[0]) << 32;                  // the list too, when there was nothing to read
#pragma unroll
        for (int f = 0; f < Depth; ++f) all |= std::uint64_t(slot[f][0]);
        if (all & mask) es::block_store<std::uint32_t, 1>(sink, es::simd<std::uint32_t, 1>(1));
        if (log) {                                              // behind the branch above, which has waited for every load
            es::simd<std::uint64_t, 4> line(0);
            line[0] = start, line[1] = es::rdtsc(), line[2] = sent;
            es::block_store<std::uint64_t, 4>(log + std::size_t(thread) * 4, line);
        }
    });
}

template <bool ITEMS>
void start(sycl::queue& queue, StreamAhead s, const Source& source, std::uint32_t* sink) {
    s.group = std::clamp(s.group, 1u, 64u);
    s.threads = std::clamp((s.threads + s.group - 1) / s.group, 1u, 2048u / s.group) * s.group;
    const auto go = [&]<int Bytes>() {
        if (s.depth >= 4) launch<4, Bytes, ITEMS>(queue, s, source, sink);
        else if (s.depth >= 2) launch<2, Bytes, ITEMS>(queue, s, source, sink);
        else launch<1, Bytes, ITEMS>(queue, s, source, sink);
    };
    if (s.chunk >= 512) go.template operator()<512>();
    else go.template operator()<256>();
}
}  // namespace

void StreamAhead::add(const std::byte* first, std::uint64_t bytes) {
    const auto at = reinterpret_cast<std::uintptr_t>(first);
    const std::uint32_t have = total(), chunks = std::uint32_t(std::min<std::uint64_t>(bytes / kChunk, kMaxChunks - have));
    if (count == kSpans || !first || at % 64 || !chunks) return;
    spans[count++] = {at, have + chunks, 0, 0};
    for (std::uint32_t k = count; k < kSpans; ++k) spans[k] = spans[count - 1];
}

void StreamAhead::add_blocks(const std::byte* first, std::uint32_t blocks, std::uint32_t block, std::uint32_t each) {
    if (blocks < 2 || blocks > 1024 || (blocks & (blocks - 1)) || block % 64 || !each || each % kChunk || each > block ||
        std::uint64_t(blocks) * each > std::uint64_t(kMaxChunks - total()) * kChunk) return;
    const std::uint32_t at = count;
    add(first, std::uint64_t(blocks) * each);
    if (count == at) return;
    std::uint32_t log2 = 0;
    while (1u << log2 < blocks) ++log2;
    for (std::uint32_t k = at; k < kSpans; ++k) spans[k].blocks_log2 = log2, spans[k].block = block;
}

void stream_ahead(sycl::queue& queue, StreamAhead s, std::uint32_t* sink) {
    Source source{{}, s.total(), {}};
    std::copy(s.spans.begin(), s.spans.end(), source.spans);
    start<false>(queue, s, source, sink);
}

void stream_items_ahead(sycl::queue& queue, StreamAhead shape, const StreamItems& items, std::uint32_t* sink) {
    if (!items.bank || !items.items || items.stride < 2 * StreamAhead::kChunk || items.stride > (1u << 20) || items.stride % StreamAhead::kChunk || !items.count || !items.list) return;
    Source source{{}, 0, items};
    source.items.chunks = std::min(items.chunks, StreamAhead::kMaxChunks);
    source.each = items.stride / StreamAhead::kChunk;
    source.inverse = std::uint32_t(((std::uint64_t(1) << 32) + source.each - 1) / source.each);
    source.items.skip = std::min(items.skip, 64u * source.each);
    start<true>(queue, shape, source, sink);
}

}  // namespace shifter_sycl
