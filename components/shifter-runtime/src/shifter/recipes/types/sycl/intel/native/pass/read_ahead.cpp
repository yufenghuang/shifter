#include "read_ahead.h"

#include "../../kernels/stream_ahead.h"

namespace shifter_sycl::native {
namespace {
struct Read { StreamAhead what; std::uint32_t* sink; };
void read(sycl::queue& q, const Read& a, const Link*) { stream_ahead(q, a.what, a.sink); }
}  // namespace

std::size_t ahead_log_words(const std::vector<AheadRead>& plan) {
    std::size_t n = 0;
    for (const auto& p : plan) n += std::size_t(p.threads) * 4;
    return n;
}

std::vector<AheadLaunch> read_ahead_launches(const std::vector<AheadRead>& plan, std::uint32_t* sink, std::uint64_t* log) {
    std::vector<AheadLaunch> out;
    std::size_t words = 0;
    for (const auto& p : plan) {
        StreamAhead s;
        s.threads = p.threads, s.group = p.group, s.chunk = p.chunk, s.depth = 1, s.limit = p.limit;
        std::vector<Range> ranges;
        for (const auto& span : p.spans) {
            if (span.blocks) s.add_blocks(span.at, span.blocks, span.block_bytes, std::uint32_t(span.bytes / span.blocks));
            else s.add(span.at, span.bytes);
            ranges.push_back(weights(span.at, span.blocks ? std::uint64_t(span.blocks - 1) * span.block_bytes + span.bytes / span.blocks : span.bytes, span.blocks, span.block_bytes));
        }
        if (!s.count) continue;
        if (log) s.log = log + words;
        Launch l = make<read>({s, sink});
        l.name = "read_ahead";
        l.shape = {p.threads / p.group, p.group, 0, 128, false};
        l.ranges = std::move(ranges);
        if (log) l.ranges.push_back(writes(s.log, std::uint64_t(p.threads) * 4));
        out.push_back({p.behind, std::move(l), words});
        words += std::size_t(p.threads) * 4;
    }
    return out;
}
}  // namespace shifter_sycl::native
