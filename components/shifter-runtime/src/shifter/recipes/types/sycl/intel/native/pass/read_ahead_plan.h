#pragma once
// Which weights of coming launches a paced reader loads into the L2, beside which launch, how many bytes and in what shape. Computed from the
// descriptions in work.h alone (no kernel names, no model, no SYCL), once for a sequence of launches.
#include "../core/work.h"

#include <functional>
#include <string>

namespace shifter_sycl::native {

// Measured on the B70 (notes-chain-pace.md, notes-readahead.md, notes-chain-gdnrun.md). MB = 1e6 bytes.
struct AheadLimits {
    std::uint32_t cores = 32, core_threads = 64, core_slm = 128 << 10;
    float mb_us = 0.545f;                    // what the memory gives to all launches together
    float start_us = 1.0f;                   // from the launch in front to the reader's first data
    float latency_us = 0.7f;                 // of a load under traffic: a launch moving x MB/us has x * latency_us in flight
    float bound = 0.85f;                     // a launch whose own traffic takes a larger part of its time has no room for a reader
    std::uint64_t l2_bytes = 16'000'000;     // read again after at most this much other traffic: still there
    std::uint32_t flight = 448 << 10, flight_signals = 272 << 10;   // bytes in flight, all launches together, when the reader shares cores; beside a launch that signals
    std::uint64_t least_bytes = 256 << 10;   // a span below this is not worth its place
    float least_us = 1.0f;                   // nor a reader with a smaller estimate
    float launch_us = 0.1f;                  // one more launch
    float slow_us_mb = 1.1f;                 // for low_us: what the launches beside it lose for a MB read (ingress at 4 rows)
    float ticks_us = 2800;
    float limit_us = 25.0f;                  // a reader sends nothing later than this after its start
    std::function<bool(std::uint32_t behind, std::uint32_t threads, std::uint32_t group)> allowed{};   // may a reader of this size start beside that launch? empty: any
};

struct AheadSpan {
    const std::byte* at;
    std::uint64_t bytes;                     // in all; bytes / blocks of every block
    std::uint32_t blocks, block_bytes;       // 0, 0: in a row
    std::uint32_t consumer;                  // the launch it is for
    std::uint32_t site = 0;                  // name_ahead_sites
};

struct AheadRead {
    std::uint32_t behind = 0, until = 0;     // submitted right behind launch `behind`; meant to be over when launch `until` begins
    std::uint32_t threads = 0, group = 1, chunk = 256;      // group 64: whole cores of its own; 1: spread. One load in flight a thread
    std::uint32_t limit = 0;                 // clocks from a thread's start after which it sends nothing more; never 0
    std::vector<AheadSpan> spans;            // in the order of need, at most 6
    // ESTIMATES. high: the launches beside it lose nothing. low: they lose slow_us_mb, and a consumer gains in proportion to its warm share.
    float high_us = 0, low_us = 0;
    std::uint64_t bytes() const { std::uint64_t n = 0; for (const auto& s : spans) n += s.bytes; return n; }
};

// Left alone: weights that are not resident or named by a launch, what a launch asks for early itself (early_bytes), launches without both times.
std::vector<AheadRead> plan_read_ahead(const std::vector<Work>& launches, const AheadLimits& limits = {});

// Switches. A site is all spans with the same carrier and the same consumer (by Work::name), in order of first use; sets AheadSpan::site.
struct AheadSite { std::string name; std::uint32_t spans = 0; std::uint64_t bytes = 0; };
std::vector<AheadSite> name_ahead_sites(std::vector<AheadRead>& plan, const std::vector<Work>& launches);
// Takes the spans of the sites in `off` out ("0,3-5"; "": none, "all"), and readers that are left with none. What remains keeps its place, shape and
// limit, so two runs differ by the sites only. Throws std::invalid_argument on anything else.
void leave_out_sites(std::vector<AheadRead>& plan, std::size_t sites, const std::string& off);

}  // namespace shifter_sycl::native
