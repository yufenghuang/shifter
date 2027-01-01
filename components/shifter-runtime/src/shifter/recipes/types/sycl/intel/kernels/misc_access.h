#pragma once
// What the drafter's taps and history snapshots and the argmax launches touch (kernel.h: KernelAccess; dflash_mtp.cpp, argmax_rows.cpp).
#include "access_common.h"

namespace misc::access {

using namespace shifter_sycl::access;
using shifter_sycl::Dispatch;
using shifter_sycl::KernelAccess;
using u32 = std::uint32_t;

struct TapArgs { u32 tokens, tap, flags, base, positions[8]; };
struct MtpGeometry { u32 width, rows, streams; float epsilon; u32 rowStride, roundInput, snapshotStride, reserved; };
struct ArgmaxGeometry { u32 rows, vocab, chunks; };

inline void shaped(KernelAccess& out, const Dispatch& d, u32 threads, u32 slm, bool barrier) {
    out.shape = {d.groups.x * d.groups.y * d.groups.z, threads, slm, 128, barrier};
}

// the ring's places come from a table on the card: the whole ring of this tap
inline bool tap_record(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<TapArgs>();
    constexpr std::uint64_t kRing = 4096ull * 2048 * 2;
    shaped(out, d, 8, 0, false);
    out.ranges = {reads(d, 0, 0, std::uint64_t(a.tokens) * 2048 * 4), writes(d, 1, a.tap * kRing, kRing), reads(d, 2, 0, d.bindings[2].range)};
    return true;
}
inline bool history_snapshots(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<MtpGeometry>();
    shaped(out, d, 4, 0, false);
    out.ranges = {reads(d, 0, 0, std::uint64_t(a.streams) * a.width * 4), reads(d, 1, 0, std::uint64_t(a.rows) * a.width * 4)};
    for (u32 n = 0; n < a.rows; ++n) out.ranges.push_back(writes(d, 2, std::uint64_t(n) * a.snapshotStride * 4, std::uint64_t(a.streams) * a.width * 4));
    return true;
}
// x = chunks, y = rows
inline bool argmax_partial(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<ArgmaxGeometry>();
    const std::uint64_t rows = d.groups.y;
    shaped(out, d, 8, 256 * 8, true);
    out.ranges = {reads(d, 0, 0, rows * a.vocab * 4), writes(d, 1, 0, rows * a.chunks * 4), writes(d, 2, 0, rows * a.chunks * 4)};
    return true;
}
// x = rows
inline bool argmax_final(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<ArgmaxGeometry>();
    const std::uint64_t rows = d.groups.x;
    shaped(out, d, 8, 256 * 8, true);
    out.ranges = {reads(d, 1, 0, rows * a.chunks * 4), reads(d, 2, 0, rows * a.chunks * 4), writes(d, 3, 0, rows * 4)};
    return true;
}

}  // namespace misc::access
