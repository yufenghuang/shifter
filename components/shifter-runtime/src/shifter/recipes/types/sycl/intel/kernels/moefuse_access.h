#pragma once
// What the expert launches of a half layer touch (kernel.h: KernelAccess), for one to eight rows: router, gate/up with the shared
// expert, rotation, down/join. Bindings: 0 1 2 the gate, up and down banks, 3 the shared expert, 4 aux, 5 the router's plane,
// 6 the hidden rows, 7 the experts' scratch, 8 the result. Scratch offsets are words (moefuse_common.h). Registered beside the
// kernels; native/pass/experts.cpp takes the same functions.
#include "access_common.h"
#include "moefuse_common.h"

namespace moefuse::access {

using namespace shifter_sycl::access;
using shifter_sycl::Dispatch;
using shifter_sycl::KernelAccess;

constexpr std::uint64_t kRecordWords = 332;                     // selectors, coefficients, counts, jobs, masks, routes (REC_*)
constexpr std::uint64_t kRouterRows = 257, kXrKind = 16384;     // words of one kind of rotated input (8 rows)

inline std::uint32_t rows_of(const Dispatch& d) { return d.constants<Args>().tokens; }
inline bool fits(const Dispatch& d) { return rows_of(d) >= 1 && rows_of(d) <= 8; }
inline std::uint64_t record(const Dispatch& d) { return std::uint64_t(d.constants<Args>().routeBase) * 4; }
inline std::uint32_t groups_of(const Dispatch& d) { return d.groups.x * d.groups.y * d.groups.z; }

// two submissions: the logits (ESIMD) and the rotation of the input with the selection; with a link one, whose shape LinkUse says and which counts its arrivals in the record
inline bool router(const Dispatch& d, KernelAccess& out) {
    if (!fits(d)) return false;
    const std::uint64_t T = rows_of(d);
    out.shape = {groups_of(d), 16, 18432, 128};
    out.ranges = {weight(d, 4), weight(d, 5), reads(d, 6, 0, T * D * 4), writes(d, 7, record(d), kRecordWords * 4),
                  updates(d, 7, SCR_LOGITS * 4, T * kRouterRows * 4)};
    for (std::uint64_t kind = 0; kind < 3; ++kind) out.ranges.push_back(writes(d, 7, (SCR_XR + kind * kXrKind) * 4, T * D * 4));
    out.ranges.push_back(writes(d, 7, (SCR_XR + 3 * kXrKind) * 4, T * D / 2 * 4));      // the routed input as f16 pairs
    return true;
}

// the split XMX kernel over row-major or lane banks; GB: the routed format
template<int GB> bool gate_up_split(const Dispatch& d, KernelAccess& out) {
    if (!fits(d)) return false;
    const std::uint64_t T = rows_of(d);
    out.shape = {groups_of(d), 8, 16384, GB > 5 && GB < 12 ? 256u : 128u};
    out.ranges = {bank(d, 0), bank(d, 1), weight(d, 3), weight(d, 4), reads(d, 7, record(d), kRecordWords * 4),
                  reads(d, 7, (SCR_XR + kXrKind) * 4, T * D * 4), reads(d, 7, (SCR_XR + 2 * kXrKind) * 4, T * D * 4),
                  reads(d, 7, (SCR_XR + 3 * kXrKind) * 4, T * D / 2 * 4), writes(d, 7, SCR_ACT * 4, T * 9 * FF * 4)};
    return true;
}

inline bool rotate_gate_output(const Dispatch& d, KernelAccess& out) {
    if (!fits(d)) return false;
    const std::uint64_t pairs = std::uint64_t(rows_of(d)) * 9;
    out.shape = {groups_of(d), 4, 16384, 128};
    out.ranges = {weight(d, 4), reads(d, 7, SCR_ACT * 4, pairs * FF * 4), writes(d, 7, SCR_ACTR * 4, pairs * FF / 2 * 4)};
    return true;
}

// down projection and join: `xmx` as moefuse_down_xmx.cpp launches it (128 blocks whatever the grid says)
inline bool down_join(const Dispatch& d, bool xmx, KernelAccess& out) {
    if (!fits(d)) return false;
    const std::uint64_t T = rows_of(d), pairs = T * 9;
    out.shape = xmx ? shifter_sycl::native::Shape{128, T == 1 ? 9u : 8u, 9 * 8 * 16 * 4, 256}
                    : shifter_sycl::native::Shape{groups_of(d), 8, 9 * 16 * 4, 128};
    out.ranges = {bank(d, 2), weight(d, 3), weight(d, 4), reads(d, 7, record(d), kRecordWords * 4),
                  reads(d, 7, SCR_ACTR * 4, pairs * FF / 2 * 4), writes(d, 8, 0, T * D * 4)};
    return true;
}

}  // namespace moefuse::access
