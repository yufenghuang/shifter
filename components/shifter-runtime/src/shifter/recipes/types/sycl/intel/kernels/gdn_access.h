#pragma once
// What the GDN recurrence of a verification window touches (kernel.h: KernelAccess; gdn_recurrence.cpp, gdn_rec_esimd.h).
#include "shifter/native/host/window_tree.h"
#include "access_common.h"

#include <cstddef>

namespace gdn::access {

using namespace shifter_sycl::access;
using shifter_sycl::Dispatch;
using shifter_sycl::KernelAccess;
using u32 = std::uint32_t;

struct Geometry { u32 qkHeads, valueHeads, valueWidth, tokens; float queryScale, epsilon; u32 pending; std::int32_t back; u32 tree, walk, marks, path; };

// The window's records at bindings 0-4 and 8; state 5, output 6, state with the pending rows 7. With pending rows of the previous
// window, its records `back` floats from this window's are read too (outside the bound views) and binding 7 is written.
inline bool recurrent_lazy(const Dispatch& d, KernelAccess& out) {
    const auto g = d.constants<Geometry>();
    const std::uint64_t heads = g.valueHeads, inner = heads * g.valueWidth, keys = std::uint64_t(g.qkHeads) * 128;
    out.shape = {d.groups.x * 4 * d.groups.y * d.groups.z, 1, g.walk ? 2048u : 0u, 128, false};     // one ESIMD thread a value head's four rows; the state of a tree's branch
    const auto records = [&](std::uint64_t rows, std::ptrdiff_t back) {
        const auto add = [&](int binding, std::uint64_t floats) {
            auto r = reads(d, binding, 0, rows * floats * 4);
            r.at += back * 4;
            out.ranges.push_back(r);
        };
        add(0, keys); add(1, keys); add(2, inner); add(3, heads); add(4, heads); add(8, 2 * std::uint64_t(g.qkHeads));
    };
    records(g.tokens, 0);
    out.ranges.push_back(reads(d, 5, 0, inner * 128 * 4));
    out.ranges.push_back(writes(d, 6, 0, g.tokens * inner * 4));
    const u32 pending = g.pending & 0xffffu;      // above it the forms of the state (gdn_rec_esimd.h), either within the bytes of FP32
    if (g.pending & 0x7ffffu) {
        records(shifter::window_tree::path_rows(g.path, pending), g.back);
        out.ranges.push_back(at(d, 7, 0) == at(d, 5, 0) ? updates(d, 7, 0, inner * 128 * 4) : writes(d, 7, 0, inner * 128 * 4));
    }
    return true;
}

struct IngressGeometry { u32 qkHeads, valueHeads, valueWidth, tokens; float queryScale, epsilon; };
struct NormGeometry { u32 valueHeads, valueWidth, tokens, sigmoidGate; float epsilon; };

// x = convolution channels / 128. The history moves in place, or (a pass that can be repeated) into binding 6, then as large as 2.
inline bool ingress_snap(const Dispatch& d, KernelAccess& out) {
    const auto g = d.constants<IngressGeometry>();
    const std::uint64_t T = g.tokens, qk = std::uint64_t(g.qkHeads) * 128, inner = std::uint64_t(g.valueHeads) * g.valueWidth, channels = 2 * qk + inner;
    out.shape = {d.groups.x * d.groups.y * d.groups.z, 4, 128 * 4, 128, true};
    out.ranges = {reads(d, 0, 0, T * channels * 4), weight(d, 1), writes(d, 3, 0, T * qk * 4), writes(d, 4, 0, T * qk * 4),
                  writes(d, 5, 0, T * inner * 4), writes(d, 7, 0, T * 3 * channels * 4), writes(d, 8, 0, T * 2 * g.qkHeads * 4)};
    if (d.bindings[6].range == d.bindings[2].range)
        out.ranges.insert(out.ranges.end(), {reads(d, 2, 0, 3 * channels * 4), writes(d, 6, 0, 3 * channels * 4)});
    else
        out.ranges.push_back(updates(d, 2, 0, 3 * channels * 4));
    return true;
}
inline bool controls(const Dispatch& d, KernelAccess& out) {
    const auto g = d.constants<IngressGeometry>();
    const std::uint64_t bytes = std::uint64_t(g.tokens) * g.valueHeads * 4;
    out.shape = {d.groups.x * d.groups.y * d.groups.z, 4, 0, 128, false};
    out.ranges = {reads(d, 0, 0, bytes), reads(d, 1, 0, bytes), weight(d, 6), writes(d, 7, 0, bytes), writes(d, 8, 0, bytes)};
    return true;
}
// x = heads / 4, y = rows; SIGNS: the rotation's signs at binding 4
template<bool SIGNS> bool output(const Dispatch& d, KernelAccess& out) {
    const auto g = d.constants<NormGeometry>();
    const std::uint64_t bytes = std::uint64_t(d.groups.y) * g.valueHeads * g.valueWidth * 4;
    out.shape = {d.groups.x * d.groups.y * d.groups.z, SIGNS ? 4u : 1u, SIGNS ? 512u * 4 : 0u, 128, SIGNS};
    out.ranges = {reads(d, 0, 0, bytes), reads(d, 1, 0, bytes), weight(d, 2), writes(d, 3, 0, bytes)};
    if (SIGNS) out.ranges.push_back(weight(d, 4));
    return true;
}

}  // namespace gdn::access
