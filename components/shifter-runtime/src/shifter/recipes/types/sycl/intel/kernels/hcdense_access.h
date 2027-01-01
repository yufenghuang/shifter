#pragma once
// What the HyperConnection, projection and PLE launches of a verification pass touch (kernel.h: KernelAccess). The layouts are those
// of the kernels (hcdense_hcf.cpp, hcdense_hcf_xmx.cpp, hcdense_hc.cpp, hcdense_proj.cpp, hcdense_xmx.cpp, hcdense_ple.cpp).
#include "access_common.h"

#include <algorithm>

namespace hcd::access {

using namespace shifter_sycl::access;
using shifter_sycl::Dispatch;
using shifter_sycl::KernelAccess;
using u32 = std::uint32_t;
constexpr u32 HC_W = 2048, HC_S = 4, HC_K = 8192, HC_RANK = 256;

struct PrologueArgs { u32 tokens, flags; float epsilon; u32 carriers; };
struct ProjectArgs { u32 tokens, downRowOffset, injRowOffset, consistent; };
struct UpMixArgs { u32 tokens, rowOffset, consistent; };
struct StreamGeometry { u32 width, streams, rankWidth, tokens, hasUpdate; float epsilon; };
struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows;
    u32 outputStride, outputOffset, codeLayout;
};
struct PleGeometry { u32 width, streams, tokens, taps, dilation; float epsilon; };
struct RowGeometry { u32 width, rowBytes, rows, copies; };

inline u32 groups_of(const Dispatch& d) { return d.groups.x * d.groups.y * d.groups.z; }
inline void shaped(KernelAccess& out, const Dispatch& d, u32 threads, u32 slm, u32 registers = 128, bool barrier = true) {
    out.shape = {groups_of(d), threads, slm, registers, barrier};
}

// x = 4 streams + weight carriers, y = rows. The carriers' sink (binding 11) is written only if their data had one value in 2^32.
inline bool prologue_wide(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<PrologueArgs>();
    const std::uint64_t rows = d.groups.y, words = rows * HC_S * HC_W;
    shaped(out, d, 16, (HC_W + 128 + 2 * 2048) * 4);
    out.ranges = {updates(d, 0, 0, words * 4), reads(d, 2, 0, rows * HC_S * 4), weight(d, 3), writes(d, 4, 0, words * 4), writes(d, 5, 0, words * 2)};
    if (a.flags & 1u) out.ranges.push_back(reads(d, 1, 0, rows * HC_W * 4));
    if (!(a.flags & 4u)) {
        out.ranges.push_back(weight(d, 7));
        if (!(a.flags & 2u)) out.ranges.insert(out.ranges.end(), {weight(d, 8), writes(d, 6, 0, words * 2)});
    }
    for (int b : {9, 10})
        if (d.bindings[b].base && d.bindings[b].range) out.ranges.push_back(weight(d, b));
    return true;
}

// x = 16 rank groups + the injection rows; 64 threads a group for up to 8 rows
inline bool project(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<ProjectArgs>();
    const std::uint64_t rows = a.tokens;
    shaped(out, d, 64, 64 * 512);
    out.ranges = {weight(d, 0), weight(d, 1), weight(d, 2), weight(d, 3), reads(d, 4, 0, rows * HC_K * 2), reads(d, 5, 0, rows * HC_K * 2),
                  writes(d, 6, 0, rows * HC_RANK * 4), writes(d, 7, 0, rows * HC_S * 4)};
    if (d.bindings[9].base && d.bindings[9].range) out.ranges.push_back(weight(d, 9));     // the up-mix's weights, asked for ahead
    return true;
}

// x = 2,048 / 16 columns, 4 threads (the streams)
inline bool up_mix(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<UpMixArgs>();
    const std::uint64_t rows = a.tokens;
    shaped(out, d, HC_S, HC_RANK / 16 * 256 + HC_S * 512);
    out.ranges = {weight(d, 0), weight(d, 1), reads(d, 2, 0, rows * HC_RANK * 4), reads(d, 3, 0, rows * HC_S * HC_W * 4), writes(d, 4, 0, rows * HC_W * 4)};
    return true;
}

inline bool norm(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<StreamGeometry>();
    const std::uint64_t rows = d.groups.y, words = rows * a.streams * a.width;
    shaped(out, d, 4, 128 * 4);
    out.ranges = {updates(d, 0, 0, words * 4), weight(d, 3), writes(d, 4, 0, words * 4)};
    if (a.hasUpdate) out.ranges.insert(out.ranges.end(), {reads(d, 1, 0, rows * a.width * 4), reads(d, 2, 0, rows * a.streams * 4)});
    return true;
}
inline bool apply(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<StreamGeometry>();
    const std::uint64_t rows = d.groups.y;
    shaped(out, d, 4, 0, 128, false);
    out.ranges = {updates(d, 0, 0, rows * a.streams * a.width * 4), reads(d, 1, 0, rows * a.width * 4), reads(d, 2, 0, rows * a.streams * 4)};
    return true;
}
inline bool activate(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<StreamGeometry>();
    shaped(out, d, 4, 0, 128, false);
    out.ranges = {updates(d, 5, 0, std::uint64_t(a.tokens) * a.rankWidth * 4)};
    return true;
}
inline bool mix(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<StreamGeometry>();
    const std::uint64_t words = std::uint64_t(a.tokens) * a.width;
    shaped(out, d, 4, 0, 128, false);
    out.ranges = {reads(d, 4, 0, words * a.streams * 4), reads(d, 6, 0, words * a.streams * 4), writes(d, 7, 0, words * 4)};
    return true;
}

// x = columns / 512, y = rows: signs and a 512-point Hadamard
inline bool prepare_h512(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<Projection>();
    const std::uint64_t bytes = std::uint64_t(d.groups.y) * a.columns * 4;
    shaped(out, d, 8, 512 * 4);
    out.ranges = {weight(d, 2), reads(d, 3, 0, bytes), writes(d, 4, 0, bytes)};
    return true;
}

// The dense XMX projections: x = 16 output rows a group, one row of the grid for all tokens (at most 32).
template<int BITS> bool dense(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<Projection>();
    const std::uint64_t rows = a.tokens, input = rows * a.columns * 4;
    shaped(out, d, 16, ((a.tokens + 7) / 8) * 16 * 512);
    const int activations = BITS == 16 || (BITS == 9 && !a.usesSigns) ? 3 : 4;
    out.ranges = {weight(d, 0), reads(d, activations, 0, input)};
    if (BITS != 16) out.ranges.push_back(weight(d, 1));
    // a dispatch of at most 32 control rows runs as dense_xmx.h control_row, which takes the source without signs
    if (BITS == 8 && a.rows <= 32 && !a.usesSigns) out.ranges.push_back(reads(d, 3, 0, input));
    if (a.mappedRows == 1) out.ranges.push_back(reads(d, 8, 0, std::uint64_t(a.rows) * 4));
    const std::uint64_t stride = a.outputStride ? a.outputStride : a.rows;
    for (std::uint64_t t = 0; t < rows; ++t) out.ranges.push_back(writes(d, 5, (t * stride + a.outputOffset) * 4, std::uint64_t(a.rows) * 4));
    // SQ6 converts the activations once into tiles first
    if (BITS == 6 && d.bindings[6].base && a.tokens <= 32 && d.bindings[6].range >= (rows + 7) / 8 * 8 * a.columns * 2)
        out.ranges.push_back(updates(d, 6, 0, (rows + 7) / 8 * 8 * std::uint64_t(a.columns) * 2));
    return true;
}

// x = 4 output rows a group, y = rows of the pass (with a slot table: 8 a slot)
inline bool narrow_b8(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<Projection>();
    const std::uint64_t rows = d.groups.y;
    const std::uint64_t inputs = a.mappedRows == 2 || a.mappedRows == 4 ? (rows + 7) / 8 : rows;
    shaped(out, d, 4, 0, 128, false);
    out.ranges = {weight(d, 0), weight(d, 1), reads(d, a.usesSigns ? 4 : 3, 0, inputs * a.columns * 4)};
    if (a.mappedRows) out.ranges.push_back(reads(d, 8, 0, d.bindings[8].range));
    const std::uint64_t stride = a.outputStride ? a.outputStride : a.rows;
    for (std::uint64_t t = 0; t < rows; ++t) out.ranges.push_back(writes(d, 5, (t * stride + a.outputOffset) * 4, std::uint64_t(a.rows) * 4));
    return true;
}

// the wave32 projections (also over lane banks) take the narrow kernel's rows and write the same places; SQ books at 6 and 7
inline bool wave32(const Dispatch& d, KernelAccess& out) {
    narrow_b8(d, out);
    const auto a = d.constants<Projection>();      // the SQ6 head copies its row into local memory
    if (a.bits == 6 && a.columns == 2048 && a.usesSigns) out.shape.slm = 4 * 416 * 4, out.shape.barrier = true;
    for (int b : {6, 7})
        if (d.bindings[b].base && d.bindings[b].range) out.ranges.push_back(weight(d, b));
    return true;
}

// x = streams, y = rows
inline bool ple_prepare(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<PleGeometry>();
    const std::uint64_t rows = d.groups.y, words = rows * a.streams * a.width;
    shaped(out, d, 4, 128 * 8);
    out.ranges = {reads(d, 0, 0, words * 4), reads(d, 1, 0, words * 4), reads(d, 2, 0, rows * a.width * 4), weight(d, 3), weight(d, 4), weight(d, 5),
                  writes(d, 6, 0, words * 4), writes(d, 7, 0, words * 4)};
    return true;
}
// The history moves in place, or (a pass that can be repeated) into binding 3, then as large as binding 8.
inline bool ple_convolve(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<PleGeometry>();
    const std::uint64_t channels = std::uint64_t(a.width) * a.streams, words = (a.tokens & 0xffffu) * channels, depth = std::uint64_t(a.taps - 1) * a.dilation;
    shaped(out, d, 4, 0, 128, false);
    out.ranges = {updates(d, 0, 0, words * 4), weight(d, 1), reads(d, 6, 0, words * 4), reads(d, 7, 0, words * 4)};
    if (d.bindings[3].range == d.bindings[8].range)
        out.ranges.insert(out.ranges.end(), {reads(d, 8, 0, depth * channels * 4), writes(d, 3, 0, depth * channels * 4)});
    else
        out.ranges.push_back(updates(d, 8, 0, depth * channels * 4));
    return true;
}

// the token rows of the step, decoded to fp32
inline bool rows_decode(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<RowGeometry>();
    shaped(out, d, 4, 0, 128, false);
    out.ranges = {reads(d, 0, 0, std::uint64_t(a.rows) * a.rowBytes), reads(d, 1, 0, std::uint64_t(a.rows) * 4),
                  writes(d, 2, 0, std::uint64_t(a.rows) * a.copies * a.width * 4)};
    return true;
}

}  // namespace hcd::access
