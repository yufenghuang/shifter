#pragma once
// What the attention launches of a verification pass touch (kernel.h: KernelAccess): query/key preparation, K/V append, the split
// scorers and their combine, the QSA index rows. The layouts are those of the kernels (attn_prepare.cpp, attn_sparse.cpp,
// attn_split.cpp, attn_qsa.cpp). Where the place of a write comes from a page table on the card, the whole cache is declared.
#include "access_common.h"

namespace attn::access {

using namespace shifter_sycl::access;
using shifter_sycl::Dispatch;
using shifter_sycl::KernelAccess;
using u32 = std::uint32_t;

struct PrepareGeometry { u32 heads, kvHeads, frontier, rotary; float theta, epsilon; };
struct SplitGeometry { u32 heads, kvHeads, tokens, frontier, shortlistStride, shortlistCapacity, chunk, splits; };
struct AttentionGeometry { u32 heads, kvHeads, tokens, frontier, shortlistStride, shortlistCapacity; };
struct IndexPrepare { u32 rows, frontier, ringRows, rotary; float theta, epsilon; };
struct IndexCommit { u32 firstBlock, blockCount, ringRows, ratio, rotary; float theta, epsilon; };

inline std::uint32_t groups_of(const Dispatch& d) { return d.groups.x * d.groups.y * d.groups.z; }
inline void shaped(KernelAccess& out, const Dispatch& d, std::uint32_t threads, std::uint32_t slm) { out.shape = {groups_of(d), threads, slm, 128}; }

// x = heads + kvHeads, y = rows. SLOTS: positions from the slot table; APPEND: folds the K/V append; QCODES: query codes.
template<bool SLOTS, bool APPEND, bool QCODES, bool AXES = false> bool prepare(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<PrepareGeometry>();
    const std::uint64_t rows = d.groups.y, q = rows * a.heads, kv = rows * a.kvHeads;
    shaped(out, d, 8, (256 + 4 * 512 + 16 + 3 * 256 + 8) * 4);
    out.ranges = {reads(d, 0, 0, q * 512 * 4), reads(d, 1, 0, kv * 256 * 4), weight(d, 2), weight(d, 3), writes(d, 4, 0, q * 256 * 4),
                  writes(d, 6, 0, q * 256 * 4)};
    if (SLOTS || AXES) out.ranges.push_back(reads(d, 8, 0, d.bindings[8].range));
    if (APPEND) {
        out.ranges.push_back(reads(d, 7, 0, kv * 256 * 4));
        out.ranges.push_back(updates(d, 9, 0, d.bindings[9].range));
        out.ranges.push_back(reads(d, 10, 0, d.bindings[10].range));
    } else {
        out.ranges.push_back(writes(d, 5, 0, kv * 256 * 4));
    }
    return true;
}

// x = kvHeads, y = rows: K and V of the rows behind `frontier`, at the pages of the page table
template<bool PAIR> bool append(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<AttentionGeometry>();
    const std::uint64_t rows = d.groups.y, kv = rows * a.kvHeads;
    shaped(out, d, 1, 0);
    out.shape.barrier = false;
    out.ranges = {reads(d, 1, 0, kv * 256 * 4), reads(d, 2, 0, kv * 256 * 4), updates(d, 3, 0, d.bindings[3].range), reads(d, 4, 0, d.bindings[4].range)};
    if (PAIR) out.ranges.push_back(updates(d, 8, 0, d.bindings[8].range));
    return true;
}

// x = splits, y = kvHeads, z = rows
inline bool split(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<SplitGeometry>();
    const std::uint64_t heads = std::uint64_t(d.groups.z) * a.heads, words = heads * 256;
    shaped(out, d, 8, (32 * 68 + 32 * 64 + 32 + 32 + 8 * 64 + 32 * 8 + 8 + 8 + 8 * 256) * 4);
    out.ranges = {reads(d, 0, 0, words * 4), reads(d, 3, 0, d.bindings[3].range), reads(d, 4, 0, d.bindings[4].range), reads(d, 8, 0, d.bindings[8].range)};
    if (a.shortlistStride) out.ranges.push_back(reads(d, 5, 0, d.bindings[5].range));
    if (a.splits == 1) {
        out.ranges.push_back(reads(d, 6, 0, words * 4));
        out.ranges.push_back(writes(d, 7, 0, words * 4));
    } else {
        out.ranges.push_back(writes(d, 1, 0, heads * a.splits * 260 * 4));
    }
    return true;
}

// x = heads, y = rows
inline bool combine(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<SplitGeometry>();
    const std::uint64_t heads = std::uint64_t(d.groups.y) * a.heads, words = heads * 256;
    shaped(out, d, 8, 8 * 256 * 4);
    out.ranges = {reads(d, 1, 0, heads * a.splits * 260 * 4), reads(d, 6, 0, words * 4), writes(d, 7, 0, words * 4), reads(d, 8, 0, d.bindings[8].range)};
    return true;
}

// x = 4 heads + the raw keys (x = 1: the raw keys only), y = rows
template<bool AXES> bool index_rows(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<IndexPrepare>();
    const std::uint32_t rows = d.groups.y;
    if (!a.ringRows) return false;
    shaped(out, d, 4, 128 * 4);
    out.ranges = {reads(d, 0, 0, std::uint64_t(rows) * 640 * 4)};
    if (d.groups.x != 1) {
        out.ranges.push_back(weight(d, 1));
        out.ranges.push_back(writes(d, 3, 0, std::uint64_t(rows) * 1024));
        out.ranges.push_back(writes(d, 4, 0, std::uint64_t(rows) * 4));
    }
    for (std::uint32_t t = 0; t < rows; ++t) out.ranges.push_back(writes(d, 2, std::uint64_t((a.frontier + t) % a.ringRows) * 256, 256));
    if (AXES) out.ranges.push_back(reads(d, 8, 0, d.bindings[8].range));
    return true;
}

// x = blocks: the pooled, normalized and rotated key of `ratio` rows of the ring
template<bool AXES> bool commit(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<IndexCommit>();
    if (!a.ringRows || !a.blockCount) return false;
    const std::uint32_t blocks = std::min(a.blockCount, d.groups.x);
    shaped(out, d, 4, (128 + 4 + 1) * 4);
    out.ranges = {weight(d, 1), writes(d, 2, std::uint64_t(a.firstBlock) * 128, std::uint64_t(blocks) * 128),
                  updates(d, 3, std::uint64_t(a.firstBlock / 2) * 4, std::uint64_t((a.firstBlock + blocks - 1) / 2 - a.firstBlock / 2 + 1) * 4)};
    const std::uint64_t first = std::uint64_t(a.firstBlock) * a.ratio, count = std::uint64_t(blocks) * a.ratio;
    if (count >= a.ringRows) out.ranges.push_back(reads(d, 0, 0, std::uint64_t(a.ringRows) * 256));
    else {
        const std::uint64_t at = first % a.ringRows, head = std::min<std::uint64_t>(count, a.ringRows - at);
        out.ranges.push_back(reads(d, 0, at * 256, head * 256));
        if (count > head) out.ranges.push_back(reads(d, 0, 0, (count - head) * 256));
    }
    if (AXES) out.ranges.push_back(reads(d, 8, 0, d.bindings[8].range));
    return true;
}

struct IndexSelection { u32 rows, scoreStride, blocks, ratio, budget, blockLimit; };

inline bool pack_queries(const Dispatch& d, KernelAccess& out) {
    const std::uint64_t heads = d.constants<u32>();
    shaped(out, d, 4, 0);
    out.shape.barrier = false;
    out.ranges = {reads(d, 0, 0, heads * 256), writes(d, 1, 0, heads * 128), writes(d, 2, 0, heads * 12)};
    return true;
}
// scoreQsa and its tiled form: block scores of rows of queries against the whole key index
template<bool TILES> bool score(const Dispatch& d, KernelAccess& out) {
    shaped(out, d, TILES ? 8 : 4, TILES ? 16 * 4 * 32 * 4 : 0);
    out.shape.barrier = TILES;
    out.ranges = {reads(d, 0, 0, d.bindings[0].range), reads(d, 1, 0, d.bindings[1].range), reads(d, 2, 0, d.bindings[2].range),
                  reads(d, 3, 0, d.bindings[3].range), writes(d, 4, 0, d.bindings[4].range)};
    return true;
}
inline bool select_blocks(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<IndexSelection>();
    shaped(out, d, 8, (256 + 2 + 2 * 256 + 2 * 512) * 4);
    out.ranges = {reads(d, 0, 0, d.bindings[0].range), reads(d, 1, 0, d.bindings[1].range),
                  writes(d, 2, 0, std::uint64_t(a.rows) * (a.budget + a.ratio) * 4)};
    return true;
}
inline bool select_rank(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<IndexSelection>();
    shaped(out, d, 4, 0);
    out.shape.barrier = false;
    out.ranges = {reads(d, 0, 0, d.bindings[0].range), reads(d, 1, 0, d.bindings[1].range), writes(d, 2, 0, std::uint64_t(a.budget + a.ratio) * 4)};
    return true;
}
inline bool attention_packed(const Dispatch& d, KernelAccess& out) {
    const auto a = d.constants<AttentionGeometry>();
    shaped(out, d, 4, (4 * 256 + 8) * 4);
    out.ranges = {reads(d, 0, 0, d.bindings[0].range), reads(d, 3, 0, d.bindings[3].range), reads(d, 4, 0, d.bindings[4].range),
                  reads(d, 6, 0, d.bindings[6].range), writes(d, 7, 0, d.bindings[7].range)};
    if (a.shortlistStride) out.ranges.push_back(reads(d, 5, 0, d.bindings[5].range));
    return true;
}

}  // namespace attn::access
