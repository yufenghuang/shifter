// attn_split: attn_split (shuffle query prologue, LDS_SPLIT=0), attn_split_qcodes (-DQCODES=1
// LDS_ATTN=0: reads the codes of prepare_append_qcodes) and attn_combine (LDS_ATTN=1, the default build). Wave32, 256 threads.
#include "attn_common.h"
#include "attn_access.h"
#include "../native/pass/linked.h"

#include <stdexcept>

using namespace attn;

namespace {

struct SplitGeometry {
    u32 heads, kvHeads, tokens, frontier, shortlistStride, shortlistCapacity, chunk, splits;
    u32 tree, start;            // the window as a draft tree (window_tree.h), and the position of its first row; 0: a line; kInTable: both follow the `tokens` rows of the table
};

constexpr u32 T = 32, KP = 68, VP = 64, REC = 260;

// In a window that is a draft tree a row sees the text in front of the window, its ancestors and itself. Keys and values lie at the places of the rows, so a
// position inside the window means the ancestor at that depth: `path` names them, `start` is where the window begins (never reached for a line).
struct RowInfo {
    u32 position, start, path, cacheBase, pageBase, listBase;
    bool dense;
    u32 count;
};

template<bool TREE = true> inline RowInfo row_info(const u32* slotTable, const SplitGeometry& args, u32 row) {
    RowInfo r;
    r.position = slotTable[row * 4 + 0];
    r.start = 0xffffffffu, r.path = 0;
    if constexpr (TREE) {
        r.start = args.tree ? args.start : 0xffffffffu;
        if (args.tree == shifter::window_tree::kInTable) {
            r.start = slotTable[(args.tokens + row) * 4 + 1];
            r.path = slotTable[(args.tokens + row) * 4 + 2];
        } else r.path = shifter::window_tree::path(args.tree, row);
    }
    r.cacheBase = slotTable[row * 4 + 1];
    r.pageBase = slotTable[row * 4 + 2];
    const u32 list = slotTable[row * 4 + 3];
    r.dense = args.shortlistStride == 0 || list == 0xffffffffu;
    r.count = r.dense ? r.position + 1 : args.shortlistCapacity;
    r.listBase = list;
    return r;
}

struct TileRegs {
    sycl::uint4 k0, k1, v0, v1;
    u32 s0, s1, ok0, ok1;
};

template<bool TREE = true> inline TileRegs fetch_tile(const u32* cache, const u32* pages, const u32* shortlist, const SplitGeometry& args, u32 first, u32 end,
                           u32 c, u32 r0, const RowInfo& row, u32 kv) {
    TileRegs r;
    const u32 e0 = first + r0, e1 = first + r0 + 16;
    const u32 i0 = sycl::min(e0, end - 1), i1 = sycl::min(e1, end - 1);
    u32 t0 = row.dense ? i0 : shortlist[row.listBase + i0];
    u32 t1 = row.dense ? i1 : shortlist[row.listBase + i1];
    const bool ok0 = e0 < end && t0 <= row.position;
    const bool ok1 = e1 < end && t1 <= row.position;
    if constexpr (!TREE) { t0 = ok0 ? t0 : 0u; t1 = ok1 ? t1 : 0u; }
    else {
    t0 = ok0 ? t0 >= row.start ? row.start + ((row.path >> (4u * ((t0 - row.start) & 7u))) & 15u) : t0 : 0u;
    t1 = ok1 ? t1 >= row.start ? row.start + ((row.path >> (4u * ((t1 - row.start) & 7u))) & 15u) : t1 : 0u;
    }
    const u32 b0 = row.cacheBase + ((pages[row.pageBase + (t0 >> 6)] * 64u + (t0 & 63u)) * args.kvHeads + kv) * 129u;
    const u32 b1 = row.cacheBase + ((pages[row.pageBase + (t1 >> 6)] * 64u + (t1 & 63u)) * args.kvHeads + kv) * 129u;
    const u32 a0 = b0 + 4 * c, a1 = b1 + 4 * c;
    r.k0 = {cache[a0], cache[a0 + 1], cache[a0 + 2], cache[a0 + 3]};
    r.k1 = {cache[a1], cache[a1 + 1], cache[a1 + 2], cache[a1 + 3]};
    r.v0 = {cache[a0 + 64], cache[a0 + 65], cache[a0 + 66], cache[a0 + 67]};
    r.v1 = {cache[a1 + 64], cache[a1 + 65], cache[a1 + 66], cache[a1 + 67]};
    r.s0 = cache[b0 + 128];
    r.s1 = cache[b1 + 128];
    r.ok0 = ok0 ? 1u : 0u;
    r.ok1 = ok1 ? 1u : 0u;
    return r;
}

// Rule 7: no load is in flight at a thread's end. A way out reads everything the thread has loaded (the arguments and the slot's record
// among it) and puts the XOR into local memory that nothing reads any more.
inline u32 bits(const RowInfo& r) { return r.position ^ r.start ^ r.path ^ r.cacheBase ^ r.pageBase ^ r.listBase ^ r.count ^ u32(r.dense); }
inline u32 bits(const sycl::uint4& v) { return v.x() ^ v.y() ^ v.z() ^ v.w(); }
inline u32 bits(const TileRegs& r) { return bits(r.k0) ^ bits(r.k1) ^ bits(r.v0) ^ bits(r.v1) ^ r.s0 ^ r.s1 ^ r.ok0 ^ r.ok1; }
inline u32 bits(const void* p) {
    const auto a = reinterpret_cast<std::uint64_t>(p);
    return u32(a) ^ u32(a >> 32);
}

// LINKED: waits for the launches that write its queries, its cache rows and its shortlist, then counts itself.
template<bool QCODES, bool STAMPED = false, bool LINKED = false>
void split(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr bool SINGLE = !LINKED;      // one split writes the output itself, through ldsOut (8 KB); the chained form is not used then
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    const auto args = d.constants<SplitGeometry>();
    const float* queries = d.binding<const float>(0);
    float* partials = d.binding<float>(1);
    const u32* cache = d.binding<const u32>(3);
    const u32* pages = d.binding<const u32>(4);
    const u32* shortlist = d.binding<const u32>(5);
    const float* gates = d.binding<const float>(6);
    float* output = d.binding<float>(7);
    const u32* slotTable = d.binding<const u32>(8);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> ldsK(T * KP, h), ldsV(T * VP, h), ldsScale(T, h), ldsValid(T, h), ldsQ(8 * 64, h);
        sycl::local_accessor<u32, 1> touched(16, h);      // linked form alone
        sycl::local_accessor<float, 1> ldsP(T * 8, h), ldsAlpha(8, h), ldsL(8, h), ldsOut(8 * 256, h);
        sycl::local_accessor<u32, 1> verdict(16, h);
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const auto group = it.get_group();
            const u32 t = id.index, split = id.gx, kv = id.gy, row = id.gz;
            const RowInfo info = row_info<!LINKED>(slotTable, args, row);
            const u32 begin = split * args.chunk;
            const u32 arguments = bits(queries) ^ bits(partials) ^ bits(cache) ^ bits(pages) ^ bits(shortlist) ^ bits(gates) ^ bits(output) ^
                                  args.heads ^ args.splits ^ args.chunk;
            if (begin >= info.count) {
                ldsValid[0] = bits(info) ^ arguments ^ t ^ kv;       // (the ids are computed from implicit arguments: loads too)
                return;
            }
            const u32 end = sycl::min(begin + args.chunk, info.count);
            const u32 wave = first_lane(sg, t >> 5), lane = t & 31u;
            const u32 c = t & 15u, r0 = t >> 4;
            const u32 head = kv * 8 + wave;

            TileRegs tile = fetch_tile<!LINKED>(cache, pages, shortlist, args, begin, end, c, r0, info, kv);
            // Linked: the tile is used here; two of its loads are otherwise first used behind a branch and stay open on a path around it (rule 7).
            if constexpr (LINKED) shifter_sycl::chain::arrive(bits(tile), it, touched);

            const u32 queryBase = (row * args.heads + head) * 256u;
            float scaleQ, correction;
            u32 outlier;
            if constexpr (QCODES) {
                ldsQ[wave * 64 + lane] = as_uint(queries[queryBase + lane]);
                ldsQ[wave * 64 + 32 + lane] = as_uint(queries[queryBase + 32 + lane]);
                scaleQ = queries[queryBase + 64];
                outlier = as_uint(queries[queryBase + 65]);
                correction = queries[queryBase + 66];
            } else {
                float x[8];
#pragma unroll
                for (u32 i = 0; i < 8; ++i) x[i] = bf(queries[queryBase + lane + i * 32]);
                rotate_h256(sg, x, lane);
                float maximum = 0;
#pragma unroll
                for (u32 i = 0; i < 8; ++i) maximum = sycl::fmax(maximum, sycl::fabs(x[i]));
                maximum = wave_max(sg, maximum);
                u32 order = 256;
#pragma unroll
                for (u32 i = 0; i < 8; ++i)
                    if (sycl::fabs(x[i]) == maximum) order = sycl::min(order, lane * 8 + i);
                order = wave_min(sg, order);
                outlier = order / 8 + (order % 8) * 32;
                float second = 0;
#pragma unroll
                for (u32 i = 0; i < 8; ++i)
                    if (lane + i * 32 != outlier) second = sycl::fmax(second, sycl::fabs(x[i]));
                scaleQ = wave_max(sg, second) * (1.0f / 127.0f);
                int code[8];
                correction = 0;
#pragma unroll
                for (u32 i = 0; i < 8; ++i) {
                    code[i] = quantize(x[i], scaleQ);
                    if (lane + i * 32 == outlier) correction = sycl::fma(-float(code[i]), scaleQ, x[i]);
                }
                correction = lane_at(sg, correction, outlier % 32);
#pragma unroll
                for (u32 i = 0; i < 8; ++i) {
                    const u32 word = gather_index_word(sg, code[i], lane);
                    if ((lane & 3u) == 0) ldsQ[wave * 64 + lane / 4 + 8 * i] = word;
                }
            }
            const u32 outlierWord = outlier >> 2;
            const u32 outlierOne = 1u << ((outlier & 3u) * 8u);

            float acc[8] = {};
            float mrun = NEG_INF, lrun = 0;
            for (u32 first = begin; first < end; first += T) {
                {
                    const u32 k0 = r0 * KP + 4 * c, k1 = (r0 + 16) * KP + 4 * c;
                    ldsK[k0] = tile.k0.x(); ldsK[k0 + 1] = tile.k0.y(); ldsK[k0 + 2] = tile.k0.z(); ldsK[k0 + 3] = tile.k0.w();
                    ldsK[k1] = tile.k1.x(); ldsK[k1 + 1] = tile.k1.y(); ldsK[k1 + 2] = tile.k1.z(); ldsK[k1 + 3] = tile.k1.w();
                    const u32 v0 = r0 * VP + 4 * c, v1 = (r0 + 16) * VP + 4 * c;
                    ldsV[v0] = tile.v0.x(); ldsV[v0 + 1] = tile.v0.y(); ldsV[v0 + 2] = tile.v0.z(); ldsV[v0 + 3] = tile.v0.w();
                    ldsV[v1] = tile.v1.x(); ldsV[v1 + 1] = tile.v1.y(); ldsV[v1 + 2] = tile.v1.z(); ldsV[v1 + 3] = tile.v1.w();
                    if (c == 0) {
                        ldsScale[r0] = tile.s0;
                        ldsScale[r0 + 16] = tile.s1;
                        ldsValid[r0] = tile.ok0;
                        ldsValid[r0 + 16] = tile.ok1;
                    }
                }
                if (first + T < end) tile = fetch_tile(cache, pages, shortlist, args, first + T, end, c, r0, info, kv);
                it.barrier(sycl::access::fence_space::local_space);

                const u32 krow = lane * KP;
                int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma unroll
                for (u32 k = 0; k < 64; k += 4) {
                    a0 = dot4add_i8(ldsK[krow + k], ldsQ[wave * 64 + k], a0);
                    a1 = dot4add_i8(ldsK[krow + k + 1], ldsQ[wave * 64 + k + 1], a1);
                    a2 = dot4add_i8(ldsK[krow + k + 2], ldsQ[wave * 64 + k + 2], a2);
                    a3 = dot4add_i8(ldsK[krow + k + 3], ldsQ[wave * 64 + k + 3], a3);
                }
                const int dot = (a0 + a1) + (a2 + a3);
                const int oc = dot4add_i8(ldsK[krow + outlierWord], outlierOne, 0);
                const u32 sc = ldsScale[lane];
                const float score = sycl::fma(scaleQ, float(dot), correction * float(oc)) * f16tof32(sc & 65535u) * 0.0625f;
                const bool valid = ldsValid[lane] != 0;
                const float s = valid ? score : NEG_INF;
                const float tileMax = wave_max(sg, s);
                const float mnew = sycl::fmax(mrun, tileMax);
                const float alpha = mnew == NEG_INF ? 1.0f : vexp(mrun - mnew);
                const float p = valid ? vexp(s - mnew) : 0.0f;
                lrun = sycl::fma(lrun, alpha, wave_sum32(sg, p));
                mrun = mnew;
                ldsP[lane * 8 + wave] = p * f16tof32(sc >> 16);
                if (lane == 0) ldsAlpha[wave] = alpha;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (u32 hh = 0; hh < 8; ++hh) acc[hh] *= ldsAlpha[hh];
                const u32 vcol = 8 * wave + (lane >> 2);
                const u32 vshift = 24u - 8u * (lane & 3u);
#pragma unroll
                for (u32 j = 0; j < T; ++j) {
                    const float v = float(int(ldsV[j * VP + vcol] << vshift) >> 24);
#pragma unroll
                    for (u32 hh = 0; hh < 8; ++hh) acc[hh] = sycl::fma(ldsP[j * 8 + hh], v, acc[hh]);
                }
                it.barrier(sycl::access::fence_space::local_space);
            }

            if constexpr (SINGLE) if (args.splits == 1) {
                if (lane == 0) ldsL[wave] = lrun;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (u32 hh = 0; hh < 8; ++hh) {
                    const float l = ldsL[hh];
                    ldsOut[hh * 256 + wave * 32 + lane] = l > 0 ? acc[hh] * rcp(l) : 0.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);
                float y[8];
#pragma unroll
                for (u32 i = 0; i < 8; ++i) y[i] = ldsOut[wave * 256 + lane + i * 32];
                rotate_h256(sg, y, lane);
#pragma unroll
                for (u32 i = 0; i < 8; ++i) {
                    const u32 address = queryBase + lane + i * 32;
                    const float gate = bf(rcp(1.0f + vexp(-bf(gates[address]))));
                    output[address] = bf(bf(y[i]) * gate);
                }
                ldsValid[0] = bits(info) ^ bits(tile) ^ arguments;
                return;
            }
            const u32 recBase = (row * args.heads + kv * 8) * args.splits + split;
#pragma unroll
            for (u32 hh = 0; hh < 8; ++hh) partials[(recBase + hh * args.splits) * REC + 4 + wave * 32 + lane] = acc[hh];
            if (lane == 0) {
                partials[(recBase + wave * args.splits) * REC] = mrun;
                partials[(recBase + wave * args.splits) * REC + 1] = lrun;
            }
            ldsValid[0] = bits(info) ^ bits(tile) ^ arguments;
        };
        if constexpr (LINKED) {
            h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                const std::uint64_t started = STAMPED ? shifter_sycl::chain::now(it) : 0;
                if (shifter_sycl::chain::enter_items(link, it, verdict)) body(it);
                else shifter_sycl::chain::arrive(held(queries, partials, cache, pages, shortlist, gates, output, slotTable, args.heads, args.kvHeads,
                                                      args.tokens, args.frontier, args.shortlistStride, args.shortlistCapacity, args.chunk,
                                                      args.splits, u32(it.get_global_linear_id())), it, verdict);
                if constexpr (STAMPED) shifter_sycl::chain::stamped(link, it, started);
                else shifter_sycl::chain::publish(link, it);
            });
        } else h.parallel_for(shifter_sycl::range(d.groups, 256), shifter_sycl::chain::timed<STAMPED>(d.link, body));
    });
}

inline float select16(const float (&v)[16], u32 index) {
    float r = v[0];
#pragma unroll
    for (u32 k = 1; k < 16; ++k) r = index == k ? v[k] : r;
    return r;
}

}  // namespace

SHIFTER_SYCL_KERNEL(attn_split) {
    const auto shape = d.constants<SplitGeometry>();
    if (d.link && d.link->counted() && !d.indirect && shape.splits >= 2 && shape.tree) throw std::invalid_argument("the linked attention split takes no draft tree");
    if (d.link && d.link->counted() && !d.indirect && shape.splits >= 2)
        d.link->stamps ? split<false, true, true>(queue, d) : split<false, false, true>(queue, d);
    else d.link && d.link->stamps ? split<false, true>(queue, d) : split<false>(queue, d);
}
SHIFTER_SYCL_KERNEL(attn_split_qcodes) { split<true>(queue, d); }

namespace {

// LINKED: waits for the splits' partials and the gates, then counts itself.
template<bool LINKED, bool STAMPED = false>
void combine(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    const auto args = d.constants<SplitGeometry>();
    const float* partials = d.binding<const float>(1);
    const float* gates = d.binding<const float>(6);
    float* output = d.binding<float>(7);
    const u32* slotTable = d.binding<const u32>(8);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> combineOut(8 * 256, h);
        sycl::local_accessor<u32, 1> touched(16, h);      // linked forms alone
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            if constexpr (LINKED) {
                // The wait first. Its words are the body's `combineOut`; the barrier keeps the body off them until every item has read the verdict.
                if (!shifter_sycl::chain::enter_items(link, it, combineOut)) {
                    shifter_sycl::chain::arrive(held(partials, gates, output, slotTable, args.heads, args.kvHeads, args.tokens, args.frontier,
                                                    args.shortlistStride, args.shortlistCapacity, args.chunk, args.splits,
                                                    u32(it.get_global_linear_id())), it, combineOut);
                    return;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const auto group = it.get_group();
            const u32 t = id.index, head = id.gx, row = id.gy;
            const RowInfo info = row_info(slotTable, args, row);
            const u32 ns = (info.count + args.chunk - 1) / args.chunk;
            const u32 wave = first_lane(sg, t >> 5), lane = t & 31u;
            const u32 recBase = (row * args.heads + head) * args.splits;
            const u32 queryBase = (row * args.heads + head) * 256u;
            const float gateRaw = gates[queryBase + t];
            const u32 last = ns - 1u;
            const u32 rL = (recBase + sycl::min(lane, last)) * REC;
            const float mL = partials[rL], lL = partials[rL + 1];
            const u32 rA = (recBase + sycl::min(wave, last)) * REC, rB = (recBase + sycl::min(wave + 8u, last)) * REC;
            const float mA = partials[rA], lA = partials[rA + 1], mB = partials[rB], lB = partials[rB + 1];
            float vA[8], vB[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                vA[i] = partials[rA + 4 + lane + i * 32];
                vB[i] = partials[rB + 4 + lane + i * 32];
            }
            // Linked: every value loaded so far is used here, where every item passes; several are otherwise first used behind branches, and the
            // loads stayed open on paths around those (rule 7).
            if constexpr (LINKED) {
                u32 loaded = held(gateRaw, mL, lL, mA, lA, mB, lB);
#pragma unroll
                for (u32 i = 0; i < 8; ++i) loaded ^= as_uint(vA[i]) ^ as_uint(vB[i]);
                shifter_sycl::chain::arrive(loaded, it, touched);
            }
            float m = NEG_INF;
            if (lane < ns && lL > 0) m = sycl::fmax(m, mL);
            for (u32 s = lane + 32; s < ns; s += 32) {
                if (partials[(recBase + s) * REC + 1] > 0) m = sycl::fmax(m, partials[(recBase + s) * REC]);
            }
            const float maxScore = wave_max(sg, m);
            float norm = 0;
            if (lane < ns && lL > 0) norm = lL * vexp(mL - maxScore);
            for (u32 s = lane + 32; s < ns; s += 32) {
                const float l = partials[(recBase + s) * REC + 1];
                if (l > 0) norm = sycl::fma(l, vexp(partials[(recBase + s) * REC] - maxScore), norm);
            }
            norm = wave_sum32(sg, norm);
            float x[8] = {};
            if (wave < ns && lA > 0) {
                const float scale = vexp(mA - maxScore);
#pragma unroll
                for (u32 i = 0; i < 8; ++i) x[i] = scale * vA[i];
            }
            if (wave + 8u < ns && lB > 0) {
                const float scale = vexp(mB - maxScore);
#pragma unroll
                for (u32 i = 0; i < 8; ++i) x[i] = sycl::fma(scale, vB[i], x[i]);
            }
            for (u32 s = wave + 16u; s < ns; s += 8) {
                const float l = partials[(recBase + s) * REC + 1];
                if (l > 0) {
                    const float scale = vexp(partials[(recBase + s) * REC] - maxScore);
#pragma unroll
                    for (u32 i = 0; i < 8; ++i) x[i] = sycl::fma(scale, partials[(recBase + s) * REC + 4 + lane + i * 32], x[i]);
                }
            }
#pragma unroll
            for (u32 i = 0; i < 8; ++i) combineOut[wave * 256 + lane + i * 32] = x[i];
            it.barrier(sycl::access::fence_space::local_space);
            float sum = combineOut[t];
#pragma unroll
            for (u32 w = 1; w < 8; ++w) sum += combineOut[w * 256 + t];
            combineOut[t] = norm > 0 ? sum * rcp(norm) : 0.0f;
            it.barrier(sycl::access::fence_space::local_space);
            float a[16];
            const u32 block = t & ~15u;
#pragma unroll
            for (u32 k = 0; k < 16; ++k) a[k] = combineOut[block + k];
#pragma unroll
            for (u32 step = 1; step < 16; step <<= 1) {
#pragma unroll
                for (u32 k = 0; k < 16; ++k) {
                    if ((k & step) == 0) {
                        const float p = a[k], q = a[k + step];
                        a[k] = p + q;
                        a[k + step] = p - q;
                    }
                }
            }
            combineOut[256 + t] = select16(a, t & 15u);
            it.barrier(sycl::access::fence_space::local_space);
            float b[16];
#pragma unroll
            for (u32 k = 0; k < 16; ++k) b[k] = combineOut[256 + (t & 15u) + 16u * k];
#pragma unroll
            for (u32 step = 1; step < 16; step <<= 1) {
#pragma unroll
                for (u32 k = 0; k < 16; ++k) {
                    if ((k & step) == 0) {
                        const float p = b[k], q = b[k + step];
                        b[k] = p + q;
                        b[k + step] = p - q;
                    }
                }
            }
            const float result = select16(b, t >> 4) * 0.0625f;
            const u32 address = queryBase + t;
            const float gate = bf(rcp(1.0f + vexp(-bf(gateRaw))));
            output[address] = bf(bf(result) * gate);
        };
        if constexpr (LINKED) {
            h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                const std::uint64_t started = STAMPED ? shifter_sycl::chain::now(it) : 0;
                body(it);
                if constexpr (STAMPED) shifter_sycl::chain::stamped(link, it, started);
                else shifter_sycl::chain::publish(link, it);
            });
        } else h.parallel_for(shifter_sycl::range(d.groups, 256), body);
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(attn_combine) {
    if (d.link && d.link->counted() && !d.indirect) d.link->stamps ? combine<true, true>(queue, d) : combine<true>(queue, d);
    else combine<false>(queue, d);
}

// 256 work-items of sub-groups of 32: 8 threads. Local memory, chained: split without ldsOut and with the wait's 16 words; combine: combineOut alone.
static const shifter_sycl::RegisterLinkUse split_link{"attn_split", [](const shifter_sycl::Dispatch& d) {
    if (!d.indirect && d.constants<SplitGeometry>().splits < 2) return shifter_sycl::LinkUse{};
    return waits_first(d, 8, (T * KP + T * VP + 2 * T + 8 * 64 + T * 8 + 2 * 8 + 16) * 4);
}};
static const shifter_sycl::RegisterLinkUse combine_link{"attn_combine", [](const shifter_sycl::Dispatch& d) { return waits_first(d, 8, 8 * 256 * 4); }};

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess split_access{"attn_split", &attn::access::split};
static const shifter_sycl::RegisterAccess split_qcodes_access{"attn_split_qcodes", &attn::access::split};
static const shifter_sycl::RegisterAccess combine_access{"attn_combine", &attn::access::combine};
