// QSA index kernels of the Intel build: qsa_prepare (prepareQsaRows), intel/qsa_key_commit
// (commitQsaKeys; -DQSA_SLOT: commitQsaSlot), qsa_query_pack (packQsaQueries), qsa_score (scoreQsa) and
// intel/qsa_select (selectQsaBlocks, selectQsaRank), qsa_score_tiles (scoreQsaTiles_m8_direct). ByteAddressBuffer offsets are bytes (/ 4 = word index here).
#include "attn_common.h"
#include "attn_access.h"
#include "../native/pass/linked.h"

using namespace attn;

namespace {

struct IndexPrepare {
    u32 rows, frontier, ringRows, rotary;
    float theta, epsilon;
    u32 tree;                   // attn_common.h: window_position
};

struct IndexCommit {
    u32 firstBlock, blockCount, ringRows, ratio, rotary;
    float theta, epsilon;
};

inline float load_bf16(const u32* buffer, u32 element) {
    const u32 word = buffer[element / 2];
    return as_float(((word >> ((element % 2) * 16)) & 0xffffu) << 16);
}

// The groups that commit() launches: one a block. A dispatch may ask for more; they would have nothing to do.
shifter_sycl::Groups commit_groups(const shifter_sycl::Dispatch& d) {
    auto groups = d.groups;
    groups.x = sycl::min(groups.x, d.constants<IndexCommit>().blockCount);
    return groups;
}

// LINKED: it may start before the launches in front of it have ended (native/pass/linked.h). In front of the wait: the gain. Behind it, past L1: the ring's rows,
// which prepareQsaRows of the same pass has written.
template<bool SLOT, bool AXES = false, bool LINKED = false, bool STAMPED = false>
void commit(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto shape = d.constants<IndexCommit>();
    u32* recentKeys = d.binding<u32>(0);
    const u32* gainWeights = d.binding<const u32>(1);
    u32* keys = d.binding<u32>(2);
    u32* scales = d.binding<u32>(3);
    const float* projected = d.binding<const float>(4);
    const u32* slotTable = d.binding<const u32>(5);
    const u32* axes = d.binding<const u32>(8);
    const auto groups = commit_groups(d);
    if (!groups.x) return;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> norm(128, h), squares(4, h), inverseRms(1, h);
        const auto early = [=](const sycl::nd_item<3>& it) { return load_bf16(gainWeights, shifter_sycl::Ids(it).index); };
        shifter_sycl::chain::linked_items<LINKED, STAMPED>(h, d.link, shifter_sycl::range(groups, 128), early, [=](const sycl::nd_item<3>& it, const auto& weight) {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const auto group = it.get_group();
            const u32 thread = id.index;
            u32 block;
            float current = 0;
            if constexpr (SLOT) {
                const u32 pos = slotTable[0];
                current = bf(projected[512 + thread]);
                if ((thread & 1) == 0) {
                    const u32 word = (as_uint(current) >> 16) | (as_uint(bf(projected[513 + thread])) & 0xffff0000u);
                    recentKeys[((pos % shape.ringRows) * 256 + thread * 2) / 4] = word;
                }
                if ((pos + 1) % shape.ratio != 0) return;
                block = pos / shape.ratio;
            } else {
                block = shape.firstBlock + id.gx;
            }
            const u32 first = block * shape.ratio;
            float pooled = 0;
            for (u32 i = 0; i < shape.ratio; ++i) {
                const u32 row = (first + i) % shape.ringRows;
                if constexpr (SLOT) {
                    if (i + 1 == shape.ratio) {
                        pooled += current;
                    } else {
                        const u32 word = recentKeys[(row * 256 + (thread / 2) * 4) / 4];
                        pooled += as_float(((word >> ((thread & 1) * 16)) & 65535u) << 16);
                    }
                } else {
                    pooled += load_bf16(recentKeys, row * 128 + thread);
                }
            }
            pooled = bf(pooled * rcp(float(shape.ratio)));
            const float waveSquares = wave_sum32(sg, pooled * pooled);
            if ((thread & 31u) == 0) squares[thread / 32] = waveSquares;
            sycl::group_barrier(group);
            if (thread == 0) {
                const float sum = (squares[0] + squares[2]) + (squares[1] + squares[3]);
                inverseRms[0] = sycl::native::rsqrt(sycl::fma(sum, 1.0f / 128.0f, shape.epsilon));
            }
            sycl::group_barrier(group);
            norm[thread] = bf((pooled * inverseRms[0]) * (1.0f + weight()));
            sycl::group_barrier(group);
            if (sg.get_group_linear_id() != 0) return;         // the same as thread >= 32, but one branch a thread: the loads below then cannot be left in flight
            float values[4];
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const u32 coordinate = thread + i * 32;
                float value = norm[coordinate];
                if (coordinate < shape.rotary) {
                    const u32 half = shape.rotary / 2;
                    const bool high = coordinate >= half;
                    const u32 pair = coordinate % half;
                    const float angle = float(AXES ? rope_position(axes, first, pair) : first) * sycl::native::powr(shape.theta, -2.0f * float(pair) * rcp(float(shape.rotary)));
                    const float same = bf(value * bf(sycl::native::cos(angle)));
                    const float other = bf(norm[high ? pair : pair + half] * bf(sycl::native::sin(angle)));
                    value = bf(high ? same + other : same - other);
                }
                values[i] = value;
            }
            rotate_h128(sg, values, thread);
            float peak = 0.0f;
#pragma unroll
            for (u32 i = 0; i < 4; ++i) peak = sycl::fmax(peak, sycl::fabs(values[i]));
            const float gain = f16tof32(f32tof16(wave_max(sg, peak) * (1.0f / 127.0f)));
            if (thread == 0) {
                const u32 address = block / 2;
                const u32 shift = (block % 2) * 16;
                sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>
                    word(scales[address]);
                word.fetch_and(~(0xffffu << shift));
                word.fetch_or(f32tof16(gain) << shift);
            }
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const int code = gain > 0 ? int(sycl::rint(sycl::clamp(values[i] * rcp(gain), -127.0f, 127.0f))) : 0;
                const u32 word = gather_index_word(sg, code, thread);
                if ((thread & 3u) == 0) keys[(block * 128 + i * 32 + thread) / 4] = word;
            }
        });
    });
}

struct IndexScore {
    u32 rows, blocks, scoreStride;
};

inline int signed_code(u32 word, u32 byteIndex) {
    const u32 code = (word >> (byteIndex * 8u)) & 255u;
    return int(code ^ 128u) - 128;
}

struct IndexSelection {
    u32 rows, scoreStride, blocks, ratio, budget, blockLimit;
};

inline bool precedes(sycl::uint2 a, sycl::uint2 b) { return a.x() > b.x() || (a.x() == b.x() && a.y() < b.y()); }

// LINKED: the wait is its first statement; behind it, past L1: the projection's rows.
template<bool AXES, bool LINKED = false, bool STAMPED = false>
void prepare_rows(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto shape = d.constants<IndexPrepare>();
    const float* projected = d.binding<const float>(0);
    const float* queryGain = d.binding<const float>(1);
    u32* rawKeys = d.binding<u32>(2);
    u32* normQueries = d.binding<u32>(3);
    u32* positions = d.binding<u32>(4);
    const u32* axes = d.binding<const u32>(8);
    // One group a row = the raw key only: a dense layer has no use for the queries and the positions.
    const bool keyOnly = d.groups.x == 1;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> work(128, h);
        shifter_sycl::chain::linked_items<LINKED, STAMPED>(h, d.link, shifter_sycl::range(d.groups, 128), [=](const sycl::nd_item<3>& it) {
            const shifter_sycl::Ids id(it);
            const auto group = it.get_group();
            const u32 lane = id.index, token = id.gy;
            const u32 position = window_position(shape.tree, shape.frontier, token), own = shape.frontier + token, rotary = shape.rotary;
            if (keyOnly || id.gx == 4) {
                if (lane == 0 && !keyOnly) positions[token] = position;
                const u32 key = token * 640 + 512 + lane;
                if ((lane & 1) == 0) {
                    const u32 word = (as_uint(bf(projected[key])) >> 16) | (as_uint(bf(projected[key + 1])) & 0xffff0000u);
                    rawKeys[((own % shape.ringRows) * 256 + lane * 2) / 4] = word;
                }
                return;
            }
            const u32 head = id.gx;
            const float q = bf(projected[token * 640 + head * 128 + lane]);
            work[lane] = q * q;
            sycl::group_barrier(group);
#pragma unroll
            for (u32 step = 64; step > 0; step >>= 1) {
                if (lane < step) work[lane] += work[lane + step];
                sycl::group_barrier(group);
            }
            const float inverse = sycl::native::rsqrt(sycl::fma(work[0], 1.0f / 128.0f, shape.epsilon));
            float norm = bf(q * inverse * (1.0f + bf(queryGain[lane] - 1.0f)));
            sycl::group_barrier(group);
            work[lane] = norm;
            sycl::group_barrier(group);
            if (lane < rotary) {
                const u32 halfWidth = rotary / 2;
                const u32 pair = lane % halfWidth;
                const float angle = float(AXES ? rope_position(axes, position, pair) : position) * sycl::native::powr(shape.theta, -float(pair) * rcp(float(halfWidth)));
                const float a = bf(norm * bf(sycl::native::cos(angle)));
                const float b = bf(work[lane < halfWidth ? lane + halfWidth : lane - halfWidth] * bf(sycl::native::sin(angle)));
                norm = bf(lane < halfWidth ? a - b : a + b);
            }
            sycl::group_barrier(group);
            work[lane] = norm;
            sycl::group_barrier(group);
            if ((lane & 1) == 0) {
                const u32 word = (as_uint(norm) >> 16) | (as_uint(work[lane + 1]) & 0xffff0000u);
                normQueries[((token * 4 + head) * 256 + lane * 2) / 4] = word;
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(prepareQsaRows) {
    if (!d.link || !d.link->counted() || d.indirect) prepare_rows<false>(queue, d);
    else if (d.link->stamps) prepare_rows<false, true, true>(queue, d);
    else prepare_rows<false, true>(queue, d);
}
static const shifter_sycl::RegisterLinkUse prepare_rows_link{"prepareQsaRows", [](const shifter_sycl::Dispatch& d) {
    if (d.indirect) return shifter_sycl::LinkUse{};
    const u32 groups = d.groups.x * d.groups.y * d.groups.z;        // 128 items in sub-groups of 32; local memory: `work` and the word of the wait
    return shifter_sycl::LinkUse{groups, true, 0, 4, (128 + 16) * 4, 128, groups};
}};
SHIFTER_SYCL_KERNEL(prepareQsaRows_axes) { prepare_rows<true>(queue, d); }
// The raw keys of several sequences that attend densely: dispatch i is layer i of the grid.
SHIFTER_SYCL_MULTI(prepareQsaRows) {
    bool alike = true;
    for (std::size_t i = 0; i < count; ++i)
        alike &= ds[i].groups.x == 1 && ds[i].groups.y == ds[0].groups.y && ds[i].groups.z == 1 && !ds[i].indirect && !(ds[i].link && ds[i].link->counted());
    if (!alike) {
        for (std::size_t i = 0; i < count; ++i) shifter_sycl_kernel_prepareQsaRows(queue, ds[i]);
        return;
    }
    struct One { const float* projected; u32* rawKeys; u32 frontier; } a[4];
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& d = ds[i < count ? i : count - 1];
        a[i] = {d.binding<const float>(0), d.binding<u32>(2), d.constants<IndexPrepare>().frontier};
    }
    const u32 ringRows = ds[0].constants<IndexPrepare>().ringRows;
    const One a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    queue.parallel_for(shifter_sycl::range({1, ds[0].groups.y, u32(count)}, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const u32 i = id.gz, lane = id.index, token = id.gy;
        const auto pick = [&](auto field) { return i == 0 ? a0.*field : i == 1 ? a1.*field : i == 2 ? a2.*field : a3.*field; };
        const float* projected = pick(&One::projected);
        u32* rawKeys = pick(&One::rawKeys);
        const u32 position = pick(&One::frontier) + token, key = token * 640 + 512 + lane;
        if ((lane & 1) == 0)
            rawKeys[((position % ringRows) * 256 + lane * 2) / 4] = (as_uint(bf(projected[key])) >> 16) | (as_uint(bf(projected[key + 1])) & 0xffff0000u);
    });
}

SHIFTER_SYCL_KERNEL(commitQsaKeys) {
    if (!d.link || !d.link->counted() || d.indirect) commit<false>(queue, d);
    else if (d.link->stamps) commit<false, false, true, true>(queue, d);
    else commit<false, false, true>(queue, d);
}
static const shifter_sycl::RegisterLinkUse commit_link{"commitQsaKeys", [](const shifter_sycl::Dispatch& d) {
    if (d.indirect) return shifter_sycl::LinkUse{};
    const auto g = commit_groups(d);
    const u32 groups = g.x * g.y * g.z;         // 128 items in sub-groups of 32; local memory: the body's three arrays and the word of the wait
    if (!groups) return shifter_sycl::LinkUse{};
    return shifter_sycl::LinkUse{groups, true, groups * 256, 4, (128 + 4 + 1 + 16) * 4, 128, groups};
}};
SHIFTER_SYCL_KERNEL(commitQsaKeys_axes) { commit<false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(commitQsaSlot) { commit<true>(queue, d); }

SHIFTER_SYCL_KERNEL(packQsaQueries) {
    const u32 heads = d.constants<u32>();
    const u32* source = d.binding<const u32>(0);
    u32* packedQueries = d.binding<u32>(1);
    float* queryMeta = d.binding<float>(2);
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 thread = id.index;
            const u32 head = id.gx * 4 + thread / 32;
            if (head >= heads) return;
            const u32 lane = thread & 31u;
            float values[4];
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const u32 coordinate = lane + i * 32;
                const u32 word = source[(head * 256 + (coordinate / 2) * 4) / 4];
                values[i] = as_float(((word >> ((coordinate % 2) * 16)) & 0xffffu) << 16);
            }
            rotate_h128(sg, values, lane);
            float peak = 0.0f;
#pragma unroll
            for (u32 i = 0; i < 4; ++i) peak = sycl::fmax(peak, sycl::fabs(values[i]));
            peak = wave_max(sg, peak);
            u32 outlier = 128;
#pragma unroll
            for (u32 i = 0; i < 4; ++i)
                if (sycl::fabs(values[i]) == peak) outlier = sycl::min(outlier, lane + 32 * i);
            outlier = wave_min(sg, outlier);
            float secondPeak = 0.0f;
#pragma unroll
            for (u32 i = 0; i < 4; ++i)
                if (lane + 32 * i != outlier) secondPeak = sycl::fmax(secondPeak, sycl::fabs(values[i]));
            const float gain = wave_max(sg, secondPeak) * (1.0f / 127.0f);
            if (lane == 0) {
                queryMeta[head * 3] = gain;
                queryMeta[head * 3 + 1] = float(outlier);
            }
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const u32 coordinate = lane + 32 * i;
                const int code = gain > 0 ? int(sycl::rint(sycl::clamp(values[i] * rcp(gain), -127.0f, 127.0f))) : 0;
                if (coordinate == outlier) {
                    const float scaledCode = gain * float(code);
                    queryMeta[head * 3 + 2] = values[i] - scaledCode;
                }
                const u32 word = gather_index_word(sg, code, lane);
                const u32 firstLane = lane & ~3u;
                if (lane == firstLane) packedQueries[(head * 128 + coordinate) / 4] = word;
            }
        });
    });
}

SHIFTER_SYCL_KERNEL(scoreQsa) {
    const auto shape = d.constants<IndexScore>();
    const u32* queries = d.binding<const u32>(0);
    const u32* keys = d.binding<const u32>(1);
    const float* meta = d.binding<const float>(2);
    const u32* scales = d.binding<const u32>(3);
    float* scores = d.binding<float>(4);
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 thread = id.index, lane = thread & 31u;
            const u32 block = id.gx * 4 + thread / 32;
            const u32 row = id.gy;
            if (block >= shape.blocks || row >= shape.rows) return;
            const u32 key = keys[block * 32 + lane];
            const u32 scaleWord = scales[block / 2];
            const float scale = f16tof32((scaleWord >> ((block & 1u) * 16)) & 65535u);
            float total = 0;
#pragma unroll
            for (u32 head = 0; head < 4; ++head) {
                const u32 qhead = row * 4 + head;
                const u32 q = queries[qhead * 32 + lane];
                const int dot = signed_code(q, 0) * signed_code(key, 0) + signed_code(q, 1) * signed_code(key, 1) +
                                signed_code(q, 2) * signed_code(key, 2) + signed_code(q, 3) * signed_code(key, 3);
                const int sum = sycl::reduce_over_group(sg, dot, sycl::plus<int>());
                if (lane == 0) {
                    const u32 outlier = sycl::min(u32(meta[qhead * 3 + 1]), 127u);   // an index: never outside its block, whatever the table holds
                    const int code = signed_code(keys[block * 32 + outlier / 4], outlier & 3u);
                    const float corrected = sycl::fma(float(sum), meta[qhead * 3], float(code) * meta[qhead * 3 + 2]);
                    const float term = sycl::fmax(0.0f, corrected * scale);
                    total = head == 0 ? term : total + term;
                }
            }
            if (lane == 0) scores[row * shape.scoreStride + block] = total;
        });
    });
}

// qsa_score_tiles -DMAT_ROWS=8 -DDIRECT_M8=1 (scoreQsaTiles_m8_direct): 256 threads, eight token pairs of a 16-row
// tile, 1024-block slices; lane l of a pair scores token first + l / 16 against blocks base + l % 16. The original's M8 INT8
// MMAs are exact integer dots, written here as DP4A over the 128-byte vectors (queries staged in shared memory).
struct IndexTileScore {
    u32 rows, blocks, scoreStride, frontier, ratio, budgetBlocks;
};

SHIFTER_SYCL_KERNEL(scoreQsaTiles_m8_direct) {
    const auto shape = d.constants<IndexTileScore>();
    const u32* queries = d.binding<const u32>(0);
    const u32* keys = d.binding<const u32>(1);
    const float* meta = d.binding<const float>(2);
    const u32* scales = d.binding<const u32>(3);
    float* scores = d.binding<float>(4);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> qtile(16 * 4 * 32, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const u32 tid = id.index, lane = tid & 31u, pair = tid / 32;
            const u32 firstRow = id.gy * 16;
            for (u32 c = tid; c < 16 * 4 * 32; c += 256) {
                const u32 token = sycl::min(firstRow + c / 128, shape.rows - 1);
                qtile[c] = queries[token * 128 + (c & 127u)];
            }
            sycl::group_barrier(it.get_group());
            const u32 first = firstRow + pair * 2;
            const u32 token = first + lane / 16;
            const u32 begin = id.gx * 1024;
            const u32 visible = (shape.frontier + sycl::min(first + 2, shape.rows)) / shape.ratio;
            const u32 end = sycl::min(begin + 1024, visible);
            if (visible <= shape.budgetBlocks || first >= shape.rows || begin >= end) return;
            const u32 local = (pair * 2 + lane / 16) * 128;
            const u32 clamped = sycl::min(token, shape.rows - 1);
            float gain[4], correction[4];
            u32 ix[4];
#pragma unroll
            for (u32 hd = 0; hd < 4; ++hd) {
                const u32 at = (clamped * 4 + hd) * 3;
                gain[hd] = meta[at];
                ix[hd] = sycl::min(u32(meta[at + 1]), 127u);
                correction[hd] = meta[at + 2];
            }
            const u32 complete = (shape.frontier + token + 1) / shape.ratio;
            for (u32 base = begin; base < end; base += 16) {
                const u32 block = base + lane % 16;
                const u32 kb = sycl::min(block, shape.blocks - 1) * 32;
                int dot[4] = {0, 0, 0, 0};
#pragma unroll 8
                for (u32 w = 0; w < 32; ++w) {
                    const u32 k = keys[kb + w];
#pragma unroll
                    for (u32 hd = 0; hd < 4; ++hd) dot[hd] = dot4add_i8(qtile[local + hd * 32 + w], k, dot[hd]);
                }
                const u32 bits = scales[sycl::min(block, shape.blocks - 1) / 2];
                const float scale = f16tof32((bits >> (16 * (block & 1))) & 65535u);
                float sum = 0;
#pragma unroll
                for (u32 hd = 0; hd < 4; ++hd) {
                    const u32 word = keys[kb + ix[hd] / 4];
                    const int code = int(word << (24 - 8 * (ix[hd] & 3))) >> 24;
                    const float corrected = sycl::fma(float(dot[hd]), gain[hd], float(code) * correction[hd]);
                    const float scaled = corrected * scale;
                    sum = hd == 0 ? sycl::fmax(0.0f, scaled) : sum + sycl::fmax(0.0f, scaled);
                }
                if (token < shape.rows && complete > shape.budgetBlocks && block < complete)
                    scores[token * shape.scoreStride + block] = sum;
            }
        });
    });
}

SHIFTER_SYCL_KERNEL(selectQsaBlocks) {
    const auto shape = d.constants<IndexSelection>();
    const float* scores = d.binding<const float>(0);
    const u32* positions = d.binding<const u32>(1);
    int* selection = d.binding<int>(2);
    constexpr u32 threads = 256, maxBlocks = 512;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> histogram(256, h), prefixBits(1, h), remaining(1, h);
        sycl::local_accessor<sycl::uint2, 1> counts(threads, h), winners(maxBlocks, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto group = it.get_group();
            const u32 lane = id.index, row = id.gx;
            if (row >= shape.rows) return;
            auto scoreBits = [&](u32 block) {
                const float v = scores[row * shape.scoreStride + block];
                return v > 0.0f ? as_uint(v) : 0u;
            };
            const u32 visible = positions[row] + 1;
            const u32 complete = visible / shape.ratio;
            const u32 limit = shape.budget / shape.ratio;
            const u32 keep = sycl::min(complete, shape.blockLimit == 0 ? limit : sycl::min(limit, shape.blockLimit));
            const u32 capacity = shape.budget + shape.ratio - 1;
            const u32 output = row * (capacity + 1);
            if (lane == 0) selection[output + capacity] = int(keep * shape.ratio + visible % shape.ratio);
            for (u32 i = keep * shape.ratio + lane; i < capacity; i += threads) {
                const u32 token = complete * shape.ratio + i - keep * shape.ratio;
                selection[output + i] = token < visible ? int(token) : -1;
            }
            if (complete == keep) {
                for (u32 i = lane; i < keep * shape.ratio; i += threads) selection[output + i] = int(i);
                return;
            }
            if (keep == 0 || complete > shape.blocks || keep > maxBlocks) return;
            if (lane == 0) {
                prefixBits[0] = 0;
                remaining[0] = keep;
            }
            sycl::group_barrier(group);
            for (int shift = 24; shift >= 0; shift -= 8) {
                histogram[lane] = 0;
                sycl::group_barrier(group);
                const u32 mask = shift == 24 ? 0 : 0xffffffffu << (u32(shift) + 8);
                const u32 prefix = prefixBits[0];
                for (u32 block = lane; block < complete; block += threads) {
                    const u32 bits = scoreBits(block);
                    if ((bits & mask) == prefix) {
                        sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(histogram[(bits >> u32(shift)) & 255u])
                            .fetch_add(1u);
                    }
                }
                sycl::group_barrier(group);
                if (lane == 0) {
                    for (int bin = 255; bin >= 0; --bin) {
                        const u32 count = histogram[bin];
                        if (remaining[0] <= count) {
                            prefixBits[0] |= u32(bin) << u32(shift);
                            break;
                        }
                        remaining[0] -= count;
                    }
                }
                sycl::group_barrier(group);
            }
            const u32 interval = (complete + threads - 1) / threads;
            const u32 begin = lane * interval, end = sycl::min(begin + interval, complete);
            const u32 cutoff = prefixBits[0];
            sycl::uint2 local(0, 0);
            for (u32 block = begin; block < end; ++block) {
                const u32 bits = scoreBits(block);
                local += sycl::uint2(bits > cutoff ? 1u : 0u, bits == cutoff ? 1u : 0u);
            }
            counts[lane] = local;
            winners[lane] = sycl::uint2(0, 0xffffffffu);
            winners[lane + threads] = sycl::uint2(0, 0xffffffffu);
            sycl::group_barrier(group);
            for (u32 step = 1; step < threads; step <<= 1) {
                const sycl::uint2 previous = lane < step ? sycl::uint2(0, 0) : counts[lane - step];
                sycl::group_barrier(group);
                counts[lane] += previous;
                sycl::group_barrier(group);
            }
            sycl::uint2 cursor = counts[lane] - local;
            cursor.y() += counts[threads - 1].x();
            for (u32 block = begin; block < end; ++block) {
                const u32 bits = scoreBits(block);
                if (bits > cutoff) winners[cursor.x()++] = sycl::uint2(bits, block);
                if (bits == cutoff && cursor.y() < keep) winners[cursor.y()++] = sycl::uint2(bits, block);
            }
            sycl::group_barrier(group);
            u32 sortSize = 1;
            while (sortSize < keep) sortSize <<= 1;
            for (u32 size = 2; size <= sortSize; size <<= 1) {
                for (u32 distance = size / 2; distance > 0; distance >>= 1) {
                    if (lane < sortSize / 2) {
                        const u32 first = (lane / distance) * 2 * distance + lane % distance;
                        const u32 second = first + distance;
                        const sycl::uint2 a = winners[first], b = winners[second];
                        if (precedes(a, b) != ((first & size) == 0)) {
                            winners[first] = b;
                            winners[second] = a;
                        }
                    }
                    sycl::group_barrier(group);
                }
            }
            for (u32 i = lane; i < keep; i += threads) {
                for (u32 offset = 0; offset < shape.ratio; ++offset)
                    selection[output + i * shape.ratio + offset] = int(winners[i].y() * shape.ratio + offset);
            }
        });
    });
}

SHIFTER_SYCL_KERNEL(selectQsaRank) {
    const auto shape = d.constants<IndexSelection>();
    const float* scores = d.binding<const float>(0);
    const u32* positions = d.binding<const u32>(1);
    int* selection = d.binding<int>(2);
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 tid = id.index;
            auto scoreBits = [&](u32 block) {
                const float v = scores[block];
                return v > 0.0f ? as_uint(v) : 0u;
            };
            const u32 visible = positions[0] + 1;
            const u32 n = visible / shape.ratio;
            const u32 keep = sycl::min(n, shape.budget / shape.ratio);
            const u32 lane = tid & 31u;
            const u32 block = id.gx * 4 + tid / 32;
            if (block == 0 && lane == 0) {
                const u32 end = shape.budget + shape.ratio - 1;
                selection[end] = int(keep * shape.ratio + visible % shape.ratio);
                for (u32 i = keep * shape.ratio; i < end; ++i) {
                    const u32 token = n * shape.ratio + i - keep * shape.ratio;
                    selection[i] = token < visible ? int(token) : -1;
                }
            }
            if (block >= n) return;
            const sycl::uint2 key(scoreBits(block), block);
            u32 better = 0;
            for (u32 i = lane; i < n; i += 32) better += precedes(sycl::uint2(scoreBits(i), i), key) ? 1u : 0u;
            const u32 rank = sycl::reduce_over_group(sg, better, sycl::plus<u32>());
            if (rank < keep)
                for (u32 j = lane; j < shape.ratio; j += 32) selection[rank * shape.ratio + j] = int(block * shape.ratio + j);
        });
    });
}

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess rows_access{"prepareQsaRows", &attn::access::index_rows<false>};
static const shifter_sycl::RegisterAccess rows_axes_access{"prepareQsaRows_axes", &attn::access::index_rows<true>};
static const shifter_sycl::RegisterAccess commit_access{"commitQsaKeys", &attn::access::commit<false>};
static const shifter_sycl::RegisterAccess commit_axes_access{"commitQsaKeys_axes", &attn::access::commit<true>};
static const shifter_sycl::RegisterAccess packQsaQueries_access{"packQsaQueries", &attn::access::pack_queries};
static const shifter_sycl::RegisterAccess scoreQsa_access{"scoreQsa", &attn::access::score<false>};
static const shifter_sycl::RegisterAccess scoreQsaTiles_m8_direct_access{"scoreQsaTiles_m8_direct", &attn::access::score<true>, shifter_sycl::Checked::no};
static const shifter_sycl::RegisterAccess selectQsaBlocks_access{"selectQsaBlocks", &attn::access::select_blocks};
static const shifter_sycl::RegisterAccess selectQsaRank_access{"selectQsaRank", &attn::access::select_rank, shifter_sycl::Checked::no};
