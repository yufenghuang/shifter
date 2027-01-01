// protected_attention_rdna4 (protected_append_rdna4; -DPAIR_KEYS: protected_append_pair;
// -DPACKED_KV_DOT: protected_attention_packed). protected_attention_m8 / _pair (intel_sparse) are ESIMD in attn_sparse_xmx.cpp.
#include "attn_common.h"
#include "attn_access.h"
#include "../native/pass/linked.h"


using namespace attn;

namespace {

struct AttentionGeometry {
    u32 heads, kvHeads, tokens, frontier, shortlistStride, shortlistCapacity;
};

inline u32 cache_offset(const u32* pages, const AttentionGeometry& args, u32 token, u32 head) {
    const u32 physicalPage = pages[token / 64u];
    return ((physicalPage * 64u + token % 64u) * args.kvHeads + head) * 129u;
}

inline int load_code(const u32* cache, u32 offset, u32 lane) {
    const u32 code = (cache[offset + lane / 4u] >> (8u * (lane & 3u))) & 255u;
    return int(code ^ 128u) - 128;
}

// LINKED: waits for the launches that write its keys and values, then counts itself (native/pass/linked.h).
template<bool PAIR, bool STAMPED = false, bool LINKED = false>
void append(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    const auto args = d.constants<AttentionGeometry>();
    const float* keys = d.binding<const float>(1);
    const float* values = d.binding<const float>(2);
    u32* cache = d.binding<u32>(3);
    const u32* pages = d.binding<const u32>(4);
    u32* pairedKV = d.binding<u32>(8);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> verdict(16, h);
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 lane = id.index, gx = id.gx, gy = id.gy;
            const u32 dimension = (gy * args.kvHeads + gx) * 256;
            const u32 plane = ((args.tokens + 1) & ~1u) * args.kvHeads * 64;
            const u32 keyBase = ((gy / 2) * args.kvHeads + gx) * 128 + (gy & 1) * 8;
            const u32 index = gy * args.kvHeads + gx;
            const u32 base = cache_offset(pages, args, args.frontier + gy, gx);
            float k[8], v[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                const u32 column = dimension + lane + i * 32;
                k[i] = bf(keys[column]);
                v[i] = bf(values[column]);
            }
            rotate_h256(sg, k, lane);
            rotate_h256(sg, v, lane);
            float kPeak = 0, vPeak = 0;
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                kPeak = sycl::fmax(kPeak, sycl::fabs(k[i]));
                vPeak = sycl::fmax(vPeak, sycl::fabs(v[i]));
            }
            const u32 kHalf = f32tof16(wave_max(sg, kPeak) * (1.0f / 127.0f));
            const u32 vHalf = f32tof16(wave_max(sg, vPeak) * (1.0f / 127.0f));
            const float ks = f16tof32(kHalf), vs = f16tof32(vHalf);
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                const u32 packedK = gather_index_word(sg, quantize(k[i], ks), lane);
                const u32 packedV = gather_index_word(sg, quantize(v[i], vs), lane);
                if ((lane & 3u) == 0) {
                    if constexpr (PAIR) {
                        pairedKV[keyBase + i * 16 + lane / 4] = packedK;
                        pairedKV[plane + index * 64 + i * 8 + lane / 4] = packedV;
                    }
                    cache[base + i * 8 + lane / 4] = packedK;
                    cache[base + 64 + i * 8 + lane / 4] = packedV;
                }
            }
            if constexpr (PAIR) {
                if (lane == 0) pairedKV[2 * plane + index] = kHalf | (vHalf << 16);
            }
            if (lane == 0) cache[base + 128] = kHalf | (vHalf << 16);
        };
        if constexpr (LINKED) {
            h.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                const std::uint64_t started = STAMPED ? shifter_sycl::chain::now(it) : 0;
                if (shifter_sycl::chain::enter_items(link, it, verdict)) body(it);
                else shifter_sycl::chain::arrive(held(keys, values, cache, pages, pairedKV, args.heads, args.kvHeads, args.tokens, args.frontier,
                                                      args.shortlistStride, args.shortlistCapacity, u32(it.get_global_linear_id())), it, verdict);
                if constexpr (STAMPED) shifter_sycl::chain::stamped(link, it, started);
                else shifter_sycl::chain::publish(link, it);
            });
        } else h.parallel_for(shifter_sycl::range(d.groups, 32), shifter_sycl::chain::timed<STAMPED>(d.link, body));
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(protected_append_rdna4) {
    if (d.link && d.link->counted() && !d.indirect) d.link->stamps ? append<false, true, true>(queue, d) : append<false, false, true>(queue, d);
    else d.link && d.link->stamps ? append<false, true>(queue, d) : append<false>(queue, d);
}
// One thread a group; local memory: the wait's 16 words.
static const shifter_sycl::RegisterLinkUse append_link{"protected_append_rdna4", [](const shifter_sycl::Dispatch& d) { return waits_first(d, 1, 16 * 4); }};
SHIFTER_SYCL_KERNEL(protected_append_pair) { append<true>(queue, d); }

// ---- protected_attention_packed: protected_attention_rdna4 with PACKED_KV_DOT (the prefill attention), 4 waves of 32 lanes,
// one (head, row) per work-group; the waves stride the keys, then wave 0 merges the four partial softmaxes.
// Not bit-exact yet (D57): about 2.6e-4 of the output words differ by one bf16 step. The accumulate / combine contraction orders and
// the division form were ruled out one at a time and in pairs.
namespace {
void attention_packed(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<AttentionGeometry>();
    const float* queries = d.binding<const float>(0);
    const u32* cache = d.binding<const u32>(3);
    const u32* pages = d.binding<const u32>(4);
    const u32* shortlist = d.binding<const u32>(5);
    const float* gates = d.binding<const float>(6);
    float* output = d.binding<float>(7);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> numerators(4 * 256, h), peaks(4, h), totals(4, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 thread = id.index, head = id.gx, row = id.gy;
            const u32 position = args.frontier + row;
            const u32 queryBase = (row * args.heads + head) * 256u;
            const u32 kvHead = head / (args.heads / args.kvHeads);
            const u32 wave = thread / 32, lane = thread & 31u;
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
            const u32 outlier = order / 8 + (order % 8) * 32;
            float second = 0;
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
                if (lane + i * 32 != outlier) second = sycl::fmax(second, sycl::fabs(x[i]));
            const float scaleQ = wave_max(sg, second) * (1.0f / 127.0f);
            int code[8];
            float correction = 0;
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                code[i] = quantize(x[i], scaleQ);
                if (lane + i * 32 == outlier) correction = x[i] - float(code[i]) * scaleQ;
            }
            correction = lane_at(sg, correction, outlier % 32);
            u32 qpair[2];
#pragma unroll
            for (u32 hh = 0; hh < 2; ++hh) {
                u32 pack = 0;
#pragma unroll
                for (u32 k = 0; k < 4; ++k) {
                    const u32 word = gather_index_word(sg, code[4 * hh + k], lane);
                    const u32 moved = lane_at(sg, word, (lane & 7u) * 4u);
                    if (lane / 8u == k) pack = moved;
                }
                qpair[hh] = pack;
            }
            float accumulated[8] = {};
            float total = 0, highest = as_float(0xff800000u);
            const u32 count = args.shortlistStride == 0 ? position + 1 : args.shortlistCapacity;
            for (u32 j = wave; j < count; j += 4) {
                const u32 token = args.shortlistStride == 0 ? j : shortlist[row * args.shortlistStride + j];
                if (token > position) continue;
                const u32 base = cache_offset(pages, args, token, kvHead);
                int dot = dot4add_i8(qpair[0], cache[base + lane], 0);
                dot = dot4add_i8(qpair[1], cache[base + 32 + lane], dot);
                dot = sycl::reduce_over_group(sg, dot, sycl::plus<int>());
                const u32 scale = cache[base + 128];
                const float score = (scaleQ * float(dot) + correction * float(load_code(cache, base, outlier))) *
                                    f16tof32(scale & 65535u) * 0.0625f;
                const float next = sycl::fmax(highest, score);
                const float previous = vexp(highest - next), weight = vexp(score - next);
                const float vScale = f16tof32(scale >> 16);
#pragma unroll
                for (u32 hh = 0; hh < 2; ++hh) {
                    const u32 p = cache[base + 64 + lane + hh * 32];
#pragma unroll
                    for (u32 k = 0; k < 4; ++k) {
                        const int val = int(p << (24 - 8 * k)) >> 24;
                        accumulated[4 * hh + k] = sycl::fma(accumulated[4 * hh + k], previous, weight * float(val) * vScale);
                    }
                }
                total = total * previous + weight;
                highest = next;
            }
#pragma unroll
            for (u32 i = 0; i < 8; ++i) numerators[wave * 256 + lane * 4 + (i & 3) + (i >> 2) * 128] = accumulated[i];
            if (lane == 0) {
                peaks[wave] = highest;
                totals[wave] = total;
            }
            sycl::group_barrier(it.get_group());
            if (wave != 0) return;
            const float maxScore = sycl::fmax(sycl::fmax(peaks[0], peaks[1]), sycl::fmax(peaks[2], peaks[3]));
            float norm = 0;
#pragma unroll
            for (u32 i = 0; i < 8; ++i) x[i] = 0;
#pragma unroll
            for (u32 other = 0; other < 4; ++other) {
                if (totals[other] == 0) continue;
                const float scale = vexp(peaks[other] - maxScore);
                norm += totals[other] * scale;
#pragma unroll
                for (u32 i = 0; i < 8; ++i) x[i] = sycl::fma(scale, numerators[other * 256 + lane + i * 32], x[i]);
            }
#pragma unroll
            for (u32 i = 0; i < 8; ++i) x[i] = norm > 0 ? div(x[i], norm) : 0.0f;
            rotate_h256(sg, x, lane);
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                const u32 address = queryBase + lane + i * 32;
                const float gate = bf(rcp(1.0f + vexp(-bf(gates[address]))));
                output[address] = bf(bf(x[i]) * gate);
            }
        });
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(protected_attention_packed) { attention_packed(queue, d); }

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess append_rdna4_access{"protected_append_rdna4", &attn::access::append<false>};
static const shifter_sycl::RegisterAccess append_pair_access{"protected_append_pair", &attn::access::append<true>};
static const shifter_sycl::RegisterAccess protected_attention_packed_access{"protected_attention_packed", &attn::access::attention_packed, shifter_sycl::Checked::no};
