// qkv_prepare_slots (prepare_qkv_slots, -DAPPEND, -DAPPEND -DQCODES) and
// qkv_prepare (prepare_qkv): RMS norm, RoPE, gate; the folded K/V append; the query codes of attn_split_qcodes.
#include "attn_common.h"
#include "attn_access.h"
#include "../native/pass/linked.h"

using namespace attn;

namespace {

struct PrepareGeometry {
    u32 heads, kvHeads, frontier, rotary;
    float theta, epsilon;
    u32 tree;                   // attn_common.h: window_position. SLOTS: kInTable, the rows' places follow the `frontier` rows of the table
};

// SLOTS: position = slotTable[row * 4] (else frontier + row). APPEND: fold the K/V append. QCODES: query codes.
// AXES: a prompt with images; the pair of coordinates turns by its own axis of the position (rope_position).
// LINKED: waits for the launch that writes its two inputs, then counts itself (native/pass/linked.h).
template<bool SLOTS, bool APPEND, bool QCODES, bool AXES = false, bool LINKED = false, bool STAMPED = false>
void prepare(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    const auto args = d.constants<PrepareGeometry>();
    const float* queryAndGate = d.binding<const float>(0);
    const float* keyInput = d.binding<const float>(1);
    const float* qNormWeight = d.binding<const float>(2);
    const float* kNormWeight = d.binding<const float>(3);
    float* query = d.binding<float>(4);
    float* key = d.binding<float>(5);
    float* gate = d.binding<float>(6);
    const float* values = d.binding<const float>(7);
    const u32* slotTable = d.binding<const u32>(8);
    u32* cache = d.binding<u32>(9);
    const u32* pages = d.binding<const u32>(10);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> work(256, h);
        sycl::local_accessor<float, 1> exchangeK(512, h), exchangeV(512, h);
        sycl::local_accessor<float, 1> peaksK(8, h), peaksV(8, h);
        sycl::local_accessor<u32, 1> codesK(256, h), codesV(256, h), ordersQ(8, h);
        sycl::local_accessor<u32, 1> touched(16, h);      // linked forms alone
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            if constexpr (LINKED) {
                // The wait first. Its words are the body's `work`; the barrier keeps the body off them until every item has read the verdict.
                if (!shifter_sycl::chain::enter_items(link, it, work)) {
                    shifter_sycl::chain::arrive(held(queryAndGate, keyInput, qNormWeight, kNormWeight, query, key, gate, values, slotTable, cache,
                                                    pages, args.heads, args.kvHeads, args.frontier, args.rotary, args.theta, args.epsilon,
                                                    u32(it.get_global_linear_id())), it, work);
                    return;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const auto group = it.get_group();
            const u32 lane = id.index, gx = id.gx, gy = id.gy;
            const bool queryHead = gx < args.heads;
            const u32 outputIndex = queryHead ? gy * args.heads + gx : gy * args.kvHeads + gx - args.heads;
            const u32 element = outputIndex * 256u + lane;
            const float x = bf(queryHead ? queryAndGate[outputIndex * 512u + lane] : keyInput[element]);
            const float weight = queryHead ? qNormWeight[lane] : kNormWeight[lane];
            const u32 position = SLOTS ? slotTable[gy * 4 + 0] : window_position(args.tree, args.frontier, gy);
            const u32 place = SLOTS && args.tree ? slotTable[(args.frontier + gy) * 4] : position;       // of the key and the value
            u32 cacheBase = 0, physicalPage = 0;
            float valueIn = 0.0f;
            if constexpr (APPEND) {
                cacheBase = slotTable[gy * 4 + 1];
                const u32 pageBase = slotTable[gy * 4 + 2];
                physicalPage = pages[pageBase + place / 64u];
                valueIn = queryHead ? 0.0f : bf(values[element]);
                ordersQ[lane & 7u] = place ^ physicalPage ^ cacheBase;      // every thread uses what it has asked for, also those that store nothing (rule 7)
            }
            // Linked: the two values are used here, where every item passes. Their first use in the kernel above the wait's build is behind the
            // reduction, and the compiler can leave a load open on a path around it (rule 7).
            if constexpr (LINKED) shifter_sycl::chain::arrive(held(x, weight), it, touched);
            work[lane] = x * x;
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (u32 step = 128; step > 0; step >>= 1) {
                if (lane < step) work[lane] += work[lane + step];
                it.barrier(sycl::access::fence_space::local_space);
            }
            const float inverse = sycl::native::rsqrt(sycl::fma(work[0], 0.00390625f, args.epsilon));
            float normalized = bf((x * inverse) * (1.0f + bf(weight - 1.0f)));
            it.barrier(sycl::access::fence_space::local_space);
            work[lane] = normalized;
            it.barrier(sycl::access::fence_space::local_space);
            if (const u32 rotary = args.rotary; lane < rotary) {
                const u32 halfWidth = rotary / 2u;
                const u32 pair = lane % halfWidth;
                const float angle = float(AXES ? rope_position(slotTable, position, pair) : position) * sycl::native::powr(args.theta, -float(pair) * rcp(float(halfWidth)));
                const float sine = sycl::native::sin(angle), cosine = sycl::native::cos(angle);
                const float other = work[lane < halfWidth ? lane + halfWidth : lane - halfWidth];
                normalized = bf(sycl::fma(normalized, cosine, (lane < halfWidth ? -other : other) * sine));
            }
            if (queryHead) {
                if constexpr (QCODES) {
                    float xq = bf(normalized);
#pragma unroll
                    for (u32 stage = 0; stage < 8; ++stage) {
                        const u32 mask = 1u << stage;
                        exchangeK[(stage & 1) * 256 + lane] = xq;
                        it.barrier(sycl::access::fence_space::local_space);
                        const float peer = exchangeK[(stage & 1) * 256 + (lane ^ mask)];
                        xq = (lane & mask) != 0 ? peer - xq : xq + peer;
                    }
                    xq *= 0.0625f;
                    const float magnitude = sycl::fabs(xq);
                    const float waveMax = wave_max(sg, magnitude);
                    if ((lane & 31u) == 0) peaksK[lane / 32] = waveMax;
                    it.barrier(sycl::access::fence_space::local_space);
                    float maximum = 0;
#pragma unroll
                    for (u32 w = 0; w < 8; ++w) maximum = sycl::fmax(maximum, peaksK[w]);
                    const u32 key_order = magnitude == maximum ? (lane & 31u) * 8u + (lane >> 5) : 256u;
                    const u32 waveOrder = wave_min(sg, key_order);
                    if ((lane & 31u) == 0) ordersQ[lane / 32] = waveOrder;
                    it.barrier(sycl::access::fence_space::local_space);
                    u32 order = 256;
#pragma unroll
                    for (u32 w = 0; w < 8; ++w) order = sycl::min(order, u32(ordersQ[w]));
                    const u32 outlier = order / 8 + (order % 8) * 32;
                    const float waveSecond = wave_max(sg, lane != outlier ? magnitude : 0.0f);
                    if ((lane & 31u) == 0) peaksV[lane / 32] = waveSecond;
                    it.barrier(sycl::access::fence_space::local_space);
                    float second = 0;
#pragma unroll
                    for (u32 w = 0; w < 8; ++w) second = sycl::fmax(second, peaksV[w]);
                    const float scaleQ = first_lane(sg, second * (1.0f / 127.0f));
                    const int code = quantize(xq, scaleQ);
                    codesK[lane] = u32(code) & 255u;
                    const u32 headBase = outputIndex * 256u;
                    if (lane == outlier) query[headBase + 66] = sycl::fma(-float(code), scaleQ, xq);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (lane < 64) {
                        query[headBase + lane] = as_float(codesK[4 * lane] | (codesK[4 * lane + 1] << 8) |
                                                          (codesK[4 * lane + 2] << 16) | (codesK[4 * lane + 3] << 24));
                    } else if (lane == 64) {
                        query[headBase + 64] = scaleQ;
                    } else if (lane == 65) {
                        query[headBase + 65] = as_float(outlier);
                    }
                } else {
                    query[element] = normalized;
                }
                gate[element] = bf(queryAndGate[outputIndex * 512u + 256u + lane]);
            } else {
                if constexpr (APPEND) {
                    float xk = bf(normalized), xv = valueIn;
#pragma unroll
                    for (u32 stage = 0; stage < 8; ++stage) {
                        const u32 mask = 1u << stage;
                        exchangeK[(stage & 1) * 256 + lane] = xk;
                        exchangeV[(stage & 1) * 256 + lane] = xv;
                        it.barrier(sycl::access::fence_space::local_space);
                        const float peerK = exchangeK[(stage & 1) * 256 + (lane ^ mask)];
                        const float peerV = exchangeV[(stage & 1) * 256 + (lane ^ mask)];
                        xk = (lane & mask) != 0 ? peerK - xk : xk + peerK;
                        xv = (lane & mask) != 0 ? peerV - xv : xv + peerV;
                    }
                    xk *= 0.0625f;
                    xv *= 0.0625f;
                    const float waveK = wave_max(sg, sycl::fabs(xk));
                    const float waveV = wave_max(sg, sycl::fabs(xv));
                    if ((lane & 31u) == 0) {
                        peaksK[lane / 32] = waveK;
                        peaksV[lane / 32] = waveV;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    float kPeak = 0, vPeak = 0;
#pragma unroll
                    for (u32 w = 0; w < 8; ++w) {
                        kPeak = sycl::fmax(kPeak, peaksK[w]);
                        vPeak = sycl::fmax(vPeak, peaksV[w]);
                    }
                    const u32 kHalf = f32tof16(kPeak * (1.0f / 127.0f));
                    const u32 vHalf = f32tof16(vPeak * (1.0f / 127.0f));
                    codesK[lane] = u32(quantize(xk, f16tof32(kHalf))) & 255u;
                    codesV[lane] = u32(quantize(xv, f16tof32(vHalf))) & 255u;
                    it.barrier(sycl::access::fence_space::local_space);
                    const u32 base = cacheBase + ((physicalPage * 64u + place % 64u) * args.kvHeads + (gx - args.heads)) * 129u;
                    if (lane < 64) {
                        cache[base + lane] = codesK[4 * lane] | (codesK[4 * lane + 1] << 8) | (codesK[4 * lane + 2] << 16) |
                                             (codesK[4 * lane + 3] << 24);
                    } else if (lane < 128) {
                        const u32 word = lane - 64;
                        cache[base + 64 + word] = codesV[4 * word] | (codesV[4 * word + 1] << 8) | (codesV[4 * word + 2] << 16) |
                                                  (codesV[4 * word + 3] << 24);
                    } else if (lane == 128) {
                        cache[base + 128] = kHalf | (vHalf << 16);
                    }
                } else {
                    key[element] = normalized;
                }
            }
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

SHIFTER_SYCL_KERNEL(prepare_qkv) {
    if (d.link && d.link->counted() && !d.indirect) d.link->stamps ? prepare<false, false, false, false, true, true>(queue, d) : prepare<false, false, false, false, true>(queue, d);
    else prepare<false, false, false>(queue, d);
}
SHIFTER_SYCL_KERNEL(prepare_qkv_axes) { prepare<false, false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(prepare_qkv_slots) { prepare<true, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(prepare_append_slots) { prepare<true, true, false>(queue, d); }
SHIFTER_SYCL_KERNEL(prepare_append_qcodes) { prepare<true, true, true>(queue, d); }

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess qkv_access{"prepare_qkv", &attn::access::prepare<false, false, false>};
static const shifter_sycl::RegisterAccess qkv_axes_access{"prepare_qkv_axes", &attn::access::prepare<false, false, false, true>};
static const shifter_sycl::RegisterAccess qkv_slots_access{"prepare_qkv_slots", &attn::access::prepare<true, false, false>};
static const shifter_sycl::RegisterAccess append_slots_access{"prepare_append_slots", &attn::access::prepare<true, true, false>};
static const shifter_sycl::RegisterAccess append_qcodes_access{"prepare_append_qcodes", &attn::access::prepare<true, true, true>};

// 256 work-items of sub-groups of 32: 8 threads; local memory: `work` alone (the other buffers are of the other forms).
static const shifter_sycl::RegisterLinkUse qkv_link{"prepare_qkv", [](const shifter_sycl::Dispatch& d) { return waits_first(d, 8, 256 * 4); }};
