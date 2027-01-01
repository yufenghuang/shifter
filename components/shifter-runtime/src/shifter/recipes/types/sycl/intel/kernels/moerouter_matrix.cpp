// XMX router kernels:
//   moe_logits_gemm         dense_m8 ROUTER_M8=1 (direct_router_m8: the B70's tiled prefill router, 8x16x16 fp16 DPAS)
//   moe_router_matrix       moe_router_matrix (decode router on the XMX engines, subgroup 16)
//   moe_pack_router_matrix  moefuse (bf16 router plane in 16-row tiles for moe_router_matrix)
// The two XMX parts (moe_logits_gemm, the logits of moe_router_matrix) are ESIMD DPAS in moerouter_xmx.cpp: the joint_matrix_apply
// element fill compiled but stored nothing on this IGC (D56).
#include "moerouter_common.h"
#include "moerouter_link.h"
#include "moefuse_common.h"
#include "moefuse_access.h"

using namespace mr;

namespace {

struct Args { u32 tokens, flags, routeBase, copyRouter, reserved, xpfChunks; };


}  // namespace

// ---- dense_m8 (ROUTER_M8): 128 threads, a 64 x 64 (rows x tokens) output tile per workgroup ---------------------------
// Eight subgroups of 16, each 4 x 1 C tiles
// (subgroup s = wave s / 2, token half s % 2), the same per-tile accumulation (k ascending from zero).
// moe_logits_gemm: ESIMD in moerouter_xmx.cpp (the joint_matrix_apply fill stored nothing).

// ---- moefuse: moe_pack_router_matrix --------------------------------------------------------------------------------
SHIFTER_SYCL_KERNEL(moe_pack_router_matrix) {
    const u32* gateBank = d.binding<const u32>(0);
    const u32* upBank = d.binding<const u32>(1);
    u32* out = d.binding<u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
        const u32 word = u32(it.get_global_id(2));
        if (word >= 272 * 1024) return;
        const u32 pair = word % 8, lane = word / 8 % 16;
        const u32 tile = word / 128, row = sycl::min(tile / 128 * 16 + lane, 256u);
        const u32 column = tile % 128 * 16 + pair * 2;
        const u32 fx = row < 256 ? gateBank[row * 2048 + column] : upBank[column];
        const u32 fy = row < 256 ? gateBank[row * 2048 + column + 1] : upBank[column + 1];
        const u32 lo = (fx + 0x7fff + ((fx >> 16) & 1u)) >> 16;
        const u32 hi = (fy + 0x7fff + ((fy >> 16) & 1u)) >> 16;
        out[word] = lo | (hi << 16);
    });
}

// ---- moe_router_matrix ----------------------------------------------------------------------------------------------
namespace {
constexpr u32 SPLITS = 16, Columns = 2048, RouterRows = 257, Logits = 512, LogitTiles = (RouterRows + 15) / 16;
constexpr u32 RecCount = 136, RecDistinct = 137, RecJobs = 140, RecMask = 204, RecRoutes = 268;
constexpr u32 Rotation = 4096;
constexpr u32 SignR = 256 * (2 * 1024 + 4096) + 6144;
constexpr u32 SignSharedGate = SignR + 4096, SignSharedUp = SignR + 6144;
constexpr float H = 0.04419417382415922f;
}  // namespace

namespace mr { void router_matrix_logits(sycl::queue& queue, const shifter_sycl::Dispatch& d, u32 tokens, u32 logits); }

namespace {

// One dispatch, two kernels: the ESIMD logits (moerouter_xmx.cpp), then the input rotation and, in work-group 0, the expert selection
// the original's last scoring work-group runs (it elects itself with an atomic counter; the kernel boundary orders the two here).
// WIDE: 9 to 32 tokens in the scratch layout of moefuse::wide, where the selection is a third launch (one group of 32 subgroups).
template<bool WIDE>
void router_matrix(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 ROTATED = WIDE ? moefuse::wide::XR : Rotation, KIND = WIDE ? moefuse::wide::XR_KIND : 16384;
    const auto args = d.constants<Args>();
    mr::router_matrix_logits(queue, d, args.tokens, WIDE ? moefuse::wide::LOGITS : Logits);
    const std::byte* aux = d.binding<const std::byte>(4);
    const std::uint16_t* plane = d.binding<const std::uint16_t>(5);
    const sycl::float2* hidden = d.binding<const sycl::float2>(6);
    u32* scratch = d.binding<u32>(7);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> chosen(64, h), traversed(256, h), destinations(256, h);
        sycl::local_accessor<sycl::float4, 1> exchanged(2 * 2 * 256, h);
        h.parallel_for(shifter_sycl::range(d.groups, 16 * SPLITS), [=](sycl::nd_item<3> it) MR_SG(16) {
            const auto sg = it.get_sub_group();
            const u32 gx = u32(it.get_group(2)), tid = u32(it.get_local_linear_id());
            if (gx >= LogitTiles) {
                // ---- rotateInput ----
                const u32 task = gx - LogitTiles, thread = tid;
                const u32 token = task / 3, kind = task % 3;
                const u32 signOffset = kind == 0 ? SignR : kind == 1 ? SignSharedGate : SignSharedUp;
                const u32 column = thread * 8;
                float values[8];
#pragma unroll
                for (u32 j = 0; j < 4; ++j) {
                    const sycl::float2 x = hidden[token * (Columns / 2) + column / 2 + j];
                    const u32 bytes = *reinterpret_cast<const u32*>(aux + signOffset + column + (j & 2u) * 2);
                    const u32 offset = (j & 1u) * 16;
                    values[j * 2] = ((bytes >> offset) & 255u) == 255u ? -x.x() : x.x();
                    values[j * 2 + 1] = ((bytes >> (offset + 8)) & 255u) == 255u ? -x.y() : x.y();
                }
                if (kind != 0 && *reinterpret_cast<const u32*>(aux + signOffset) == 0x02020202u) {     // a BF16 shared expert is not rotated
#pragma unroll
                    for (u32 j = 0; j < 8; ++j) scratch[ROTATED + kind * KIND + token * Columns + column + j] = bf16_bits(values[j]);
                    return;
                }
#pragma unroll
                for (u32 dd = 1; dd <= 4; dd <<= 1) {
#pragma unroll
                    for (u32 j = 0; j < 8; ++j) {
                        if ((j & dd) == 0) {
                            const float a = values[j], b = values[j + dd];
                            values[j] = a + b;
                            values[j + dd] = a - b;
                        }
                    }
                }
                sycl::float4 low(values[0], values[1], values[2], values[3]);
                sycl::float4 high(values[4], values[5], values[6], values[7]);
#pragma unroll
                for (u32 stage = 0; stage < 6; ++stage) {
                    const u32 mask = 1u << stage;
                    const float sign = (thread & mask) ? -1.f : 1.f;
                    sycl::float4 peerLo, peerHi;
                    if (stage < 2) {
                        peerLo = sycl::permute_group_by_xor(sg, low, mask);
                        peerHi = sycl::permute_group_by_xor(sg, high, mask);
                    } else {
                        const u32 ping = stage & 1;
                        exchanged[(ping * 2 + 0) * 256 + thread] = low;
                        exchanged[(ping * 2 + 1) * 256 + thread] = high;
                        sycl::group_barrier(it.get_group());
                        peerLo = exchanged[(ping * 2 + 0) * 256 + (thread ^ mask)];
                        peerHi = exchanged[(ping * 2 + 1) * 256 + (thread ^ mask)];
                    }
                    low = sycl::fma(low, sycl::float4(sign), peerLo);
                    high = sycl::fma(high, sycl::float4(sign), peerHi);
                }
                const u32 base = ROTATED + kind * KIND + token * Columns + column;
#pragma unroll
                for (u32 j = 0; j < 8; ++j) {
                    const float y = (j < 4 ? low[j] : high[j - 4]) * H;
                    scratch[base + j] = bf16_bits(y);
                }
                if (kind == 0) {
                    const u32 packed = ROTATED + 3 * KIND + (token * Columns + column) / 2;
#pragma unroll
                    for (u32 j = 0; j < 4; ++j) {
                        const sycl::float4 x = j < 2 ? low : high;
                        const u32 offset = 2 * (j & 1u);
                        const u32 a = f32tof16(asf(bf16_bits(x[offset] * H)));
                        const u32 b = f32tof16(asf(bf16_bits(x[offset + 1] * H)));
                        scratch[packed + j] = a | (b << 16);
                    }
                }
                return;
            }
            // ---- the logits are in scratch (mr::router_matrix_logits ran first): work-group 0 selects the experts ----
            if (WIDE || gx != 0) return;
            const u32 lane = tid % 16;
            const u32 T = args.tokens;
            // ---- selectExperts ----
            {
                const u32 thread = tid, token = thread / 16;
                traversed[thread] = 0;
                destinations[thread] = 0;
                sycl::group_barrier(it.get_group());
                if (token < T) {
                    u32 keys[16];
                    // D80: plain loads. The logits were written by the previous launch of this dispatch, so the kernel boundary orders them;
                    // the device-scope atomic loads this replaces (the original reads them after an in-kernel election) cost 0.9-1.4 us per layer.
                    u32 raw16[16];
#pragma unroll
                    for (u32 j = 0; j < 16; ++j) raw16[j] = scratch[Logits + token * RouterRows + lane * 16 + j];
#pragma unroll
                    for (u32 j = 0; j < 16; ++j) {
                        const u32 expert = lane * 16 + j;
                        u32 bits = raw16[j];
                        if (bits == 0x80000000u) bits = 0;
                        const u32 ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                        keys[j] = ((ordered >> 16) << 8) | (255u - expert);
                    }
                    u32 experts[8];
                    float scores[8];
#pragma unroll
                    for (u32 r = 0; r < 8; ++r) {
                        u32 maximum = 0;
#pragma unroll
                        for (u32 j = 0; j < 16; ++j) maximum = sycl::max(maximum, keys[j]);
                        maximum = sycl::reduce_over_group(sg, maximum, sycl::maximum<u32>());
#pragma unroll
                        for (u32 j = 0; j < 16; ++j) if (keys[j] == maximum) keys[j] = 0;
                        experts[r] = 255u - (maximum & 255u);
                        const u32 encoded = maximum >> 8;
                        scores[r] = asf(((encoded & 0x8000u) ? (encoded ^ 0x8000u) : (~encoded & 65535u)) << 16);
                    }
                    float coeff[8];
                    float denominator = 0;
#pragma unroll
                    for (u32 r = 0; r < 8; ++r) {
                        coeff[r] = vexp(scores[r] - scores[0]);
                        denominator += coeff[r];
                    }
                    if (lane < 8) {
                        u32 expert = 0;
                        float mine = 0;
#pragma unroll
                        for (u32 r = 0; r < 8; ++r) if (lane == r) { expert = experts[r]; mine = coeff[r]; }
                        u32 rank = 0;
#pragma unroll
                        for (u32 r = 0; r < 8; ++r) rank += experts[r] < expert ? 1u : 0u;
                        chosen[token * 8 + rank] = expert;
                        sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(traversed[expert]).fetch_or(1u << token);
                        sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(destinations[expert]).fetch_or(rank << (token * 4));
                        scratch[args.routeBase + token * 8 + rank] = expert;
                        scratch[args.routeBase + 64 + token * 9 + rank] = asu(vdiv(mine, denominator));
                    }
                    if (lane == 8) {
                        const float score = asf(scratch[Logits + token * RouterRows + 256]);
                        scratch[args.routeBase + 64 + token * 9 + 8] = asu(vdiv(1.f, 1.f + vexp(-score)));
                    }
                }
                sycl::group_barrier(it.get_group());
                if (token == 0) {
                    u32 offset = 0;
#pragma unroll
                    for (u32 wave = 0; wave < 4; ++wave) {
                        const u32 item = wave * 16 + lane;
                        const bool active = item < T * 8;
                        const u32 expert = active ? chosen[item] : 0;
                        const u32 mask = traversed[expert];
                        const bool first = active && (mask & ((1u << (item / 8)) - 1u)) == 0;
                        u32 ballot = 0;
                        sycl::ext::oneapi::group_ballot(sg, first).extract_bits(ballot);
                        if (first) {
                            const u32 at = args.routeBase + offset + sycl::popcount(ballot & ((1u << lane) - 1u));
                            scratch[at + RecJobs] = expert;
                            scratch[at + RecMask] = mask;
                            scratch[at + RecRoutes] = destinations[expert];
                        }
                        offset += sycl::popcount(ballot);
                    }
                    if (lane == 0) {
                        scratch[args.routeBase + RecDistinct] = offset;
                        scratch[args.routeBase + RecCount] = 0;
                    }
                }
            }
        });
    });
}

// The selection of router_matrix<false> for up to 32 tokens: the same keys, order and coefficients; the job list spans four rank words.
void select_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    namespace w = moefuse::wide;
    const u32 T = d.constants<Args>().tokens;
    u32* scratch = d.binding<u32>(7);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> chosen(w::JOBS, h), traversed(256, h), destinations(4 * 256, h);
        h.parallel_for(sycl::nd_range<1>(512, 512), [=](sycl::nd_item<1> it) MR_SG(16) {
            const auto sg = it.get_sub_group();
            const u32 thread = u32(it.get_local_linear_id()), token = thread / 16, lane = thread % 16;
            if (thread < 256) traversed[thread] = 0;
            destinations[thread] = 0;
            destinations[512 + thread] = 0;
            sycl::group_barrier(it.get_group());
            if (token < T) {
                u32 keys[16];
#pragma unroll
                for (u32 j = 0; j < 16; ++j) {
                    const u32 expert = lane * 16 + j;
                    u32 bits = scratch[w::LOGITS + token * w::ROUTER_ROWS + expert];
                    if (bits == 0x80000000u) bits = 0;
                    const u32 ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    keys[j] = ((ordered >> 16) << 8) | (255u - expert);
                }
                u32 experts[8];
                float scores[8], coeff[8];
#pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    u32 maximum = 0;
#pragma unroll
                    for (u32 j = 0; j < 16; ++j) maximum = sycl::max(maximum, keys[j]);
                    maximum = sycl::reduce_over_group(sg, maximum, sycl::maximum<u32>());
#pragma unroll
                    for (u32 j = 0; j < 16; ++j) if (keys[j] == maximum) keys[j] = 0;
                    experts[r] = 255u - (maximum & 255u);
                    const u32 encoded = maximum >> 8;
                    scores[r] = asf(((encoded & 0x8000u) ? (encoded ^ 0x8000u) : (~encoded & 65535u)) << 16);
                }
                float denominator = 0;
#pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    coeff[r] = vexp(scores[r] - scores[0]);
                    denominator += coeff[r];
                }
                if (lane < 8) {
                    u32 expert = 0, rank = 0;
                    float mine = 0;
#pragma unroll
                    for (u32 r = 0; r < 8; ++r) if (lane == r) { expert = experts[r]; mine = coeff[r]; }
#pragma unroll
                    for (u32 r = 0; r < 8; ++r) rank += experts[r] < expert ? 1u : 0u;
                    chosen[token * 8 + rank] = expert;
                    const auto set = [](u32& word, u32 bits) {
                        sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(word).fetch_or(bits);
                    };
                    set(traversed[expert], 1u << token);
                    set(destinations[(token >> 3) * 256 + expert], rank << ((token & 7u) * 4));
                    scratch[w::REC_SEL + token * 8 + rank] = expert;
                    scratch[w::REC_COEF + token * 9 + rank] = asu(vdiv(mine, denominator));
                }
                if (lane == 8) {
                    const float score = asf(scratch[w::LOGITS + token * w::ROUTER_ROWS + 256]);
                    scratch[w::REC_COEF + token * 9 + 8] = asu(vdiv(1.f, 1.f + vexp(-score)));
                }
            }
            sycl::group_barrier(it.get_group());
            if (token == 0) {
                u32 offset = 0, work = 0;
#pragma unroll 1
                for (u32 item = lane; item < w::JOBS; item += 16) {
                    const bool active = item < T * 8;
                    const u32 expert = active ? chosen[item] : 0;
                    const u32 mask = traversed[expert];
                    const bool first = active && (mask & ((1u << (item / 8)) - 1u)) == 0;
                    u32 ballot = 0;
                    sycl::ext::oneapi::group_ballot(sg, first).extract_bits(ballot);
                    if (first) {
                        const u32 at = offset + sycl::popcount(ballot & ((1u << lane) - 1u));
                        scratch[w::REC_DIST + at] = expert;
                        scratch[w::REC_MASK + at] = mask;
#pragma unroll
                        for (u32 k = 0; k < 4; ++k) scratch[w::REC_ROUTES + k * w::JOBS + at] = destinations[k * 256 + expert];
                    }
                    offset += sycl::popcount(ballot);
                    // the same expert as jobs of at most eight tokens
                    const u32 pieces = first ? (sycl::popcount(mask) + 7) / 8 : 0;
                    const u32 behind = sycl::exclusive_scan_over_group(sg, pieces, sycl::plus<u32>());
                    u32 left = first ? mask : 0;
#pragma unroll 1
                    for (u32 piece = 0; piece < 4; ++piece) {
                        if (piece >= pieces) break;
                        u32* job = scratch + w::WORK + (work + behind + piece) * w::WORK_WORDS;
                        u32 pairs[4] = {0, 0, 0, 0}, n = 0;
#pragma unroll
                        for (u32 k = 0; k < 8; ++k) {
                            if (left == 0) continue;
                            const u32 t = sycl::ctz(left);
                            left &= left - 1;
                            const u32 route = (destinations[(t >> 3) * 256 + expert] >> ((t & 7u) * 4)) & 15u;
                            pairs[k / 2] |= (t * 9 + route) << (16 * (k & 1u));
                            ++n;
                        }
                        job[0] = expert;
                        job[1] = n;
#pragma unroll
                        for (u32 k = 0; k < 4; ++k) job[2 + k] = pairs[k];
                    }
                    work += sycl::reduce_over_group(sg, pieces, sycl::plus<u32>());
                }
                if (lane == 0) {
                    scratch[w::REC_NDIST] = offset;
                    scratch[w::REC_NWORK] = work;
                }
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moe_router_matrix) {
    const u32 tokens = d.constants<Args>().tokens;
    if (tokens <= 8) return d.link && d.link->counted() ? mr::router_linked(queue, d, tokens) : router_matrix<false>(queue, d);
    router_matrix<true>(queue, d);
    select_wide(queue, d);
}
// With a link: one launch that waits, and signals once a group.
static const shifter_sycl::RegisterLinkUse moe_router_matrix_link{"moe_router_matrix", [](const shifter_sycl::Dispatch& d) {
    const u32 tokens = d.constants<Args>().tokens;
    if (!tokens || tokens > 8) return shifter_sycl::LinkUse{};
    const u32 groups = mr::router_groups(tokens);
    return shifter_sycl::LinkUse{groups, true, mr::router_early_bytes(), 16, mr::router_local_memory(tokens), 128, groups};
}};
static const shifter_sycl::RegisterAccess moe_router_matrix_access{"moe_router_matrix", &moefuse::access::router};
