// The router logits of moe_router_matrix (scoring work-groups 0 .. 16) in ESIMD: per work-group 16 experts, per
// subgroup (one ESIMD work-item) one k split; the A fragment is the tokens' hidden rows rounded to bf16, the B fragment the packed bf16
// router plane, both converted with the original's half(x) (subnormals flushed), the DPAS chain k ascending from zero, then the splits are
// summed in shared memory in split order and the bf16 bits of the sums are stored. moerouter_matrix.cpp runs the rest of the dispatch
// (input rotation, expert selection) as a second kernel; the SPMD joint_matrix fill of the original's fragments did not work on IGC.
#include "../native/pass/linked.h"
#include "esimd_common.h"
#include "moefuse_common.h"
#include "moerouter_link.h"

#include <stdexcept>

using namespace esx;

namespace mr {

// TILES tiles of eight tokens per load of the router rows; logits of token t at base + t * RouterRows
template<U32 TILES>
static void matrix_logits(sycl::queue& queue, const shifter_sycl::Dispatch& d, const U32 Logits) {
    struct Args { U32 tokens, flags, routeBase, copyRouter, reserved, xpfChunks; };
    constexpr U32 SPLITS = 16, Columns = 2048, RouterRows = 257, LogitTiles = (RouterRows + 15) / 16;
    const auto args = d.constants<Args>();
    const U32* plane = d.binding<const U32>(5);
    const float* hidden = d.binding<const float>(6);
    U32* scratch = d.binding<U32>(7);
    const shifter_sycl::Groups groups{LogitTiles, 1, 1};
    queue.parallel_for(shifter_sycl::range(groups, SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<TILES * SPLITS * 512>();
        const U32 gx = U32(it.get_group(2)), split = U32(it.get_local_id(2));
        const U32 T = args.tokens;
        const VU lane(0, 1);
        // D80: the loop of eight k steps was a chain of memory round trips (the trip count depends on `split`, so nothing was issued ahead).
        // The packed router rows of MR_BATCH steps are requested first (they come from HBM), then the activations (L2) and the DPAS chain of
        // those steps, k ascending from zero as before: the same arithmetic (hash-identical logits). Four steps: 5.45 -> 4.91 us per layer in
        // routerbench; all eight at once spill (6.2 us).
        constexpr U32 STEPS = Columns / (16 * SPLITS);
#ifndef MR_BATCH
#define MR_BATCH 4
#endif
        es::simd<float, 128> acc[TILES];
#pragma unroll
        for (U32 j = 0; j < TILES; ++j) acc[j] = 0.0f;
        // lane n: the 16 bf16 coefficients k .. k + 15 of expert gx * 16 + n (32 contiguous bytes); dword e = B rows 2e, 2e + 1
        const auto router_rows = [&](U32 step) SYCL_ESIMD_FUNCTION {
            const U32 k = (split + SPLITS * step) * 16;
            return es::simd<U32, 128>(es::gather<U32, 128, 8>(plane, VU((gx * Columns * 16 + k * 16) * 2 + lane * 32)));
        };
#pragma unroll
        for (U32 first = 0; first < STEPS; first += MR_BATCH) {
            es::simd<U32, 128> raw[MR_BATCH];
#pragma unroll
            for (U32 i = 0; i < MR_BATCH; ++i) raw[i] = router_rows(first + i);
#pragma unroll
            for (U32 i = 0; i < MR_BATCH; ++i) {
                const U32 k = (split + SPLITS * (first + i)) * 16;
                es::simd<half, 256> b;
#pragma unroll
                for (U32 e = 0; e < 8; ++e) {
                    const VU pair = raw[i].template select<16, 1>(e * 16);
                    bf16_b_pair(b, e, pair);
                }
#pragma unroll
                for (U32 j = 0; j < TILES; ++j) {
                    es::simd<half, 128> a;
#pragma unroll
                    for (U32 m = 0; m < 8; ++m) {
                        const U32 token = 8 * j + m < T - 1 ? 8 * j + m : T - 1;
                        a.template select<16, 1>(m * 16) = to_half(round_bf16_v(es::block_load<float, 16>(hidden + token * Columns + k)));
                    }
                    acc[j] = xmx::dpas<8, 8, float>(acc[j], b, a);
                }
            }
        }
#pragma unroll
        for (U32 j = 0; j < TILES; ++j) es::slm_block_store<float, 128>((j * SPLITS + split) * 512, acc[j]);
        es::fence<es::memory_kind::local>();
        es::barrier();
        // work item w: token w (and w + 16), experts gx * 16 + lane (the original's threads tid = w * 16 + lane)
#pragma unroll
        for (U32 part = 0; part < (TILES > 2 ? 2u : 1u); ++part) {
            const U32 token = split + part * SPLITS;
            if (token >= T) break;
            VF sum(0.0f);
#pragma unroll
            for (U32 j = 0; j < SPLITS; ++j) sum += es::slm_block_load<float, 16>(((token >> 3) * SPLITS + j) * 512 + (token & 7u) * 64);
            const VU raw = vu(sum);
            const VU rounded = (raw + 0x7fffu + ((raw >> 16) & 1u)) & 0xffff0000u;
            const VU row = VU(gx * 16) + lane;
            es::scatter(scratch, VU((Logits + token * RouterRows + row) * 4u), rounded, row < RouterRows);
        }
    });
}

void router_matrix_logits(sycl::queue& queue, const shifter_sycl::Dispatch& d, U32 tokens, U32 logits) {
    switch ((tokens + 7) / 8) {
    case 1: return matrix_logits<1>(queue, d, logits);
    case 2: return matrix_logits<2>(queue, d, logits);
    case 3: return matrix_logits<3>(queue, d, logits);
    case 4: return matrix_logits<4>(queue, d, logits);
    default: throw std::invalid_argument("the matrix router takes at most 32 tokens");
    }
}

// ---- The router as ONE launch: the form of moe_router_matrix that takes a link (native/pass/linked.h), one to eight rows. It waits, scores, selects, rotates the
// input for gate/up and signals. The split of the work is that of Radiance's router_gemm_topk_scatter_kernel (libr4d/r4d_moe.hip:3581, Apache-2.0; see
// NOTICE): one work-group for 16 experts, and the one that arrives last ranks the rows and writes the record. The arithmetic, and so every bit, is that of the
// two launches of the plain form (matrix_logits above, router_matrix in moerouter_matrix.cpp).
// Why one launch: gate/up waits for its count, and its groups take the local memory of every core that is free. All groups that add to the count are placed here before
// the first of those comes; with two launches the second, which wrote the record, could be shut out until every wait had run to its bound.
// The count of arrivals is REC_COUNT of the record: 0 between launches (the engine clears the scratch when it makes it, the plain form stores 0). Every scoring
// group adds to it on every way, also when its wait gave up, and the last one stores 0 again. The record of a pass that will be dropped is made of stale logits,
// any bits, and stays in range by construction (eight_largest).
// Read behind the wait: the hidden rows (binding 6), by ordinary loads, because every thread has dropped its L1 there (enter_fresh). The logits and the count go from
// group to group past L1.
namespace one {

constexpr U32 D = 2048, ROWS = 257, SCORING = 17, THREADS = 16, STEPS = D / (16 * THREADS);
constexpr U32 AHEAD = 4;                      // k steps of router rows a thread asks for in front of the wait, and has in flight behind it
constexpr U32 PLAIN_SIGN = 0x02020202u;       // a shared expert that is not rotated
constexpr float H512 = 0.04419417382415922f;
// local memory: the partial tiles, and when the logits are out the tables of the selection
constexpr U32 S_LAST = 0, S_CHOSEN = 64, S_MASK = S_CHOSEN + 256, S_ROUTE = S_MASK + 1024, S_END = S_ROUTE + 1024;

constexpr es::properties PAST_L1_STORE{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>, es::alignment<4>};
constexpr es::properties PAST_L1_LOAD{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
constexpr es::properties LINE{es::alignment<64>};

// Every stage leaves the sums of neighbours in the lower and the differences in the upper half, so the next index bit is always the lowest one; after nine stages
// the order is the original. Stages 1, 2, ..., 256 as in the wave kernels: the same bits.
SYCL_ESIMD_FUNCTION inline void hadamard512(es::simd<float, 512>& v) {
#pragma unroll
    for (U32 stage = 0; stage < 9; ++stage) {
        es::simd<float, 512> out;
#pragma unroll
        for (U32 i = 0; i < 16; ++i) {
            VF a = v.template select<16, 2>(i * 32), b = v.template select<16, 2>(i * 32 + 1);
            out.template select<16, 1>(i * 16) = a + b;
            out.template select<16, 1>(256 + i * 16) = a - b;
        }
        v = out;
    }
}

// 512 columns of one row for one reader: the routed experts (kind 0, also as f16 pairs), the shared expert's gate (1) and up (2)
SYCL_ESIMD_FUNCTION inline void rotate_block(const float* hidden, const U32* aux, U32* scratch, U32 token, U32 kind, U32 block) {
    constexpr U32 KIND = 16384;
    const U32 at = token * D + block * 512;
    const U32 signs = kind == 0 ? moefuse::AUX_SIGN_R : kind == 1 ? moefuse::AUX_SIGN_SG : moefuse::AUX_SIGN_SU;
    es::simd<float, 512> v;
#pragma unroll
    for (U32 i = 0; i < 4; ++i) v.template select<128, 1>(i * 128) = es::block_load<float, 128>(hidden + at + i * 128, LINE);
    es::simd<U32, 128> s = es::block_load<U32, 128>(aux + (signs + block * 512) / 4, es::properties{es::alignment<4>});
    const U32 first = es::block_load<U32, 1>(aux + signs / 4, es::properties{es::alignment<4>})[0];
    auto bytes = s.template bit_cast_view<std::uint8_t>();
#pragma unroll
    for (U32 i = 0; i < 32; ++i) {
        const VU flip = VU(es::simd<std::uint8_t, 16>(bytes.template select<16, 1>(i * 16)));
        VU x = vu(VF(v.template select<16, 1>(i * 16)));
        x.merge(VU(x ^ 0x80000000u), flip == 255u);
        v.template select<16, 1>(i * 16) = vf(x);
    }
    const bool plain = (kind != 0) & (first == PLAIN_SIGN);       // no short cut: every way uses the load
    if (!plain) {
        hadamard512(v);
        v *= H512;
    }
#pragma unroll
    for (U32 i = 0; i < 32; ++i) v.template select<16, 1>(i * 16) = round_bf16_v(VF(v.template select<16, 1>(i * 16)));
    constexpr es::properties OUT{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>, es::alignment<64>};
    float* out = reinterpret_cast<float*>(scratch) + moefuse::SCR_XR + kind * KIND + at;
#pragma unroll
    for (U32 i = 0; i < 4; ++i) es::block_store<float, 128>(out + i * 128, es::simd<float, 128>(v.template select<128, 1>(i * 128)), OUT);
    if (kind == 0) {
        es::simd<half, 512> h;
#pragma unroll
        for (U32 i = 0; i < 32; ++i) h.template select<16, 1>(i * 16) = VH(VF(v.template select<16, 1>(i * 16)));
        auto w = h.template bit_cast_view<U32>();
        U32* packed = scratch + moefuse::SCR_XR + 3 * KIND + at / 2;
#pragma unroll
        for (U32 i = 0; i < 2; ++i) es::block_store<U32, 128>(packed + i * 128, es::simd<U32, 128>(w.template select<128, 1>(i * 128)), OUT);
    }
}

// True in every thread of the scoring group that arrives last. The logits of every thread are in memory before its group counts.
SYCL_ESIMD_FUNCTION inline bool arrive_last(const shifter_sycl::chain::Link& link, U32* arrivals, U32 thread) {
    es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
    es::barrier();
    if (thread == 0) {
        const es::simd<U32, 1> before = es::atomic_update<es::atomic_op::add, U32, 1>(arrivals, es::simd<U32, 1>(0u), es::simd<U32, 1>(1u));
        es::slm_block_store<U32, 1>(S_LAST, es::simd<U32, 1>(before[0] == SCORING - 1 ? 1u : 0u));
        // The word was not 0 at the start: the pass is dropped, and its repetition without links puts the 0 there.
        es::atomic_update<es::atomic_op::store, U32, 1>(link.failed, es::simd<U32, 1>(0u), es::simd<U32, 1>(link.target | 1u), before >= SCORING);
        es::fence<es::memory_kind::local>();
    }
    es::barrier();
    return es::slm_block_load<U32, 1>(S_LAST)[0] != 0;
}

struct Picked { es::simd<U32, 8> expert, rank; es::simd<float, 8> weight; };      // rank: place among the eight by expert number

// The eight largest logits of a row, ties to the lower expert: the sortable key of the wave kernels, picked by an unsigned maximum. For any bits the keys differ
// (255 - expert in the low byte), so these are eight different experts in 0 .. 255 with ranks 0 .. 7, and there are at most 8 T jobs; only the weights are data.
SYCL_ESIMD_FUNCTION inline Picked eight_largest(const U32* logits) {
    es::simd<U32, 256> key;
#pragma unroll
    for (U32 i = 0; i < 4; ++i) key.template select<64, 1>(i * 64) = es::block_load<U32, 64>(logits + i * 64, PAST_L1_LOAD);
#pragma unroll
    for (U32 i = 0; i < 16; ++i) {
        VU bits = key.template select<16, 1>(i * 16);
        bits.merge(VU(0u), bits == 0x80000000u);
        const VU ordered = pick((bits & 0x80000000u) != 0, VU(~bits), VU(bits | 0x80000000u));
        key.template select<16, 1>(i * 16) = ((ordered >> 16) << 8) | (VU(255u - i * 16) - VU(0, 1));
    }
    es::simd<U32, 8> expert;
    es::simd<float, 8> score;
#pragma unroll
    for (U32 r = 0; r < 8; ++r) {
        VU top = key.template select<16, 1>(0);
#pragma unroll
        for (U32 i = 1; i < 16; ++i) top = es::max<U32>(top, VU(key.template select<16, 1>(i * 16)));
        const U32 best = es::hmax<U32>(top);
#pragma unroll
        for (U32 i = 0; i < 16; ++i) {
            VU row = key.template select<16, 1>(i * 16);
            row.merge(VU(0u), row == best);
            key.template select<16, 1>(i * 16) = row;
        }
        expert[r] = 255u - (best & 255u);
        const U32 encoded = best >> 8;
        score[r] = sycl::bit_cast<float>(((encoded & 0x8000u) ? (encoded ^ 0x8000u) : (~encoded & 65535u)) << 16);
    }
    Picked p;
    p.expert = expert;
    const float first = score[0];
    VF x(0.0f);
    x.template select<8, 1>(0) = score - first;
    VF e = es::exp2(VF(x * 1.44269504f));
    float total = 0;
#pragma unroll
    for (U32 r = 0; r < 8; ++r) total += float(e[r]);
    p.weight = e.template select<8, 1>(0) * es::inv(es::simd<float, 1>(total))[0];
    es::simd<U32, 8> rank(0u);
#pragma unroll
    for (U32 r = 0; r < 8; ++r) {
        const U32 other = expert[r];
        rank.merge(es::simd<U32, 8>(rank + 1u), expert > other);
    }
    p.rank = rank;
    return p;
}

// The last group: selection of every row (threads 0 .. T - 1 take one each) and the list by expert, in the layout of moefuse_common.h.
SYCL_ESIMD_FUNCTION inline void rank_rows(const U32* logits, U32* record, U32 T, U32 thread) {
    if (thread < 8) es::slm_block_store<U32, 64>(S_MASK + thread * 256, es::simd<U32, 64>(0u));
    es::fence<es::memory_kind::local>();
    es::barrier();
    if (thread < T) {
        const U32* row = logits + thread * ROWS;
        Picked p = eight_largest(row);
        const es::simd<U32, 8> at = p.rank + thread * 8;
        es::slm_scatter<U32, 8>(es::simd<U32, 8>(at * 4 + S_CHOSEN), p.expert);
        es::slm_atomic_update<es::atomic_op::bit_or, U32, 8>(es::simd<U32, 8>(p.expert * 4 + S_MASK), es::simd<U32, 8>(1u << thread));
        es::slm_atomic_update<es::atomic_op::bit_or, U32, 8>(es::simd<U32, 8>(p.expert * 4 + S_ROUTE), es::simd<U32, 8>(p.rank << (thread * 4)));
        es::scatter<U32, 8>(record + moefuse::REC_SEL, es::simd<U32, 8>(at * 4), p.expert, PAST_L1_STORE);
        const es::simd<U32, 8> weight = p.weight.template bit_cast_view<U32>();
        es::scatter<U32, 8>(record + moefuse::REC_COEF, es::simd<U32, 8>((p.rank + thread * 9) * 4), weight, PAST_L1_STORE);
        const es::simd<float, 1> gate = es::block_load<float, 1>(reinterpret_cast<const float*>(row) + 256, PAST_L1_LOAD);
        const es::simd<float, 1> denominator = 1.0f + es::exp2(es::simd<float, 1>(-gate * 1.44269504f));
        es::block_store<float, 1>(reinterpret_cast<float*>(record) + moefuse::REC_COEF + thread * 9 + 8, es::simd<float, 1>(es::inv(denominator)), PAST_L1_STORE);
    }
    es::fence<es::memory_kind::local>();
    es::barrier();
    if (thread != 0) return;
    U32 count = 0;
#pragma unroll
    for (U32 part = 0; part < 4; ++part) {
        if (part * 2 >= T) break;
        const VU item = VU(part * 16) + VU(0, 1);
        const es::simd_mask<16> active = item < T * 8;
        VU expert = es::slm_block_load<U32, 16>(S_CHOSEN + part * 64);
        expert.merge(VU(0u), !active);
        const VU mask = es::slm_gather<U32, 16>(VU(expert * 4 + S_MASK)), routes = es::slm_gather<U32, 16>(VU(expert * 4 + S_ROUTE));
        const es::simd_mask<16> first = active & ((mask & ((VU(1u) << (item >> 3)) - 1u)) == 0);
        const U32 ballot = es::pack_mask(first);
        const VU before = es::cbit(VU(VU(ballot) & ((VU(1u) << VU(0, 1)) - 1u)));
        const VU at = (before + count) * 4;
        es::scatter<U32, 16>(record + moefuse::REC_DIST, at, expert, first, PAST_L1_STORE);
        es::scatter<U32, 16>(record + moefuse::REC_MASK, at, mask, first, PAST_L1_STORE);
        es::scatter<U32, 16>(record + moefuse::REC_ROUTES, at, routes, first, PAST_L1_STORE);
        count += es::cbit(ballot);
    }
    es::simd<U32, 2> tail;
    tail[0] = 0;               // the arrivals, for the next launch
    tail[1] = count;
    static_assert(moefuse::REC_NDIST == moefuse::REC_COUNT + 1);
    es::block_store<U32, 2>(record + moefuse::REC_COUNT, tail, PAST_L1_STORE);
}

// ROW: rows of the DPAS tile
template<U32 ROW, bool STAMPED>
void router(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    struct Args { U32 tokens, flags, routeBase, copyRouter, reserved, xpfChunks; };
    namespace chain = shifter_sycl::chain;
    const auto args = d.constants<Args>();
    const U32 T = args.tokens;
    const U32* aux = d.binding<const U32>(4);
    const U32* plane = d.binding<const U32>(5);
    const float* hidden = d.binding<const float>(6);
    U32* scratch = d.binding<U32>(7);
    U32* record = scratch + args.routeBase;
    const chain::Link link = *d.link;
    queue.parallel_for(shifter_sycl::range({router_groups(T), 1, 1}, THREADS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr U32 PART = ROW * 64;
        es::slm_init<(THREADS * PART > S_END ? THREADS * PART : S_END)>();
        const U32 gx = U32(it.get_group(2)), thread = U32(it.get_local_id(2));
        chain::Clocked<STAMPED> clock;
        clock.start();
        // The kernel's arguments are loads too: used here by every thread, so that none ends with one in flight (the store is never made).
        const std::uint64_t arguments = reinterpret_cast<std::uint64_t>(aux) ^ reinterpret_cast<std::uint64_t>(plane) ^ reinterpret_cast<std::uint64_t>(hidden) ^
                                        reinterpret_cast<std::uint64_t>(scratch) ^ reinterpret_cast<std::uint64_t>(record) ^ (std::uint64_t(T) << 32);
        if (arguments == 0x5eed5eed5eedull) es::slm_block_store<U32, 1>(0, es::simd<U32, 1>(0u));

        if (gx >= SCORING) {                            // the rotated input: a thread for 512 columns, four threads for a row and a reader of it
            if (chain::enter_fresh(link, thread, 0)) {
                clock.ready();
                const U32 pair = (gx - SCORING) * 4 + (thread >> 2), token = pair * 171 >> 9;       // pair / 3, no division
                if (pair < 3 * T) rotate_block(hidden, aux, scratch, token, pair - 3 * token, thread & 3);
            }
            chain::signal(link, thread);
            clock.stamp(link, gx, thread);
            return;
        }

        // lane n: the 16 bf16 coefficients k .. k + 15 of expert gx * 16 + n (32 contiguous bytes), as in matrix_logits
        const auto rows_at = [&](U32 step) SYCL_ESIMD_FUNCTION { return VU((gx * D * 16 + (thread + THREADS * step) * 256) * 2 + VU(0, 1) * 32); };
        const auto router_rows = [&](U32 step) SYCL_ESIMD_FUNCTION { return es::simd<U32, 128>(es::gather<U32, 128, 8>(plane, rows_at(step))); };
        // In front of the wait: half of the weights. The thread that looks keeps no load in flight; it asks for its share to come into the L2.
        es::simd<U32, 128> raw[AHEAD];
#pragma unroll
        for (U32 i = 0; i < AHEAD; ++i) raw[i] = 0u;
        if (thread != 0) {
#pragma unroll
            for (U32 i = 0; i < AHEAD; ++i) raw[i] = router_rows(i);
        } else {
#pragma unroll
            for (U32 i = 0; i < AHEAD; ++i)
                es::prefetch<U32, 128, 8>(plane, rows_at(i), es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>});
        }
        es::fence<std::uint8_t(0x80)>();                // no access moves across (no instruction)
        if (chain::enter_fresh(link, thread, 0)) {
            clock.ready();
            if (thread == 0) {
#pragma unroll
                for (U32 i = 0; i < AHEAD; ++i) raw[i] = router_rows(i);
            }
            es::simd<float, ROW * 16> acc(0.0f);
#pragma unroll
            for (U32 step = 0; step < STEPS; ++step) {
                es::simd<U32, 128>& now = raw[step % AHEAD];
                es::simd<half, 256> b;
#pragma unroll
                for (U32 e = 0; e < 8; ++e) bf16_b_pair(b, e, VU(now.template select<16, 1>(e * 16)));
                if (step + AHEAD < STEPS) now = router_rows(step + AHEAD);
                const U32 k = (thread + THREADS * step) * 16;
                es::simd<half, ROW * 16> a;
#pragma unroll
                for (U32 m = 0; m < ROW; ++m) {
                    const U32 token = m < T - 1 ? m : T - 1;
                    a.template select<16, 1>(m * 16) = to_half(round_bf16_v(es::block_load<float, 16>(hidden + token * D + k, LINE)));
                }
                acc = xmx::dpas<8, ROW, float>(acc, b, a);
            }
            es::slm_block_store<float, ROW * 16>(thread * PART, acc);
            es::fence<es::memory_kind::local>();
            es::barrier();
            if (thread < T) {
                VF sum(0.0f);
#pragma unroll
                for (U32 j = 0; j < THREADS; ++j) sum += es::slm_block_load<float, 16>(j * PART + thread * 64);
                VF rounded = round_bf16_v(sum);
                float* out = reinterpret_cast<float*>(scratch) + moefuse::SCR_LOGITS + thread * ROWS + gx * 16;
                if (gx < SCORING - 1) es::block_store<float, 16>(out, rounded, PAST_L1_STORE);
                else es::block_store<float, 1>(out, es::simd<float, 1>(rounded.template select<1, 1>(0)), PAST_L1_STORE);
            }
        } else {
#pragma unroll
            for (U32 i = 0; i < AHEAD; ++i) settle(raw[i]);
        }
        if (arrive_last(link, record + moefuse::REC_COUNT, thread)) rank_rows(scratch + moefuse::SCR_LOGITS, record, T, thread);
        chain::signal(link, thread);
        clock.stamp(link, gx, thread);
    });
}
template<bool STAMPED> void router_of(sycl::queue& queue, const shifter_sycl::Dispatch& d, U32 tokens) {
    if (tokens <= 1) router<1, STAMPED>(queue, d);
    else if (tokens <= 2) router<2, STAMPED>(queue, d);
    else if (tokens <= 4) router<4, STAMPED>(queue, d);
    else router<8, STAMPED>(queue, d);
}

}  // namespace one

void router_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d, U32 tokens) {
    if (!tokens || tokens > 8) throw std::logic_error("the linked router takes one to eight tokens");    // link_use says so
    if (d.link->stamps) one::router_of<true>(queue, d, tokens);
    else one::router_of<false>(queue, d, tokens);
}

}  // namespace mr

// moe_logits_gemm (dense_m8, ROUTER_M8): router logits of a prefill chunk, a 64 x 64 (experts x tokens) tile per work-group, four
// wave32 subgroups of 32 x 32 (4 x 2 C tiles). The original's wave32 fragment formulas are the SIMD32 DPAS register layout, so each
// coopMatMulAdd is one DPAS on the logical tiles: A = 8 router rows x 16 columns, B = 16 columns x 16 tokens, both half(roundBF16(x)).
SHIFTER_SYCL_KERNEL(moe_logits_gemm) {
    struct RouterGeometry { U32 width, experts, tokens, expertTiles, packedRoutes; };
    const auto args = d.constants<RouterGeometry>();
    const float* routed = d.binding<const float>(0);
    const float* sharedGate = d.binding<const float>(1);
    const float* inputs = d.binding<const float>(2);
    float* logits = d.binding<float>(3);
    queue.parallel_for(shifter_sycl::range(d.groups, 4), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const U32 group = U32(it.get_group(2)), wave = U32(it.get_local_id(2));
        const U32 rows = args.experts + 1, columns = args.width, tokens = args.tokens;
        const U32 tiles = (rows + 63) / 64;
        const U32 r = group % tiles * 64 + (wave / 2) * 32;
        const U32 t = group / tiles * 64 + (wave % 2) * 32;
        es::simd<float, 128> c[4][2];
#pragma unroll
        for (U32 i = 0; i < 4; ++i)
#pragma unroll
            for (U32 j = 0; j < 2; ++j) c[i][j] = 0.0f;
        for (U32 k = 0; k < columns; k += 16) {
            es::simd<half, 256> b[2];
#pragma unroll
            for (U32 j = 0; j < 2; ++j) {
                es::simd<float, 256> tmp;
#pragma unroll
                for (U32 n = 0; n < 16; ++n) {
                    const U32 token = t + j * 16 + n < tokens - 1 ? t + j * 16 + n : tokens - 1;
                    tmp.template select<16, 1>(n * 16) = round_bf16_v(es::block_load<float, 16>(inputs + token * columns + k));
                }
                b[j] = vnni_b(tmp);
            }
#pragma unroll
            for (U32 i = 0; i < 4; ++i) {
                es::simd<half, 128> a;
#pragma unroll
                for (U32 e = 0; e < 8; ++e) {
                    const U32 logical = r + i * 8 + e < rows - 1 ? r + i * 8 + e : rows - 1;
                    const float* src = logical == args.experts ? sharedGate + k : routed + logical * columns + k;
                    a.template select<16, 1>(e * 16) = to_half(round_bf16_v(es::block_load<float, 16>(src)));
                }
#pragma unroll
                for (U32 j = 0; j < 2; ++j) c[i][j] = xmx::dpas<8, 8, float>(c[i][j], b[j], a);
            }
        }
        const VU n(0, 1);
#pragma unroll
        for (U32 i = 0; i < 4; ++i)
#pragma unroll
            for (U32 j = 0; j < 2; ++j)
#pragma unroll
                for (U32 e = 0; e < 8; ++e) {
                    const U32 row = r + i * 8 + e;
                    if (row < rows) {
                        const VU token = VU(t + j * 16) + n;
                        es::scatter<float, 16>(logits, VU((token * rows + row) * 4u),
                                               round_bf16_v(VF(c[i][j].template select<16, 1>(e * 16))), token < tokens);
                    }
                }
    });
}
