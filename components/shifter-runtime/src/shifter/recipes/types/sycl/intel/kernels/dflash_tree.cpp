// The best-first draft tree of a block drafter, grown on the card (ESIMD).
//
// Adapted from B-Line's df_tree_fast (src/kernels/drafter/dflash.cpp, nxtlvltech, Apache-2.0; see NOTICE), a DDTree (Ringel and Romano,
// arXiv:2604.12989): sixteen threads bring every depth's candidates into shared memory and ask for their codebook rows, then thread 0 grows the
// tree alone, its state in registers, without another barrier. All sixteen candidates of a parent stay in the race. A step's chances are the
// softmax of its scores over a temperature: drafters are too sure of themselves, and the temperature decides between depth and breadth.
//
// Changed here: our codebooks (BF16, or INT8 codes with a scale a row), our candidate and gate buffers, no rounding of the products to BF16, no
// sampling noise, and every node leaves with the logarithm of its chance WITHOUT the temperature. The temperature decides which nodes are grown and
// in what order; what they are worth is the drafter's own judgement. A host that prices rows takes the first of them, one that does not all.
//
// Constants: 0 candidates (f32 [8][16], then tokens u32 [8][16]), 1 gates (f32 [1 + 7][256], the first row unused), 3 guesses, which are the nodes too,
// 5 the successor book, 6 the scales behind a book's codes, 7 the result in Control, 8 one over the temperature (f32).
// Result (24 words): the count; tokens at 1; parents at 9 (a node's number from 1, 0 the pending token); chances at 17 (f32 logarithms, without the temperature).
#include "dflash_common.h"
#include "esimd_common.h"

#include <functional>

using namespace d2;

namespace {

namespace es = sycl::ext::intel::esimd;
using es::simd;

#define TREE_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline

constexpr int NODES = 8, CANDIDATES = 16, THREADS = 16;
constexpr u32 S_TOKEN = 0, S_VALUE = NODES * 64, S_CHANCE = 2 * NODES * 64, S_CHOICE = 3 * NODES * 64, S_PLAIN = 4 * NODES * 64, S_BYTES = 5 * NODES * 64;
constexpr float NEVER = -3.0e38f;

struct Book {
    const std::byte* rows;
    u32 scales;
};
template<bool Q8> TREE_INLINE simd<float, RANK> book_row(const Book& book, u32 token) {
    if constexpr (Q8) {
        const simd<std::int8_t, RANK> codes = es::block_load<std::int8_t, RANK>(reinterpret_cast<const std::int8_t*>(book.rows) + std::size_t(token) * RANK, es::properties{es::alignment<4>});
        const simd<float, 1> scale = es::block_load<float, 1>(reinterpret_cast<const float*>(book.rows + book.scales) + token);
        return es::convert<float>(codes) * float(scale[0]);
    } else {
        simd<u32, RANK> bits = es::convert<u32>(es::block_load<std::uint16_t, RANK>(reinterpret_cast<const std::uint16_t*>(book.rows) + std::size_t(token) * RANK, es::properties{es::alignment<4>}));
        bits <<= 16u;
        return bits.template bit_cast_view<float>();
    }
}
template<bool Q8> TREE_INLINE void ask_row(const Book& book, u32 token) {
    constexpr auto near = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    const u32* row = reinterpret_cast<const u32*>(book.rows + std::size_t(token) * RANK * (Q8 ? 1 : 2));
#pragma unroll
    for (int i = 0; i < (Q8 ? 1 : 2); ++i) es::prefetch<u32, 64>(row + 64 * i, near);
}

template<bool Q8> void selector_tree(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.parallel_for(sycl::nd_range<1>(THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<S_BYTES>();
        const int tid = int(item.get_local_id(0));
        const int guesses = int(pc.u[3]) < NODES ? int(pc.u[3]) : NODES - 1, most = guesses;
        const Book before{b.cb, pc.u[6]}, after{b.cb + pc.u[5], pc.u[6]};
        const float* values = reinterpret_cast<const float*>(b.ws + pc.u[0]);
        const u32* choices = reinterpret_cast<const u32*>(b.ws + pc.u[0]) + 8 * CANDIDATES;
        const float* gates = reinterpret_cast<const float*>(b.ws + pc.u[1]) + RANK;
        if (tid < guesses) {
            const simd<u32, CANDIDATES> tokens = es::block_load<u32, CANDIDATES>(choices + tid * CANDIDATES);
            es::slm_block_store<float, CANDIDATES>(S_VALUE + tid * 64, es::block_load<float, CANDIDATES>(values + tid * CANDIDATES));
            es::slm_block_store<u32, CANDIDATES>(S_TOKEN + tid * 64, tokens);
#pragma unroll 1
            for (int c = 0; c < CANDIDATES; ++c) {
                ask_row<Q8>(after, tokens[c]);
                if (tid + 1 < guesses) ask_row<Q8>(before, tokens[c]);
            }
        }
        es::barrier();
        if (tid != 0) return;

        // node 0 is the pending token
        const simd<u32, 1> pending = es::block_load<u32, 1>(reinterpret_cast<const u32*>(b.ctl + CTL_ANCHOR));
        simd<u32, NODES> token = 0u;
        simd<int, NODES> parent = 0, depth = 0, taken = 0;
        simd<float, NODES> chance = 0.0f, offer = NEVER, belief = 0.0f;     // a node's own; that of its best continuation still free; its own without the temperature
        token.template select<1, 1>(0) = pending;
        const float sharpness = asf(pc.u[8]);
        const auto expand = [&](int node) SYCL_ESIMD_FUNCTION {
            const int at = depth[node];
            const simd<u32, CANDIDATES> tokens = es::slm_block_load<u32, CANDIDATES>(S_TOKEN + at * 64);
            simd<float, CANDIDATES> score = es::slm_block_load<float, CANDIDATES>(S_VALUE + at * 64);
            simd<float, RANK> gate;
#pragma unroll
            for (int i = 0; i < 4; ++i) gate.template select<64, 1>(64 * i) = es::block_load<float, 64>(gates + at * RANK + 64 * i);
            const simd<float, RANK> gated = book_row<Q8>(before, token[node]) * gate;
#pragma unroll 1
            for (int c = 0; c < CANDIDATES; ++c) {
                const simd<float, RANK> products = book_row<Q8>(after, tokens[c]) * gated;
                score[c] = score[c] + es::reduce<float>(products, std::plus<>());
            }
            const auto total = [](simd<float, CANDIDATES> of, float top) SYCL_ESIMD_FUNCTION -> float {
                return top + (es::log<float, 1>(simd<float, 1>(es::reduce<float>(simd<float, CANDIDATES>(es::exp<float, CANDIDATES>(of - top)), std::plus<>()))))[0];
            };
            const simd<float, CANDIDATES> plain = score - total(score, es::hmax<float>(score));
            score *= sharpness;
            const float top = es::hmax<float>(score);
            const float all = total(score, top);
            simd<int, CANDIDATES> rank = 0;
            const simd<int, CANDIDATES> number(0, 1);
#pragma unroll
            for (int c = 0; c < CANDIDATES; ++c) {
                const float mine = score[c];
                rank.merge(rank + 1, (score < mine) | ((score == mine) & (number > c)));
            }
            const simd<u32, CANDIDATES> places = es::convert<u32>(rank) * 4u + u32(node) * 64u;
            es::slm_scatter<float, CANDIDATES>(places + S_CHANCE, score - all);
            es::slm_scatter<float, CANDIDATES>(places + S_PLAIN, plain);
            es::slm_scatter<u32, CANDIDATES>(places + S_CHOICE, tokens);
            offer[node] = chance[node] + (top - all);
        };
        int count = 0;
        expand(0);
#pragma unroll 1
        while (count < most) {
            const float best = es::hmax<float>(offer);
            if (!(best > -1.0e30f)) break;                          // nothing left, or scores that are no numbers
            const int from = int(es::fbl<u32>(es::pack_mask<NODES>(offer == best))), nth = taken[from], node = ++count;
            token.template select<1, 1>(node) = es::slm_block_load<u32, 1>(S_CHOICE + u32(from * CANDIDATES + nth) * 4u);
            parent[node] = from;
            depth[node] = depth[from] + 1;
            chance[node] = best;
            belief.template select<1, 1>(node) = belief.template select<1, 1>(from) + es::slm_block_load<float, 1>(S_PLAIN + u32(from * CANDIDATES + nth) * 4u);
            taken[from] = nth + 1;
            if (nth + 1 < CANDIDATES) offer[from] = chance[from] + es::slm_block_load<float, 1>(S_CHANCE + u32(from * CANDIDATES + nth + 1) * 4u)[0];
            else offer[from] = NEVER;
            if (int(depth[node]) < guesses && node < most) expand(node);
        }
        simd<u32, 24> out;
        out.template select<NODES, 1>(0) = token;
        out[0] = u32(count);
        out.template select<NODES, 1>(8) = parent.template bit_cast_view<u32>();
        out.template select<NODES, 1>(16) = belief.template bit_cast_view<u32>();
        u32* to = reinterpret_cast<u32*>(b.ctl + pc.u[7]);
        es::block_store<u32, 16>(to, out.template select<16, 1>(0));
        es::block_store<u32, 8>(to + 16, out.template select<8, 1>(16));
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(d2_selector_tree) { selector_tree<false>(queue, d); }
SHIFTER_SYCL_KERNEL(d2_selector_tree_q8) { selector_tree<true>(queue, d); }
