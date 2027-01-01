// dense_xmx_b16 behind an awaited input (native/pass/linked.h): BF16 rows without signs over activations that a launch of the pass writes (the up-mix's, for
// the sparse index's projections). Radiance's counterpart, r4d_gemm_bf16_nt_m64.hip:134, waits in its first statement and loads nothing in front of it. Here
// every thread asks for its whole share of the weights first, eight gathers of 512 B into registers, and then waits: the thread that polls too, as its look has
// a token of its own. The activations are read behind the wait, past L1. The arithmetic is dense_xmx_body.inc's for 16 bits and one tile, term for term.
#include "hcdense_common.h"
#include "dense_xmx.h"
#include "../native/pass/linked.h"

namespace shifter_sycl::dense {
namespace {
constexpr u32 COLUMNS = 2048, STEPS = COLUMNS / (16 * D_SPLITS);      // a step: 16 columns of 16 rows, one DPAS
u32 groups_of(const Projection& a) { return (a.rows + 15) / 16; }     // only groups that have rows are launched (rule 7)
}  // namespace

// The dispatches it takes; the link's count is of the groups launched here.
shifter_sycl::LinkUse dense_xmx_b16_link_use(const shifter_sycl::Dispatch& d) {
    const auto a = d.constants<Projection>();
    if (d.indirect || a.columns != COLUMNS || a.tokens < 1 || a.tokens > 8 || a.rows < 1 || a.mappedRows != 0 || d.groups.y != 1 || d.groups.z != 1 ||
        d.groups.x < groups_of(a)) return {};
    const u32 groups = groups_of(a);
    return {groups, true, groups * D_SPLITS * STEPS * 512, D_SPLITS, D_SPLITS * 512, 128, groups};
}

void dense_xmx_b16_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    const auto b = dense_bindings(d);
    const u32* weights = reinterpret_cast<const u32*>(b.weights);
    const float* input = b.sourcePairs;
    float* result = b.result;
    const shifter_sycl::chain::Link link = *d.link;
    const u32 tokens = args.tokens, rows = args.rows, rowOffset = args.rowOffset, rowStride = args.rowStride, outputOffset = args.outputOffset,
              outputStride = args.outputStride != 0 ? args.outputStride : args.rows;
    queue.parallel_for(shifter_sycl::range(shifter_sycl::Groups{groups_of(args), 1, 1}, D_SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        namespace ee = sycl::ext::intel::experimental::esimd;
        es::slm_init<D_SPLITS * 512>();                                                  // the wait keeps its verdict at the start, before anything is stored there
        const u32 split = u32(it.get_local_id(2));
        const VU lane(0, 1);
        const VU row = VU(u32(it.get_group(2)) * 16 + lane);
        const es::simd_mask<16> active = row < rows;
        const VU base = VU(VU(rowOffset + pick(active, row, VU(0))) * rowStride);       // bytes
        const auto column = [&](u32 i) SYCL_ESIMD_FUNCTION { return split * 32 + (i >> 1) * (D_SPLITS * 32) + (i & 1) * 16; };      // the plain kernel's order
        const auto keep_order = []() SYCL_ESIMD_FUNCTION { es::fence<std::uint8_t(0x80)>(); };                                       // no access moves across (no instruction)
        es::simd<u32, 128> raw[STEPS];
#pragma unroll
        for (u32 i = 0; i < STEPS; ++i) raw[i] = es::gather<u32, 128, 8>(weights, VU(base + 2 * column(i)));
        keep_order();
        if (!shifter_sycl::chain::enter(link, split, 0)) {                              // nothing is written; no load stays in flight at the end of a thread
#pragma unroll
            for (u32 i = 0; i < STEPS; ++i) ee::wait(raw[i]);
            shifter_sycl::chain::signal(link, split);
            return;
        }
        // eight rows of 16 columns in one 2D load, past L1: rows past the last token read as zeros, and no token takes them
        const auto ask = [&](u32 i) SYCL_ESIMD_FUNCTION -> es::simd<float, 128> {
            return ee::lsc_load_2d<float, 16, 8, 1, false, false, ee::cache_hint::uncached, ee::cache_hint::cached>(
                input, COLUMNS * 4 - 1, tokens - 1, COLUMNS * 4 - 1, int(column(i)), 0);
        };
        constexpr u32 AHEAD = 3;                                                         // loads of activations in flight beside a step
        es::simd<float, 128> x[STEPS], acc(0.0f);
#pragma unroll
        for (u32 i = 0; i < AHEAD; ++i) x[i] = ask(i);
        keep_order();                                                                    // else the compiler waits for the first weights in front of these
#pragma unroll
        for (u32 i = 0; i < STEPS; ++i) {
            es::simd<half, 256> tile;                                                    // in the registers that raw[i] leaves
#pragma unroll
            for (u32 w = 0; w < 8; ++w) bf16_b_pair(tile, w, raw[i].template select<16, 1>(w * 16));
            if (i + AHEAD < STEPS) x[i + AHEAD] = ask(i + AHEAD);
            es::simd<half, 128> a;
#pragma unroll
            for (u32 m = 0; m < 8; ++m) a.template select<16, 1>(m * 16) = to_half(round_bf16_v(x[i].template select<16, 1>(m * 16)));
            acc = xmx::dpas<8, 8, float>(acc, tile, a);
        }
        es::slm_block_store<float, 128>(split * 512, acc);
        es::barrier();
        if (split < tokens) {
            VF total(0.0f);
#pragma unroll
            for (u32 s = 0; s < D_SPLITS; ++s) total += es::slm_block_load<float, 16>(s * 512 + split * 64);
            es::scatter(result, VU((split * outputStride + outputOffset + row) * 4u), round_bf16_v(total), active);
        }
        shifter_sycl::chain::signal(link, split);
    });
}

}  // namespace shifter_sycl::dense
