// Xe2 XMX (16-lane subgroup, 8x16x16 FP16 DPAS) kernels of the hcdense group, written in ESIMD:
//   hcf_project_xmx   hcf_project_xmx
//   hcf_up_mix_xmx    hcf_up_mix_xmx
//   dense_xmx         dense_xmx (WEIGHT_BITS 6 / 8 / 16, AFILL=2; 4, 5 and 9 only here): registered as dense_xmx_b6/_b8/_b16,
//                                              the names under which the host keys the three pipelines (entry "dense_xmx")
// A cooperative matrix is built in registers (lane = column of A's 16 k / row n of B; element = row m of A / k of B) and goes to the
// DPAS as it is. SYCL's joint_matrix cannot do that on the B70 (element access to a fragment crashes IGC), so the SPMD port staged
// every fragment through shared memory (element stores, barriers, joint_matrix_load: twice the instructions of Mesa's code, 1.3-2x
// the time). An ESIMD work-item is one hardware thread = one subgroup: the fragments are plain register vectors and xmx::dpas takes
// them directly, the matrices, the DPAS sequence and the k order are the original's, so results stay bit-identical.
#include "hcdense_common.h"
#include "hcdense_access.h"
#include "dense_xmx.h"
#include "../native/pass/linked.h"

#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <cstdlib>
#include <vector>
#include <stdexcept>

// dense_xmx_b16_linked.cpp: the waiting form of dense_xmx_b16
namespace shifter_sycl::dense {
__attribute__((weak)) shifter_sycl::LinkUse dense_xmx_b16_link_use(const shifter_sycl::Dispatch& d);
__attribute__((weak)) void dense_xmx_b16_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d);
}  // namespace shifter_sycl::dense

using namespace hcd;
namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using sycl::half;
// the dense thread body's types and helpers (dense_xmx.h), also used by the HyperConnection kernels here
using shifter_sycl::dense::VU, shifter_sycl::dense::VF, shifter_sycl::dense::VH, shifter_sycl::dense::vf, shifter_sycl::dense::vu,
    shifter_sycl::dense::pick, shifter_sycl::dense::to_half, shifter_sycl::dense::round_bf16_v, shifter_sycl::dense::a_fragment,
    shifter_sycl::dense::int8_b, shifter_sycl::dense::bf16_b_pair, shifter_sycl::dense::Projection,
    shifter_sycl::dense::DenseBindings, shifter_sycl::dense::dense_bindings, shifter_sycl::dense::D_SPLITS,
    shifter_sycl::dense::sq_spread, shifter_sycl::dense::sq_weights;

namespace {

constexpr u32 HC_W = 2048, HC_S = 4, HC_K = 8192, HC_RANK = 256;

// Weights are streamed once per decode step: do not allocate them in the L1 (cold-load probe: 15% faster than the default hints).
// Used by hcf_project_xmx and hcf_up_mix_xmx only: dense_xmx reads 16-byte slices of the same cache lines in several gathers (B6) and
// the LM head ran 854 -> 1,027 us in the engine with the hint (the L1 merges the slices), and b8/b16 got no faster.
#ifndef WEIGHT_L1
#define WEIGHT_L1 uncached
#endif
constexpr auto WEIGHT_HINTS = es::properties{es::cache_hint_L1<es::cache_hint::WEIGHT_L1>, es::cache_hint_L2<es::cache_hint::cached>};

// sigmoid of the original kernels: 1 / (1 + exp(-x)), the native exp and the division of the SPMD ports.
SYCL_ESIMD_FUNCTION inline VF sigmoid_v(const VF& x) {
    const VF one(1.0f);
    return one / (one + es::exp(VF(-x)));
}

// The A fragment of 8 rows x 16 floats (row m at base + min(m, last) * stride) in ONE gather message: 16 lanes = 8 rows x 2 halves of 8 floats
// (32 bytes per lane); dword e of half j of row m comes back at [e * 16 + j * 8 + m].
SYCL_ESIMD_FUNCTION inline es::simd<u32, 128> a_gather_floats(const float* base, u32 stride, u32 last) {
    const VU lane(0, 1);
    const VU m = lane & 7u;
    const VU row = pick(m < last, m, VU(last));
    return es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(base), VU((row * stride + (lane >> 3) * 8u) * 4u));
}

SYCL_ESIMD_FUNCTION inline es::simd<half, 128> a_of_gathered_floats(es::simd<u32, 128> g) {
    es::simd<half, 128> a;
#pragma unroll
    for (u32 m = 0; m < 8; ++m) {
        VU f;
        f.template select<8, 1>(0) = g.template select<8, 16>(m);
        f.template select<8, 1>(8) = g.template select<8, 16>(8 + m);
        a.template select<16, 1>(m * 16) = to_half(vf(f));
    }
    return a;
}

// The bf16 pairs of the two A tiles of a step: ONE gather message (16 lanes = 2 tiles x 8 rows, 32 bytes per lane) instead of sixteen
// block loads. A thread has 16 scoreboard tokens for register-returning loads; the weight gathers (cold, DRAM latency) take 8 of them, so
// every extra load forces the thread to wait for the oldest weight gather before it can issue. Layout of the result: dword e of row m of
// tile j at [e * 16 + j * 8 + m].
SYCL_ESIMD_FUNCTION inline es::simd<u32, 128> load_bf16_step(const u32* x, u32 pair_stride, u32 last, u32 first_pair) {
    const VU lane(0, 1);
    const VU m = lane & 7u;
    const VU row = pick(m < last, m, VU(last));
    return es::gather<u32, 128, 8>(x, VU((row * pair_stride + first_pair + (lane >> 3) * 8u) * 4u));
}

SYCL_ESIMD_FUNCTION inline es::simd<half, 128> a_of_bf16_step(es::simd<u32, 128> step, u32 j) {
    es::simd<half, 128> a;
#pragma unroll
    for (u32 m = 0; m < 8; ++m) {
        es::simd<u32, 8> w = step.template select<8, 16>(j * 8 + m);
        VU f;
        f.template select<8, 2>(0) = w << 16;
        f.template select<8, 2>(1) = w & 0xffff0000u;
        a.template select<16, 1>(m * 16) = to_half(vf(f));
    }
    return a;
}

// row_scale of hcdense_common.h for 16 rows: the bf16 at byte 2 * row of the table
SYCL_ESIMD_FUNCTION inline VF row_scale_v(const std::byte* scales, const VU& row, const es::simd_mask<16>& active) {
    const VU word = es::gather<u32, 16>(reinterpret_cast<const u32*>(scales), VU((row >> 1) * 4u), active);
    const es::simd_mask<16> odd = (row & 1u) != 0;
    VU half_word = word & 0xffffu;
    half_word.merge(VU(word >> 16), odd);
    return vf(half_word << 16);
}

// 32 columns of 16 rows of the HyperConnection banks (SQ8, SQ9 or plain BF16), [dword][row], and their two operand tiles.
template<int BITS> using WeightStep = es::simd<u32, BITS == 8 ? 128 : BITS == 9 ? 144 : 256>;
template<int BITS>
SYCL_ESIMD_FUNCTION inline WeightStep<BITS> load_weight_step(const std::byte* weights, const VU& rowBase, u32 step) {
    const u32* rows = reinterpret_cast<const u32*>(weights);
    const VU at = VU(rowBase + step * (4 * BITS));
    if constexpr (BITS == 8) return es::gather<u32, 128, 8>(rows, at, es::simd_mask<16>(true), WEIGHT_HINTS);
    else {
        WeightStep<BITS> raw;
        raw.template select<128, 1>(0) = es::gather<u32, 128, 8>(rows, at, es::simd_mask<16>(true), WEIGHT_HINTS);
        if constexpr (BITS == 9) raw.template select<16, 1>(128) = es::gather<u32, 16>(rows, VU(at + 32), es::simd_mask<16>(true));
        else raw.template select<128, 1>(128) = es::gather<u32, 128, 8>(rows, VU(at + 32), es::simd_mask<16>(true), WEIGHT_HINTS);
        return raw;
    }
}
template<int BITS>
SYCL_ESIMD_FUNCTION inline es::simd<half, 256> weight_tile(WeightStep<BITS> raw, u32 t) {
    if constexpr (BITS == 8) return int8_b(raw.template select<64, 1>(t * 64));
    else {
        es::simd<half, 256> b;
#pragma unroll
        for (u32 k = 0; k < (BITS == 9 ? 16u : 8u); ++k) {
            if constexpr (BITS == 9) {
                const u32 bit = 9 * (16 * t + k), e = bit >> 5, shift = bit & 31u;
                VU x = raw.template select<16, 1>(e * 16);
                if (shift) x >>= shift;
                if (shift > 23) x |= VU(raw.template select<16, 1>((e + 1) * 16) << (32 - shift));
                VH h = es::simd<i32, 16>(es::simd<i32, 16>(VU(x << 23)) >> 23);
                b.template select<16, 2>((k / 2) * 32 + (k & 1)) = h;
            } else bf16_b_pair(b, k, raw.template select<16, 1>((8 * t + k) * 16));
        }
        return b;
    }
}

// ---- hcf_project_xmx -----------------------------------------------------------------------------------------------------------
// `consistent`: the XMX kernel at every token count. The wave kernels that are faster at up to four tokens add up in another order, so a
// verification row would depend on the number of rows beside it.
struct ProjectArgs { u32 tokens, downRowOffset, injRowOffset, consistent; };

}  // namespace

__attribute__((weak)) void hcf_project_split2(sycl::queue& queue, const shifter_sycl::Dispatch& d);   // hcdense_hcf.cpp
template<u32 P_SPLITS, int BITS = 8>
void project_xmx(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 P_STEPS = HC_K / (P_SPLITS * 32);
    const auto args = d.constants<ProjectArgs>();
    const std::byte* downWeights = d.binding<const std::byte>(0);
    const std::byte* downScales = d.binding<const std::byte>(1);
    const std::byte* injWeights = d.binding<const std::byte>(2);
    const std::byte* injScales = d.binding<const std::byte>(3);
    const u32* rotDown = d.binding<const u32>(4);
    const u32* rotInj = d.binding<const u32>(5);
    float* rankOut = d.binding<float>(6);
    float* gatesOut = d.binding<float>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, P_SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<P_SPLITS * 512>();
        const u32 gx = u32(it.get_group(2)), split = u32(it.get_local_id(2));
        const bool injection = gx == 16;
        const VU lane(0, 1);
        const VU row = injection ? pick(lane < 4u, lane, VU(0)) : VU(gx * 16 + lane);
        const VU rowBase = VU((injection ? args.injRowOffset + row : args.downRowOffset + row) * (HC_K / 8 * BITS));
        const std::byte* weights = injection ? injWeights : downWeights;
        const u32* rot = injection ? rotInj : rotDown;
        const u32 last = args.tokens - 1;
        // D78: the row scales of the epilogue are requested with the weights (a cold gather after the reduction is a memory latency at the
        // end of the chain)
        const VF scale = BITS == 16 ? VF(1.0f) : injection ? row_scale_v(injScales, VU(args.injRowOffset + lane), es::simd_mask<16>(lane < 4u))
                                   : row_scale_v(downScales, VU(args.downRowOffset + gx * 16 + lane), es::simd_mask<16>(true));
        // all weight tiles first (two tiles = 32 bytes of the row per step), then the DPAS chain
        WeightStep<BITS> raw[P_STEPS];
#pragma unroll
        for (u32 i = 0; i < P_STEPS; ++i)
            raw[i] = load_weight_step<BITS>(weights, rowBase, split + i * P_SPLITS);
        // the activation rows of a step (two tiles) are gathered one message each, PREFETCH steps ahead of the DPAS that needs them
        constexpr u32 PREFETCH = P_SPLITS >= 64 ? P_STEPS : 2;   // 64 threads per block: 4 steps, every activation gather is issued up front
        auto step_pair = [&](u32 i) SYCL_ESIMD_FUNCTION { return ((split + i * P_SPLITS) * 32) / 2; };
        es::simd<u32, 128> rows[P_STEPS];
#pragma unroll
        for (u32 i = 0; i < PREFETCH; ++i) rows[i] = load_bf16_step(rot, HC_K / 2, last, step_pair(i));
        es::simd<float, 128> acc(0.0f);
#pragma unroll
        for (u32 i = 0; i < P_STEPS; ++i) {
            if (i + PREFETCH < P_STEPS) rows[i + PREFETCH] = load_bf16_step(rot, HC_K / 2, last, step_pair(i + PREFETCH));
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const es::simd<half, 128> a = a_of_bf16_step(rows[i], j);
                const es::simd<half, 256> b = weight_tile<BITS>(raw[i], j);
                acc = xmx::dpas<8, 8, float>(acc, b, a);
            }
        }
        es::slm_block_store<float, 128>(split * 512, acc);
        es::barrier();
        if (split < 8) {
            const u32 token = split;
            if (token < args.tokens) {
                VF total(0.0f);
#pragma unroll
                for (u32 s = 0; s < P_SPLITS; ++s) total += es::slm_block_load<float, 16>(s * 512 + token * 64);
                if (injection) {
                    const es::simd_mask<16> active = lane < 4u;
                    const VF v = total * scale;
                    es::scatter(gatesOut, VU((token * HC_S + lane) * 4u), v, active);
                } else {
                    const VF v = total * scale;
                    const VF a = round_bf16_v(round_bf16_v(v) / VF(float(HC_S)));
                    es::block_store<float, 16>(rankOut + token * HC_RANK + gx * 16, round_bf16_v(a * sigmoid_v(a)));
                }
            }
        }
    });
}

// The same projection for 9 to 32 tokens (TILES tiles of 8): the weights stay in registers while the tiles take turns, two in shared memory
// at a time. The 64 splits and the order of every sum are those of project_xmx<64>.
template<u32 TILES, int BITS = 8>
void project_xmx_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 P_SPLITS = 64, P_STEPS = HC_K / (P_SPLITS * 32);
    const auto args = d.constants<ProjectArgs>();
    const std::byte* downWeights = d.binding<const std::byte>(0);
    const std::byte* downScales = d.binding<const std::byte>(1);
    const std::byte* injWeights = d.binding<const std::byte>(2);
    const std::byte* injScales = d.binding<const std::byte>(3);
    const u32* rotDown = d.binding<const u32>(4);
    const u32* rotInj = d.binding<const u32>(5);
    float* rankOut = d.binding<float>(6);
    float* gatesOut = d.binding<float>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, P_SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<2 * P_SPLITS * 512>();
        const u32 gx = u32(it.get_group(2)), split = u32(it.get_local_id(2));
        const bool injection = gx == 16;
        const VU lane(0, 1);
        const VU row = injection ? pick(lane < 4u, lane, VU(0)) : VU(gx * 16 + lane);
        const VU rowBase = VU((injection ? args.injRowOffset + row : args.downRowOffset + row) * (HC_K / 8 * BITS));
        const std::byte* weights = injection ? injWeights : downWeights;
        const u32* rot = injection ? rotInj : rotDown;
        const u32 last = args.tokens - 1;
        const VF scale = BITS == 16 ? VF(1.0f) : injection ? row_scale_v(injScales, VU(args.injRowOffset + lane), es::simd_mask<16>(lane < 4u))
                                   : row_scale_v(downScales, VU(args.downRowOffset + gx * 16 + lane), es::simd_mask<16>(true));
        WeightStep<BITS> raw[P_STEPS];
#pragma unroll
        for (u32 i = 0; i < P_STEPS; ++i)
            raw[i] = load_weight_step<BITS>(weights, rowBase, split + i * P_SPLITS);
#pragma unroll
        for (u32 first = 0; first < TILES; first += 2) {
            constexpr u32 PAIR = 2;
            es::simd<float, 128> acc[PAIR];
#pragma unroll
            for (u32 j = 0; j < PAIR; ++j) acc[j] = 0.0f;
#pragma unroll
            for (u32 i = 0; i < P_STEPS; ++i) {
                const u32 pair = ((split + i * P_SPLITS) * 32) / 2;
                es::simd<u32, 128> rows[PAIR];
#pragma unroll
                for (u32 j = 0; j < PAIR; ++j)
                    if (first + j < TILES) rows[j] = load_bf16_step(rot + (first + j) * 8 * (HC_K / 2), HC_K / 2, last - 8 * (first + j), pair);
#pragma unroll
                for (u32 half_step = 0; half_step < 2; ++half_step) {
                    const es::simd<half, 256> b = weight_tile<BITS>(raw[i], half_step);
#pragma unroll
                    for (u32 j = 0; j < PAIR; ++j)
                        if (first + j < TILES) acc[j] = xmx::dpas<8, 8, float>(acc[j], b, a_of_bf16_step(rows[j], half_step));
                }
            }
            if (first) es::barrier();        // the sums of the tiles before these have been read
#pragma unroll
            for (u32 j = 0; j < PAIR; ++j)
                if (first + j < TILES) es::slm_block_store<float, 128>((j * P_SPLITS + split) * 512, acc[j]);
            es::barrier();
            const u32 token = first * 8 + split;
            if (split < 16 && token < args.tokens) {
                VF total(0.0f);
#pragma unroll
                for (u32 s = 0; s < P_SPLITS; ++s) total += es::slm_block_load<float, 16>(((split >> 3) * P_SPLITS + s) * 512 + (split & 7u) * 64);
                const VF v = total * scale;
                if (injection) {
                    es::scatter(gatesOut, VU((token * HC_S + lane) * 4u), v, es::simd_mask<16>(lane < 4u));
                } else {
                    const VF a = round_bf16_v(round_bf16_v(v) / VF(float(HC_S)));
                    es::block_store<float, 16>(rankOut + token * HC_RANK + gx * 16, round_bf16_v(a * sigmoid_v(a)));
                }
            }
        }
    });
}

SHIFTER_SYCL_KERNEL(hcf_project_xmx) {
    const auto args = d.constants<ProjectArgs>();
    if (args.tokens > 32) throw std::invalid_argument("hcf_project_xmx takes at most 32 tokens");
    if (args.tokens > 24) return project_xmx_wide<4>(queue, d);
    if (args.tokens > 16) return project_xmx_wide<3>(queue, d);
    if (args.tokens > 8) return project_xmx_wide<2>(queue, d);
    static const bool split2 = std::getenv("SHIFTER_HCF_SPLIT2") == nullptr || std::getenv("SHIFTER_HCF_SPLIT2")[0] != '0';
    static const u32 split_max = std::getenv("SHIFTER_HCF_SPLIT_MAX") ? u32(std::atoi(std::getenv("SHIFTER_HCF_SPLIT_MAX"))) : 4u;
    if (!args.consistent && split2 && hcf_project_split2 && args.tokens <= split_max) { hcf_project_split2(queue, d); return; }
    // D76: SHIFTER_HCF_XSPLITS runs 16/32/64 hardware threads per 16-row block (17 work-groups hold only 544 threads at 32).
    // D78: 64 is the default (every activation gather goes out up front): 12.2 -> 11.1 us at 8 rows
    static const u32 xsplits = std::getenv("SHIFTER_HCF_XSPLITS") ? u32(std::atoi(std::getenv("SHIFTER_HCF_XSPLITS"))) : 64u;
    if (xsplits == 64) project_xmx<64>(queue, d); else if (xsplits == 16) project_xmx<16>(queue, d); else project_xmx<32>(queue, d);
}

// The same for SQ9 and plain BF16 banks at every decode width: the wave kernels up to four tokens, else the matrix units.
template<int BITS>
void project_format(sycl::queue& queue, const shifter_sycl::Dispatch& d, void (*waves)(sycl::queue&, const shifter_sycl::Dispatch&)) {
    const auto args = d.constants<ProjectArgs>();
    if (args.tokens > 32) throw std::invalid_argument("the HyperConnection decode projection takes at most 32 tokens");
    if (!args.consistent && args.tokens <= 4) return waves(queue, d);
    if (args.tokens > 24) return project_xmx_wide<4, BITS>(queue, d);
    if (args.tokens > 16) return project_xmx_wide<3, BITS>(queue, d);
    if (args.tokens > 8) return project_xmx_wide<2, BITS>(queue, d);
    project_xmx<64, BITS>(queue, d);
}
void hcf_project_split_b9(sycl::queue& queue, const shifter_sycl::Dispatch& d);       // hcdense_hcf.cpp
void hcf_project_split_b16(sycl::queue& queue, const shifter_sycl::Dispatch& d);
SHIFTER_SYCL_KERNEL(hcf_project_b9) { project_format<9>(queue, d, hcf_project_split_b9); }
SHIFTER_SYCL_KERNEL(hcf_project_b16) { project_format<16>(queue, d, hcf_project_split_b16); }

// ---- hcf_up_mix_xmx ------------------------------------------------------------------------------------------------------------
namespace {
struct UpMixArgs { u32 tokens, rowOffset, consistent; };
}

__attribute__((weak)) void hcf_up_mix_wave2(sycl::queue& queue, const shifter_sycl::Dispatch& d);   // hcdense_hcf.cpp

// ROWS tiles of 8 tokens per load of the weights
template<u32 ROWS, int BITS = 8>
void up_mix_xmx(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<UpMixArgs>();
    const std::byte* upWeights = d.binding<const std::byte>(0);
    const std::byte* upScales = d.binding<const std::byte>(1);
    const float* rank = d.binding<const float>(2);
    const float* normalized = d.binding<const float>(3);
    float* hidden = d.binding<float>(4);
    queue.parallel_for(shifter_sycl::range(d.groups, HC_S), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        // SLM: the 16 A tiles (256 bytes each, identical for the four streams) then the four streams' logits
        constexpr u32 TILES = HC_RANK / 16, LOGITS = ROWS * TILES * 256;
        es::slm_init<LOGITS + ROWS * HC_S * 512>();
        const u32 c0 = u32(it.get_group(2)) * 16, stream = u32(it.get_local_id(2));
        const VU lane(0, 1);
        const VU rowBase = VU((args.rowOffset + stream * HC_W + c0 + lane) * (HC_RANK / 8 * BITS));
        const u32 last = args.tokens - 1;
        // Memory returns a thread's loads in the order it issued them: the (hot) activation gathers go first so they are not stuck behind the
        // cold weight gathers; stream tau converts the A tiles tau, tau + 4, ... (the same 8 x 16 fragment is used by all four streams)
        // (ROWS > 1: a tile of tokens at a time behind the weights, and the streams in the epilogue: all of them do not fit the registers)
        es::simd<u32, 128> ag[TILES / HC_S];
        const auto gather_tile = [&](u32 r) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (u32 j = 0; j < TILES / HC_S; ++j) ag[j] = a_gather_floats(rank + r * 8 * HC_RANK + (stream + j * HC_S) * 16, HC_RANK, last - 8 * r);
        };
        const auto load_stream = [&](u32 token, u32 s) SYCL_ESIMD_FUNCTION { return es::block_load<float, 16>(normalized + (token * HC_S + s) * HC_W + c0); };
        if constexpr (ROWS == 1) gather_tile(0);
        WeightStep<BITS> raw[8];
#pragma unroll
        for (u32 g = 0; g < 8; ++g) raw[g] = load_weight_step<BITS>(upWeights, rowBase, g);
        // D78: the epilogue's row scales (cold) and streams (hot) are requested right behind the weight gathers (they return behind them), not after the barrier
        VF scale[HC_S], xin[2][HC_S];
#pragma unroll
        for (u32 s = 0; s < HC_S; ++s) scale[s] = BITS == 16 ? VF(1.0f) : row_scale_v(upScales, VU(args.rowOffset + s * HC_W + c0 + lane), es::simd_mask<16>(true));
        if constexpr (ROWS == 1) {
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const u32 token = stream + 4 * j;
#pragma unroll
                for (u32 s = 0; s < HC_S; ++s) xin[j][s] = token < args.tokens ? load_stream(token, s) : VF(0.0f);
            }
        }
#pragma unroll
        for (u32 r = 0; r < ROWS; ++r) {
            if constexpr (ROWS > 1) gather_tile(r);
#pragma unroll
            for (u32 j = 0; j < TILES / HC_S; ++j)
                es::slm_block_store<half, 128>((r * TILES + stream + j * HC_S) * 256, a_of_gathered_floats(ag[j]));
        }
        es::barrier();
        es::simd<float, 128> acc[ROWS];
#pragma unroll
        for (u32 r = 0; r < ROWS; ++r) acc[r] = 0.0f;
#pragma unroll
        for (u32 t = 0; t < TILES; ++t) {
            const es::simd<half, 256> b = weight_tile<BITS>(raw[t / 2], t % 2);
#pragma unroll
            for (u32 r = 0; r < ROWS; ++r) acc[r] = xmx::dpas<8, 8, float>(acc[r], b, es::slm_block_load<half, 128>((r * TILES + t) * 256));
        }
#pragma unroll
        for (u32 r = 0; r < ROWS; ++r) es::slm_block_store<float, 128>(LOGITS + (r * HC_S + stream) * 512, acc[r]);
        es::barrier();
#pragma unroll
        for (u32 j = 0; j < 2 * ROWS; ++j) {
            const u32 token = stream + 4 * j;
            if (token < args.tokens) {
                VF sum(0.0f);
#pragma unroll
                for (u32 s = 0; s < HC_S; ++s) {
                    const VF logit = es::slm_block_load<float, 16>(LOGITS + ((token >> 3) * HC_S + s) * 512 + (token & 7u) * 64) * scale[s];
                    const VF weight = round_bf16_v(sigmoid_v(round_bf16_v(logit)));
                    if constexpr (ROWS == 1) sum += round_bf16_v(weight * xin[j][s]);
                    else sum += round_bf16_v(weight * load_stream(token, s));
                }
                es::block_store<float, 16>(hidden + token * HC_W + c0, round_bf16_v(sum / VF(float(HC_S))));
            }
        }
    });
}

SHIFTER_SYCL_KERNEL(hcf_up_mix_xmx) {
    const auto args = d.constants<UpMixArgs>();
    static const bool wave2 = std::getenv("SHIFTER_HCF_UP2") == nullptr || std::getenv("SHIFTER_HCF_UP2")[0] != '0';
    static const u32 wave_max = std::getenv("SHIFTER_HCF_UP_MAX") ? u32(std::atoi(std::getenv("SHIFTER_HCF_UP_MAX"))) : 4u;
    if (!args.consistent && wave2 && hcf_up_mix_wave2 && args.tokens <= wave_max) { hcf_up_mix_wave2(queue, d); return; }
    if (args.tokens > 32) throw std::invalid_argument("hcf_up_mix_xmx takes at most 32 tokens");
    if (args.tokens > 24) up_mix_xmx<4>(queue, d); else if (args.tokens > 16) up_mix_xmx<3>(queue, d);
    else if (args.tokens > 8) up_mix_xmx<2>(queue, d); else up_mix_xmx<1>(queue, d);
}

template<int BITS>
void up_mix_format(sycl::queue& queue, const shifter_sycl::Dispatch& d, void (*waves)(sycl::queue&, const shifter_sycl::Dispatch&)) {
    const auto args = d.constants<UpMixArgs>();
    if (args.tokens > 32) throw std::invalid_argument("the HyperConnection decode mix takes at most 32 tokens");
    if (!args.consistent && args.tokens <= 4) return waves(queue, d);
    if (args.tokens > 24) up_mix_xmx<4, BITS>(queue, d); else if (args.tokens > 16) up_mix_xmx<3, BITS>(queue, d);
    else if (args.tokens > 8) up_mix_xmx<2, BITS>(queue, d); else up_mix_xmx<1, BITS>(queue, d);
}
void hcf_up_mix_wave_b9(sycl::queue& queue, const shifter_sycl::Dispatch& d);         // hcdense_hcf.cpp
void hcf_up_mix_wave_b16(sycl::queue& queue, const shifter_sycl::Dispatch& d);
SHIFTER_SYCL_KERNEL(hcf_up_mix_b9) { up_mix_format<9>(queue, d, hcf_up_mix_wave_b9); }
SHIFTER_SYCL_KERNEL(hcf_up_mix_b16) { up_mix_format<16>(queue, d, hcf_up_mix_wave_b16); }

// ---- dense_xmx -----------------------------------------------------------------------------------------------------------------
namespace {
// SQ6 rows (the output head) cost as much to unpack as to read: a pre-pass converts the activation tiles to fp16 once a dispatch,
// in a_fragment's layout, instead of every thread doing it at every step (output head, 8 rows: 823 -> 785 us on the B70, same
// bits). The tiles go to binding 6, device memory the host provides for this kernel; with no buffer there, or a smaller one,
// every thread converts for itself.
// Tile t (16 columns) of the tokens 8j .. 8j + 7 at [(j * columns / 16 + t) * 128], 8 rows of 16 halves.
inline sycl::event pack_activations(sycl::queue& queue, const float* activations, u32 columns, u32 tokens, half* out) {
    const u32 tiles = columns / 16;
    return queue.parallel_for(sycl::range<2>((tokens + 7) / 8, tiles), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const u32 j = u32(id[0]), t = u32(id[1]);
        const es::simd<half, 128> a = a_fragment(activations + std::size_t(8 * j) * columns + t * 16, columns, tokens - 1 - 8 * j,
                                                 [](const VF& x) SYCL_ESIMD_FUNCTION { return x; });
        es::block_store<half, 128>(out + (std::size_t(j) * tiles + t) * 128, a);
    });
}

// 8 x TILES tokens at most; the accumulators of all tiles share the thread's registers with one step of weights
// STAMPED: measurement (link.h: stamps), a compiled form of its own; without it nothing of it is in the kernel.
template<int BITS, u32 TILES, bool PACKED = false, bool STAMPED = false>
void dense_xmx_tiles(sycl::queue& queue, const shifter_sycl::Dispatch& d, half* tiles = nullptr) {
    const auto args = d.constants<Projection>();
    const std::byte* weights = d.binding<const std::byte>(0);
    const std::byte* scales = d.binding<const std::byte>(1);
    const float* sourcePairs = d.binding<const float>(3);
    const float* actPairs = d.binding<const float>(4);
    float* result = d.binding<float>(5);
    const u32* rowMap = d.binding<const u32>(8);
    const half* packed = tiles;
    sycl::event ready;
    if constexpr (PACKED) ready = pack_activations(queue, actPairs, args.columns, args.tokens, tiles);
    const auto launch = [&](const Projection args, const u32* rowMap, const shifter_sycl::Groups groups) {
    if constexpr (STAMPED) {
        const shifter_sycl::chain::Link link = *d.link;
        queue.parallel_for(shifter_sycl::range(groups, D_SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
            shifter_sycl::chain::Clocked<true> clock;
            clock.start();
            es::slm_init<TILES * D_SPLITS * 512>();
            const u32 gx = u32(it.get_group(2)), gz = u32(it.get_group(0)), split = u32(it.get_local_id(2));
            [&]() SYCL_ESIMD_FUNCTION {         // a group past the last row leaves the body at once, all threads alike, and still stamps
#include "dense_xmx_body.inc"
            }();
            es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
            es::barrier();
            clock.stamp(link, u32(it.get_group_linear_id()), split);
        });
    } else {
    const auto kernel = [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<TILES * D_SPLITS * 512>();
        const u32 gx = u32(it.get_group(2)), gz = u32(it.get_group(0)), split = u32(it.get_local_id(2));
        if constexpr (BITS == 16 && TILES == 4)     // the arguments before the early return of a group past the last row
            sycl::ext::intel::experimental::esimd::wait(es::simd<std::uint64_t, 1>(
                reinterpret_cast<std::uint64_t>(weights) ^ reinterpret_cast<std::uint64_t>(scales) ^ reinterpret_cast<std::uint64_t>(actPairs) ^
                reinterpret_cast<std::uint64_t>(sourcePairs) ^ reinterpret_cast<std::uint64_t>(result) ^ reinterpret_cast<std::uint64_t>(rowMap) ^
                std::uint64_t(args.rows ^ args.rowStride ^ args.columns ^ args.tokens)));
#include "dense_xmx_body.inc"
        };
        if constexpr (PACKED) queue.parallel_for(shifter_sycl::range(groups, D_SPLITS), ready, kernel);
        else queue.parallel_for(shifter_sycl::range(groups, D_SPLITS), kernel);
    }
    };
    // Rule 7: only groups that have rows are launched (a group past them leaves at once, with a load of a constant outstanding). The
    // last 32,768-row slice of a large table is not full: it goes in a launch of its own, as a table that begins at its first row.
    const u32 first = (d.groups.z - 1) * 32768, tail = args.rows - first;
    if (d.groups.z > 1 && d.groups.y == 1 && (tail + 15) / 16 < d.groups.x) {
        Projection rest = args;
        rest.rows = tail;
        rest.rowOffset += first;
        rest.outputOffset += first;
        if (rest.outputStride == 0) rest.outputStride = args.rows;
        launch(args, rowMap, {d.groups.x, 1, d.groups.z - 1});
        launch(rest, args.mappedRows == 1 ? rowMap + first : rowMap, {(tail + 15) / 16, 1, 1});
    } else launch(args, rowMap, d.groups);
}

template<int BITS, u32 TILES, bool CONTROL = false, bool STAMPED = false>
void dense_xmx_multi_tiles(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count);

// The GDN control rows (shifter_sycl::dense::control_row) run on the XMX engines as any other rows do: their FP32 form waits on one
// load after another and held up the launch they are in. SHIFTER_SYCL_CONTROL_XMX=0 selects it again (the sums differ slightly).
inline bool control_in_fp32() {
    static const bool fp32 = [] { const char* v = std::getenv("SHIFTER_SYCL_CONTROL_XMX"); return v && std::atoi(v) == 0; }();
    return fp32;
}
// The activations of a dispatch of control rows that takes no signs are its source pairs.
inline shifter_sycl::dense::DenseBindings projection_bindings(const shifter_sycl::Dispatch& d) {
    auto b = dense_bindings(d);
    const auto args = d.constants<Projection>();
    if (args.bits != 16 && args.rows <= shifter_sycl::dense::CONTROL_ROWS && args.usesSigns == 0) b.actPairs = b.sourcePairs;
    return b;
}

bool awaited_ok(const shifter_sycl::Dispatch& d);
bool b16_waits(const shifter_sycl::Dispatch& d) { return shifter_sycl::dense::dense_xmx_b16_linked && shifter_sycl::dense::dense_xmx_b16_link_use(d).signals; }
void dense_b8_awaited(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count);

template<int BITS>
void dense_xmx(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    if constexpr (BITS == 8) { if (d.link && d.link->counted() && awaited_ok(d)) return dense_b8_awaited(queue, &d, 1); }
    if constexpr (BITS == 16) { if (d.link && d.link->counted() && b16_waits(d)) return shifter_sycl::dense::dense_xmx_b16_linked(queue, d); }
    if constexpr (BITS == 8) {          // control rows alone in FP32: the launch of several dispatches, with one
        const auto args = d.constants<Projection>();
        if (control_in_fp32() && args.rows <= shifter_sycl::dense::CONTROL_ROWS && d.groups.y == 1 && d.groups.z == 1)
            switch ((args.tokens + 7) / 8) {
                case 1: return d.link && d.link->stamps ? dense_xmx_multi_tiles<BITS, 1, true, true>(queue, &d, 1) : dense_xmx_multi_tiles<BITS, 1, true>(queue, &d, 1);
                case 2: return dense_xmx_multi_tiles<BITS, 2, true>(queue, &d, 1);
                case 3: return dense_xmx_multi_tiles<BITS, 3, true>(queue, &d, 1);
                case 4: return dense_xmx_multi_tiles<BITS, 4, true>(queue, &d, 1);
                default: break;
            }
    }
    if constexpr (BITS == 6) {
        const auto args = d.constants<Projection>();
        half* tiles = d.binding<half>(6);
        const std::size_t need = std::size_t((args.tokens + 7) / 8 * 8) * args.columns * sizeof(half);
        if (tiles && args.tokens >= 1 && args.tokens <= 32 && d.bindings[6].range >= need)
            switch ((args.tokens + 7) / 8) {
                case 1: return dense_xmx_tiles<BITS, 1, true>(queue, d, tiles);
                case 2: return dense_xmx_tiles<BITS, 2, true>(queue, d, tiles);
                case 3: return dense_xmx_tiles<BITS, 3, true>(queue, d, tiles);
                default: return dense_xmx_tiles<BITS, 4, true>(queue, d, tiles);
            }
    }
    if constexpr (BITS == 16 || BITS == 8)
        if (d.link && d.link->stamps && d.constants<Projection>().tokens >= 1 && d.constants<Projection>().tokens <= 8)
            return dense_xmx_tiles<BITS, 1, false, true>(queue, d);
    switch ((d.constants<Projection>().tokens + 7) / 8) {
    case 0: case 1: return dense_xmx_tiles<BITS, 1>(queue, d);
    case 2: return dense_xmx_tiles<BITS, 2>(queue, d);
    case 3: return dense_xmx_tiles<BITS, 3>(queue, d);
    case 4: return dense_xmx_tiles<BITS, 4>(queue, d);
    default: throw std::invalid_argument("dense_xmx takes at most 32 tokens");
    }
}

// Field-wise selection of dispatch i's parameters for the multi-dispatch launch: scalar selects on kernel arguments stay in
// registers (indexing a captured array with the work-group's index copies the whole array to scratch in every work-item).
template<class T> inline T pick4(u32 i, const T& a, const T& b, const T& c, const T& d) { return i == 0 ? a : i == 1 ? b : i == 2 ? c : d; }

inline Projection pick_projection(u32 i, const Projection& a, const Projection& b, const Projection& c, const Projection& d) {
    Projection r;
#define SHIFTER_PICK(field) r.field = pick4(i, a.field, b.field, c.field, d.field)
    SHIFTER_PICK(columns); SHIFTER_PICK(rows); SHIFTER_PICK(rowOffset); SHIFTER_PICK(bits); SHIFTER_PICK(rowStride);
    SHIFTER_PICK(blockStride); SHIFTER_PICK(scaleStride); SHIFTER_PICK(usesSigns); SHIFTER_PICK(tokens); SHIFTER_PICK(mappedRows);
    SHIFTER_PICK(outputStride); SHIFTER_PICK(outputOffset);
#undef SHIFTER_PICK
    return r;
}

// ---- dense_xmx_b8 behind an awaited input (native/pass/linked.h) --------------------------------------------------------
// Up to four dispatches of one group row and at most 8 tokens in one launch, as dense_xmx_multi_tiles<8, 1> lays them out. Every
// thread asks for its row scales and its first four weight steps (2 KB: all of a 2,048-column dispatch) before the wait and holds
// them through it, and for block prefetches of the other steps into L2; the activations are read behind it with ordinary loads
// (the wait drops the core's L1). Every group signals once on every way out; a group whose wait gave up writes nothing. The arithmetic is
// dense_xmx_body.inc's for eight bits and one tile, term for term.
bool awaited_ok(const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    return !d.indirect && args.tokens >= 1 && args.tokens <= 8 && args.rows >= 1 && args.columns >= 512 && args.columns % 512 == 0 &&
           d.groups.y == 1 && d.groups.z == 1 && d.groups.x == (args.rows + 15) / 16;
}

// A waiting launch holds its threads while its producer runs. A group takes 32 KiB of local memory, of which it uses 8: three groups
// a core, so 48 of the 64 threads and 96 of the 128 KiB, and 16 threads and 32 KiB stay free for the groups of its producer (the
// rotation: 4 threads and 4 KiB a group, at most two a core; prepare_h512: 8 threads and 2 KiB). Of 128 groups 96 to 120 then start
// beside the producer; with 48 KiB it was 64 (SHIFTER_SYCL_DENSE_WAIT_ROOM=0: all the threads, 8 KiB a group).
inline bool waiting_leaves_room() {
    static const bool leaves = [] { const char* v = std::getenv("SHIFTER_SYCL_DENSE_WAIT_ROOM"); return !v || std::atoi(v) != 0; }();
    return leaves;
}
constexpr u32 kWaitingSlm = 32 * 1024;

template<bool ROOM>
void dense_b8_awaited_groups(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count) {
    const u32 n = u32(count);
    Projection a[4];
    DenseBindings b[4];
    u32 start[5] = {0, 0, 0, 0, 0};
    for (u32 i = 0; i < 4; ++i) {
        const auto& d = ds[i < n ? i : n - 1];
        a[i] = d.constants<Projection>();
        b[i] = projection_bindings(d);
        start[i + 1] = i < n ? start[i] + ds[i].groups.x : start[i];
    }
    const Projection a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const DenseBindings b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    const u32 s1 = start[1], s2 = start[2], s3 = start[3], total = start[4];
    const shifter_sycl::chain::Link link = *ds[0].link;
    const bool fp32_control = control_in_fp32();         // control rows as the plain launch runs them: on the XMX engines, or FP32 when asked
    queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, std::size_t(total) * D_SPLITS), sycl::range<3>(1, 1, D_SPLITS)),
                       [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<ROOM ? kWaitingSlm : D_SPLITS * 512>();
        const u32 wg = u32(it.get_group(2));
        const u32 i = (wg >= s1 ? 1u : 0u) + (wg >= s2 ? 1u : 0u) + (wg >= s3 ? 1u : 0u);
        const u32 gx = wg - pick4(i, 0u, s1, s2, s3), split = u32(it.get_local_id(2));
        const Projection args = pick_projection(i, a0, a1, a2, a3);
        const std::byte* weights = pick4(i, b0.weights, b1.weights, b2.weights, b3.weights);
        const std::byte* scales = pick4(i, b0.scales, b1.scales, b2.scales, b3.scales);
        const float* sourcePairs = pick4(i, b0.sourcePairs, b1.sourcePairs, b2.sourcePairs, b3.sourcePairs);
        const float* actPairs = pick4(i, b0.actPairs, b1.actPairs, b2.actPairs, b3.actPairs);
        float* result = pick4(i, b0.result, b1.result, b2.result, b3.result);
        const u32* rowMap = pick4(i, b0.rowMap, b1.rowMap, b2.rowMap, b3.rowMap);
        const bool control = fp32_control && args.rows <= shifter_sycl::dense::CONTROL_ROWS;
        const VU lane(0, 1);
        const u32 rowFirst = gx * 16, columns = args.columns, last = args.tokens - 1, k0 = split * 32;
        const VU row = VU(rowFirst + lane);
        VU rowBase(0), scaleLo(0), scaleHi(0), scaleBit(0);
        // What the thread holds through its wait: its row scales and its first HELD weight steps (512 B each), the whole of a 2,048-column dispatch.
        // Nothing that any launch of the pass writes. Steps behind them are asked for into L2.
        constexpr u32 STEP = D_SPLITS * 32;                  // columns a step of this thread is apart from its next
        es::simd<u32, 128> w0(0), w1(0), w2(0), w3(0);
        if (!control) {
            const VU logical = pick(row < args.rows, row, VU(0));
            VU physical;
            if (args.mappedRows == 1) physical = es::gather<u32, 16>(rowMap, VU(logical * 4u));
            else physical = VU(args.rowOffset + logical);
            rowBase = VU(physical * args.rowStride);
            w0 = es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k0));
            if (k0 + STEP < columns) w1 = es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k0 + STEP));
            if (k0 + 2 * STEP < columns) w2 = es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k0 + 2 * STEP));
            if (k0 + 3 * STEP < columns) w3 = es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k0 + 3 * STEP));
            if (split < args.tokens) {
                const es::simd_mask<16> present = row < args.rows;
                const VU at = physical * args.scaleStride;
                scaleLo = es::gather<u32, 16>(reinterpret_cast<const u32*>(scales), VU((at >> 2) * 4u), present);
                scaleHi = es::gather<u32, 16>(reinterpret_cast<const u32*>(scales), VU(((at + 1u) >> 2) * 4u), present);
                scaleBit = (at & 3u) * 8u;
            }
            constexpr auto L2 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>,
                                               es::alignment<4>};
            for (u32 k = k0 + 4 * STEP; k < columns; k += STEP)       // a prefetch writes no register, so none has to be waited for
                es::prefetch<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k), es::simd_mask<16>(1), L2);
        }
        const auto drop = [&]() SYCL_ESIMD_FUNCTION {          // no load stays in flight at the end of a thread
            sycl::ext::intel::experimental::esimd::wait(w0);
            sycl::ext::intel::experimental::esimd::wait(w1);
            sycl::ext::intel::experimental::esimd::wait(w2);
            sycl::ext::intel::experimental::esimd::wait(w3);
            sycl::ext::intel::experimental::esimd::wait(scaleLo);
            sycl::ext::intel::experimental::esimd::wait(scaleHi);
        };
        if (!shifter_sycl::chain::enter<true>(link, split, 0)) {
            drop();
            shifter_sycl::chain::signal(link, split);
            return;
        }
        if (control) {
            // the address is loaded ahead of control_row's test of the row (see dense_xmx_multi_tiles)
            sycl::ext::intel::experimental::esimd::wait(es::simd<std::uint64_t, 1>(reinterpret_cast<std::uint64_t>(sourcePairs)));
            shifter_sycl::dense::control_row<true>(args, {weights, scales, sourcePairs, actPairs, result, rowMap}, gx, split);
        } else {
            es::simd<float, 128> acc(0.0f);
            // the eight rows of the tile in one 2D load, as the plain kernel: the wait has dropped this core's L1, so the group's loads see the producer's rows and
            // share them; rows past the last token read as zeros, and no token takes them
            using AE = std::conditional_t<shifter_sycl::dense::DENSE_BF16, sycl::ext::oneapi::bfloat16, half>;    // as the plain kernel
            const auto activation = [&](u32 k) SYCL_ESIMD_FUNCTION {
                es::simd<float, 128> x = sycl::ext::intel::experimental::esimd::lsc_load_2d<float, 16, 8>(
                    actPairs, columns * 4 - 1, args.tokens - 1, columns * 4 - 1, int(k), 0);
                es::simd<AE, 128> a_;
#pragma unroll
                for (u32 m = 0; m < 8; ++m) {
                    const VF values = x.template select<16, 1>(m * 16);
                    if constexpr (std::is_same_v<AE, half>) a_.template select<16, 1>(m * 16) = to_half(values);
                    else a_.template select<16, 1>(m * 16) = es::simd<AE, 16>(values);
                }
                return a_;
            };
            const auto part = [&](es::simd<u32, 128>& raw, u32 k) SYCL_ESIMD_FUNCTION {       // one step: 32 columns of the sixteen rows
#pragma unroll
                for (u32 t = 0; t < 2; ++t) {
                    const auto x = activation(k + t * 16);
                    const auto w = shifter_sycl::dense::int8_b<AE>(raw.template select<64, 1>(t * 64));
                    acc = xmx::dpas<8, 8, float>(acc, w, x);
                }
            };
            part(w0, k0);
            if (k0 + STEP < columns) part(w1, k0 + STEP);
            if (k0 + 2 * STEP < columns) part(w2, k0 + 2 * STEP);
            if (k0 + 3 * STEP < columns) part(w3, k0 + 3 * STEP);
            if (k0 + 4 * STEP < columns) {                       // the rest as the plain kernel: the next step in flight beside the DPAS
                const auto step = [&](u32 k) SYCL_ESIMD_FUNCTION {
                    return es::simd<u32, 128>(es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k)));
                };
                es::simd<u32, 128> raw = step(k0 + 4 * STEP), next(0u);
                for (u32 k = k0 + 4 * STEP;;) {
                    const u32 ahead = k + STEP;
                    const bool more = ahead < columns;
                    if (more) next = step(ahead);
                    part(raw, k);
                    if (!more) break;
                    raw = next;
                    k = ahead;
                }
                sycl::ext::intel::experimental::esimd::wait(next);
            }
            es::slm_block_store<float, 128>(split * 512, acc);
            es::barrier();
            if (split < args.tokens) {
                VF sum(0.0f);
#pragma unroll
                for (u32 s = 0; s < D_SPLITS; ++s) sum += es::slm_block_load<float, 16>(s * 512 + split * 64);
                const es::simd_mask<16> active = row < args.rows;
                const VU index = VU(split * (args.outputStride != 0 ? args.outputStride : args.rows) + args.outputOffset + row);
                VU field = scaleLo >> scaleBit;
                field.merge(VU(field | (scaleHi << (32u - scaleBit))), scaleBit + 16u > 32u);
                const VF value = sum * vf(VU((field & 0xffffu) << 16));
                es::scatter(result, VU(index * 4u), value, active);
            }
        }
        // every way here ends the thread: what was asked for early and not used (by a test the compiler does not correlate) is waited for
        drop();
        shifter_sycl::chain::signal(link, split);
    });
}

void dense_b8_awaited(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count) {
    // room is held back only by a launch that does wait: one that only signals is a producer and must fit the card with all its groups
    if (waiting_leaves_room() && ds[0].link->pause != shifter_sycl::chain::Link::kThere) return dense_b8_awaited_groups<true>(queue, ds, count);
    dense_b8_awaited_groups<false>(queue, ds, count);
}

// Unordered dispatches of dense_xmx (a layer's projections: no barrier between them in the original stream) in one launch: the
// work-groups of dispatch i follow those of i - 1. Only dispatches of one group row (y = z = 1); else one launch each.
template<int BITS, u32 TILES, bool CONTROL, bool STAMPED>
void dense_xmx_multi_tiles(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count) {
    const u32 n = u32(count);
    Projection a[4];
    DenseBindings b[4];
    u32 start[5] = {0, 0, 0, 0, 0};
    for (u32 i = 0; i < 4; ++i) {
        const auto& d = ds[i < n ? i : n - 1];
        a[i] = d.constants<Projection>();
        b[i] = projection_bindings(d);
        start[i + 1] = i < n ? start[i] + ds[i].groups.x : start[i];
    }
    const Projection a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const DenseBindings b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    const u32 s1 = start[1], s2 = start[2], s3 = start[3], total = start[4];
    if constexpr (STAMPED) {                // measurement, as in dense_xmx_tiles
        const shifter_sycl::chain::Link link = *ds[0].link;
        queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, std::size_t(total) * D_SPLITS), sycl::range<3>(1, 1, D_SPLITS)),
                           [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
            shifter_sycl::chain::Clocked<true> clock;
            clock.start();
            es::slm_init<TILES * D_SPLITS * 512>();
            [&]() SYCL_ESIMD_FUNCTION {
#include "dense_xmx_multi_body.inc"
            }();
            es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
            es::barrier();
            clock.stamp(link, u32(it.get_group_linear_id()), u32(it.get_local_id(2)));
        });
    } else {
    queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, std::size_t(total) * D_SPLITS), sycl::range<3>(1, 1, D_SPLITS)),
                       [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<TILES * D_SPLITS * 512>();
#include "dense_xmx_multi_body.inc"
    });
    }
}

template<int BITS>
void dense_xmx_multi(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count) {
    const auto tiles = [&](std::size_t i) { return (ds[i].constants<Projection>().tokens + 7) / 8; };
    if constexpr (BITS == 8) {
        bool awaited = count >= 1 && count <= 4 && ds[0].link && ds[0].link->counted();
        for (std::size_t i = 0; awaited && i < count; ++i) awaited = awaited_ok(ds[i]);
        if (awaited) return dense_b8_awaited(queue, ds, count);
        // One of them cannot wait: none of them gets the link. The ledger counts nothing for such a launch (native/core/work.h:
        // combined_use), and a dispatch that signalled by itself in a fallback below would add to a count that does not hold it.
        bool all = true;
        for (std::size_t i = 0; i < count; ++i) all = all && awaited_ok(ds[i]);
        if (!all && ds[0].link) {
            std::vector<shifter_sycl::Dispatch> plain(ds, ds + count);
            for (auto& d : plain) d.link = nullptr;
            return dense_xmx_multi<BITS>(queue, plain.data(), count);
        }
    }
    // One launch each, on one lane: each waits for the same count and signals its own groups, together what the link counts. One that cannot: none of them.
    if constexpr (BITS == 16) {
        if (count >= 1 && ds[0].link && ds[0].link->counted()) {
            const bool all = std::all_of(ds, ds + count, [](const shifter_sycl::Dispatch& d) { return b16_waits(d); });
            for (std::size_t i = 0; i < count; ++i) {
                shifter_sycl::Dispatch d = ds[i];
                d.link = all ? ds[0].link : nullptr;
                dense_xmx<BITS>(queue, d);
            }
            return;
        }
    }
    bool together = count >= 2 && count <= 4, control = false;
    for (std::size_t i = 0; together && i < count; ++i)
        together = ds[i].groups.y == 1 && ds[i].groups.z == 1 && tiles(i) == tiles(0);
    if constexpr (BITS == 8) {
        for (std::size_t i = 0; together && i < count; ++i)
            control = control || (control_in_fp32() && ds[i].constants<Projection>().rows <= shifter_sycl::dense::CONTROL_ROWS);
        if (together && tiles(0) == 1 && ds[0].link && ds[0].link->stamps)
            return control ? dense_xmx_multi_tiles<BITS, 1, true, true>(queue, ds, count) : dense_xmx_multi_tiles<BITS, 1, false, true>(queue, ds, count);
        if (control)
            switch (tiles(0)) {
            case 1: return dense_xmx_multi_tiles<BITS, 1, true>(queue, ds, count);
            case 2: return dense_xmx_multi_tiles<BITS, 2, true>(queue, ds, count);
            case 3: return dense_xmx_multi_tiles<BITS, 3, true>(queue, ds, count);
            case 4: return dense_xmx_multi_tiles<BITS, 4, true>(queue, ds, count);
            default: break;
            }
    }
    switch (together ? tiles(0) : 0u) {
    case 1: return dense_xmx_multi_tiles<BITS, 1>(queue, ds, count);
    case 2: return dense_xmx_multi_tiles<BITS, 2>(queue, ds, count);
    case 3: return dense_xmx_multi_tiles<BITS, 3>(queue, ds, count);
    case 4: return dense_xmx_multi_tiles<BITS, 4>(queue, ds, count);
    default: for (std::size_t i = 0; i < count; ++i) dense_xmx<BITS>(queue, ds[i]);
    }
}
}  // namespace

SHIFTER_SYCL_KERNEL(dense_xmx_b4) { dense_xmx<4>(queue, d); }
SHIFTER_SYCL_KERNEL(dense_xmx_b5) { dense_xmx<5>(queue, d); }
SHIFTER_SYCL_KERNEL(dense_xmx_b6) { dense_xmx<6>(queue, d); }
SHIFTER_SYCL_KERNEL(dense_xmx_b8) { dense_xmx<8>(queue, d); }
SHIFTER_SYCL_KERNEL(dense_xmx_b9) { dense_xmx<9>(queue, d); }
// one dispatch; a launch of several sums what each says (the kernel waits only if all of them can)
static const shifter_sycl::RegisterLinkUse dense_xmx_b8_link{"dense_xmx_b8", [](const shifter_sycl::Dispatch& d) {
    if (!awaited_ok(d)) return shifter_sycl::LinkUse{};
    const u32 groups = d.groups.x;
    const bool weighted = !control_in_fp32() || d.constants<Projection>().rows > shifter_sycl::dense::CONTROL_ROWS;      // FP32 control rows load nothing early
    return shifter_sycl::LinkUse{groups, true, weighted ? groups * (D_SPLITS - 1) * 512 : 0u, D_SPLITS, waiting_leaves_room() ? kWaitingSlm : D_SPLITS * 512, 128, groups,
                                 D_SPLITS * 512};
}};
SHIFTER_SYCL_KERNEL(dense_xmx_b16) { dense_xmx<16>(queue, d); }
static const shifter_sycl::RegisterLinkUse dense_xmx_b16_link{"dense_xmx_b16", [](const shifter_sycl::Dispatch& d) {
    return b16_waits(d) ? shifter_sycl::dense::dense_xmx_b16_link_use(d) : shifter_sycl::LinkUse{};
}};

SHIFTER_SYCL_MULTI(dense_xmx_b4) { dense_xmx_multi<4>(queue, ds, count); }
SHIFTER_SYCL_MULTI(dense_xmx_b5) { dense_xmx_multi<5>(queue, ds, count); }
SHIFTER_SYCL_MULTI(dense_xmx_b9) { dense_xmx_multi<9>(queue, ds, count); }
SHIFTER_SYCL_MULTI(dense_xmx_b6) { dense_xmx_multi<6>(queue, ds, count); }
SHIFTER_SYCL_MULTI(dense_xmx_b8) { dense_xmx_multi<8>(queue, ds, count); }
SHIFTER_SYCL_MULTI(dense_xmx_b16) { dense_xmx_multi<16>(queue, ds, count); }

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess dense_xmx_b4_access{"dense_xmx_b4", &hcd::access::dense<4>};
static const shifter_sycl::RegisterAccess dense_xmx_b5_access{"dense_xmx_b5", &hcd::access::dense<5>};
static const shifter_sycl::RegisterAccess dense_xmx_b6_access{"dense_xmx_b6", &hcd::access::dense<6>};
static const shifter_sycl::RegisterAccess dense_xmx_b8_access{"dense_xmx_b8", &hcd::access::dense<8>};
static const shifter_sycl::RegisterAccess dense_xmx_b9_access{"dense_xmx_b9", &hcd::access::dense<9>};
static const shifter_sycl::RegisterAccess dense_xmx_b16_access{"dense_xmx_b16", &hcd::access::dense<16>};
static const shifter_sycl::RegisterAccess hcf_project_xmx_access{"hcf_project_xmx", &hcd::access::project};
static const shifter_sycl::RegisterAccess hcf_up_mix_xmx_access{"hcf_up_mix_xmx", &hcd::access::up_mix};
