// HyperConnection prefill kernels in ESIMD (replacing the joint_matrix ports of hcdense_m8.cpp / hcdense_prefill_xmx.cpp, which
// IGC did not compile into working code):
//   hc_up_mix_m8   hc_up_mix_m8      wave32 cooperative matrices (SIMD32 DPAS layout, see gdn_delta_xmx.cpp)
//   hc_up_mix_f16  hc_up_mix_f16     16-lane cooperative matrices, K staged through shared memory
//                                           hc_activate_f16   element-wise
// Each output is the same DPAS chain (K = 256 in ascending steps of 16 from zero) on the same fp16 operands, followed by the
// kernel's element-wise epilogue; the work split differs (one ESIMD work-item per kernel subgroup, operands read straight from memory).
#include "esimd_common.h"
#include "../kernel.h"

using namespace esx;

namespace {

struct Projection {
    U32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride, outputOffset;
};

// int8 weights of 16 rows (one per lane), 16 consecutive k from `byteOffset[n]`: B[k][n] = half(int8 byte k) (VNNI)
SYCL_ESIMD_FUNCTION inline es::simd<half, 256> int8_b(const std::uint8_t* weights, VU byteOffset) {
    es::simd<U32, 64> raw = es::gather<U32, 64, 4>(reinterpret_cast<const U32*>(weights), byteOffset);
    es::simd<std::int8_t, 256> bytes = raw.template bit_cast_view<std::int8_t>();
    es::simd<half, 256> b;
#pragma unroll
    for (U32 q = 0; q < 4; ++q)
#pragma unroll
        for (U32 t = 0; t < 4; ++t) {
            es::simd<std::int8_t, 16> codes = bytes.template select<16, 4>(q * 64 + t);
            VH h = codes;
            b.template select<16, 2>((2 * q + (t >> 1)) * 32 + (t & 1)) = h;
        }
    return b;
}

// bf16 row scale of weight rows `row` (two per word)
SYCL_ESIMD_FUNCTION inline VF row_scale(const std::uint8_t* scales, VU row) {
    const VU word = es::gather<U32, 16>(reinterpret_cast<const U32*>(scales), VU((row / 2) * 4));
    return vf(pick((row & 1u) != 0, VU(word & 0xffff0000u), VU(word << 16)));
}

// bf16(sigmoid(x)) of the original kernels: 1.0 / (1.0 + exp(-x))
SYCL_ESIMD_FUNCTION inline VF sigmoid_v(VF x) { return es::inv(VF(1.0f + es::exp(VF(-x)))); }

}  // namespace

// ---- hc_up_mix_m8: 256 threads = 8 wave32; wave w: 16 channels x 16 tokens x 4 streams -------------------------------------------
SHIFTER_SYCL_KERNEL(hc_up_mix_m8) {
    const auto args = d.constants<Projection>();
    const std::uint8_t* weights = d.binding<const std::uint8_t>(0);
    const std::uint8_t* scales = d.binding<const std::uint8_t>(1);
    const float* source = d.binding<const float>(3);
    const float* prepared = d.binding<const float>(4);
    float* result = d.binding<float>(5);
    queue.parallel_for(shifter_sycl::range(d.groups, 8), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const U32 gx = U32(it.get_group(2)), wave = U32(it.get_local_id(2));
        const U32 channel0 = gx % 64 * 32 + wave % 2 * 16;
        const U32 t0 = gx / 64 * 64 + wave / 2 * 16;
        const U32 T = args.tokens;
        if (t0 >= T) return;
        const VU lane(0, 1);
        es::simd<float, 128> acc[4][2];
#pragma unroll
        for (U32 s = 0; s < 4; ++s)
#pragma unroll
            for (U32 j = 0; j < 2; ++j) acc[s][j] = 0.0f;
        for (U32 k = 0; k < 256; k += 16) {
            es::simd<half, 128> x[2];
#pragma unroll
            for (U32 j = 0; j < 2; ++j)
#pragma unroll
                for (U32 r = 0; r < 8; ++r) {
                    const U32 token = t0 + j * 8 + r < T - 1 ? t0 + j * 8 + r : T - 1;
                    x[j].template select<16, 1>(r * 16) = to_half(es::block_load<float, 16>(prepared + token * 256 + k));
                }
#pragma unroll
            for (U32 s = 0; s < 4; ++s) {
                const VU row = VU(args.rowOffset + s * 2048 + channel0) + lane;
                const es::simd<half, 256> b = int8_b(weights, VU(row * args.rowStride + k));
#pragma unroll
                for (U32 j = 0; j < 2; ++j) acc[s][j] = xmx::dpas<8, 8, float>(acc[s][j], b, x[j]);
            }
        }
        VF scale[4];
#pragma unroll
        for (U32 s = 0; s < 4; ++s) scale[s] = row_scale(scales, VU(args.rowOffset + s * 2048 + channel0) + lane);
        const U32* sourceWords = reinterpret_cast<const U32*>(source);
#pragma unroll
        for (U32 j = 0; j < 2; ++j)
#pragma unroll
            for (U32 r = 0; r < 8; ++r) {
                const U32 token = t0 + j * 8 + r;
                if (token >= T) continue;
                VF sum(0.0f);
#pragma unroll
                for (U32 s = 0; s < 4; ++s) {
                    const VF logit = round_bf16_v(VF(VF(acc[s][j].template select<16, 1>(r * 16)) * scale[s]));
                    const VF gate = round_bf16_v(sigmoid_v(logit));
                    const VU at = VU(token * 8192 + s * 2048 + channel0) + lane;
                    VF normal;
                    if (args.outputStride == 4096) {
                        const VU word = es::gather<U32, 16>(sourceWords, VU(((at >> 8) * 128 + (at & 127u)) * 4));
                        normal = vf(pick(((at >> 7) & 1u) != 0, VU(word & 0xffff0000u), VU(word << 16)));
                    } else {
                        normal = es::block_load<float, 16>(source + token * 8192 + s * 2048 + channel0);
                    }
                    sum += round_bf16_v(VF(gate * normal));
                }
                es::block_store<float, 16>(result + token * 2048 + channel0, round_bf16_v(VF(sum * 0.25f)));
            }
    });
}

// ---- hc_activate_f16: rank = bf16(v * sigmoid(v)), v = bf16(bf16(low rank) / 4), fp16 out (subnormals kept, as f32tof16) -----------
SHIFTER_SYCL_KERNEL(hc_activate_f16) {
    const auto args = d.constants<Projection>();
    const float* lowRank = d.binding<const float>(7);
    U32* acts = d.binding<U32>(4);
    queue.parallel_for(shifter_sycl::range(d.groups, 8), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        // work-item w of group g covers the original's threads i = g * 128 + w * 16 .. + 15, eight values each
        const U32 first = (U32(it.get_group(2)) * 128 + U32(it.get_local_id(2)) * 16) * 8;
        const U32 total = args.tokens * 256;
        if (first >= total) return;
        const es::simd<U32, 128> index = es::simd<U32, 128>(first, 1);
        const es::simd_mask<128> in = index < total;
        es::simd<float, 128> low = es::gather<float, 128>(lowRank, es::simd<U32, 128>(index * 4), in);
        es::simd<float, 128> out;
#pragma unroll
        for (U32 c = 0; c < 8; ++c) {
            const VF x = low.template select<16, 1>(c * 16);
            const VF v = round_bf16_v(VF(round_bf16_v(x) * 0.25f));
            out.template select<16, 1>(c * 16) = round_bf16_v(VF(v * sigmoid_v(v)));
        }
        es::simd<half, 128> h = out;
        es::simd<U32, 64> words = h.template bit_cast_view<U32>();
        const es::simd<U32, 64> wi = es::simd<U32, 64>(first / 2, 1);
        es::scatter<U32, 64>(acts, es::simd<U32, 64>(wi * 4), words, wi < total / 2);
    });
}

// ---- hc_up_mix_f16: 128 tokens x {c0 .. c0 + 15, c0 + 128 .. c0 + 143} per work-group, 16 subgroups (8 token x 2 channel groups) ------
namespace {
void up_mix_f16(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    const std::uint8_t* weights = d.binding<const std::uint8_t>(0);
    const std::uint8_t* scales = d.binding<const std::uint8_t>(1);
    const float* inverse = d.binding<const float>(2);
    const U32* residual = d.binding<const U32>(3);
    const U32* acts = d.binding<const U32>(4);
    float* result = d.binding<float>(5);
    const float* gain = d.binding<const float>(6);
    queue.parallel_for(shifter_sycl::range(d.groups, 16), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const U32 gx = U32(it.get_group(2)), warp = U32(it.get_local_id(2));
        const U32 t0 = (gx / 64) * 128;
        const U32 channelTile = gx % 64;
        const U32 c0 = (channelTile / 8) * 256 + (channelTile % 8) * 16;
        const U32 warpM = warp / 2, warpN = warp % 2;
        const U32 channel0 = c0 + warpN * 128;
        const VU lane(0, 1);
        es::simd<float, 128> acc[8];
#pragma unroll
        for (U32 i = 0; i < 8; ++i) acc[i] = 0.0f;
        for (U32 k = 0; k < 256; k += 16) {
            es::simd<half, 128> a[2];
#pragma unroll
            for (U32 i = 0; i < 2; ++i) {
                es::simd<U32, 64> w;
#pragma unroll
                for (U32 r = 0; r < 8; ++r) w.template select<8, 1>(r * 8) = es::block_load<U32, 8>(acts + ((t0 + (warpM * 2 + i) * 8 + r) * 256 + k) / 2);
                w = flush_f16_pairs<64>(w);   // the graphics driver's DPAS flushes fp16 subnormal operands, raw loads included (measured)
                a[i] = w.template bit_cast_view<half>();
            }
#pragma unroll
            for (U32 j = 0; j < 4; ++j) {
                const VU row = VU(args.rowOffset + j * 2048 + channel0) + lane;
                const es::simd<half, 256> b = int8_b(weights, VU(row * args.rowStride + k));
#pragma unroll
                for (U32 i = 0; i < 2; ++i) acc[i * 4 + j] = xmx::dpas<8, 8, float>(acc[i * 4 + j], b, a[i]);
            }
        }
        VF rowScale[4], gainOf[4];
#pragma unroll
        for (U32 s = 0; s < 4; ++s) {
            rowScale[s] = row_scale(scales, VU(args.rowOffset + s * 2048 + channel0) + lane);
            gainOf[s] = es::block_load<float, 16>(gain + s * 2048 + channel0);
        }
        const U32 wordInStream = (channel0 >> 8) * 128 + (channel0 & 127u);
#pragma unroll
        for (U32 i = 0; i < 2; ++i)
#pragma unroll
            for (U32 e = 0; e < 8; ++e) {
                const U32 token = t0 + (warpM * 2 + i) * 8 + e;
                if (token >= args.tokens) continue;
                VF sum(0.0f);
#pragma unroll
                for (U32 s = 0; s < 4; ++s) {
                    const VF logit = round_bf16_v(VF(VF(acc[i * 4 + s].template select<16, 1>(e * 16)) * rowScale[s]));
                    const VF gate = round_bf16_v(sigmoid_v(logit));
                    const VU word = es::block_load<U32, 16>(residual + token * 4096 + s * 1024 + wordInStream);
                    const VF x = vf(warpN != 0 ? VU(word & 0xffff0000u) : VU(word << 16));
                    const VF normal = round_bf16_v(VF(VF(x * inverse[token * 4 + s]) * gainOf[s]));
                    sum += round_bf16_v(VF(gate * normal));
                }
                es::block_store<float, 16>(result + token * 2048 + channel0, round_bf16_v(VF(sum * 0.25f)));
            }
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(hc_up_mix_f16) { up_mix_f16(queue, d); }
