// moe_pack (entry moe_pack_a8): fused [sign flip + Hadamard-512 + bf16] -> A8 codes with outliers.
//   moe_pack_down          COLS=512 INBF16=1
//   moe_pack_gate_plain    DIRECT_M8=1 PLAIN_CODES=1 COLS=2048 INBF16=0
//   moe_pack_gate          COLS=2048 INBF16=0
//   moe_pack_gate_m8_vec   DIRECT_M8=1 COLS=2048 INBF16=0
// Push: Projection (tokens = rows to pack, usesSigns). Bindings: 2 signs, 3 source, 4 codes, 5 metadata (66 words per row).
// 128 threads, one wave32 per row, required subgroup size 32.
#include "moerouter_common.h"

using namespace mr;

namespace {

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride, outputOffset;
};

constexpr u32 metadataWords = 66;
constexpr float H = 0.04419417382415922f;

inline float vround(float x) {
#if MR_ROUND_AWAY
    return sycl::round(x);
#else
    return sycl::rint(x);
#endif
}

template<u32 COLS, bool INBF16, bool DIRECT, bool PLAIN>
void pack_impl(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 NB = COLS / 512;
    constexpr u32 NX = DIRECT ? 16 : NB * 16;
    const auto args = d.constants<Projection>();
    const std::byte* signs = d.binding<const std::byte>(2);
    const sycl::uint4* src4 = d.binding<const sycl::uint4>(3);
    sycl::uint4* codes4 = d.binding<sycl::uint4>(4);
    float* result = d.binding<float>(5);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> staged_l(DIRECT ? 128 * COLS / 64 : 1, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) MR_SG(32) {
            const auto sg = it.get_sub_group();
            const u32 thread = u32(it.get_local_linear_id()), lane = u32(sg.get_local_linear_id());
            const u32 row = u32(it.get_group(2)) * 4 + thread / 32;
            if (row >= args.tokens) return;
            u32* staged = &staged_l[0];
            const auto pidx = [](u32 b, u32 i) { return DIRECT ? i : b * 16 + i; };
            const auto staged_value = [&](u32 b, u32 i) -> float {
                if (args.usesSigns != 0) {
                    const u32 w = staged[(b * 8 + i / 2) * 128 + thread];
                    return asf((i & 1u) != 0 ? (w & 0xFFFF0000u) : (w << 16));
                }
                return asf(src4[(row * COLS + b * 512 + lane * 16 + i) / 4][i & 3]);
            };
            float x[NX];
            float energy = 0;
            const auto load_block = [&](u32 b) {
                const u32 first = row * COLS + b * 512 + lane * 16;
                if constexpr (INBF16) {
#pragma unroll
                    for (u32 q = 0; q < 2; ++q) {
                        const sycl::uint4 u = src4[first / 8 + q];
#pragma unroll
                        for (u32 dd = 0; dd < 4; ++dd) {
                            x[pidx(b, q * 8 + dd * 2)] = asf(u[dd] << 16);
                            x[pidx(b, q * 8 + dd * 2 + 1)] = asf(u[dd] & 0xFFFF0000u);
                        }
                    }
                } else {
#pragma unroll
                    for (u32 q = 0; q < 4; ++q) {
                        const sycl::uint4 u = src4[first / 4 + q];
#pragma unroll
                        for (u32 dd = 0; dd < 4; ++dd) x[pidx(b, q * 4 + dd)] = asf(u[dd]);
                    }
                }
            };
            const auto rotate_block = [&](u32 b) {
#pragma unroll
                for (u32 q = 0; q < 4; ++q) {
                    const u32 s4 = *reinterpret_cast<const u32*>(signs + b * 512 + lane * 16 + q * 4);
#pragma unroll
                    for (u32 dd = 0; dd < 4; ++dd)
                        if (((s4 >> (8 * dd)) & 255u) == 255u) x[pidx(b, q * 4 + dd)] = -x[pidx(b, q * 4 + dd)];
                }
#pragma unroll
                for (u32 dist = 1; dist < 16; dist <<= 1) {
#pragma unroll
                    for (u32 i = 0; i < 16; ++i) {
                        if ((i & dist) == 0) {
                            const float a = x[pidx(b, i)], c = x[pidx(b, i + dist)];
                            x[pidx(b, i)] = a + c;
                            x[pidx(b, i + dist)] = a - c;
                        }
                    }
                }
#pragma unroll
                for (u32 m = 0; m < 5; ++m) {
                    const bool high = ((lane >> m) & 1u) != 0;
#pragma unroll
                    for (u32 i = 0; i < 16; ++i) {
                        const float mine = x[pidx(b, i)];
                        const float other = lane_xor(sg, mine, 1u << m);
                        x[pidx(b, i)] = high ? (other - mine) : (mine + other);
                    }
                }
#pragma unroll
                for (u32 i = 0; i < 16; ++i) x[pidx(b, i)] = round_bf16(x[pidx(b, i)] * H);
            };
            if constexpr (DIRECT) {
#pragma nounroll
                for (u32 b = 0; b < NB; ++b) {
                    load_block(b);
                    if (args.usesSigns != 0) rotate_block(b);
#pragma unroll
                    for (u32 i = 0; i < 16; ++i) energy = sycl::fma(x[i], x[i], energy);
                    if (args.usesSigns != 0) {
#pragma unroll
                        for (u32 i = 0; i < 8; ++i)
                            staged[(b * 8 + i) * 128 + thread] = (asu(x[2 * i]) >> 16) | (asu(x[2 * i + 1]) & 0xFFFF0000u);
                    }
                }
            } else {
#pragma unroll
                for (u32 b = 0; b < NB; ++b) load_block(b);
                if (args.usesSigns != 0) {
#pragma unroll
                    for (u32 b = 0; b < NB; ++b) rotate_block(b);
                }
#pragma unroll
                for (u32 i = 0; i < NB * 16; ++i) energy = sycl::fma(x[i], x[i], energy);
            }
            energy = sycl::reduce_over_group(sg, energy, sycl::plus<float>());
            float threshold = 6.0f * vsqrt(vdiv(energy, float(COLS)));
            u32 count;
            float peak;
            for (;;) {
                u32 c = 0;
                float p = 0;
                if constexpr (DIRECT) {
#pragma nounroll
                    for (u32 b = 0; b < NB; ++b) {
#pragma unroll
                        for (u32 i = 0; i < 16; ++i) {
                            const float ax = sycl::fabs(staged_value(b, i));
                            if (ax > threshold) ++c;
                            else p = sycl::fmax(p, ax);
                        }
                    }
                } else {
#pragma unroll
                    for (u32 i = 0; i < NB * 16; ++i) {
                        const float ax = sycl::fabs(x[i]);
                        if (ax > threshold) ++c;
                        else p = sycl::fmax(p, ax);
                    }
                }
                count = sycl::reduce_over_group(sg, c, sycl::plus<u32>());
                peak = sycl::reduce_over_group(sg, p, sycl::maximum<float>());
                if (count <= 32) break;
                threshold *= 2;
            }
            const float scale = sycl::fmax(vdiv(peak, 127.0f), 1e-30f);
            const u32 meta = row * metadataWords;
            if (lane == 0) {
                result[meta] = scale;
                result[meta + 1] = asf(count);
            }
            u32 written = 0;
            const auto emit_block = [&](u32 b) {
                u32 word[4];
                u32 c = 0;
#pragma unroll
                for (u32 q = 0; q < 4; ++q) {
                    word[q] = 0;
#pragma unroll
                    for (u32 dd = 0; dd < 4; ++dd) {
                        const float v = x[pidx(b, q * 4 + dd)];
                        const bool out = sycl::fabs(v) > threshold;
                        const i32 code = out ? 0 : i32(sycl::clamp(vround(vdiv(v, scale)), -127.0f, 127.0f));
                        word[q] |= (u32(code) & 255u) << (8 * dd);
                        c += out ? 1 : 0;
                    }
                }
                const u32 at16 = (row * COLS + b * 512 + lane * 16) / 16;
                if constexpr (DIRECT && !PLAIN) {
                    const bool odd = (lane & 1u) != 0;
                    const sycl::uint2 send = odd ? sycl::uint2(word[0], word[2]) : sycl::uint2(word[1], word[3]);
                    const sycl::uint2 other = lane_xor(sg, send, 1u);
                    codes4[at16] = odd ? sycl::uint4(other.x(), other.y(), word[1], word[3])
                                       : sycl::uint4(word[0], word[2], other.x(), other.y());
                } else {
                    codes4[at16] = sycl::uint4(word[0], word[1], word[2], word[3]);
                }
                if (count != 0) {
                    u32 at = written + sycl::exclusive_scan_over_group(sg, c, sycl::plus<u32>());
                    written += sycl::reduce_over_group(sg, c, sycl::plus<u32>());
#pragma unroll
                    for (u32 i = 0; i < 16; ++i) {
                        const float v = x[pidx(b, i)];
                        if (sycl::fabs(v) > threshold) {
                            result[meta + 2 + at * 2] = asf(b * 512 + lane * 16 + i);
                            result[meta + 3 + at * 2] = v;
                            ++at;
                        }
                    }
                }
            };
            if constexpr (DIRECT) {
#pragma nounroll
                for (u32 b = 0; b < NB; ++b) {
#pragma unroll
                    for (u32 i = 0; i < 16; ++i) x[i] = staged_value(b, i);
                    emit_block(b);
                }
            } else {
#pragma unroll
                for (u32 b = 0; b < NB; ++b) emit_block(b);
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moe_pack_down) { pack_impl<512, true, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_pack_gate_plain) { pack_impl<2048, false, true, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_pack_gate) { pack_impl<2048, false, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_pack_gate_m8_vec) { pack_impl<2048, false, true, false>(queue, d); }
