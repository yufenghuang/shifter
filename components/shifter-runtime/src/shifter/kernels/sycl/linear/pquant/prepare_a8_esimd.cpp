#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/esimd_rotation.h"
#include "shifter/kernels/sycl/linear/pquant/packed_rows.h"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdlib>
#include <limits>
#include <stdexcept>

// Signed-H512 rotation and protected INT8 quantization of BF16 activation rows (the preparation of every dense
// projection) in one ESIMD kernel. One hardware thread owns one token: it loads the row once, rotates every 512-element
// block with vector adds and subtracts, keeps the BF16-rounded rotated row in registers while it measures the energy and
// the largest magnitude, and quantizes from the registers. No intermediate row travels through memory and no
// work-group synchronization is needed.
//
// Semantics are those of prepare_protected_a8: rotated = bf16(H512(input * sign) / sqrt(512)); the outlier threshold is
// 6 * rms of the row (doubled until at most protected_a8_correction_slots values exceed it); the scale is the largest
// magnitude at or below the threshold divided by 127; values above the threshold become corrections (ascending
// column order) and quantize to zero.

namespace shifter_native::ops::sycl_backend {
namespace {

using namespace esimd_rows;

constexpr int kSlots = protected_a8_correction_slots;

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, 16> fold16(simd<float, 512> value) {
    simd<float, 256> a = value.template select<256, 1>(0) + value.template select<256, 1>(256);
    simd<float, 128> b = a.template select<128, 1>(0) + a.template select<128, 1>(128);
    simd<float, 64> c = b.template select<64, 1>(0) + b.template select<64, 1>(64);
    simd<float, 32> d = c.template select<32, 1>(0) + c.template select<32, 1>(32);
    return d.template select<16, 1>(0) + d.template select<16, 1>(16);
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, 16> fold16_max(simd<float, 512> value) {
    simd<float, 256> a = es::max(value.template select<256, 1>(0).read(), value.template select<256, 1>(256).read());
    simd<float, 128> b = es::max(a.template select<128, 1>(0).read(), a.template select<128, 1>(128).read());
    simd<float, 64> c = es::max(b.template select<64, 1>(0).read(), b.template select<64, 1>(64).read());
    simd<float, 32> d = es::max(c.template select<32, 1>(0).read(), c.template select<32, 1>(32).read());
    return es::max(d.template select<16, 1>(0).read(), d.template select<16, 1>(16).read());
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) float max_of16(simd<float, 16> e) {
    simd<float, 8> f = es::max(e.template select<8, 1>(0).read(), e.template select<8, 1>(8).read());
    simd<float, 4> g = es::max(f.template select<4, 1>(0).read(), f.template select<4, 1>(4).read());
    simd<float, 2> h = es::max(g.template select<2, 1>(0).read(), g.template select<2, 1>(2).read());
    return h[0] > h[1] ? h[0] : h[1];
}

#ifndef PREPARE_A8_THREADS_512
#define PREPARE_A8_THREADS_512 1
#endif
#ifndef PREPARE_A8_THREADS_2048
#define PREPARE_A8_THREADS_2048 1
#endif
#ifndef PREPARE_A8_THREADS_4096
#define PREPARE_A8_THREADS_4096 2
#endif

// 512 gated and normalized readout values (GatedGroupNorm) of the row starting at `at`
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) simd<float, kChunk> gated_chunk(const std::uint16_t* input, const GatedGroupNorm& norm,
                                                                                  const simd<float, 128>& gain, std::size_t at) {
    constexpr int group = 128;
    simd<float, kChunk> x = widen(es::block_load<std::uint16_t, kChunk>(input + at));
    simd<float, kChunk> z = widen(es::block_load<std::uint16_t, kChunk>(norm.gate + at));
    simd<float, kChunk> squares = x * x;
    simd<float, kChunk> activated;
    #pragma unroll
    for (int g = 0; g < kChunk / group; ++g) {
        simd<float, group> part = squares.template select<group, 1>(group * g);
        simd<float, 64> a = part.template select<64, 1>(0) + part.template select<64, 1>(64);
        simd<float, 32> b = a.template select<32, 1>(0) + a.template select<32, 1>(32);
        simd<float, 16> d = b.template select<16, 1>(0) + b.template select<16, 1>(16);
        const float total = es::reduce<float>(d, std::plus<>());
        const float inverse = reciprocal_ieee(sqrt_ieee(total / float(group) + norm.epsilon));
        simd<float, group> value = x.template select<group, 1>(group * g) * inverse * gain;
        simd<float, group> gate = z.template select<group, 1>(group * g);
        activated.template select<group, 1>(group * g) = value * es::inv(1.0f + es::exp(-gate));
    }
    return activated;
}

// One work-group of `Threads` hardware threads per token; every thread owns Width / 512 / Threads consecutive rotation
// blocks and keeps their rotated BF16 values in registers. The threads exchange the energy and the largest magnitude
// of their blocks through local memory (a single barrier when no value exceeds the outlier threshold).
//
// With `Gated` the row is not read from `input` but produced from the gated delta rule's readout rows, which are
// normalized per group of 128 columns and gated before the rotation:
//     row = bf16(readout * (1 / sqrt(mean(readout^2) + epsilon)) * gain * sigmoid(gate))
// so the normalized and gated rows never travel through memory (see GatedGroupNorm).
template<int Width, int Threads, bool Gated>
sycl::event launch(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens,
                   ProtectedA8Workspace workspace, const GatedGroupNorm* group_norm, const sycl::event& dependency) {
    const bool store_rotated = workspace.keep_rotated && workspace.rotated;
    constexpr int per = Width / kChunk / Threads;       // rotation blocks per thread
    static_assert(per >= 1 && per * Threads * kChunk == Width);
    const GatedGroupNorm norm = group_norm ? *group_norm : GatedGroupNorm{nullptr, nullptr, 0.0f};
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tokens) * Threads, Threads}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            // Local memory: one 64-byte slot per thread; floats [0] energy, [1] largest magnitude, and in the outlier loop
            // [2] outlier count (as float), [3] largest magnitude at or below the threshold.
            if constexpr (Threads > 1) es::slm_init<Threads * 64>();
            const int part = int(item.get_local_linear_id());
            const std::size_t token = item.get_group_linear_id();
            const std::size_t col0 = std::size_t(part) * per * kChunk;
            simd<std::uint16_t, kChunk> row[per];
            if constexpr (Gated) {
                constexpr int group = 128;
                const simd<float, group> gain = widen(es::block_load<std::uint16_t, group>(norm.gain));
                #pragma unroll
                for (int c = 0; c < per; ++c) {
                    const std::size_t at = token * Width + col0 + c * kChunk;
                    row[c] = bf16_raw(gated_chunk(input, norm, gain, at));
                }
            } else {
                #pragma unroll
                for (int c = 0; c < per; ++c)
                    row[c] = es::block_load<std::uint16_t, kChunk>(input + token * Width + col0 + c * kChunk);
            }

            simd<float, 16> energy_vector = 0.0f, peak_vector = 0.0f;
            #pragma unroll
            for (int c = 0; c < per; ++c) {
                const simd<std::int8_t, kChunk> sign = es::block_load<std::int8_t, kChunk>(signs + col0 + c * kChunk);
                simd<float, kChunk> v = widen(row[c]) * simd<float, kChunk>(sign);
                hadamard512(v);
                v *= kRotationScale;
                simd<BF, kChunk> rotated = v;
                row[c] = rotated.template bit_cast_view<std::uint16_t>().read();
                if (store_rotated)
                    es::block_store<std::uint16_t, kChunk>(workspace.rotated + token * Width + col0 + c * kChunk, row[c]);
                const simd<float, kChunk> r = simd<float, kChunk>(rotated);
                energy_vector += fold16(r * r);
                peak_vector = es::max(peak_vector, fold16_max(es::abs(r)));
            }
            float total = es::reduce<float>(energy_vector, std::plus<>());
            float global_peak = max_of16(peak_vector);
            if constexpr (Threads > 1) {
                simd<float, 16> slot = 0.0f;
                slot[0] = total;
                slot[1] = global_peak;
                es::slm_block_store<float, 16>(part * 64, slot);
                es::barrier();
                const simd<float, Threads * 16> slots = es::slm_block_load<float, Threads * 16>(0);
                total = slots[0];
                global_peak = slots[1];
                #pragma unroll
                for (int t = 1; t < Threads; ++t) {
                    total += slots[16 * t];
                    global_peak = larger(global_peak, slots[16 * t + 1]);
                }
            }
            float threshold = total >= 0x1p-117f ? 6.0f * sqrt_ieee(total / float(Width)) : std::numeric_limits<float>::infinity();
            const bool outliers = global_peak > threshold;
            float peak = global_peak;
            int my_count = 0, offset = 0, all = 0;
            if (outliers) {
                // Rare path: count the rotated values above the threshold and double it until at most `kSlots` remain.
                for (;;) {
                    simd<float, 16> count_lanes = 0.0f, kept_lanes = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < per; ++c) accumulate_outlier_statistics(widen(row[c]), threshold, count_lanes, kept_lanes);
                    const int count = int(es::reduce<float>(count_lanes, std::plus<>()));
                    const float mine = max_of16(kept_lanes);
                    my_count = count;
                    if constexpr (Threads > 1) {
                        simd<float, 16> slot = 0.0f;
                        slot[2] = float(count);
                        slot[3] = mine;
                        es::barrier();          // everybody has finished reading the previous round
                        es::slm_block_store<float, 16>(part * 64, slot);
                        es::barrier();
                        const simd<float, Threads * 16> slots = es::slm_block_load<float, Threads * 16>(0);
                        all = 0; peak = 0.0f; offset = 0;
                        #pragma unroll
                        for (int t = 0; t < Threads; ++t) {
                            all += int(slots[16 * t + 2]);
                            peak = larger(peak, slots[16 * t + 3]);
                            if (t < part) offset += int(slots[16 * t + 2]);
                        }
                    } else {
                        all = count; peak = mine; offset = 0;
                    }
                    if (all <= kSlots) break;
                    threshold *= 2.0f;
                }
            }
            if (part == 0) workspace.correction_counts[token] = all;
            const float scale = larger(peak / 127.0f, 1.0e-30f);
            if (part == 0) workspace.scales[token] = scale;
            const float inverse_scale = reciprocal_ieee(scale);
            #pragma unroll
            for (int c = 0; c < per; ++c) {
                simd<float, kChunk> r = widen(row[c]);
                simd<float, kChunk> code = es::rnde<float>(r * inverse_scale);
                code = es::max(es::min(code, 127.0f), -127.0f);
                if (outliers) {
                    // Outliers quantize to zero and go to the correction list in ascending column order.
                    code.merge(0.0f, es::abs(r) > threshold);
                    if (my_count > 0)
                        offset += record_outliers(r, threshold, int(col0 + c * kChunk), workspace.correction_columns + token * kSlots + offset,
                                                  workspace.correction_values + token * kSlots + offset);
                }
                simd<std::int8_t, kChunk> packed = code;
                es::block_store<std::int8_t, kChunk>(workspace.codes + token * Width + col0 + c * kChunk, packed);
            }
        });
    });
}

// The rows alone, in BF16: gated (Gated), rotated when `signs` is set. A thread owns 1,024 columns of a token (512 of a narrower row).
template<bool Gated>
sycl::event launch_rows(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens, int width, std::uint16_t* output,
                        const GatedGroupNorm& norm, const sycl::event& dependency) {
    const int chunks = width >= 1024 ? 2 : 1, parts = width / (chunks * kChunk);
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tokens) * parts, std::size_t(parts)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const std::size_t token = item.get_group_linear_id();
            simd<float, 128> gain = 0.0f;
            if constexpr (Gated) gain = widen(es::block_load<std::uint16_t, 128>(norm.gain));
            #pragma unroll 1
            for (int c = 0; c < chunks; ++c) {
                const std::size_t column = (item.get_local_linear_id() * chunks + c) * kChunk, at = token * width + column;
                simd<float, kChunk> v;
                if constexpr (Gated) {
                    const simd<BF, kChunk> rounded = gated_chunk(input, norm, gain, at);
                    v = rounded;
                } else v = widen(es::block_load<std::uint16_t, kChunk>(input + at));
                if (signs) {
                    v = v * simd<float, kChunk>(es::block_load<std::int8_t, kChunk>(signs + column));
                    hadamard512(v);
                    v *= kRotationScale;
                }
                es::block_store<std::uint16_t, kChunk>(output + at, bf16_raw(v));
            }
        });
    });
}

}  // namespace

bool prepare_protected_a8_esimd_supported(const sycl::queue& queue, int tokens, int width, const std::int8_t* signs,
                                          const std::uint16_t* input_scales) {
    static const bool disabled = std::getenv("SHIFTER_B70_NO_PREPARE_A8_ESIMD") != nullptr;
    if (disabled || !signs || input_scales || tokens < 64) return false;
    if (width != 512 && width != 2048 && width != 4096) return false;
    const auto device = queue.get_device();
    return device.is_gpu() && device.get_info<sycl::info::device::vendor_id>() == 0x8086;
}

sycl::event prepare_protected_a8_esimd(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens,
                                       int width, ProtectedA8Workspace workspace, const sycl::event& dependency) {
    if (!input || !signs || !workspace.codes || !workspace.scales || !workspace.correction_counts ||
        !workspace.correction_columns || !workspace.correction_values || tokens <= 0)
        throw std::invalid_argument("Invalid protected A8 activation workspace or input");
    switch (width) {
        case 512: return launch<512, PREPARE_A8_THREADS_512, false>(queue, input, signs, tokens, workspace, nullptr, dependency);
        case 2048: return launch<2048, PREPARE_A8_THREADS_2048, false>(queue, input, signs, tokens, workspace, nullptr, dependency);
        case 4096: return launch<4096, PREPARE_A8_THREADS_4096, false>(queue, input, signs, tokens, workspace, nullptr, dependency);
        default: throw std::invalid_argument("Unsupported protected A8 preparation width");
    }
}

bool prepare_protected_a8_gated_supported(const sycl::queue& queue, int tokens, int width, const std::int8_t* signs) {
    static const bool disabled = std::getenv("SHIFTER_B70_NO_GATED_PREPARE") != nullptr;
    return !disabled && width == 4096 && prepare_protected_a8_esimd_supported(queue, tokens, width, signs, nullptr);
}

sycl::event prepare_protected_a8_gated(sycl::queue& queue, const std::uint16_t* readout, GatedGroupNorm group_norm,
                                       const std::int8_t* signs, int tokens, int width, ProtectedA8Workspace workspace,
                                       const sycl::event& dependency) {
    if (!readout || !signs || !group_norm.gate || !group_norm.gain || !(group_norm.epsilon > 0.0f) || width != 4096 ||
        !workspace.codes || !workspace.scales || !workspace.correction_counts || !workspace.correction_columns ||
        !workspace.correction_values || tokens <= 0)
        throw std::invalid_argument("Invalid gated protected A8 activation workspace or input");
    return launch<4096, PREPARE_A8_THREADS_4096, true>(queue, readout, signs, tokens, workspace, &group_norm, dependency);
}

sycl::event prepare_bf16_rows(sycl::queue& queue, const std::uint16_t* input, const std::int8_t* signs, int tokens, int width, std::uint16_t* output,
                              const GatedGroupNorm* gated, const sycl::event& dependency) {
    if (!input || !output || tokens <= 0 || width < 512 || width % 512 || (width >= 1024 && width % 1024) ||
        (gated && (!gated->gate || !gated->gain || !(gated->epsilon > 0.0f))))
        throw std::invalid_argument("Invalid BF16 activation rows");
    if (gated) return launch_rows<true>(queue, input, signs, tokens, width, output, *gated, dependency);
    return launch_rows<false>(queue, input, signs, tokens, width, output, GatedGroupNorm{nullptr, nullptr, 0.0f}, dependency);
}

}  // namespace shifter_native::ops::sycl_backend
