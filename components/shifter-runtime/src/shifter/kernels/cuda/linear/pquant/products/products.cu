// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/linear/pquant/products/products.h"
#include "shifter/kernels/cuda/linear/pquant/products/compact_sq2.cuh"
#if SHIFTER_NATIVE_HAS_E0M3
#include "shifter/kernels/cuda/linear/pquant/products/mma.cuh"
#endif
#if SHIFTER_NATIVE_HAS_E0M3
#include "shifter/kernels/cuda/linear/pquant/products/paired.cuh"
#endif
#include "shifter/kernels/cuda/common/numeric/hadamard.cuh"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter_quant/cuda/packed_channel.cuh"

#include <stdexcept>
#include <type_traits>
#include "shifter/kernels/cuda/linear/pquant/balanced_three_prepare.cuh"
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#endif
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/cuda/pipeline.cuh"

namespace shifter_native::ops::detail {
namespace products {
#include "shifter_quant/cuda/signed_products/kernels.cuh"

#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
struct ProductProblem {
    const unsigned char* a;
    const unsigned char* w;
    const float* sa;
    const float* sw;
    float* pair;
    bf* output;
    int stride, begin, mode, rows, tokens, correction_columns;
};
#include "shifter_quant/cuda/signed_products/packed_cutlass.cuh"
#include "shifter_quant/cuda/signed_products/compact_mainloop.cuh"
#include "shifter_quant/cuda/signed_products/paired_cutlass.cuh"

template<int K>
bool launch_rtx4090_product(const ProductProblem& p, const bf* scales, int count, bool compact,
                           cudaStream_t stream) {
    if (p.tokens < 512 || p.tokens % 128 || p.rows % 128 ||
        ((p.stride | p.begin) & 1) || reinterpret_cast<std::uintptr_t>(p.output) % 4)
        return false;
    if constexpr (K == 5120) {
        if (p.mode == 2 && p.rows == 17408 && p.pair && (compact || count == 3)) {
            const auto launch = [&]<int Output>() {
                if (compact)
                    compact_mainloop::launch<K,2,256,64,64,32,128,3,128,3,8,true,Output,3>(p, scales, stream);
                else
                    cutlass_product::launch<K,3,256,64,64,32,128,3,128,3,8,true,Output>(p, stream);
            };
            if (p.output) launch.template operator()<3>();
            else launch.template operator()<2>();
            return true;
        }
    }
    if (!p.output) return false;
    if (compact) {
        if constexpr (K == 17408) {
            if (p.rows == 5120 && p.mode == 1) {
                compact_mainloop::launch<K,2,128,128,32,64,256,3,128,3,1,true,1,3>(p, scales, stream);
                return true;
            }
        }
        if constexpr (K == 5120) {
            if (p.mode == 0) {
                compact_mainloop::launch<K,2,128,128,32,64,256,3,128,3,2,true,0,3>(p, scales, stream);
                return true;
            }
        }
    }
    if (count != 3) return false;
    if constexpr (K == 6144 || K == 17408) {
        if (p.rows == 5120 && p.mode == 1) {
            cutlass_product::launch<K,3,128,128,32,64,256,3,128,3,4,true,1>(p, stream);
            return true;
        }
    }
    if constexpr (K == 5120) {
        if (p.rows == 6144 && p.mode == 0) {
            cutlass_product::launch<K,3,128,128,32,64,256,3,128,3,4,true,0>(p, stream);
            return true;
        }
        if ((p.rows == 1024 || p.rows == 2048) && p.mode == 0) {
            cutlass_product::launch<K,3,64,128,32,32,128,3,128,3,4,true,0>(p, stream);
            return true;
        }
    }
    return false;
}

template<int K>
bool launch_cutlass_product(const ProductProblem& p, const bf* scales, int count, bool compact,
                            SignedProductSchedule schedule, cudaStream_t stream) {
    if (schedule == SignedProductSchedule::WideTiles &&
        launch_rtx4090_product<K>(p, scales, count, compact, stream))
        return true;
    if (p.tokens < 512 || p.tokens % 128 || p.rows % 128 || !p.output ||
        ((p.stride | p.begin) & 1) || reinterpret_cast<std::uintptr_t>(p.output) % 4)
        return false;
    // This smaller tile fits the SM8x shared-memory budget. The tuned
    // schedules above can use larger tiles when their geometry is qualified.
    const auto launch = [&]<int Mode>() {
        if (compact)
            compact_mainloop::launch<K,2,128,64,32,32,128,3,128,3,4,true,Mode,3>(p, scales, stream);
        else if (count == 3)
            cutlass_product::launch<K,3,128,64,32,32,128,3,128,3,4,true,Mode>(p, stream);
        else
            return false;
        return true;
    };
    if (p.mode == 0) return launch.template operator()<0>();
    if (p.mode == 1) return launch.template operator()<1>();
    return false;
}

template<int K>
bool launch_cutlass_g4(const ProductProblem& p, const bf* scales,
                       SignedProductSchedule schedule, cudaStream_t stream) {
    if (schedule == SignedProductSchedule::General || p.tokens < 512 ||
        p.tokens % 128 || p.rows % 128 || ((p.stride | p.begin) & 1) ||
        reinterpret_cast<std::uintptr_t>(p.output) % 4)
        return false;
    const auto launch = [&]<int Mode>() {
        if (schedule == SignedProductSchedule::WideTiles) {
            if (p.tokens % 256 == 0 && p.rows == 3072) {
                compact_mainloop::launch<K,1,256,64,64,32,128,3,128,3,4,true,Mode,1>(p, scales, stream);
                return;
            }
            if (p.rows >= 2048) {
                compact_mainloop::launch<K,1,128,128,64,64,128,3,128,3,4,true,Mode,1>(p, scales, stream);
                return;
            }
            compact_mainloop::launch<K,1,128,64,32,32,128,3,128,3,4,true,Mode,1>(p, scales, stream);
            return;
        }
        compact_mainloop::launch<K,1,128,64,32,32,128,3,128,3,4,true,Mode,1>(p, scales, stream);
    };
    if (p.mode == 0) launch.template operator()<0>();
    else if (p.mode == 1) launch.template operator()<1>();
    else if (p.output) launch.template operator()<3>();
    else launch.template operator()<2>();
    return true;
}

template<int UpTerms>
void launch_cutlass_pair(const Tensor& x, const Weight& w, Tensor& y,
                         const SignedProductSlice& gate, const SignedProductSlice& up,
                         MemoryArena& arena, cudaStream_t stream) {
    constexpr int k = 5120, kc = signed_product_group_stride(k);
    constexpr int gate_width = k + kc, up_width = k + (UpTerms - 1) * kc;
    const int n = w.n / 2, t = x.ne[1], panels = n / 128;
    auto scope = arena.scope();
    auto* activation = static_cast<unsigned char*>(
        arena.alloc_bytes(std::size_t(t) * (gate_width + up_width) / 2).data);
    auto* steps = static_cast<float*>(arena.alloc_bytes(std::size_t(t) * (2 + UpTerms) * sizeof(float)).data);
    const auto* input = static_cast<const bf*>(x.data);
    const auto* signs = static_cast<const bf*>(w.rotation_signs);
    const auto* pre = static_cast<const bf*>(w.pre_rotation_scales);
    const auto* scales = static_cast<const bf*>(w.scales);
    const auto* up_scales = scales + panels * (128 + k);
    auto* up_activation = activation + std::size_t(t) * gate_width / 2;
    if (UpTerms == 2 && gate.clip == up.clip) {
        prepare_two_vectorized<k><<<dim3(t, 2), two_threads<k>, 0, stream>>>(
            input, signs, pre, scales, activation, steps, t, kc, panels, gate.clip);
    } else {
        prepare_two_vectorized<k><<<t, two_threads<k>, 0, stream>>>(
            input, signs, pre, scales, activation, steps, t, kc, 0, gate.clip);
        if constexpr (UpTerms == 2)
            prepare_two_vectorized<k><<<t, two_threads<k>, 0, stream>>>(
                input, signs, pre + panels*k, up_scales, up_activation, steps + 2*t, t, kc, 0, up.clip);
        else
            prepare<k,true,true,true><<<t, 512, 0, stream>>>(
                input, up_scales + 128, up_activation, steps + 2*t, t, kc, signs, pre + panels*k, up.clip, up.radix);
    }
    const auto* up_codes = static_cast<const unsigned char*>(up.codes);
    const auto* up_ratios = UpTerms == 2 ? nullptr :
        reinterpret_cast<const float*>(up_codes + std::size_t(n)*up_width/2);
    const cutlass_pair::PackedProduct g{activation, static_cast<const unsigned char*>(gate.codes),
        steps, nullptr, scales, nullptr, n, t, kc};
    const cutlass_pair::PackedProduct u{up_activation, up_codes, steps + 2*t, up_ratios,
        up_scales, static_cast<bf*>(y.data), n, t, kc};
    if (gate.schedule == SignedProductSchedule::WideTiles) {
        if constexpr (UpTerms == 2) {
            if (t % 256 == 0) {
                cutlass_pair::launch<k,256,64,64,32,128,3,8,3,2>(g, u, stream);
                return;
            }
        } else {
            cutlass_pair::launch<k,128,128,32,64,256,3,16,3,3>(g, u, stream);
            return;
        }
    }
    cutlass_pair::launch<k,128,64,32,32,128,3,8,3,UpTerms>(g, u, stream);
}

template<int UpTerms, bool CompactUp2 = false>
void launch_cutlass_g4_pair(const Tensor& x, const Weight& w, Tensor& y,
                            const SignedProductSlice& gate, const SignedProductSlice& up,
                            MemoryArena& arena, cudaStream_t stream) {
    constexpr int k = 5120, kc = signed_product_group_stride(k);
    constexpr int up_width = k + (UpTerms - 1) * kc;
    const int n = w.n / 2, t = x.ne[1], panels = n / 128;
    auto scope = arena.scope();
    auto* activation = static_cast<unsigned char*>(
        arena.alloc_bytes(std::size_t(t) * (k + up_width) / 2).data);
    auto* steps = static_cast<float*>(arena.alloc_bytes(size_t(t) * (1 + UpTerms) * sizeof(float)).data);
    const auto* input = static_cast<const bf*>(x.data);
    const auto* signs = static_cast<const bf*>(w.rotation_signs);
    const auto* pre = static_cast<const bf*>(w.pre_rotation_scales);
    const auto* scales = static_cast<const bf*>(w.scales);
    const auto* up_pre = pre + panels * k;
    const auto* up_scales = scales + panels * (128 + k);
    auto* up_activation = activation + size_t(t) * k / 2;
    auto* up_steps = steps + t;
    launch_prepare_one<k>(input, signs, pre, scales + 128, activation, steps, gate.clip, t, gate.schedule, stream);
    if constexpr (UpTerms == 1)
        launch_prepare_one<k>(input, signs, up_pre, up_scales + 128, up_activation, up_steps,
                              up.clip, t, gate.schedule, stream);
    else if constexpr (UpTerms == 3)
        prepare<k,true,true,true><<<t, 512, 0, stream>>>(
            input, up_scales + 128, up_activation, up_steps, t, kc, signs, up_pre, up.clip, up.radix);
    else if constexpr (CompactUp2)
        prepare_two_vectorized<k><<<t, two_threads<k>, 0, stream>>>(
            input, signs, up_pre, up_scales, up_activation, up_steps, t, kc, 0, up.clip);
    else
        prepare_two<k><<<t, two_threads<k>, 0, stream>>>(
            input, signs, up_pre, up_scales, up_activation, up_steps, t, kc, 0, up.clip);
    const auto* up_codes = static_cast<const unsigned char*>(up.codes);
    const auto* up_ratios = UpTerms == 1 || CompactUp2 ? nullptr :
        reinterpret_cast<const float*>(up_codes + size_t(n) * up_width / 2);
    const cutlass_pair::PackedProduct g{activation, static_cast<const unsigned char*>(gate.codes),
        steps, nullptr, scales, nullptr, n, t, kc};
    const cutlass_pair::PackedProduct u{up_activation, up_codes, up_steps, up_ratios,
        up_scales, static_cast<bf*>(y.data), n, t, kc};
    if (gate.schedule == SignedProductSchedule::WideTiles) {
        if constexpr (UpTerms == 1) {
            if (t % 256 == 0) {
                cutlass_pair::launch<k,256,64,64,32,128,3,8,1,1,1,false,true>(g, u, stream);
                return;
            }
        }
        cutlass_pair::launch<k,128,128,32,64,256,3,4,1,UpTerms,1,CompactUp2>(g, u, stream);
        return;
    }
    if constexpr (UpTerms == 1) {
        if (t % 256 == 0) {
            // Reuse each compact G4 weight tile across a complete 256-token tile.
            cutlass_pair::launch<k,256,64,64,32,128,3,8,1,UpTerms,1,false>(g, u, stream);
            return;
        }
    }
    cutlass_pair::launch<k,128,64,32,32,128,3,8,1,UpTerms,1,CompactUp2>(g, u, stream);
}
#endif

} // namespace products

SignedProductSchedule select_signed_product_schedule(const DeviceCapabilities& device,
                                                       std::string_view requested) {
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
    constexpr bool cutlass_available = true;
#else
    constexpr bool cutlass_available = false;
#endif
    return signed_product_schedule_for(
        cutlass_available, device.capability, requested, SHIFTER_NATIVE_HAS_E0M3);
}

bool supports_signed_products(int columns) {
    // The compiled schedule catalog. Other widths keep the A8 binding.
    if (columns != 5120 && columns != 6144 && columns != 17408)
        return false;
#if !SHIFTER_NATIVE_HAS_E0M3
    int device, major;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    return major == 8;
#else
    return true;
#endif
}

namespace {
template<int Radix>
__global__ void gather_canonical_products(const unsigned char* codes, const std::uint32_t* panels,
                                           unsigned char* raw, int rows, int columns) {
    const int row = blockIdx.x;
    const auto* panel = codes + (panels[row / 128] >> 2);
    auto* main = raw + std::size_t(row) * columns / 2;
    auto* correction = raw + std::size_t(rows) * columns / 2 + std::size_t(row) * columns / 16;
    const int local_row = row % 128;
    for (int block = threadIdx.x; block < columns / 32; block += blockDim.x) {
        if constexpr (Radix == 16) {
            const unsigned char* base;
            unsigned state;
            if (panel[2] == kCoalescedSignedPanel) {
                const auto fields = coalesced_g4_fields(panel, columns, local_row, block);
                base = reinterpret_cast<const unsigned char*>(fields.codes);
                state = fields.state;
            } else {
                base = panel + 4 + (local_row * (columns / 32) + block) * 18;
                state = unsigned(base[16]) | (unsigned(base[17]) << 8);
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                main[block * 16 + i] = base[i];
            correction[block * 2] = state & 255;
            correction[block * 2 + 1] = state >> 8;
        } else {
            const auto* base = panel + 4 + (local_row * (columns / 32) + block) * 14;
            const unsigned state = unsigned(base[12]) | (unsigned(base[13]) << 8);
            unsigned grouped = 0;
            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                const auto* codes = base + group * 3;
                const unsigned word = codes[0] | (unsigned(codes[1]) << 8) | (unsigned(codes[2]) << 16);
                const unsigned field = (state >> (group * 4)) & 15;
                const int factor = 1 << (field >> 3);
                grouped |= (unsigned(int(field & 7) * factor - 8 * (factor - 1)) & 15) << (group * 4);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int low = int(((word >> (pair * 6)) & 7) ^ 4) - 4;
                    const int high = int(((word >> (pair * 6 + 3)) & 7) ^ 4) - 4;
                    main[block * 16 + group * 4 + pair] =
                        (unsigned(low * factor + factor - 1) & 15) |
                        ((unsigned(high * factor + factor - 1) & 15) << 4);
                }
            }
            correction[block * 2] = grouped & 255;
            correction[block * 2 + 1] = grouped >> 8;
        }
    }
}

SignedProductSlice stage_product(const SignedProductSlice& slice, const Weight& weight,
                                 MemoryArena& arena, cudaStream_t stream) {
    if (!slice.from_packed_core) return slice;
    const int k = weight.k;
    auto* raw = static_cast<unsigned char*>(arena.alloc_bytes(std::size_t(slice.rows) * k * 9 / 16, 256).data);
    auto* staged = arena.alloc_bytes(
        (slice.rows / 128) * signed_product_prepared_panel_bytes(k, slice.products), 256).data;
    const auto* codes = static_cast<const unsigned char*>(slice.codes);
    const auto* panels = static_cast<const std::uint32_t*>(slice.logical_origin);
    if (slice.radix == 16)
        gather_canonical_products<16><<<slice.rows, 128, 0, stream>>>(codes, panels, raw, slice.rows, k);
    else
        gather_canonical_products<8><<<slice.rows, 128, 0, stream>>>(codes, panels, raw, slice.rows, k);
    CUDA_CHECK(cudaGetLastError());
    const auto* scales = static_cast<const products::bf*>(weight.scales) +
        std::int64_t(signed_product_row(weight, slice) / 128) * (128 + k);
    pack_signed_products(raw, staged, scales, slice.rows, k, slice.products, slice.radix, stream, false);
    auto result = slice;
    result.codes = staged;
    return result;
}
} // namespace

void pack_signed_products(const void* raw, void* packed, const void* scales,
                          int rows, int columns, int count, int radix, cudaStream_t stream,
                          bool save_exact_codes) {
    const int correction = (columns / 8 + 255) / 256 * 256;
    const auto packed_bytes = std::size_t(rows) * (columns + (count - 1) * correction) / 2;
    auto* codes = static_cast<unsigned char*>(packed);
    auto* ratios = reinterpret_cast<float*>(codes + packed_bytes);
    const auto* source = static_cast<const unsigned char*>(raw);
    const auto* output_scales = static_cast<const products::bf*>(scales);
    if (save_exact_codes) {
        products::save_int8_reconstruction<<<rows, products::threads, 0, stream>>>(
            source, codes + signed_product_flags_offset(rows, columns, count), rows, columns);
        CUDA_CHECK(cudaGetLastError());
    }
    if (count == 3)
        products::pack_weights<true><<<rows, products::threads, 0, stream>>>(
            source, output_scales, codes, ratios, rows, columns, correction, radix, rows, 0);
    else
        products::pack_weights<false><<<rows, products::threads, 0, stream>>>(
            source, output_scales, codes, ratios, rows, columns, correction, radix, rows, 0);
    CUDA_CHECK(cudaGetLastError());
}

void expand_signed_product_int8(const SignedProductSlice& slice, int columns, void* output,
                                cudaStream_t stream) {
    if (slice.products == 1) {
        products::expand_compact_g4<<<slice.rows, products::threads, 0, stream>>>(
            static_cast<const unsigned char*>(slice.codes), static_cast<signed char*>(output), columns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (slice.compact_sq2) {
        products::expand_compact_sq2<<<slice.rows, products::threads, 0, stream>>>(
            static_cast<const unsigned char*>(slice.codes), static_cast<signed char*>(output), columns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    products::expand_int8<<<slice.rows, products::threads, 0, stream>>>(
        static_cast<const unsigned char*>(slice.codes), static_cast<signed char*>(output),
        slice.rows, columns, slice.products, slice.radix, signed_product_group_stride(columns),
        signed_product_flags_offset(slice.rows, columns, slice.products));
    CUDA_CHECK(cudaGetLastError());
}

bool run_paired_signed_products(const Tensor& x, const Weight& w, Tensor& y,
                                const SignedProductSlice& gate_source, const SignedProductSlice& up_source,
                                MemoryArena& arena, cudaStream_t stream) {
#if SHIFTER_NATIVE_HAS_E0M3
    using namespace products;
    constexpr int k = 5120, kc = (k / 8 + 255) / 256 * 256, kt = k + kc;
    using Schedule = ProductSchedule<k, 2, 256>;
    const int n = w.n / 2, t = x.ne[1];
    if (w.k != k || gate_source.products != 2 || up_source.products != 2 || gate_source.rows != n || up_source.rows != n ||
        n % (Schedule::kBlockRows / 2))
        return false;
    auto scope = arena.scope();
    const auto gate = stage_product(gate_source, w, arena, stream);
    const auto up = stage_product(up_source, w, arena, stream);
    auto* a = static_cast<unsigned char*>(arena.alloc_bytes(std::size_t(t) * kt).data);
    auto* sa = static_cast<float*>(arena.alloc_bytes(std::size_t(t) * 4 * sizeof(float)).data);
    const auto* input = static_cast<const bf*>(x.data);
    const auto* signs = static_cast<const bf*>(w.rotation_signs);
    const auto* pre = static_cast<const bf*>(w.pre_rotation_scales);
    const auto* sc = static_cast<const bf*>(w.scales);
    const auto panels = n / 128;
    if (gate.clip == up.clip) {
        prepare_two<k><<<dim3(t, 2), two_threads<k>, 0, stream>>>(
            input, signs, pre, sc, a, sa, t, kc, panels, gate.clip);
    } else {
        prepare_two<k><<<t, two_threads<k>, 0, stream>>>(
            input, signs, pre, sc, a, sa, t, kc, 0, gate.clip);
        prepare_two<k><<<t, two_threads<k>, 0, stream>>>(
            input, signs, pre + panels * k, sc + panels * (128 + k),
            a + std::size_t(t) * kt / 2, sa + 2 * t, t, kc, 0, up.clip);
    }
    PairedProductDescriptors desc{};
    const auto activation_map = [&](unsigned char* data, const char* label) {
        return make_tma_2d(data, CU_TENSOR_MAP_DATA_TYPE_UINT8, kt / 2, t, kt / 2,
                           64, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B, label);
    };
    const auto weight_map = [&](void* data, int stride, const char* label) {
        return make_tma_2d(data, CU_TENSOR_MAP_DATA_TYPE_UINT8, stride, n, stride, 64,
                           Schedule::kBlockRows / 2, CU_TENSOR_MAP_SWIZZLE_64B,
                           label, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    };
    const auto main_bytes = std::size_t(n) * k / 2;
    auto* gate_codes = static_cast<unsigned char*>(gate.codes);
    auto* up_codes = static_cast<unsigned char*>(up.codes);
    desc.a_codes = activation_map(a, "two-product gate activation");
    desc.a_scales = activation_map(a + std::size_t(t) * kt / 2, "two-product up activation");
    desc.b_codes = weight_map(gate_codes, k / 2, "two-product gate main");
    desc.b_scales = weight_map(gate_codes + main_bytes, kc / 2, "two-product gate correction");
    desc.up_codes = weight_map(up_codes, k / 2, "two-product up main");
    desc.up_scales = weight_map(up_codes + main_bytes, kc / 2, "two-product up correction");
    const auto packed_bytes = std::size_t(n) * kt / 2;
    const auto* gate_ratios = reinterpret_cast<const float*>(gate_codes + packed_bytes);
    const auto* up_ratios = reinterpret_cast<const float*>(up_codes + packed_bytes);
    constexpr auto fn = folded_gate_kernel<Schedule, PairFinish, PairOutput, 2>;
    constexpr int bytes = sizeof(DualShared<Schedule>);
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    fn<<<dim3(n / (Schedule::kBlockRows / 2), (t + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens),
         Schedule::kThreads, bytes, stream>>>(desc, PairFinish{}, PairOutput{static_cast<bf*>(y.data), n},
                                              sa, gate_ratios, up_ratios, t, 2 * n, kc);
    CUDA_CHECK(cudaGetLastError());
    return true;
#elif SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
    const int n = w.n / 2, t = x.ne[1];
    if (w.k != 5120 || gate_source.schedule == SignedProductSchedule::General ||
        up_source.schedule != gate_source.schedule || y.ne[0] != n || gate_source.rows != n || up_source.rows != n ||
        n % 128 || t < 512 || t % 128)
        return false;
    if (gate_source.products == 1) {
        auto scope = arena.scope();
        const auto up = stage_product(up_source, w, arena, stream);
        const auto& gate = gate_source;
        if (up.products == 1)
            products::launch_cutlass_g4_pair<1>(x, w, y, gate, up, arena, stream);
        else if (up.products == 2 && up.compact_sq2)
            products::launch_cutlass_g4_pair<2,true>(x, w, y, gate, up, arena, stream);
        else if (up.products == 2)
            products::launch_cutlass_g4_pair<2>(x, w, y, gate, up, arena, stream);
        else if (up.products == 3)
            products::launch_cutlass_g4_pair<3>(x, w, y, gate, up, arena, stream);
        else
            return false;
        return true;
    }
    if (!gate_source.compact_sq2 ||
        (up_source.products == 2 ? !up_source.compact_sq2 : up_source.products != 3))
        return false;
    auto scope = arena.scope();
    const auto up = stage_product(up_source, w, arena, stream);
    const auto& gate = gate_source;
    if (up.products == 2)
        products::launch_cutlass_pair<2>(x, w, y, gate, up, arena, stream);
    else
        products::launch_cutlass_pair<3>(x, w, y, gate, up, arena, stream);
    return true;
#else
    return false;
#endif
}

void run_signed_product(const Tensor& x, const Weight& w, Tensor& output,
                        const SignedProductSlice& source, int begin, int mode,
                        float* pair, MemoryArena& arena, cudaStream_t stream, int dst_offset) {
    using namespace products;
    auto scope = arena.scope();
    const auto slice = stage_product(source, w, arena, stream);
    const int k = w.k, n = slice.rows, t = x.ne[1];
    const int kc = signed_product_group_stride(k), count = slice.products;
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
    const bool use_cutlass = slice.schedule != SignedProductSchedule::General;
#endif
    auto* codes = static_cast<unsigned char*>(slice.codes);
    const size_t packed_bytes = size_t(n) * (k + (count - 1) * kc) / 2;
    auto* ratios = count == 1 || slice.compact_sq2 ? nullptr : reinterpret_cast<float*>(codes + packed_bytes);
    const auto* sc = static_cast<const bf*>(w.scales) + std::int64_t(begin / 128) * (128 + k);
    const auto* pre = static_cast<const bf*>(w.pre_rotation_scales) + std::int64_t(begin / 128) * k;
    const auto* signs = static_cast<const bf*>(w.rotation_signs);
    const auto* input = static_cast<const bf*>(x.data);
    auto* a = static_cast<unsigned char*>(arena.alloc_bytes(size_t(t) * (k + (count - 1) * kc) / 2).data);
    auto* steps = static_cast<float*>(arena.alloc_bytes(size_t(t) * count * sizeof(float)).data);
    const auto dispatch = [&]<int K>() {
        auto* final = mode == 2 && begin < w.n / 2 ? nullptr : static_cast<bf*>(output.data);
        const int stride = mode == 0 ? int(output.ne[0]) : w.n;
        if (count == 1) {
#if SHIFTER_NATIVE_HAS_E0M3
            if (slice.schedule == SignedProductSchedule::E0M3) {
                prepare_one<K, one_threads, 4, true><<<t, one_threads, 0, stream>>>(
                    input, signs, pre, sc + 128, a, steps, slice.clip);
                // Stage one bounded row panel at a time. The artifact and
                // resident weights keep their original 2.5 bits per weight.
                constexpr int tile_rows = 4096;
                auto* weights = static_cast<unsigned char*>(
                    arena.alloc_bytes(std::size_t(min(n, tile_rows)) * K / 2, 256).data);
                auto* scales = static_cast<float*>(
                    arena.alloc_bytes(std::size_t(min(n, tile_rows)) * sizeof(float), 256).data);
                for (int row = 0; row < n; row += tile_rows) {
                    const int rows = min(n - row, tile_rows);
                    const auto* compact = codes + std::size_t(row) * K * 5 / 16;
                    const auto* local_scales = sc + std::size_t(row / 128) * (128 + K);
                    prepare_g4_e0m3_weights<K><<<rows, 128, 0, stream>>>(
                        compact, local_scales, reinterpret_cast<uint4*>(weights), scales);
                    launch_product<K, 1, short_tile>(a, weights, steps, scales, rows, t, kc,
                        Finish{nullptr, nullptr, false},
                        Output{pair, stride, begin + dst_offset + row, final, mode}, stream);
                }
                return;
            }
#endif
            launch_prepare_one<K>(input, signs, pre, sc + 128, a, steps, slice.clip, t, slice.schedule, stream);
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
            if (launch_cutlass_g4<K>(
                    {a, codes, steps, nullptr, pair, final, stride, begin + dst_offset, mode, n, t, kc},
                    sc, slice.schedule, stream))
                return;
#endif
            tiled_signed_mma::launch<K, 1, true>(
                {a, codes, steps, nullptr, sc, pair, final, stride, begin + dst_offset, mode, n, t, kc}, stream);
            return;
        }
#if SHIFTER_NATIVE_HAS_E0M3
        const Output out{pair, stride, begin + dst_offset, final, mode};
#endif
#if !SHIFTER_NATIVE_HAS_E0M3
        const auto launch_general = [&]<int Terms, bool Compact = false>() {
            if (t >= 64) {
                tiled_signed_mma::launch<K, Terms, Compact>(
                    {a, codes, steps, ratios, sc, pair, final, stride, begin + dst_offset, mode, n, t, kc}, stream);
            } else {
                launch_signed_mma<K, Terms, Compact>(a, codes, steps, ratios, pair, final, stride,
                                                      begin + dst_offset, mode, n, t, kc, stream, sc);
            }
        };
#endif
        if (count == 3) {
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
            if (use_cutlass) {
                prepare<K,true,true,true><<<t, 512, 0, stream>>>(
                    input, sc + 128, a, steps, t, kc, signs, pre, slice.clip, slice.radix);
                if (launch_cutlass_product<K>(
                        {a, codes, steps, ratios, pair, final, stride, begin + dst_offset, mode, n, t, kc},
                        sc, count, false, slice.schedule, stream))
                    return;
                launch_general.template operator()<3>();
                return;
            }
#endif
            prepare<K, true, true><<<t, 512, 0, stream>>>(input, sc + 128, a, steps, t, kc,
                                                        signs, pre, slice.clip);
            fold_scales<<<(t + threads - 1) / threads, threads, 0, stream>>>(steps, t, count, slice.radix);
#if SHIFTER_NATIVE_HAS_E0M3
            launch_product<K, 3, short_tile>(a, codes, steps, ratios, n, t, kc,
                                            Finish{nullptr, nullptr, false}, out, stream);
#else
            launch_general.template operator()<3>();
#endif
        } else {
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
            if (use_cutlass && slice.compact_sq2) {
                prepare_two_vectorized<K><<<t, two_threads<K>, 0, stream>>>(
                    input, signs, pre, sc, a, steps, t, kc, 0, slice.clip);
                if (launch_cutlass_product<K>(
                        {a, codes, steps, nullptr, pair, final, stride, begin + dst_offset, mode, n, t, kc},
                        sc, count, true, slice.schedule, stream))
                    return;
                launch_general.template operator()<2, true>();
                return;
            }
#endif
            prepare_two<K><<<t, two_threads<K>, 0, stream>>>(input, signs, pre, sc, a, steps,
                                                            t, kc, 0, slice.clip);
#if SHIFTER_NATIVE_HAS_E0M3
            launch_product<K, 2, short_tile>(a, codes, steps, ratios, n, t, kc,
                                            Finish{nullptr, nullptr, false}, out, stream);
#else
            if (slice.compact_sq2)
                launch_general.template operator()<2, true>();
            else
                launch_general.template operator()<2>();
#endif
        }
    };
    switch (k) {
    case 5120: dispatch.template operator()<5120>(); break;
    case 6144: dispatch.template operator()<6144>(); break;
    case 17408: dispatch.template operator()<17408>(); break;
    default: throw std::logic_error("signed product binding received an unsupported input width");
    }
}

} // namespace shifter_native::ops::detail
