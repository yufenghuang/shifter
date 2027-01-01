#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/mma.cuh"
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include "shifter_quant/hip/packed_activation_operands.h"
#include "shifter_quant/hip/packed_channel.cuh"
#include "shifter_quant/hip/linear_epilogue.cuh"
#include <type_traits>
namespace shifter_native::ops::detail {
inline constexpr int kPackedA8DecodeRows = 16;

// Canonical G4 stores one K32 fragment in five aligned halfwords. The four
// lanes assigned to a row share its two state bytes and each expand two quads
// straight into the S8 MMA operands.
__device__ __forceinline__ uint2 packed_g4_s8_fragment(
        const unsigned char* block, int lane_in_row) {
    const auto* words = reinterpret_cast<const unsigned short*>(block);
    const unsigned states = unsigned(words[4]) >> (2 * lane_in_row);
    const int word = lane_in_row / 2;
    const int shift = (lane_in_row % 2) * 8;
    return make_uint2(
        compact_products::g4_int8_quad_fields((words[word] >> shift) & 255u, states),
        compact_products::g4_int8_quad_fields((words[word + 2] >> shift) & 255u, states >> 8));
}

// The K256 representation stores separate vector-aligned code and state
// planes. Each uint2 supplies both K16 halves in the MMA fragment's lane order.
__device__ __forceinline__ uint2 interleaved_g4_s8_fragment(
        const unsigned char* panel, int k, int row, int block, int quad) {
    const int index = (block / 8) * 128 + row;
    const auto codes = reinterpret_cast<const uint2*>(panel + index * 64)[block % 8];
    const auto* states = reinterpret_cast<const unsigned short*>(panel + 128 * (k / 4) + index * 16);
    const unsigned state = unsigned(states[block % 8]) >> (2 * quad);
    const int shift = (quad / 2) * 2 + (quad % 2) * 16;
    return make_uint2(compact_products::interleaved_g4_int8_quad_fields(codes.x >> shift, state),
                      compact_products::interleaved_g4_int8_quad_fields(codes.y >> shift, state >> 8));
}

template<bool Signed>
__device__ __forceinline__ uint2 decode_g4_weight_fragment(
        const unsigned short* words, unsigned state, int quad) {
    const unsigned first = words[quad];
    const unsigned second = words[quad + 4];
    if constexpr (Signed) {
        const unsigned states = state >> (4 * (quad / 2));
        return make_uint2(shi4_decode_four(first, int((states & 15u) ^ 8u) - 8),
                          shi4_decode_four(second, int(((states >> 8) & 15u) ^ 8u) - 8));
    } else {
        const unsigned states = state >> (2 * quad);
        return make_uint2(g4_a1s1_nibbles(first, states),
                          g4_a1s1_nibbles(second, states >> 8));
    }
}

template<bool Signed, bool Coalesced>
__device__ __forceinline__ uint2 packed_g4_weight_fragment(
        const unsigned char* panel, int columns, int row, int block, int quad) {
    if constexpr (Coalesced) {
        const auto [codes, state] = coalesced_g4_fields(panel, columns, row, block);
        return decode_g4_weight_fragment<Signed>(codes, state, quad);
    } else {
        const int row_bytes = columns / 32 * 18;
        const auto* words = reinterpret_cast<const unsigned short*>(panel + 4 + row * row_bytes + block * 18);
        return decode_g4_weight_fragment<Signed>(words, words[8], quad);
    }
}

struct SignedProductDecodeOperand {
    const unsigned char* codes = nullptr;
    int products = 0;
    int radix = 0;
    int group_stride = 0;
    std::size_t flags_offset = 0;
};

__device__ __forceinline__ uint2 signed_product_s8_fragment(
        SignedProductDecodeOperand operand, int rows, int k, int row, int col) {
    const auto* main = operand.codes + std::int64_t(row) * k / 2 + col / 2;
    const auto* corrections = operand.codes + std::int64_t(rows) * k / 2 +
                              std::int64_t(row) * (operand.products - 1) * operand.group_stride / 2;
    const auto expand = [&](int offset) {
        const int column = col + offset;
        const int group = column / 8;
        const unsigned raw = unsigned(main[offset / 2]) | (unsigned(main[offset / 2 + 1]) << 8);
        const unsigned correction = (corrections[group / 2] >> (4 * (group % 2))) & 15u;
#if SHQ_CUDA_ENABLE_E0M3
        const int groups = k / 8;
        const auto* flags = operand.codes + operand.flags_offset;
        const unsigned base_flags = flags[std::int64_t(row) * groups + group] >> (column % 8);
        const auto* correction_flags = flags + std::int64_t(rows) * groups +
                                       std::int64_t(row) * (groups / 8);
        const auto nibble = [](unsigned v, bool was_minus_eight) {
            return was_minus_eight ? -8 : ((v & 8u) ? -int(v & 7u) : int(v & 7u));
        };
        const int corr = nibble(correction, (correction_flags[group / 8] >> (group % 8)) & 1u);
#else
        const int corr = int(correction ^ 8u) - 8;
#endif
        unsigned value = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned code = (raw >> (i * 4)) & 15u;
#if SHQ_CUDA_ENABLE_E0M3
            const int base = nibble(code, (base_flags >> i) & 1u);
#else
            const int base = int(code ^ 8u) - 8;
#endif
            value |= (unsigned(max(-128, min(127, operand.radix * base + corr))) & 255u) << (8 * i);
        }
        return value;
    };
    return make_uint2(expand(0), expand(16));
}

// Split K across warps and reduce in INT32 before the ordinary output epilogue.
// Each warp's half-tile (four live columns) holds only register fragments.
template<int Warps, bool Paired, bool DirectFive = false, bool SignedProducts = false,
         class Output, class Epilogue>
__device__ __forceinline__ void packed_a8_decode_mma_tile(
        int tile, PquantOperands p, PquantA8Workspace a, PquantDomains domains, Output out, Epilogue ep,
        SignedProductDecodeOperand operand = {}) {
    constexpr int Rows = kPackedA8DecodeRows, Columns = 4;
    constexpr int Branches = Paired ? 2 : 1;
    const int row_begin = tile * Rows;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row_in_fragment = lane / 4, quad = lane % 4;
    const auto* descriptors = reinterpret_cast<const unsigned*>(p.high);
    __shared__ int partial[Branches][Warps][Columns][Rows];

#pragma unroll
    for (int branch = 0; branch < Branches; ++branch) {
        const int first = row_begin + branch * (p.rows / 2);
        const unsigned descriptor = descriptors[first / 128];
        const auto* panel = p.codes + (descriptor >> 2);
        const unsigned encoding = descriptor & 3;
        const int row = first % 128 + row_in_fragment;
        const int domain = domains.index(first);
        // The inactive token fragments are discarded after the integer MMA.
        const int token = row_in_fragment < p.tokens ? row_in_fragment : 0;
        const auto* x = a.codes + (std::int64_t(domain) * p.tokens + token) * p.k;
        int sum[4]{};

        if constexpr (SignedProducts) {
            for (int block = warp; block < p.k / 32; block += Warps) {
                const int col = block * 32 + quad * 4;
                const unsigned x0 = *reinterpret_cast<const unsigned*>(x + col);
                const unsigned x1 = *reinterpret_cast<const unsigned*>(x + col + 16);
                const int r = first + row_in_fragment;
                const auto w0 = signed_product_s8_fragment(operand, p.rows, p.k, r, col);
                const auto w1 = signed_product_s8_fragment(operand, p.rows, p.k, r + 8, col);
                common::mma_s8(sum[0], sum[1], sum[2], sum[3], w0.x, w1.x, w0.y, w1.y, x0, x1);
            }
        } else if (encoding == 1 && p.balanced_tiled) {
            for (int block = warp; block < p.k / 32; block += Warps) {
                const int col = block * 32 + quad * 4;
                const unsigned x0 = *reinterpret_cast<const unsigned*>(x + col);
                const unsigned x1 = *reinterpret_cast<const unsigned*>(x + col + 16);
                const uint2 w0 = interleaved_g4_s8_fragment(panel, p.k, row, block, quad);
                const uint2 w1 = interleaved_g4_s8_fragment(panel, p.k, row + 8, block, quad);
                common::mma_s8(sum[0], sum[1], sum[2], sum[3], w0.x, w1.x, w0.y, w1.y, x0, x1);
            }
        } else if (encoding == 1) {
            const int row_bytes = p.k / 32 * 10;
            const auto* weights = panel + row * row_bytes;
            for (int k = warp * 32; k < p.k; k += Warps * 32) {
                const auto* block = weights + (k / 32) * 10;
                const int col = k + quad * 4;
                const unsigned x0 = *reinterpret_cast<const unsigned*>(x + col);
                const unsigned x1 = *reinterpret_cast<const unsigned*>(x + col + 16);
                const uint2 w0 = packed_g4_s8_fragment(block, quad);
                const uint2 w1 = packed_g4_s8_fragment(block + 8 * row_bytes, quad);
                common::mma_s8(sum[0], sum[1], sum[2], sum[3], w0.x, w1.x, w0.y, w1.y, x0, x1);
            }
        } else if (encoding == 3 && panel[0] == 0 &&
                   (panel[2] == 4 || panel[2] == 5 ||
                    panel[2] == kCoalescedA1S1Panel || panel[2] == kCoalescedSignedPanel)) {
            const auto contract = [&]<bool Signed, bool Coalesced>() {
                for (int block = warp; block < p.k / 32; block += Warps) {
                    const int col = block * 32 + quad * 4;
                    const unsigned x0 = *reinterpret_cast<const unsigned*>(x + col);
                    const unsigned x1 = *reinterpret_cast<const unsigned*>(x + col + 16);
                    const uint2 w0 = packed_g4_weight_fragment<Signed, Coalesced>(panel, p.k, row, block, quad);
                    const uint2 w1 = packed_g4_weight_fragment<Signed, Coalesced>(panel, p.k, row + 8, block, quad);
                    common::mma_s8(sum[0], sum[1], sum[2], sum[3], w0.x, w1.x, w0.y, w1.y, x0, x1);
                }
            };
            switch (panel[2]) {
            case 4: contract.template operator()<false, false>(); break;
            case 5: contract.template operator()<true, false>(); break;
            case kCoalescedA1S1Panel: contract.template operator()<false, true>(); break;
            case kCoalescedSignedPanel: contract.template operator()<true, true>(); break;
            }
        } else {
            const auto contract = [&]<int Bits, int Group, int Append, int Shift>() {
                for (int col = warp * 32 + quad * 4; col < p.k; col += Warps * 32) {
                    const unsigned x0 = *reinterpret_cast<const unsigned*>(x + col);
                    const unsigned x1 = *reinterpret_cast<const unsigned*>(x + col + 16);
                    const auto load = [&](int r, int c) {
                        if constexpr (Bits != 0)
                            return extended_channel_four<Bits, Group, Append, Shift>(panel, r * p.k + c);
                        return packed_channel_panel_four(panel, encoding, p.k, r, c, p.balanced_tiled);
                    };
                    const unsigned w0 = load(row, col);
                    const unsigned w1 = load(row + 8, col);
                    const unsigned w2 = load(row, col + 16);
                    const unsigned w3 = load(row + 8, col + 16);
                    common::mma_s8(sum[0], sum[1], sum[2], sum[3], w0, w1, w2, w3, x0, x1);
                }
            };
            if constexpr (Paired) {
                // A panel has one codec for the entire contraction. Select
                // the three-bit decoder once before the K loop.
                const unsigned kind = encoding == 3 && panel[0] == 0 ? panel[2] : 0;
                switch (kind) {
                case 1: contract.template operator()<3, 4, 1, 1>(); break;
                case 2: contract.template operator()<3, 8, 2, 2>(); break;
                case 3: contract.template operator()<3, 8, 3, 1>(); break;
                default: contract.template operator()<0, 0, 0, 0>(); break;
                }
            } else if constexpr (DirectFive) {
                if (encoding == 3 && panel[0] == 0 && panel[2] == 6)
                    contract.template operator()<5, 4, 1, 1>();
                else
                    contract.template operator()<0, 0, 0, 0>();
            } else {
                contract.template operator()<0, 0, 0, 0>();
            }
        }

        if (quad < Columns / 2) {
            partial[branch][warp][quad * 2][row_in_fragment] = sum[0];
            partial[branch][warp][quad * 2 + 1][row_in_fragment] = sum[1];
            partial[branch][warp][quad * 2][row_in_fragment + 8] = sum[2];
            partial[branch][warp][quad * 2 + 1][row_in_fragment + 8] = sum[3];
        }
    }

    __syncthreads();
    const int token = threadIdx.x / Rows;
    const int local_row = threadIdx.x % Rows;
    if (token >= p.tokens) return;
    const int row = row_begin + local_row;
    float values[Branches];

#pragma unroll
    for (int branch = 0; branch < Branches; ++branch) {
        const int weight_row = row + branch * (p.rows / 2);
        const int domain = domains.index(weight_row);
        int dot = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w)
            dot += partial[branch][w][token][local_row];
        const float scaled = __fmul_rn(float(dot), a.scales[domain * p.tokens + token]);
        const float co = __bfloat162float(*pquant_output_scales(p, weight_row));
        if constexpr (Paired) {
            values[branch] = scaled * co;
        } else if constexpr (std::is_same_v<Epilogue, LinearResidualAddEpilogue>) {
            out.store(row, token, __fmaf_rn(scaled, co, ep.residual.load(row, token)));
        } else {
            const float value[] = {scaled * co};
            linear_finish_row(out, ep, row, token, value, 1);
        }
    }
    if constexpr (Paired) ep.apply_pair(out, row, token, values[0], values[1]);
}

template<int Warps, bool Paired, int BlocksPerSm = 1, bool DirectFive = false, class Output, class Epilogue>
__global__ __launch_bounds__(32 * Warps, BlocksPerSm) void packed_a8_decode_mma(
        PquantOperands p, PquantA8Workspace a, PquantDomains domains, Output out, Epilogue ep) {
    packed_a8_decode_mma_tile<Warps, Paired, DirectFive>(blockIdx.x, p, a, domains, out, ep);
}

template<int Warps, class Output, class Epilogue>
__global__ __launch_bounds__(32 * Warps) void packed_signed_product_a8_decode_mma(
        PquantOperands p, PquantA8Workspace a, PquantDomains domains, Output out, Epilogue ep,
        SignedProductDecodeOperand operand) {
    packed_a8_decode_mma_tile<Warps, false, false, true>(blockIdx.x, p, a, domains, out, ep, operand);
}

}
