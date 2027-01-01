// Width-one GDN projection with signed-H512, INT8 activation group scales,
// and Radiance's native int8 fragment order for the single SQ8 weight bank.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_gdn_wmma.h"

#include <cstdint>

namespace {
constexpr int Width = 4096, Rows = 2048, Group = 128;
constexpr int Waves = 4, Threads = Waves * 32, RowsPerTile = 16;
using B = __hip_bfloat16;

template<bool Residual>
__device__ __forceinline__ void gdn_sq8_a8_body(
    const std::int8_t* input, const float* input_scales,
    const std::uint8_t* packed, const B* row_scales, B* output,
    const uint16_t* injection, uint16_t* residual) {
    using namespace r4d_fp8;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int base_row = blockIdx.x * RowsPerTile;
    const auto* weight = packed + blockIdx.x * Width * RowsPerTile + lane * kLaneBytes;
    __shared__ float partial[Waves][RowsPerTile];
    float acc = 0.f;
    for (int group = wave; group < Width / Group; group += Waves) {
        f8v integer = acc_zero();
        const int base = group * Group;
        #pragma unroll
        for (int step = 0; step < Group / kSuperK; ++step) {
            const int k = base + step * kSuperK;
            const Stage8 stage = stage8_load(weight + (k / kSuperK) * kTileBytes, true);
            #pragma unroll
            for (int frag = 0; frag < kSuperK / kFragK; ++frag) {
                i2v activation = {};
#ifdef GDN_OUT_BROADCAST_INPUT
                constexpr bool Broadcast = Residual;
#else
                constexpr bool Broadcast = false;
#endif
                if (Broadcast || frag_c(lane) == 0) {
                    const auto* ptr = input + k + frag * kFragK + frag_k0(lane);
                    activation = *reinterpret_cast<const i2v*>(ptr);
                }
                integer = mma_i8(activation, frag_of(stage, frag), integer);
            }
        }
        if (lane < RowsPerTile) acc = fmaf(acc_i32(integer[0]), input_scales[group], acc);
    }
    if (lane < RowsPerTile) partial[wave][lane] = acc;
    __syncthreads();
    if (threadIdx.x < RowsPerTile) {
        const int row = threadIdx.x;
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < Waves; ++w) sum += partial[w][row];
        const int channel = base_row + row;
        const B value = __float2bfloat16_rn(sum * __bfloat162float(row_scales[channel]));
        output[channel] = value;
        if constexpr (Residual) {
            // Keep the projection's BF16 round, then use native hc_write's conversion.
            for (int c = 0; c < 4; ++c) {
                auto& h = residual[c * Rows + channel];
                h = f2bf(bf2f(h) + bf2f(injection[c]) * __bfloat162float(value));
            }
        }
    }
}

template<class Chain, bool Residual>
__global__ __launch_bounds__(Threads) void gdn_sq8_a8_width1(
    const std::int8_t* input, const float* input_scales,
    const std::uint8_t* packed, const B* row_scales, B* output,
    const uint16_t* injection, uint16_t* residual, R4dTail) {
    if constexpr (Chain::on) {
        if constexpr (Residual) r4d_chain_wait();
        else r4d_chain_wait_vec();
    }
    gdn_sq8_a8_body<Residual>(input, input_scales, packed, row_scales, output, injection, residual);
    if (Chain::on) r4d_chain_done();
}
} // namespace

int emit_gdn_sq8_a8_width1(
    RadStream stream, bool chain, const std::int8_t* input, const float* input_scales,
    const std::uint8_t* packed, const B* row_scales, B* output) {
    if (!input || !input_scales || !packed || !row_scales || !output) return RAD_E_INVAL;
    const dim3 grid(Rows / RowsPerTile), block(Threads);
    if (chain)
        return R4D_EMIT(stream, (gdn_sq8_a8_width1<r4dchain, false>), grid, block, 0,
                        input, input_scales, packed, row_scales, output, nullptr, nullptr);
    return R4D_EMIT(stream, (gdn_sq8_a8_width1<R4dUnchained, false>), grid, block, 0,
                    input, input_scales, packed, row_scales, output, nullptr, nullptr);
}

int emit_gdn_sq8_out_residual(RadStream stream, bool chain, const int8_t* input,
    const float* input_scales, const uint8_t* packed, const B* row_scales, B* output,
    const uint16_t* injection, uint16_t* residual) {
    const dim3 grid(Rows / RowsPerTile), block(Threads);
#define EMIT(C) R4D_EMIT(stream, (gdn_sq8_a8_width1<C, true>), grid, block, 0, \
    input, input_scales, packed, row_scales, output, injection, residual)
    return chain ? EMIT(r4dchain) : EMIT(R4dUnchained);
#undef EMIT
}
