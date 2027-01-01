// Fused QKV/z projection. Signed H512 input preparation is private to the
// projection workgroup and uses the same INT8 fragments as Radiance.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "gdn-out-a8-width1-epilogue.cuh"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#ifdef GDN_IN_FUSED_CONTROLS
#include "gdn-ab-a16-body.cuh"
#endif

namespace {
constexpr int Group = 128;
#ifdef SQ8_DECODE_REPLAY
constexpr int Width = SQ8_REPLAY_INPUT, Rows = SQ8_REPLAY_OUTPUT;
#else
constexpr int Width = 2048, Rows = 12288;
#endif
constexpr int Waves = 4, Threads = Waves * 32, RowsPerTile = 16;
using B = __hip_bfloat16;

template<class Chain, bool WideTile = false, bool AlreadyPrepared = false, int Pipeline = 0,
         int WorkgroupWaves = Waves, bool WithControls = false>
__global__ __launch_bounds__(WorkgroupWaves * 32) void gdn_sq8_in_a8_width1(
    const uint16_t* input, const int8_t* signs, const uint8_t* packed,
    const B* row_scales, B* output, const int8_t* prepared_codes, const float* prepared_scales,
    const int8_t* control_codes, const B* control_scales, const int8_t* control_signs, B* controls, R4dTail) {
    using namespace r4d_fp8;
    if constexpr (Chain::on && Pipeline != 5) r4d_chain_wait_vec();
    unsigned block = blockIdx.x;
    if constexpr (WithControls) {
#ifdef GDN_IN_FUSED_CONTROLS
        constexpr unsigned ControlBlocks = 16;
        if (block < ControlBlocks) {
            gdn_ab_a16_rows(reinterpret_cast<const B*>(input),control_codes,control_scales,control_signs,controls,block);
            if constexpr (Chain::on) r4d_chain_done();
            return;
        }
        block -= ControlBlocks;
#endif
    }
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int tile = WideTile ? block * WorkgroupWaves + wave : block;
    const int row = tile * RowsPerTile;
    const auto token = blockIdx.y;
    const auto* weight = packed + static_cast<size_t>(row) * Width + lane * kLaneBytes;
    Stage8 early[2];
    if constexpr (Pipeline == 5) {
        early[0] = stage8_load(weight, true);
        early[1] = stage8_load(weight + kTileBytes, true);
        // The weight bank is immutable. Only the activation requires the producer's release.
        asm volatile("" :: "v"(early[0].v.x), "v"(early[0].w.x),
                           "v"(early[1].v.x), "v"(early[1].w.x));
        if constexpr (Chain::on) r4d_chain_wait_vec();
    }
    __shared__ __align__(16) int8_t codes[Width];
    __shared__ float scales[Width / Group], partial[Waves][RowsPerTile];
    if constexpr (!AlreadyPrepared) {
        for (int group = wave; group < Width / 512; group += WorkgroupWaves)
            shifter_gdn_out_a8::prepare_group(input + static_cast<size_t>(token) * Width, signs,
                                             codes, scales, group);
        __syncthreads();
    }

    float acc = 0.f;
    constexpr int GroupsPerWave = Width / (Group * (WideTile ? 1 : Waves));
    const auto* activation_codes = AlreadyPrepared ? prepared_codes : codes;
    const auto load_group = [&](int group, Stage8 (&weights)[2], i2v (&activation)[8]) {
        using U4 = unsigned __attribute__((ext_vector_type(4)));
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto* src = weight + (group * 2 + i) * kTileBytes;
            if constexpr (Pipeline == 3)
                weights[i] = {__builtin_bit_cast(StageU4, __builtin_nontemporal_load(reinterpret_cast<const U4*>(src))),
                              __builtin_bit_cast(StageU4, __builtin_nontemporal_load(reinterpret_cast<const U4*>(src + 16)))};
            else
                weights[i] = stage8_load(src, true);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            activation[i] = *reinterpret_cast<const i2v*>(
                activation_codes + group * Group + i * kFragK + frag_k0(lane));
    };
    Stage8 current_weights[2];
    i2v current_activation[8];
    if constexpr (Pipeline >= 2 && Pipeline <= 4) load_group(0, current_weights, current_activation);
    #pragma unroll 1
    for (int g = 0; g < GroupsPerWave; ++g) {
        const int group = WideTile ? g : wave * GroupsPerWave + g;
        f8v integer = acc_zero();
        if constexpr (Pipeline >= 2 && Pipeline <= 4) {
            Stage8 next_weights[2];
            i2v next_activation[8];
            if (g + 1 < GroupsPerWave) load_group(g + 1, next_weights, next_activation);
            if constexpr (Pipeline == 4) {
                int even = 0, odd = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const auto w = frag_of(current_weights[i / 4], i % 4);
                    even = __dp4a(w[0], current_activation[i][0], even);
                    odd = __dp4a(w[1], current_activation[i][1], odd);
                }
                const int dot = even + odd;
                const int peer = __shfl_xor_sync(0xffffffffu, dot, 16);
                if (lane < RowsPerTile)
                    acc = fmaf(float(dot + peer), (AlreadyPrepared ? prepared_scales : scales)[group], acc);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    integer = mma_i8(current_activation[i], frag_of(current_weights[i / 4], i % 4), integer);
            }
            if (g + 1 < GroupsPerWave) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) current_weights[i] = next_weights[i];
                #pragma unroll
                for (int i = 0; i < 8; ++i) current_activation[i] = next_activation[i];
            }
        } else {
            #pragma unroll
            for (int step = 0; step < Group / kSuperK; ++step) {
                const int k = group * Group + step * kSuperK;
                const Stage8 stage = Pipeline == 5 && g == 0 ? early[step] :
                    stage8_load(weight + (k / kSuperK) * kTileBytes, true);
                #pragma unroll
                for (int frag = 0; frag < kSuperK / kFragK; ++frag) {
                    i2v activation = {};
                    if (Pipeline == 1 || frag_c(lane) == 0) {
                        const auto* ptr = activation_codes + k + frag * kFragK + frag_k0(lane);
                        activation = *reinterpret_cast<const i2v*>(ptr);
                    }
                    integer = mma_i8(activation, frag_of(stage, frag), integer);
                }
            }
        }
        if constexpr (Pipeline != 4) {
            if (lane < RowsPerTile)
                acc = fmaf(acc_i32(integer[0]), (AlreadyPrepared ? prepared_scales : scales)[group], acc);
        }
    }
    if constexpr (WideTile) {
        // Keep all lanes participating in the matrix operations until the
        // output store. The other half-wave supplies the upper K fragments.
        asm volatile("" : "+v"(acc));
        if (lane < RowsPerTile)
            output[static_cast<size_t>(token) * Rows + row + lane] =
                __float2bfloat16_rn(acc * __bfloat162float(row_scales[row + lane]));
    } else {
        if (lane < RowsPerTile) partial[wave][lane] = acc;
        __syncthreads();
        if (threadIdx.x < RowsPerTile) {
            const int element = threadIdx.x;
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < Waves; ++w) sum += partial[w][element];
            output[row + element] = __float2bfloat16_rn(sum * __bfloat162float(row_scales[row + element]));
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
}
} // namespace

int emit_gdn_sq8_in_a8_rows(RadStream stream, bool chain, const uint16_t* input,
                            const int8_t* signs, const uint8_t* packed, const B* scales, B* output,
                            unsigned tokens) {
    const dim3 grid(Rows / (RowsPerTile * Waves), tokens), block(Threads);
#ifdef GDN_IN_DECODE_PIPELINE
    if (tokens == 1) {
#ifndef GDN_IN_DECODE_WAVES
#define GDN_IN_DECODE_WAVES 4
#endif
#define EMIT(C) R4D_EMIT(stream, (gdn_sq8_in_a8_width1<C, true, false, GDN_IN_DECODE_PIPELINE, GDN_IN_DECODE_WAVES>), \
    decode_grid, decode_block, 0, input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)
        constexpr int decode_waves = GDN_IN_DECODE_WAVES;
        const dim3 decode_grid(Rows / (RowsPerTile * decode_waves), tokens), decode_block(decode_waves * 32);
        return chain ? EMIT(r4dchain) : EMIT(R4dUnchained);
#undef EMIT
    }
#endif
    if (chain)
        return R4D_EMIT(stream, (gdn_sq8_in_a8_width1<r4dchain, true>), grid, block, 0,
                        input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return R4D_EMIT(stream, (gdn_sq8_in_a8_width1<R4dUnchained, true>), grid, block, 0,
                    input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

int emit_gdn_sq8_in_a8_wide(RadStream stream, bool chain, const uint16_t* input,
                            const int8_t* signs, const uint8_t* packed, const B* scales, B* output) {
    return emit_gdn_sq8_in_a8_rows(stream, chain, input, signs, packed, scales, output, 1);
}
int emit_gdn_sq8_in_a8_width1(RadStream stream, bool chain, const uint16_t* input,
                              const int8_t* signs, const uint8_t* packed, const B* scales, B* output) {
    const dim3 grid(Rows / RowsPerTile), block(Threads);
    if (chain)
        return R4D_EMIT(stream, gdn_sq8_in_a8_width1<r4dchain>, grid, block, 0,
                        input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return R4D_EMIT(stream, gdn_sq8_in_a8_width1<R4dUnchained>, grid, block, 0,
                    input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

#ifdef GDN_IN_FUSED_CONTROLS
int emit_gdn_sq8_in_controls(RadStream stream, bool chain, const uint16_t* input,
    const int8_t* signs, const uint8_t* packed, const B* scales, B* output,
    const int8_t* control_codes, const B* control_scales, const int8_t* control_signs, B* controls) {
    const dim3 grid(Rows / (RowsPerTile * Waves) + 16), block(Threads);
#define EMIT_AB(C) R4D_EMIT(stream, (gdn_sq8_in_a8_width1<C, true, false, 0, Waves, true>), \
    grid, block, 0, input, signs, packed, scales, output, nullptr, nullptr, \
    control_codes, control_scales, control_signs, controls)
    return chain ? EMIT_AB(r4dchain) : EMIT_AB(R4dUnchained);
#undef EMIT_AB
}
#endif

#ifdef GDN_IN_PREPARED_TEST
int replay_gdn_sq8_in_pipeline(int variant, const uint16_t* input, const int8_t* signs,
                               const uint8_t* packed, const B* scales, B* output) {
    const dim3 grid(Rows / (RowsPerTile * Waves)), block(Threads);
#define EMIT(P) R4D_EMIT(nullptr, (gdn_sq8_in_a8_width1<R4dUnchained, true, false, P>), \
    grid, block, 0, input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)
    if (variant == 1) return EMIT(1);
    if (variant == 2) return EMIT(2);
    if (variant == 3) return EMIT(3);
    if (variant == 4) return EMIT(4);
    if (variant == 5) return EMIT(5);
#undef EMIT
#define WIDE(W) R4D_EMIT(nullptr, (gdn_sq8_in_a8_width1<R4dUnchained, true, false, 0, W>), \
    dim3(Rows / (RowsPerTile * W)), dim3(W * 32), 0, input, signs, packed, scales, output, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)
    if (variant == 6) return WIDE(2);
    if (variant == 7) return WIDE(8);
#undef WIDE
    return RAD_E_UNSUPPORTED;
}

int emit_gdn_sq8_in_a8_prepared_control(RadStream stream, const int8_t* input, const float* scales,
                                        const uint8_t* packed, const B* weight_scales, B* output) {
    const dim3 grid(Rows / (RowsPerTile * Waves)), block(Threads);
    return R4D_EMIT(stream, (gdn_sq8_in_a8_width1<R4dUnchained, true, true>), grid, block, 0,
                    nullptr, nullptr, packed, weight_scales, output, input, scales, nullptr, nullptr, nullptr, nullptr);
}
#endif
