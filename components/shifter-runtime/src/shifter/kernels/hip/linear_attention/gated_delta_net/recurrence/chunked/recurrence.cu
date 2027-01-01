#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/common/host/launch.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/launch.h"
#include "shifter/kernels/hip/common/numeric/convert.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/cuda/memory.cuh"

#include <stdexcept>

// Chunk recurrence ported from NInfer's RTX 5090 path: one producer warp streams Q/K, control and value
// packets through a four-stage LDS ring; each consumer warp owns all 128 keys of eight value columns.
namespace shifter_native::ops::detail::gated_delta_net::chunked {
namespace {
template <int DV>
inline constexpr int kThreads = (DV / 8 + 1) * 32;

// Keep the recurrence's eight-column accumulator layout and load packet
// fragments directly in the lane order used by the gfx12 BF16 instruction.
using common::mma_detail::v8s;
using common::mma_detail::v8f;

__device__ __forceinline__ v8s load_wmma_packet(const __hip_bfloat16* packet, int key, int lane) {
    const int half = lane >> 4;
    // The upper K half uses the pair order of the original m16n8k16 path.
    const auto v = common::load_vec<uint4>(packet + vector_index(lane & 15, key + 8 * half));
    return __builtin_bit_cast(v8s, half ? make_uint4(v.z, v.w, v.x, v.y) : v);
}

__device__ __forceinline__ v8s load_wmma_transposed_key(const __hip_bfloat16* packet,
                                                       int key, int lane) {
    const int half = lane >> 4, col = key + (lane & 15);
    v8s v{};
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = __builtin_bit_cast(short, packet[vector_index(8 * half + (i ^ (4 * half)), col)]);
    return v;
}

__device__ __forceinline__ v8s wmma_state_operand(unsigned low, unsigned high, int lane) {
    const int half = lane >> 4, row = lane & 7, pair = lane & 3;
    unsigned words[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        words[j] = common::mma_detail::from_lane(
            ((pair ^ j) & 2) ? high : low, 4 * row + (j ^ (2 * half)));
    return __builtin_bit_cast(v8s, words);
}

__device__ __forceinline__ void wmma_add_converted(float (&acc)[4], v8f product) {
    unsigned result[4], registers[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) registers[i] = __float_as_uint(product[i]);
    common::mma_detail::result_fragment(registers, result);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += __uint_as_float(result[i]);
}

__device__ unsigned transpose_word(unsigned pair) {
    unsigned v;
    ((v) = shifter_native::ops::common::movmatrix_trans((pair)));
    return v;
}

__device__ __forceinline__ unsigned transposed_pair(float x, float y) {
    return transpose_word(common::pack_bf16x2(x, y));
}

// The FP32 control tile is already stored in the order expected by the
// TF32 reference. Read each pair from LDS and fetch the two value lanes
// directly, preserving TF32 truncation and the reference FMA order.
// Both control matrices are lower triangular. Skip their structural zeros
// after the lane shuffles, which must run with the full wave active.
__device__ void warp_product(float (&c)[4], const float (&v)[4], const float* matrix, int lane) {
    const int group = lane / 4, value_pair = lane % 4;
    const auto tf32 = [](float x) { return __uint_as_float(__float_as_uint(x) & 0xffffe000u); };
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto a = common::load_vec<float4>(matrix + (k * 32 + group * 4 + j) * 4);
            const int even = 8 * j + value_pair;
            const int odd = even + 4;
            const float p0 = tf32(__shfl_sync(0xffffffffu, v[2 * k], even));
            const float p1 = tf32(__shfl_sync(0xffffffffu, v[2 * k], odd));
            const float q0 = tf32(__shfl_sync(0xffffffffu, v[2 * k + 1], even));
            const float q1 = tf32(__shfl_sync(0xffffffffu, v[2 * k + 1], odd));
            if (k == 0 && 2 * j <= group) c[0] = fmaf(tf32(a.x), p0, c[0]);
            if (k == 0 && 2 * j + 1 <= group) c[0] = fmaf(tf32(a.z), p1, c[0]);
            if (k == 0 && 2 * j <= group) c[1] = fmaf(tf32(a.x), q0, c[1]);
            if (k == 0 && 2 * j + 1 <= group) c[1] = fmaf(tf32(a.z), q1, c[1]);
            if (k == 0 || 2 * j <= group) c[2] = fmaf(tf32(a.y), p0, c[2]);
            if (k == 0 || 2 * j + 1 <= group) c[2] = fmaf(tf32(a.w), p1, c[2]);
            if (k == 0 || 2 * j <= group) c[3] = fmaf(tf32(a.y), q0, c[3]);
            if (k == 0 || 2 * j + 1 <= group) c[3] = fmaf(tf32(a.w), q1, c[3]);
        }
    }
}

constexpr int kStages = 4;

// SM90 adds the suspending try_wait and the cluster-scope init fence. SM80 parts poll test_wait;
// the CTA barrier after initialization orders the init before any arrival.
__device__ __forceinline__ void stage_init(std::uint64_t* barrier, std::uint32_t arrivals) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
    common::cta_mbarrier_init(barrier, arrivals);
#else
    shifter_hip_compat::mbarrier_init((common::smem_addr(barrier)), (arrivals));
#endif
}

__device__ __forceinline__ void stage_init_fence() {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
    common::cta_mbarrier_fence_init();
#endif
}

__device__ __forceinline__ void stage_wait(std::uint64_t* barrier, std::uint32_t phase) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
    common::cta_mbarrier_wait(barrier, phase);
#else
    shifter_hip_compat::mbarrier_wait((common::smem_addr(barrier)), (phase));
#endif
}

__device__ __forceinline__ void stage_arrive(std::uint64_t* barrier) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 900
    common::cta_mbarrier_arrive(barrier);
#else
    shifter_hip_compat::mbarrier_arrive((common::smem_addr(barrier)));
#endif
}

__device__ __forceinline__ void wait_packet(unsigned* phase, unsigned ready) {
    while (__hip_atomic_load(phase, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) != ready) {
        __builtin_amdgcn_s_sleep(1);
    }
}

template <int DV>
struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk qk;
        ControlChunk control;
        __hip_bfloat16 value[kChunkSize * DV];
    } stage[kStages];

    unsigned full_phase[kStages];
    std::uint64_t empty[kStages];
};

struct SegmentPackets {
    const QkChunk* qk;
    const ControlChunk* control;
};

template <int DV>
__device__ __forceinline__ void
load_stage(typename RecurrenceShared<DV>::Stage& stage, const RecurrenceOperands& args, int head,
           int value_start, int chunk, int tid, SegmentPackets packets) {
    const auto* qk_src = reinterpret_cast<const uint4*>(packets.qk + chunk);
    auto* qk_dst       = reinterpret_cast<uint4*>(&stage.qk);
#pragma unroll
    for (int i = tid; i < sizeof(QkChunk) / 16; i += 32)
        common::cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(packets.control + chunk);
    auto* ctrl_dst       = reinterpret_cast<uint4*>(&stage.control);
#pragma unroll
    for (int i = tid; i < sizeof(ControlChunk) / 16; i += 32)
        common::cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = kChunkSize * DV / 8;
#pragma unroll
    for (int i = tid; i < vectors; i += 32) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        common::cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off,
                                              token < args.tokens ? 16 : 0);
    }
}

__device__ __forceinline__ void store_output(const RecurrenceOperands& args, float (&acc)[4],
                                             int chunk, int head, int value_start, int n,
                                             int lane) {
    const int row = lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        common::store_vec(args.out + o0,
                          __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        common::store_vec(args.out + o0 +
                              static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                          __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

__device__ __forceinline__ v8f wmma_product(v8s state, v8s packet) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(state, packet, v8f{});
}

template <int DV>
__device__ __forceinline__ void consume(RecurrenceShared<DV>& sm, const RecurrenceOperands& args,
                                        int head, int value_start, int chunks, int warp, int lane) {
    const int g = lane / 4, t = lane & 3;
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const float* state_in = args.state_in;
    float* state_out      = args.state_out;
    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[kStateDim / 16][4];
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int key   = mi * 16 + g;
        const int value = value_start + warp * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state[mi][i] = state_in[state_base + (value + i % 2) * kStateDim + key + i / 2 * 8];
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kStages;
        wait_packet(&sm.full_phase[slot], unsigned(chunk / kStages + 1));
        const auto& stage = sm.stage[slot];
        const auto& p     = stage.control;
        // Sum the FP32 products in key order, then exchange lanes once.
        v8f prediction_wmma{}, history_wmma{};
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            const int key = mi * 16;
            const auto& st = state[mi];
            const auto b = wmma_state_operand(transposed_pair(st[0], st[1]),
                                              transposed_pair(st[2], st[3]), lane);
            prediction_wmma += wmma_product(b, load_wmma_packet(stage.qk.k, key, lane));
            history_wmma += wmma_product(b, load_wmma_packet(stage.qk.q, key, lane));
        }
        // The warp owns all 128 keys of its eight value columns. Both
        // triangular products consume transposed accumulator pairs directly.
        float prediction[4]{}, history[4]{};
        wmma_add_converted(prediction, prediction_wmma);
        wmma_add_converted(history, history_wmma);
        const int col = warp * 8 + 2 * t;
        const float2 v0 =
            __bfloat1622float2(common::load_vec<__hip_bfloat162>(stage.value + g * DV + col));
        const float2 v1 =
            __bfloat1622float2(common::load_vec<__hip_bfloat162>(stage.value + (g + 8) * DV + col));
        float r[4]{v0.x - p.key_prefix[g] * prediction[0], v0.y - p.key_prefix[g] * prediction[1],
                   v1.x - p.key_prefix[g + 8] * prediction[2],
                   v1.y - p.key_prefix[g + 8] * prediction[3]};
        float delta[4]{};
        warp_product(delta, r, p.solve, lane);
        history[0] *= p.query_prefix[g];
        history[1] *= p.query_prefix[g];
        history[2] *= p.query_prefix[g + 8];
        history[3] *= p.query_prefix[g + 8];
        warp_product(history, delta, p.mqk, lane);
        store_output(args, history, chunk, head, value_start, warp, lane);
        const auto update = wmma_state_operand(
            transposed_pair(delta[0] * p.suffix[g], delta[1] * p.suffix[g]),
            transposed_pair(delta[2] * p.suffix[g + 8], delta[3] * p.suffix[g + 8]), lane);
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            auto& st = state[mi];
#pragma unroll
            for (int i = 0; i < 4; ++i) st[i] *= p.prefix[kChunkSize - 1];
            wmma_add_converted(
                st, wmma_product(update, load_wmma_transposed_key(stage.qk.k, mi * 16, lane)));
        }
        __syncwarp();
        if (!lane) stage_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int value = value_start + warp * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state_out[state_base + (value + i % 2) * kStateDim + mi * 16 + g + i / 2 * 8] = state[mi][i];
    }
}

template <int DV>
__global__ __launch_bounds__(kThreads<DV>, (DV >= 32 ? 2 : 4)) void chunk_recurrence_kernel(
    RecurrenceOperands args, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH < 800
    // The recurrence planner selects the recurrent binding on these targets.
    __builtin_trap();
#else
    constexpr int consumers = DV / 8;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int head        = blockIdx.x / (kStateDim / DV);
    const int value_start = blockIdx.x % (kStateDim / DV) * DV;
    const int chunks      = chunk_count(args.tokens);
    const int qh          = head / (args.value_heads / args.qk_heads);
    const SegmentPackets packets{qk_workspace + std::int64_t(qh) * chunks,
                                 control_workspace + std::int64_t(head) * chunks};
    if (!tid) {
        for (int j = 0; j < kStages; ++j) {
            sm.full_phase[j] = 0;
            stage_init(&sm.empty[j], consumers);
        }
        stage_init_fence();
    }
    __syncthreads();
    // One warp produces packets. Each consumer owns all keys of eight
    // value columns, so both state projections and their solves stay warp-local.
    if (warp == consumers) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kStages;
            if (chunk >= kStages)
                stage_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
            load_stage<DV>(sm.stage[slot], args, head, value_start, chunk, lane, packets);
            // Order all lanes' LDS writes before publishing the packet from lane zero.
            __syncwarp();
            if (!lane) {
                __hip_atomic_store(&sm.full_phase[slot], unsigned(chunk / kStages + 1),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
            }
        }
    } else {
        consume<DV>(sm, args, head, value_start, chunks, warp, lane);
    }
#endif
}

template <int DV>
void launch(const RecurrenceOperands& args, const QkChunk* qk, const ControlChunk* control,
            hipStream_t stream) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>);
    (void)common::prepare_shared<shared_bytes, chunk_recurrence_kernel<DV>, true>();
    chunk_recurrence_kernel<DV>
        <<<args.value_heads * (kStateDim / DV), kThreads<DV>, shared_bytes, stream>>>(args, qk, control);
    CUDA_CHECK(hipGetLastError());
}

} // namespace

void launch_recurrence(const RecurrenceOperands& args, const QkChunk* qk,
                       const ControlChunk* control, int value_tile, hipStream_t stream) {
    switch (value_tile) {
    case 64: return launch<64>(args, qk, control, stream);
    case 32: return launch<32>(args, qk, control, stream);
    case 16: return launch<16>(args, qk, control, stream);
    case 8: return launch<8>(args, qk, control, stream);
    }
    throw std::logic_error("linear attention: invalid recurrence value tile");
}

} // namespace shifter_native::ops::detail::gated_delta_net::chunked
