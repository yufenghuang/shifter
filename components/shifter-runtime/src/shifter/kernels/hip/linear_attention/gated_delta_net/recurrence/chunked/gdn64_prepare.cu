// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/launch.h"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

extern "C" int shifter_gdn64_solve(const void*, const void*, const void*, void*, const void*,
                                   int, int, int, int, int, int, void*);
extern "C" int shifter_gdn64_scan(const void* q, const void* k, const void* v, const void* solve,
                                  const void* g, const void* beta, const void* state_in, void* out,
                                  void* state_out, const void* bounds, int sequences,
                                  int value_heads, int qk_heads, int key_dim, int value_dim,
                                  int chunk, float scale, int fp16_state, void* stream);

namespace shifter_native::ops::detail::gated_delta_net::chunked {
namespace {

constexpr int kScanChunkSize = 64;
constexpr int kWaveSize = 32;
constexpr int kWavesPerBlock = 4;

__device__ void normalize_packets(RecurrenceOperands args, __hip_bfloat16* query,
                                  __hip_bfloat16* key, bool normalize) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const auto row = std::size_t(blockIdx.x) * kWavesPerBlock + wave;
    if (row >= std::size_t(args.tokens) * args.qk_heads) return;
    const auto base = row * kStateDim + lane * 4;
    float q[4], k[4], qsum = 0.f, ksum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __bfloat162float(args.q[base + i]);
        k[i] = __bfloat162float(args.k[base + i]);
        qsum = fmaf(q[i], q[i], qsum);
        ksum = fmaf(k[i], k[i], ksum);
    }
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        qsum += __shfl_down(qsum, stride, kWaveSize);
        ksum += __shfl_down(ksum, stride, kWaveSize);
    }
    const float qscale = normalize ? rsqrtf(__shfl(qsum, 0, kWaveSize) + kNormEps) : 1.f;
    const float kscale = normalize ? rsqrtf(__shfl(ksum, 0, kWaveSize) + kNormEps) : 1.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        query[base + i] = __float2bfloat16_rn(q[i] * qscale);
        key[base + i] = __float2bfloat16_rn(k[i] * kscale);
    }
}

__device__ void prefix_gates(RecurrenceOperands args, float* prefix, int* boundaries, int block) {
    const int head = block % args.value_heads;
    const int start = (block / args.value_heads) * kScanChunkSize;
    const int lane = threadIdx.x % kWaveSize;
    const int first = start + lane;
    const int second = first + kWaveSize;
    float low = first < args.tokens ? args.g[first * args.value_heads + head] : 0.f;
    float high = second < args.tokens ? args.g[second * args.value_heads + head] : 0.f;
    // Keep the original 64-element addition tree with both halves in a single wave.
#pragma unroll
    for (int stride = 1; stride < kWaveSize; stride *= 2) {
        const int source = (lane - stride) & (kWaveSize - 1);
        const float previous_low = __shfl(low, source, kWaveSize);
        const float previous_high = __shfl(high, source, kWaveSize);
        low += lane >= stride ? previous_low : 0.f;
        high += lane >= stride ? previous_high : previous_low;
    }
    high += low;
    low += 0.f;
    if (first < args.tokens) prefix[first * args.value_heads + head] = low;
    if (second < args.tokens) prefix[second * args.value_heads + head] = high;
    if (!block && !lane) {
        boundaries[0] = 0;
        boundaries[1] = args.tokens;
    }
}

__global__ void prepare_packets(RecurrenceOperands args, __hip_bfloat16* query,
                                __hip_bfloat16* key, bool normalize, float* prefix,
                                int* boundaries, int normalization_blocks, int gate_packets) {
    if (blockIdx.x < unsigned(normalization_blocks)) {
        normalize_packets(args, query, key, normalize);
    } else {
        const int packet = (int(blockIdx.x) - normalization_blocks) * kWavesPerBlock
            + threadIdx.x / kWaveSize;
        if (packet < gate_packets) prefix_gates(args, prefix, boundaries, packet);
    }
}

struct ScanWorkspace {
    __hip_bfloat16* query;
    __hip_bfloat16* key;
    __hip_bfloat16* solve;
    float* prefix;
    int* boundaries;
};

ScanWorkspace scan_workspace(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control) {
    // The existing 16-token workspace reserves more bytes than these packed 64-token buffers
    // for the supported 16 Q/K and 32 value heads, including partial final chunks.
    auto* query = reinterpret_cast<__hip_bfloat16*>(qk);
    auto* key = query + std::size_t(args.tokens) * args.qk_heads * kStateDim;
    auto* solve = reinterpret_cast<__hip_bfloat16*>(control);
    auto* prefix = reinterpret_cast<float*>(
        solve + std::size_t(args.tokens) * args.value_heads * kScanChunkSize);
    auto* boundaries = reinterpret_cast<int*>(prefix + std::size_t(args.tokens) * args.value_heads);
    return {query, key, solve, prefix, boundaries};
}

} // namespace

void launch_gdn64_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                          bool normalize, hipStream_t stream) {
    const auto workspace = scan_workspace(args, qk, control);
    const int vectors = args.tokens * args.qk_heads;
    const int normalization_blocks = normalize ? (vectors + kWavesPerBlock - 1) / kWavesPerBlock : 0;
    const int chunks = (args.tokens + kScanChunkSize - 1) / kScanChunkSize;
    const int gate_packets = chunks * args.value_heads;
    const int gate_blocks = (gate_packets + kWavesPerBlock - 1) / kWavesPerBlock;
    hipLaunchKernelGGL(prepare_packets, dim3(normalization_blocks + gate_blocks),
                       dim3(kWaveSize * kWavesPerBlock), 0, stream, args, workspace.query,
                       workspace.key, normalize, workspace.prefix, workspace.boundaries,
                       normalization_blocks, gate_packets);
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(static_cast<hipError_t>(shifter_gdn64_solve(
        normalize ? workspace.key : args.k, args.beta, workspace.prefix, workspace.solve, workspace.boundaries,
        1, args.tokens, args.value_heads, args.qk_heads, kStateDim, kScanChunkSize, stream)));
}

void launch_gdn64_recurrence(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                             bool normalize_qk, hipStream_t stream) {
    const auto workspace = scan_workspace(args, qk, control);
    CUDA_CHECK(static_cast<hipError_t>(shifter_gdn64_scan(
        normalize_qk ? workspace.query : args.q, normalize_qk ? workspace.key : args.k,
        args.v, workspace.solve, workspace.prefix, args.beta,
        args.state_in, args.out, args.state_out, workspace.boundaries, 1, args.value_heads,
        args.qk_heads, kStateDim, kStateDim, kScanChunkSize, args.scale, 0, stream)));
}

} // namespace shifter_native::ops::detail::gated_delta_net::chunked
