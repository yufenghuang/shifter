#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/launch.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/kernels/transition.cuh"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <hip/hip_bf16.h>

namespace shifter_native::ops::detail::gated_delta_net {
namespace {

struct StateViews {
    const float* source;
    float* destination;
    const std::int64_t* source_offsets;
    const std::int64_t* destination_offsets;
    bool save_prefixes;
};

constexpr int warps = 4;
constexpr int lanes = 32;

__device__ float warp_sum(float value) {
    return __shfl_sync(0xffffffff, common::warp_reduce_sum(value), 0);
}

// Each warp owns one value row throughout the sequence. State in other rows
// is independent, including when source and destination are the same buffer.
__global__ void recurrent(RecurrenceOperands args, StateViews state, int key_dim,
                          int value_dim, bool normalize) {
    const int lane = threadIdx.x % lanes;
    const auto row = std::size_t(blockIdx.x) * warps + threadIdx.x / lanes;
    const auto rows = std::size_t(value_dim) * args.value_heads;
    if (row >= rows) return;

    const int value_head = row / value_dim;
    const int key_head = value_head / (args.value_heads / args.qk_heads);
    const auto batch = std::size_t(blockIdx.y);
    const auto token_base = batch * args.tokens;
    const auto row_offset = row * key_dim;
    const auto* prev = state.source + row_offset;
    auto* next = state.destination + row_offset;
    if (state.source_offsets) {
        prev += state.source_offsets[batch] / sizeof(float);
        next += state.destination_offsets[batch] / sizeof(float);
    }

    for (int step = 0; step < args.tokens; ++step) {
        const auto token = token_base + step;
        const auto offset = (token * args.qk_heads + key_head) * key_dim;
        const auto* q = args.q + offset;
        const auto* k = args.k + offset;
        float q_norm = 1.f;
        float k_norm = 1.f;
        if (normalize) {
            float q_sq = 0.f;
            float k_sq = 0.f;
            for (int d = lane; d < key_dim; d += lanes) {
                const float qf = __bfloat162float(q[d]);
                const float kf = __bfloat162float(k[d]);
                q_sq += qf * qf;
                k_sq += kf * kf;
            }
            q_norm = rsqrtf(warp_sum(q_sq) + kQkL2NormEps);
            k_norm = rsqrtf(warp_sum(k_sq) + kQkL2NormEps);
        }
        const auto control = token * args.value_heads + value_head;
        const float alpha = expf(args.g[control]);
        float prediction = 0.f;
        for (int d = lane; d < key_dim; d += lanes)
            prediction += prev[d] * (__bfloat162float(k[d]) * k_norm);
        const auto output = token * rows + row;
        const float delta = args.beta[control] *
                            (__bfloat162float(args.v[output]) - alpha * warp_sum(prediction));
        float sum = 0.f;
        for (int d = lane; d < key_dim; d += lanes) {
            const float updated = alpha * prev[d] + delta * (__bfloat162float(k[d]) * k_norm);
            next[d] = updated;
            sum += updated * (__bfloat162float(q[d]) * q_norm);
        }
        sum = warp_sum(sum);
        if (lane == 0) args.out[output] = __float2bfloat16(args.scale * sum);
        prev = next;
        if (state.save_prefixes && step + 1 < args.tokens) next += rows * key_dim;
    }
}

void launch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
            const Tensor& beta, float scale, bool normalize, StateViews state, Tensor& out,
            hipStream_t stream) {
    const RecurrenceOperands args{
        static_cast<const __hip_bfloat16*>(q.data), static_cast<const __hip_bfloat16*>(k.data),
        static_cast<const __hip_bfloat16*>(v.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), state.source, state.destination,
        static_cast<__hip_bfloat16*>(out.data), q.ne[1], v.ne[1], q.ne[2], scale};
    const auto rows = std::size_t(v.ne[0]) * v.ne[1];
    recurrent<<<dim3((rows + warps - 1) / warps, q.ne[3]), warps * lanes, 0, stream>>>(
        args, state, q.ne[0], v.ne[0], normalize);
    CUDA_CHECK(hipGetLastError());
}

} // namespace

void launch_generic_recurrence(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, float scale, bool normalize,
                               const Tensor& source, Tensor& destination, Tensor& out,
                               hipStream_t stream) {
    launch(q, k, v, g, beta, scale, normalize,
           {static_cast<const float*>(source.data), static_cast<float*>(destination.data),
            nullptr, nullptr, destination.ne[3] > 1}, out, stream);
}

void launch_generic_recurrence_batch(const Tensor& q, const Tensor& k, const Tensor& v,
                                     const Tensor& g, const Tensor& beta, float scale,
                                     bool normalize, ConstStateFieldView source,
                                     StateFieldView destination, Tensor& out, hipStream_t stream) {
    launch(q, k, v, g, beta, scale, normalize,
           {common::operand::state_field_base<const float>(source),
            common::operand::state_field_base<float>(destination),
            static_cast<const std::int64_t*>(source.records.byte_offsets.data),
            static_cast<const std::int64_t*>(destination.records.byte_offsets.data), false},
           out, stream);
}

} // namespace shifter_native::ops::detail::gated_delta_net
