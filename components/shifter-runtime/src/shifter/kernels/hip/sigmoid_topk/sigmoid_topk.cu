#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/sigmoid_topk.h"

#include <hip/hip_math_constants.h>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace shifter_native::ops {
namespace {
constexpr int threads = 128;
constexpr int warp_size = 32;
constexpr int warps = threads / warp_size;

struct Candidate {
    float score;
    int expert;
};

__device__ Candidate prefer(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.expert < a.expert) ? b : a;
}

__device__ Candidate warp_best(Candidate value) {
    for (int offset = warp_size / 2; offset; offset /= 2) {
        const Candidate peer{__shfl_xor_sync(0xffffffff, value.score, offset),
                             __shfl_xor_sync(0xffffffff, value.expert, offset)};
        value = prefer(value, peer);
    }
    return value;
}

__global__ void route(const float* logits, const float* bias, int* ids, float* coefficients,
                      int experts, int topk, float scale) {
    const auto row = std::int64_t(blockIdx.x);
    const auto* input = logits + row * experts;
    auto* choices = ids + row * topk;
    auto* weights = coefficients + row * topk;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    __shared__ Candidate best[warps];
    for (int i = 0; i < topk; ++i) {
        Candidate candidate{-HIP_INF_F, INT_MAX};
        for (int e = threadIdx.x; e < experts; e += blockDim.x) {
            bool used = false;
            for (int j = 0; j < i; ++j) used |= choices[j] == e;
            if (!used) {
                const float score = 1.f / (1.f + expf(-input[e])) + bias[e];
                candidate = prefer(candidate, {score, e});
            }
        }
        const auto selected = warp_best(candidate);
        if (lane == 0) best[warp] = selected;
        __syncthreads();
        if (threadIdx.x == 0) {
            auto winner = best[0];
            for (int w = 1; w < warps; ++w) winner = prefer(winner, best[w]);
            choices[i] = winner.expert;
            const float z = input[winner.expert];
            weights[i] = fminf(z, 0.f) - log1pf(expf(-fabsf(z)));
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float peak = weights[0];
        for (int i = 1; i < topk; ++i) peak = fmaxf(peak, weights[i]);
        float total = 0.f;
        for (int i = 0; i < topk; ++i) {
            weights[i] = expf(weights[i] - peak);
            total += weights[i];
        }
        const float factor = scale / total;
        for (int i = 0; i < topk; ++i) weights[i] *= factor;
    }
}

// Sort each warp's candidates, then merge the top eight from each warp.
__device__ Candidate warp_sort(Candidate value, int lane) {
    for (int width = 2; width <= warp_size; width *= 2) {
        for (int offset = width / 2; offset; offset /= 2) {
            const Candidate peer{__shfl_xor_sync(0xffffffff, value.score, offset),
                                 __shfl_xor_sync(0xffffffff, value.expert, offset)};
            const bool keep_best = ((lane & width) == 0) == ((lane & offset) == 0);
            const bool peer_better = peer.score > value.score ||
                (peer.score == value.score && peer.expert < value.expert);
            if (keep_best == peer_better) value = peer;
        }
    }
    return value;
}

__global__ void route_narrow(const float* logits, const float* bias, int* ids,
                             float* coefficients, int experts, int topk, float scale) {
    constexpr int candidates_per_warp = warp_size / warps;
    const auto row = std::int64_t(blockIdx.x);
    const auto* input = logits + row * experts;
    const int expert = threadIdx.x, lane = expert % warp_size;
    Candidate candidate{-HIP_INF_F, INT_MAX};
    if (expert < experts)
        candidate = {1.f / (1.f + expf(-input[expert])) + bias[expert], expert};
    candidate = warp_sort(candidate, lane);
    __shared__ Candidate top[warp_size];
    if (lane < candidates_per_warp)
        top[(expert / warp_size) * candidates_per_warp + lane] = candidate;
    __syncthreads();
    if (expert >= warp_size) return;
    candidate = warp_sort(top[lane], lane);
    float log_weight = -HIP_INF_F;
    if (lane < topk) {
        ids[row * topk + lane] = candidate.expert;
        const float z = input[candidate.expert];
        log_weight = fminf(z, 0.f) - log1pf(expf(-fabsf(z)));
    }
    float peak = log_weight;
    for (int offset = warp_size / 2; offset; offset /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
    const float weight = lane < topk ? expf(log_weight - peak) : 0.f;
    float total = 0.f;
    for (int i = 0; i < topk; ++i)
        total += __shfl_sync(0xffffffff, weight, i);
    if (lane < topk) coefficients[row * topk + lane] = weight * (scale / total);
}

bool tensor_is(const Tensor& t, Device device, DType dtype, int x, int y) {
    return t.data && t.device == device && t.dtype == dtype && t.is_contiguous() &&
        t.ne[0] == x && t.ne[1] == y && t.ne[2] == 1 && t.ne[3] == 1;
}
} // namespace

void sigmoid_topk(const Tensor& logits, const Tensor& bias, float route_scale,
                  ExpertRoutes& output, CudaExecutionView execution) {
    const auto device = execution.device();
    const int experts = logits.ne[0], tokens = logits.ne[1], topk = output.ids.ne[0];
    if (experts <= 0 || tokens <= 0 || topk <= 0 || topk > experts ||
        !std::isfinite(route_scale) || route_scale <= 0 ||
        !tensor_is(logits, device, DType::FP32, experts, tokens) ||
        !tensor_is(bias, device, DType::FP32, experts, 1) ||
        !tensor_is(output.ids, device, DType::I32, topk, tokens) ||
        !tensor_is(output.coefficients, device, DType::FP32, topk, tokens))
        throw std::invalid_argument("invalid sigmoid top-k routing operands");
    const auto* scores = static_cast<const float*>(logits.data);
    const auto* offsets = static_cast<const float*>(bias.data);
    auto* ids = static_cast<int*>(output.ids.data);
    auto* coefficients = static_cast<float*>(output.coefficients.data);
    if (experts <= threads && topk <= warp_size / warps)
        route_narrow<<<tokens, threads, 0, execution.stream()>>>(
            scores, offsets, ids, coefficients, experts, topk, route_scale);
    else
        route<<<tokens, threads, 0, execution.stream()>>>(
            scores, offsets, ids, coefficients, experts, topk, route_scale);
    CUDA_CHECK(hipGetLastError());
}
} // namespace shifter_native::ops
