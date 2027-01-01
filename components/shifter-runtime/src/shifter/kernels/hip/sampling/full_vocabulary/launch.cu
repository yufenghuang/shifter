#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/sampling/full_vocabulary/launch.h"

#include "shifter/kernels/hip/sampling/kernels/distribution.cuh"
#include "shifter/kernels/hip/sampling/kernels/random.cuh"

#include <hipcub/block/block_reduce.hpp>
#include <hipcub/block/block_scan.hpp>
#include <hipcub/device/device_radix_sort.hpp>
#include <hipcub/device/device_scan.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops::full_vocabulary {
namespace {

using sampling_detail::TokenRow;
using sampling_detail::sampling_adjusted_logit;
using sampling_detail::sampling_uniform;

constexpr int kThreads = 256;
constexpr int kItems = 4;
constexpr int kTile = kThreads * kItems;
using ReduceFloat = hipcub::BlockReduce<float, kThreads>;
using ReduceInt = hipcub::BlockReduce<int, kThreads>;
using Scan = hipcub::BlockScan<float, kThreads>;

struct Maximum {
    template<class T>
    __device__ T operator()(T left, T right) const { return left < right ? right : left; }
};

struct TileMass {
    float maximum;
    float mass;
};

using Rank = unsigned long long;
struct Filter {
    Rank cutoff;
    float maximum;
};

int tile_count(int domain) { return 1 + (domain - 1) / kTile; }

__device__ Rank rank(float value, int token) {
    if (!isfinite(value)) return 0;
    const unsigned bits = value == 0 ? 0 : __float_as_uint(value);
    const unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    return (Rank(ordered) << 32) | ~static_cast<unsigned>(token);
}

__device__ float score(Rank key) {
    const auto ordered = static_cast<unsigned>(key >> 32);
    return __uint_as_float(ordered & 0x80000000u ? ordered ^ 0x80000000u : ~ordered);
}

__device__ float temperature(const SamplingConfig& policy) {
    return policy.temperature > 0 ? policy.temperature : 1.0f;
}

__device__ float logit(const __hip_bfloat16* values, int token, const SamplingConfig& policy,
                       TokenRow drafts, int column, const Filter* filter) {
    const float value = sampling_adjusted_logit(__bfloat162float(values[token]), token, policy, drafts, column);
    if (filter && (rank(value, token) < filter->cutoff ||
        (policy.temperature > 0 && policy.min_p > 0 &&
         expf((value - filter->maximum) / policy.temperature) < policy.min_p)))
        return -HIP_INF_F;
    return value;
}

__global__ void prepare_ranks(const __hip_bfloat16* values, int domain, int column,
                              const SamplingConfig* config, const int* drafts,
                              const int* extent, Rank* keys) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token < domain) {
        keys[token] = !extent || column <= *extent
            ? rank(sampling_adjusted_logit(__bfloat162float(values[token]), token, *config, TokenRow{drafts}, column), token)
            : 0;
    }
}

__device__ Rank top_k_cutoff(const Rank* ranks, int domain, int k) {
    // Keep ties at the top-k score threshold.
    return k > 0 && k < domain ? ranks[k - 1] & 0xffffffff00000000ull : 0;
}

__global__ void prepare_weights(const Rank* ranks, int domain,
                                const SamplingConfig* config, float* weights) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < domain) {
        float weight = 0;
        if (config->temperature > 0 && config->top_p < 1 && ranks[i] &&
            ranks[i] >= top_k_cutoff(ranks, domain, config->top_k)) {
            const float mass = expf((score(ranks[i]) - score(ranks[0])) / config->temperature);
            if (mass >= config->min_p) weight = mass;
        }
        weights[i] = weight;
    }
}

__global__ void set_filter(const Rank* ranks, const float* cumulative, int domain,
                           const SamplingConfig* config, Filter* out) {
    const float maximum = score(ranks[0]);
    Rank cutoff = top_k_cutoff(ranks, domain, config->top_k);
    if (config->temperature <= 0) {
        cutoff = ranks[0];
    } else if (config->top_p < 1 && cumulative[domain - 1] > 0) {
        const float target = config->top_p * cumulative[domain - 1];
        int left = 0, right = domain - 1;
        while (left < right) {
            const int index = left + (right - left) / 2;
            if (cumulative[index] < target) left = index + 1;
            else right = index;
        }
        cutoff = ranks[left];
    }
    *out = {cutoff, maximum};
}

// Use a local maximum for the sum.
__global__ void reduce_tiles(const __hip_bfloat16* logits, int domain, int physical,
                             int columns, const SamplingConfig* configs,
                             const int* drafts, const int* extents,
                             const Filter* filters, TileMass* tiles) {
    const int row = blockIdx.y / columns;
    const int column = blockIdx.y % columns;
    const int extent = extents ? extents[row] : 0;
    if (column > extent) return;
    const auto cfg = configs[row];
    const auto* filter = filters ? filters + blockIdx.y : nullptr;
    const TokenRow prefix{drafts ? drafts + row * (columns - 1) : nullptr, 1};
    const auto* values = logits + static_cast<std::size_t>(blockIdx.y) * physical;
    const int begin = blockIdx.x * kTile;
    float logits_local[kItems];
    float best = -HIP_INF_F;
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int token = begin + i * kThreads + threadIdx.x;
        const float value = token < domain
            ? logit(values, token, cfg, prefix, column, filter) : -HIP_INF_F;
        logits_local[i] = isfinite(value) ? value : -HIP_INF_F;
        best = fmaxf(best, logits_local[i]);
    }
    __shared__ ReduceFloat::TempStorage scratch;
    __shared__ float maximum;
    const float block_best = ReduceFloat(scratch).Reduce(best, Maximum{});
    if (threadIdx.x == 0) maximum = block_best;
    __syncthreads();
    float mass = 0.0f;
    if (isfinite(maximum)) {
        #pragma unroll
        for (int i = 0; i < kItems; ++i)
            mass += expf((logits_local[i] - maximum) / temperature(cfg));
    }
    const float block_mass = ReduceFloat(scratch).Sum(mass);
    if (threadIdx.x == 0) tiles[blockIdx.y * gridDim.x + blockIdx.x] = {maximum, block_mass};
}

__device__ float scale_mass(TileMass tile, float maximum, float temperature) {
    return tile.mass > 0 ? tile.mass * expf((tile.maximum - maximum) / temperature) : 0.0f;
}

// The draw of ordinary decoding at every row's own position: the seed and the scores decide the token, not the round.
__global__ void draw_rows(const __hip_bfloat16* logits, int domain, int physical, int columns,
                          int tile_count, const SamplingConfig* configs,
                          const int* positions, int purpose, const int* drafts,
                          const int* extents, const Filter* filters,
                          const TileMass* tiles, int* picks) {
    const int index = blockIdx.x;
    const int row = index / columns, col = index % columns;
    if (col > (extents ? extents[row] : 0)) return;
    const TokenRow prefix{drafts ? drafts + row * (columns - 1) : nullptr, 1};
    const auto cfg = configs[row];
    const float temp = temperature(cfg);
    const auto* column_tiles = tiles + index * tile_count;
    __shared__ union {
        ReduceFloat::TempStorage values;
        Scan::TempStorage scan;
        ReduceInt::TempStorage reduction;
    } scratch;
    __shared__ float maximum, target;
    __shared__ int selected, tile;
    float best = -HIP_INF_F;
    for (int i = threadIdx.x; i < tile_count; i += kThreads) best = fmaxf(best, column_tiles[i].maximum);
    const float block_best = ReduceFloat(scratch.values).Reduce(best, Maximum{});
    if (threadIdx.x == 0) maximum = block_best;
    __syncthreads();
    float mass = 0.0f;
    for (int i = threadIdx.x; i < tile_count; i += kThreads) mass += scale_mass(column_tiles[i], maximum, temp);
    const float sum = ReduceFloat(scratch.values).Sum(mass);
    if (threadIdx.x == 0) {
        float threshold = sampling_uniform(cfg.seed, positions[row] + col, purpose, 0) * sum;
        tile = -1;
        selected = domain;
        for (int i = 0; i < tile_count; ++i) {
            const float scaled = scale_mass(column_tiles[i], maximum, temp);
            if (scaled <= 0) continue;
            const float local_mass = column_tiles[i].mass;
            tile = i;
            // Handle the upper endpoint if sum and the ordered tile scan
            // differ by rounding. The draw remains inside a live tile.
            target = nextafterf(local_mass, 0);
            if (threshold < scaled) {
                target = fminf((threshold / scaled) * local_mass, target);
                break;
            }
            threshold -= scaled;
        }
    }
    __syncthreads();
    if (tile < 0) {
        if (threadIdx.x == 0) picks[index] = -1;
        return;
    }
    const auto* values = logits + static_cast<std::size_t>(index) * physical;
    const auto* filter = filters ? filters + index : nullptr;
    const float tile_maximum = column_tiles[tile].maximum;
    const int begin = tile * kTile + threadIdx.x * kItems;
    float masses[kItems];
    float local = 0.0f;
    int last = -1;
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int id = begin + i;
        const float value = id < domain ? logit(values, id, cfg, prefix, col, filter) : -HIP_INF_F;
        masses[i] = isfinite(value) ? expf((value - tile_maximum) / temp) : 0.0f;
        local += masses[i];
        if (masses[i] > 0) last = id;
    }
    float prefix_mass;
    Scan(scratch.scan).ExclusiveSum(local, prefix_mass);
    __syncthreads();
    if (prefix_mass <= target && target < prefix_mass + local) {
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            prefix_mass += masses[i];
            if (masses[i] > 0 && target < prefix_mass) {
                atomicMin(&selected, begin + i);
                break;
            }
        }
    }
    __syncthreads();
    if (selected == domain) {
        const int last_live = ReduceInt(scratch.reduction).Reduce(last, Maximum{});
        if (threadIdx.x == 0) selected = last_live;
    }
    if (threadIdx.x == 0) picks[index] = selected;
}

// Keep the drafts that equal their row's draw, then the first draw that differs (or the one after the last draft).
__global__ void accept_draws(const int* picks, int columns, const int* drafts, const int* extents,
                             int* tokens, int* counts) {
    const int row = blockIdx.x;
    const int* pick = picks + row * columns;
    const int extent = extents ? extents[row] : 0;
    int col = 0;
    while (col < extent && pick[col] == drafts[row * (columns - 1) + col]) ++col;
    for (int i = 0; i < columns; ++i) tokens[row * columns + i] = i <= col ? pick[i] : 0;
    if (counts) counts[row] = col + 1;
}

} // namespace

FilterPlan plan_filters(int domain) {
    FilterPlan plan;
    CUDA_CHECK(hipcub::DeviceRadixSort::SortKeysDescending(
        nullptr, plan.sort_bytes, static_cast<const Rank*>(nullptr), static_cast<Rank*>(nullptr), domain));
    CUDA_CHECK(hipcub::DeviceScan::InclusiveSum(
        nullptr, plan.scan_bytes, static_cast<const float*>(nullptr), static_cast<float*>(nullptr), domain));
    return plan;
}

std::size_t workspace_bytes(int domain, int columns, int batch, const FilterPlan* filters) {
    if (domain <= 0 || columns < 1 || columns > 16 || batch < 1 || batch > 8)
        throw std::invalid_argument("invalid full-vocabulary sampling geometry");
    const auto draw_bytes = static_cast<std::size_t>(tile_count(domain)) * columns * batch * sizeof(TileMass)
        + std::size_t(columns) * batch * sizeof(int) + 255;
    if (!filters) return draw_bytes;
    return draw_bytes + std::size_t(domain) * (2 * sizeof(Rank) + 2 * sizeof(float)) +
           std::size_t(columns) * batch * sizeof(Filter) +
           std::max(filters->sort_bytes, filters->scan_bytes) + 6 * 255;
}

void launch(const Tensor& logits, int domain, const SamplingConfig* configs,
            const Tensor& positions, int purpose, const Tensor* drafts,
            const Tensor* extents, Tensor& tokens, Tensor* counts,
            MemoryArena& workspace, CudaExecutionView execution, const FilterPlan* filters) {
    const int columns = drafts ? logits.ne[1] : 1;
    const int batch = drafts ? logits.ne[2] : logits.ne[1];
    const int tiles = tile_count(domain);
    auto scope = workspace.scope();
    auto* masses = static_cast<TileMass*>(
        workspace.alloc_bytes(static_cast<std::size_t>(tiles) * columns * batch * sizeof(TileMass)).data);
    auto* picks = static_cast<int*>(workspace.alloc_bytes(columns * batch * sizeof(int)).data);
    const auto stream = execution.stream();
    const auto* values = static_cast<const __hip_bfloat16*>(logits.data);
    const auto* ids = drafts ? static_cast<const int*>(drafts->data) : nullptr;
    const auto* lengths = extents ? static_cast<const int*>(extents->data) : nullptr;
    auto* result = static_cast<int*>(tokens.data);
    Filter* support = nullptr;
    if (filters) {
        support = static_cast<Filter*>(workspace.alloc_bytes(columns * batch * sizeof(Filter)).data);
        const auto n = std::size_t(domain);
        auto* keys = static_cast<Rank*>(workspace.alloc_bytes(n * sizeof(Rank)).data);
        auto* sorted = static_cast<Rank*>(workspace.alloc_bytes(n * sizeof(Rank)).data);
        auto* weights = static_cast<float*>(workspace.alloc_bytes(n * sizeof(float)).data);
        auto* cumulative = static_cast<float*>(workspace.alloc_bytes(n * sizeof(float)).data);
        auto* scratch = workspace.alloc_bytes(std::max(filters->sort_bytes, filters->scan_bytes)).data;
        const int blocks = 1 + (domain - 1) / kThreads;
        for (int row = 0; row < batch; ++row) {
            for (int col = 0; col < columns; ++col) {
                const int index = row * columns + col;
                prepare_ranks<<<blocks, kThreads, 0, stream>>>(
                    values + std::size_t(index) * logits.ne[0], domain, col, configs + row,
                    ids ? ids + row * (columns - 1) : nullptr, lengths ? lengths + row : nullptr, keys);
                CUDA_CHECK(hipGetLastError());
                auto sort_bytes = filters->sort_bytes;
                CUDA_CHECK(hipcub::DeviceRadixSort::SortKeysDescending(
                    scratch, sort_bytes, keys, sorted, domain, 0, 64, stream));
                prepare_weights<<<blocks, kThreads, 0, stream>>>(sorted, domain, configs + row, weights);
                CUDA_CHECK(hipGetLastError());
                auto scan_bytes = filters->scan_bytes;
                CUDA_CHECK(hipcub::DeviceScan::InclusiveSum(
                    scratch, scan_bytes, weights, cumulative, domain, stream));
                set_filter<<<1, 1, 0, stream>>>(sorted, cumulative, domain, configs + row, support + index);
                CUDA_CHECK(hipGetLastError());
            }
        }
    }
    reduce_tiles<<<dim3(tiles, columns * batch), kThreads, 0, stream>>>(
        values, domain, logits.ne[0], columns, configs, ids, lengths, support, masses);
    CUDA_CHECK(hipGetLastError());
    draw_rows<<<columns * batch, kThreads, 0, stream>>>(
        values, domain, logits.ne[0], columns, tiles, configs, static_cast<const int*>(positions.data),
        purpose, ids, lengths, support, masses, picks);
    CUDA_CHECK(hipGetLastError());
    accept_draws<<<batch, 1, 0, stream>>>(
        picks, columns, ids, lengths, result, counts ? static_cast<int*>(counts->data) : nullptr);
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops::full_vocabulary
