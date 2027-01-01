#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/softmax_attention/paged_attention.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops {
namespace {

constexpr int threads = 256;

struct Plane {
    const char* data;
    std::size_t row_bytes;
    std::size_t head_bytes;

    template <typename T>
    __device__ const T* row(std::int64_t page, unsigned slot, int head) const {
        return reinterpret_cast<const T*>(data + page + slot * row_bytes + head * head_bytes);
    }
};

struct Attention {
    const __hip_bfloat16* query;
    __hip_bfloat16* output;
    const int* positions;
    const int* shortlist;
    const std::int64_t* pages;
    Plane keys, values;
    int dim, heads, group, stride;
    unsigned page_tokens, page_count;
    float scale;
};

__global__ void attend(Attention args) {
    const int head = blockIdx.x;
    const int token = blockIdx.y;
    const int lane = threadIdx.x;
    const int feature = blockIdx.z * threads + lane;
    const int kv_head = head / args.group;
    const auto base = (std::size_t(token) * args.heads + head) * args.dim;
    const auto* query = args.query + base;
    const int last = args.positions[token];
    const auto* selected = args.shortlist ? args.shortlist + std::size_t(token) * args.stride : nullptr;
    const auto capacity = std::uint64_t(args.page_tokens) * args.page_count;
    const int count = selected ? max(0, min(selected[args.stride - 1], args.stride - 1))
                               : int(min(std::int64_t(last) + 1, std::int64_t(capacity)));
    __shared__ float warp_parts[threads / 32];
    __shared__ float old_scale, new_scale, denominator;
    float peak = -HIP_INF_F;
    float sum = 0.f;
    float numerator = 0.f;
    for (int i = 0; i < count; ++i) {
        const int pos = selected ? selected[i] : i;
        if (pos < 0 || pos > last || std::uint64_t(pos) >= capacity) continue;
        const auto page = args.pages[pos / args.page_tokens];
        if (page < 0) continue;
        const unsigned slot = pos % args.page_tokens;
        const auto* key = args.keys.row<__hip_bfloat16>(page, slot, kv_head);
        const auto* value = args.values.row<__half>(page, slot, kv_head);
        float dot = 0.f;
        for (int d = lane; d < args.dim; d += threads)
            dot += __bfloat162float(query[d]) * __bfloat162float(key[d]);
        dot = common::warp_reduce_sum(dot);
        if (lane % 32 == 0) warp_parts[lane / 32] = dot;
        __syncthreads();
        if (lane == 0) {
            float score = 0.f;
            for (int w = 0; w < threads / 32; ++w) score += warp_parts[w];
            score *= args.scale;
            const float next_peak = fmaxf(peak, score);
            old_scale = expf(peak - next_peak);
            new_scale = expf(score - next_peak);
            sum = sum * old_scale + new_scale;
            peak = next_peak;
        }
        __syncthreads();
        if (feature < args.dim)
            numerator = numerator * old_scale + __half2float(value[feature]) * new_scale;
        __syncthreads();
    }
    if (lane == 0) denominator = sum;
    __syncthreads();
    if (feature < args.dim)
        args.output[base + feature] = __float2bfloat16(denominator > 0.f ? numerator / denominator : 0.f);
}

} // namespace

void paged_attention(const Tensor& q, const Tensor& positions, const Tensor* shortlist,
                     float scale, ConstPagedKVLayerView cache, Tensor& out,
                     CudaExecutionView execution) {
    constexpr const char* op = "paged_attention";
    const int dim = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    if (dim <= 0 || heads <= 0 || tokens <= 0 || cache.head_dim != dim ||
        cache.num_kv_heads <= 0 || heads % cache.num_kv_heads ||
        cache.storage != KvCacheStorage::BFloat16 || !std::isfinite(scale) || scale <= 0.f)
        throw std::invalid_argument("paged_attention: invalid geometry, cache format, or scale");
    const auto device = execution.device();
    const auto& records = cache.k_pages.records;
    const int page_tokens = records.page_tokens;
    common::operand::tensor(q, DType::BF16, {dim, heads, tokens}, 2, op, "query", device);
    common::operand::tensor(out, DType::BF16, {dim, heads, tokens}, 2, op, "output", device);
    common::operand::tensor(positions, DType::I32, {tokens}, 4, op, "positions", device);
    if (shortlist) {
        if (shortlist->ne[0] < 2) throw std::invalid_argument("paged_attention: empty shortlist");
        common::operand::tensor(*shortlist, DType::I32, {shortlist->ne[0], tokens}, 4, op,
                                "shortlist", device);
    }
    common::operand::paged_plane(cache.k_pages, DType::BF16, {dim, page_tokens, cache.num_kv_heads},
                                 2, op, "keys", device);
    common::operand::paged_plane(cache.v_pages, DType::FP16, {dim, page_tokens, cache.num_kv_heads},
                                 2, op, "values", device);
    common::operand::same_paged_records(cache.k_pages, cache.v_pages, op, "keys and values");
    if (records.page_offsets.ne[1] != 1)
        throw std::invalid_argument("paged_attention: expected one page table");
    if (std::int64_t(page_tokens) * records.page_offsets.ne[0] > std::numeric_limits<int>::max())
        throw std::invalid_argument("paged_attention: positions exceed int32 capacity");
    const auto plane = [](const ConstPagedPlaneView& p) {
        return Plane{static_cast<const char*>(p.data()), p.row_stride_bytes(), p.head_stride_bytes()};
    };
    const Attention args{static_cast<const __hip_bfloat16*>(q.data),
                         static_cast<__hip_bfloat16*>(out.data),
                         static_cast<const int*>(positions.data),
                         shortlist ? static_cast<const int*>(shortlist->data) : nullptr,
                         static_cast<const std::int64_t*>(records.page_offsets.data),
                         plane(cache.k_pages), plane(cache.v_pages), dim, heads,
                         heads / cache.num_kv_heads, shortlist ? shortlist->ne[0] : 0,
                         records.page_tokens, unsigned(records.page_offsets.ne[0]), scale};
    attend<<<dim3(heads, tokens, (std::size_t(dim) + threads - 1) / threads), threads, 0,
             execution.stream()>>>(args);
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops
