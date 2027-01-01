#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/paged_bf16_append.h"

#include "shifter/kernels/hip/kv_cache/kernels/layout.cuh"
#include <algorithm>
#include <stdexcept>

namespace shifter_native::ops {
namespace {
constexpr int threads = 128;

struct Plane {
    const std::uint16_t* rows;
    const std::int64_t* offsets;
    std::uint16_t* storage;
};

__global__ void append(Plane key, Plane value, const int* positions,
                       int dim, int heads, int tokens, std::int64_t head_stride) {
    const auto plane = blockIdx.y == 0 ? key : value;
    const auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= std::int64_t(dim) * heads * tokens) return;
    const int feature = index % dim;
    const int head = index / dim % heads;
    const int token = index / (std::int64_t(dim) * heads);
    const int position = positions[token];
    const auto offset = detail::kv::lookup_page(plane.offsets, position) / 2;
    const auto row = std::int64_t(position & detail::kv::kPageMask) * dim;
    plane.storage[offset + head * head_stride + row + feature] = plane.rows[index];
}

bool vector_is(const Tensor& t, Device device, DType type, int n) {
    return t.data && t.device == device && t.dtype == type && t.is_contiguous() &&
        t.ne[0] == n && t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1;
}
Plane prepare(const Tensor& rows, const Tensor& positions, PagedPlaneView plane, Device device) {
    const int dim = rows.ne[0], heads = rows.ne[1], tokens = rows.ne[2];
    const auto& offsets = plane.records.page_offsets;
    const auto blocks = (rows.numel() + threads - 1) / threads;
    if (dim <= 0 || heads <= 0 || tokens <= 0 || blocks > 2147483647 ||
        rows.ne[3] != 1 || rows.device != device || rows.dtype != DType::BF16 ||
        !rows.data || !rows.is_contiguous() ||
        !vector_is(positions, device, DType::I32, tokens) ||
        offsets.ne[0] <= 0 || !vector_is(offsets, device, DType::I64, offsets.ne[0]) ||
        !plane.data() || plane.device() != device || plane.dtype() != DType::BF16 ||
        plane.records.page_tokens != kPagedKVPageSize ||
        plane.shape() != std::array<std::int32_t, 4>{dim, kPagedKVPageSize, heads, 1} ||
        plane.head_stride_bytes() != std::size_t(dim) * kPagedKVPageSize * sizeof(std::uint16_t))
        throw std::invalid_argument("invalid paged BF16 append operands");
    return {static_cast<const std::uint16_t*>(rows.data),
            static_cast<const std::int64_t*>(offsets.data),static_cast<std::uint16_t*>(plane.data())};
}

void launch(Plane key, Plane value, const Tensor& shape, const Tensor& positions,
            CudaExecutionView execution, int planes) {
    const auto blocks = (shape.numel() + threads - 1) / threads;
    append<<<dim3(blocks,planes),threads,0,execution.stream()>>>(
        key,value,static_cast<const int*>(positions.data),shape.ne[0],shape.ne[1],shape.ne[2],
        std::int64_t(shape.ne[0]) * kPagedKVPageSize);
    CUDA_CHECK(hipGetLastError());
}
} // namespace

void paged_bf16_append(const Tensor& rows, const Tensor& positions, PagedPlaneView plane,
                       CudaExecutionView execution) {
    launch(prepare(rows,positions,plane,execution.device()),{},rows,positions,execution,1);
}

void paged_bf16_append(const Tensor& keys, const Tensor& values, const Tensor& positions,
                       PagedPlaneView key_plane, PagedPlaneView value_plane,
                       CudaExecutionView execution) {
    if (!std::equal(keys.ne,keys.ne+4,values.ne)) throw std::invalid_argument("mismatched paged BF16 key and value rows");
    const auto key = prepare(keys,positions,key_plane,execution.device());
    const auto value = prepare(values,positions,value_plane,execution.device());
    launch(key,value,keys,positions,execution,2);
}
} // namespace shifter_native::ops
