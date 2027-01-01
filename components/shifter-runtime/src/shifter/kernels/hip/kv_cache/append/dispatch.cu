#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/kv_cache/append/dispatch.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/kernels/hip/kv_cache/append/prefix.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/write.h"

namespace shifter_native::ops::detail {
namespace {

kv::PagedWriteInstance select_append(KvCacheStorage storage, int heads, int tokens) {
    using Instance = kv::PagedWriteInstance;
    if (storage == KvCacheStorage::BFloat16)
        return heads == 4 ? Instance::Copy128 : Instance::Copy96;
    return tokens >= 128 && heads == 2 ? Instance::Page8x256 : Instance::WarpRows256;
}

struct AppendPlanes {
    char* key;
    char* value;
    const std::int64_t* pages;
    std::size_t key_row, value_row, key_head, value_head;
    unsigned page_tokens, page_count;
};

__global__ void append_unscaled(const __hip_bfloat16* keys, const __hip_bfloat16* values,
                                const int* positions, AppendPlanes planes, int dim, int heads,
                                std::size_t elements) {
    const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const int pos = positions[index / dim / heads];
    if (pos < 0 || unsigned(pos) / planes.page_tokens >= planes.page_count) return;
    const auto page = planes.pages[unsigned(pos) / planes.page_tokens];
    if (page < 0) return;
    const auto row = unsigned(pos) % planes.page_tokens;
    const auto head = index / dim % heads;
    const auto feature = index % dim;
    auto* k = reinterpret_cast<__hip_bfloat16*>(planes.key + page + row * planes.key_row +
                                               head * planes.key_head);
    auto* v = reinterpret_cast<__half*>(planes.value + page + row * planes.value_row +
                                        head * planes.value_head);
    k[feature] = keys[index];
    v[feature] = __float2half_rn(__bfloat162float(values[index]));
}

int select_cyclic_threads(int max_count, int batch) { return max_count * batch <= 128 ? 64 : 128; }

template <int Capacity, int Threads>
void launch_cyclic(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                   CyclicKVCacheLayerView cache, KVCacheAppendPrefixExecutionEnvelope envelope,
                   hipStream_t stream) {
    constexpr int UnitsPerToken = 128;
    const dim3 grid((envelope.max_count * UnitsPerToken + Threads - 1) / Threads, k.ne[3]);
    prefix_cyclic_kernel<Capacity, Threads><<<grid, Threads, 0, stream>>>(
        static_cast<const __hip_bfloat16*>(k.data), static_cast<const __hip_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(counts.data),
        static_cast<const std::int64_t*>(cache.k.records.byte_offsets.data),
        common::operand::state_field_base<__hip_bfloat16>(cache.k),
        common::operand::state_field_base<__half>(cache.v), envelope.min_count, envelope.max_count,
        k.ne[2], cache.padded_capacity);
}

} // namespace

void kv_cache_append_dispatch(const Tensor& k, const Tensor& v, const Tensor& positions,
                              PagedKVLayerView cache, hipStream_t stream) {
    if (!supports_fixed_paged_append(k.ne[0], k.ne[1])) {
        const auto& records = cache.k_pages.records;
        const AppendPlanes planes{static_cast<char*>(cache.k_pages.data()),
                                  static_cast<char*>(cache.v_pages.data()),
                                  static_cast<const std::int64_t*>(records.page_offsets.data),
                                  cache.k_pages.row_stride_bytes(), cache.v_pages.row_stride_bytes(),
                                  cache.k_pages.head_stride_bytes(), cache.v_pages.head_stride_bytes(),
                                  records.page_tokens, unsigned(records.page_offsets.ne[0])};
        constexpr int threads = 256;
        const auto elements = std::size_t(k.ne[0]) * k.ne[1] * k.ne[2];
        append_unscaled<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
            static_cast<const __hip_bfloat16*>(k.data), static_cast<const __hip_bfloat16*>(v.data),
            static_cast<const int*>(positions.data), planes, k.ne[0], k.ne[1], elements);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    kv::launch_paged_write(select_append(cache.storage, k.ne[1], k.ne[2]), k, v, positions, cache,
                           stream);
}

void kv_cache_append_prefix_dispatch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                     const Tensor& counts, const Tensor& table_rows,
                                     PagedKVBatchLayerView cache,
                                     KVCacheAppendPrefixExecutionEnvelope envelope,
                                     hipStream_t stream) {
    if (envelope.max_count == 0) return;
    if (cache.head_dim == 256) {
        kv::launch_paged_write(kv::PagedWriteInstance::BatchRows256, k, v, positions, counts,
                               table_rows, cache, stream);
        return;
    }
    const dim3 grid(1 + (envelope.max_count - 1) / 4, k.ne[3]);
    prefix_paged_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __hip_bfloat16*>(k.data), static_cast<const __hip_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(counts.data),
        static_cast<const std::int32_t*>(table_rows.data),
        static_cast<__hip_bfloat16*>(cache.k_pages.data()),
        static_cast<__half*>(cache.v_pages.data()),
        static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data),
        cache.k_pages.records.page_offsets.ne[0], envelope.min_count, envelope.max_count, k.ne[2]);
    CUDA_CHECK(hipGetLastError());
}

void kv_cache_append_prefix_dispatch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                     const Tensor& counts, CyclicKVCacheLayerView cache,
                                     KVCacheAppendPrefixExecutionEnvelope envelope,
                                     hipStream_t stream) {
    if (envelope.max_count == 0) return;
    const int threads = select_cyclic_threads(envelope.max_count, k.ne[3]);
    const auto launch = [&]<int Capacity>() {
        if (threads == 64)
            launch_cyclic<Capacity, 64>(k, v, positions, counts, cache, envelope, stream);
        else
            launch_cyclic<Capacity, 128>(k, v, positions, counts, cache, envelope, stream);
    };
    if (cache.capacity == 2048)
        launch.template operator()<2048>();
    else
        launch.template operator()<4096>();
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops::detail
