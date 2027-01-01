#include "shifter/kernels/cuda/kv_cache/kernels/write.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/kernels/cuda/common/numeric/math.h"
#include "shifter/kernels/cuda/kv_cache/kernels/write/bf16.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/write/int8.cuh"
#include "shifter/kernels/cuda/kv_cache/kernels/write/int8_vector.cuh"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"

#include <stdexcept>

namespace shifter_native::ops::detail::kv {
namespace {

struct WriteArguments {
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const std::int32_t* positions;
    void* keys;
    void* values;
    void* key_scales;
    void* value_scales;
    int width;
    int batch;
};

template <class Cache>
WriteArguments arguments(const Tensor& k, const Tensor& v, const Tensor& positions, Cache cache) {
    return {static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data),
            cache.k_pages.data(),
            cache.v_pages.data(),
            cache.k_scale_pages.data(),
            cache.v_scale_pages.data(),
            k.ne[2],
            k.ne[3]};
}

template <KvCacheStorage Storage, class G, class Metadata, PagedWriteInstance Instance>
void launch_quantized(const WriteArguments& a, Metadata metadata, cudaStream_t stream) {
    constexpr bool Page   = Instance == PagedWriteInstance::Page8x256;
    constexpr bool Batch  = Instance == PagedWriteInstance::BatchRows256;
    constexpr auto kernel = [] {
        if constexpr (Storage == KvCacheStorage::Int8HadamardVector) {
            return write_i8_vector_kernel<G, Metadata, Batch, Page>;
        } else {
            static_assert(Storage == KvCacheStorage::Int8Group64);
            if constexpr (Page)
                return write_i8_page_kernel<G, Metadata>;
            else
                return write_i8_kernel<G, Metadata, Batch>;
        }
    }();
    const dim3 grid  = Page ? dim3(common::div_up(a.width + 7, 8), G::KVHeads)
                            : dim3(common::div_up(a.width * G::KVHeads, 8), 1, Batch ? a.batch : 1);
    const auto launch = [&](auto&&... args) {
        if constexpr (Storage == KvCacheStorage::Int8HadamardVector)   // waits for its producer
            CUDA_CHECK(pdl::launch_overlapped({grid, 256, 0, stream}, kernel, args...));
        else
            kernel<<<grid, 256, 0, stream>>>(args...);
    };
    launch(a.k, a.v, a.positions, metadata, static_cast<std::int8_t*>(a.keys), static_cast<std::int8_t*>(a.values),
        static_cast<__half*>(a.key_scales), static_cast<__half*>(a.value_scales), a.width);
}

template <KvCacheStorage Storage, class G, class Metadata>
void launch_instance(PagedWriteInstance instance, const WriteArguments& a, Metadata metadata,
                     cudaStream_t stream) {
    if constexpr (Storage == KvCacheStorage::BFloat16) {
        if constexpr (requires { Metadata::masked; }) {
            if (instance == PagedWriteInstance::BatchRows256) {
                constexpr int Threads = 128;
                const auto units      = static_cast<std::int64_t>(a.width) * G::KVHeads * (256 / 8);
                const dim3 grid(common::div_up(units, static_cast<std::int64_t>(Threads)), 1,
                                a.batch);
                write_bf16_kernel<G, Metadata, true><<<grid, Threads, 0, stream>>>(
                    a.k, a.v, a.positions, metadata, static_cast<__nv_bfloat16*>(a.keys),
                    static_cast<__half*>(a.values), a.width);
                return;
            }
        }
        if (a.batch != 1 ||
            (instance != PagedWriteInstance::Copy96 && instance != PagedWriteInstance::Copy128))
            throw std::logic_error("KV write: invalid BF16 instance");
        const int threads = instance == PagedWriteInstance::Copy128 ? 128 : 96;
        const auto units  = static_cast<std::int64_t>(a.width) * G::KVHeads * (256 / 8);
        const int blocks  = common::div_up(units, static_cast<std::int64_t>(threads));
        write_bf16_kernel<G, Metadata><<<blocks, threads, 0, stream>>>(
            a.k, a.v, a.positions, metadata, static_cast<__nv_bfloat16*>(a.keys),
            static_cast<__half*>(a.values), a.width);
        return;
    } else {
        switch (instance) {
        case PagedWriteInstance::WarpRows256:
            return launch_quantized<Storage, G, Metadata, PagedWriteInstance::WarpRows256>(
                a, metadata, stream);
        case PagedWriteInstance::Page8x256:
            return launch_quantized<Storage, G, Metadata, PagedWriteInstance::Page8x256>(
                a, metadata, stream);
        case PagedWriteInstance::BatchRows256:
            if constexpr (requires { Metadata::masked; })
                return launch_quantized<Storage, G, Metadata, PagedWriteInstance::BatchRows256>(
                    a, metadata, stream);
            break;
        default:
            break;
        }
        throw std::logic_error("KV write: invalid quantized instance");
    }
}

template <class G, class Metadata>
void storage_dispatch(KvCacheStorage storage, PagedWriteInstance instance, const WriteArguments& a,
                      Metadata metadata, cudaStream_t stream) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return launch_instance<KvCacheStorage::BFloat16, G>(instance, a, metadata, stream);
    case KvCacheStorage::Int8HadamardVector:
        return launch_instance<KvCacheStorage::Int8HadamardVector, G>(instance, a, metadata, stream);
    case KvCacheStorage::Int8Group64:
        return launch_instance<KvCacheStorage::Int8Group64, G>(instance, a, metadata, stream);
    default:
        break;
    }
    throw std::logic_error("KV write: unsupported storage");
}

template <class Metadata>
void geometry_dispatch(int heads, KvCacheStorage storage, PagedWriteInstance instance,
                       const WriteArguments& a, Metadata metadata, cudaStream_t stream) {
    if (heads == 4)
        storage_dispatch<D256Geometry<4>>(storage, instance, a, metadata, stream);
    else
        storage_dispatch<D256Geometry<2>>(storage, instance, a, metadata, stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_paged_write(PagedWriteInstance instance, const Tensor& k, const Tensor& v,
                        const Tensor& positions, PagedKVLayerView cache, cudaStream_t stream) {
    geometry_dispatch(
        k.ne[1], cache.storage, instance, arguments(k, v, positions, cache),
        DirectMetadata{static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data)},
        stream);
}

void launch_paged_write(PagedWriteInstance instance, const Tensor& k, const Tensor& v,
                        const Tensor& positions, const Tensor& valid_columns,
                        const Tensor& table_rows, PagedKVBatchLayerView cache,
                        cudaStream_t stream) {
    const auto launch = [&]<bool Masked>() {
        const BatchMetadata<Masked> metadata{
            static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data),
            static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(table_rows.data),
            cache.k_pages.records.page_offsets.ne[0]};
        geometry_dispatch(k.ne[1], cache.storage, instance, arguments(k, v, positions, cache),
                          metadata, stream);
    };
    if (valid_columns.data)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

} // namespace shifter_native::ops::detail::kv
