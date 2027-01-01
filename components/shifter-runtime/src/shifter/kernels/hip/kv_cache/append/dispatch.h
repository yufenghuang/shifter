#pragma once

#include "shifter/native/hip_include/shifter_native/ops/kv_cache_append.h"

namespace shifter_native::ops::detail {

constexpr bool supports_fixed_paged_append(int head_dim, int kv_heads) {
    return head_dim == 256 && (kv_heads == 2 || kv_heads == 4);
}

void kv_cache_append_dispatch(const Tensor& k, const Tensor& v, const Tensor& positions,
                              PagedKVLayerView cache, hipStream_t stream);
void kv_cache_append_prefix_dispatch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                     const Tensor& counts, const Tensor& table_rows,
                                     PagedKVBatchLayerView cache,
                                     KVCacheAppendPrefixExecutionEnvelope envelope,
                                     hipStream_t stream);
void kv_cache_append_prefix_dispatch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                     const Tensor& counts, CyclicKVCacheLayerView cache,
                                     KVCacheAppendPrefixExecutionEnvelope envelope,
                                     hipStream_t stream);

} // namespace shifter_native::ops::detail
