#pragma once

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/paged_kv_cache.h"

namespace shifter_native::ops {

// Copy [channel, head, token] BF16 rows into a head-major BF16 plane. Live
// I32 absolute positions must choose distinct slots and every addressed page
// must be present. The caller manages page lifetimes and the sequence frontier.
void paged_bf16_append(const Tensor& rows, const Tensor& positions, PagedPlaneView plane,
                       CudaExecutionView execution);

/** Appends paired key and value rows with the same logical positions. */
void paged_bf16_append(const Tensor& keys, const Tensor& values, const Tensor& positions,
                       PagedPlaneView key_plane, PagedPlaneView value_plane,
                       CudaExecutionView execution);

} // namespace shifter_native::ops
