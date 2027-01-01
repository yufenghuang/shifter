#pragma once
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/native/include/shifter_native/ops/linear.h"
#include <span>

namespace shifter_native::ops::detail {

inline bool float_rows_weight(const Weight& w) {
    return w.qtype == QType::PQ_INT9_CHANNEL_BF16 || w.qtype == QType::BF16_ROWS;
}
// Whether windows of SQ9 or BF16 rows take the tensor-core kernel below.
inline bool float_window_supported(int rows, int width) {
    return rows % 16 == 0 && (width == 512 || width == 2048 || width == 4096);
}
// The widest batch the window kernel takes; wider ones decode rows into scratch for a library product.
inline constexpr int kFloatWindow = 32;
// Rows ready for the library's BF16 product: plain rows as they are, SQ9 rows decoded into scratch with their scale.
// `scales` holds one BF16 value a row, or (paneled) 128 values before each 128 rows' unused input scales.
const void* float_matrix(const void* codes, const void* scales, bool plain, int rows, int width, bool paneled,
                         MemoryArena& workspace, cudaStream_t stream);
// output (rows x tokens) = matrix (rows x width) times x, in BF16. `library` is 4 MiB of scratch.
void float_product(const void* matrix, const void* x, void* output, int rows, int width, int tokens, void* library, cudaStream_t stream);
// Project x through SQ9 or BF16 rows and write consecutive row ranges to `outputs`.
// Activations are rotated and rounded to BF16 once. Up to kFloatWindow columns an output depends only on its own column.
void float_split(const Tensor& x, const Weight& w, std::span<const Tensor> outputs, MemoryArena* workspace,
               cudaStream_t stream);

}  // namespace shifter_native::ops::detail
