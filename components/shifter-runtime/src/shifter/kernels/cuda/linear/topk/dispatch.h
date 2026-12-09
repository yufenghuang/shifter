#pragma once
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/kernels/cuda/linear/topk/workspace.h"

#include <cuda_runtime.h>

namespace shifter_native::ops::detail {

enum class LinearTopKProfile { PquantFull };
using LinearTopKProducer = void (*)(const Tensor&, const Weight&, const Tensor*,
                                    const LinearTopKWorkspace&, cudaStream_t);

struct LinearTopKPlan {
    LinearTopKProducer producer;
    int rows_per_producer;
};

LinearTopKProfile select_linear_topk_profile(QType type, int rows, int k);
LinearTopKPlan select_linear_topk(LinearTopKProfile profile, int columns);
std::size_t linear_topk_capacity(LinearTopKProfile profile, int head_rows, int first, int last);
void validate_topk_io(const Tensor& hidden, const Tensor& ids, const Tensor& scores);
void validate_topk_head(const Weight& head, LinearTopKProfile profile, const Tensor* id_map);
void validate_topk_storage(const Weight& head, const Tensor& hidden, const Tensor& ids,
                           const Tensor& scores, const Tensor* id_map,
                           const LinearTopKWorkspace& scratch);
void launch_linear_topk_merge(const LinearTopKWorkspace&, Tensor& ids, Tensor& scores,
                              cudaStream_t);
LinearTopKProducer select_topk_pquant_n248320_k5120_sliced(int columns);
} // namespace shifter_native::ops::detail
