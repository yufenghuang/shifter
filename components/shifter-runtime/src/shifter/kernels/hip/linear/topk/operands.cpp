#include "shifter/kernels/hip/linear/topk/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/common/host/operands.h"

#include <stdexcept>
#include <string>

namespace shifter_native::ops::detail {
namespace {
bool overlaps(const void* lhs, std::size_t lhs_bytes, const void* rhs, std::size_t rhs_bytes) {
    if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) { return false; }
    return common::operand::overlaps(common::operand::range(lhs, lhs_bytes, "linear_topk"),
                                     common::operand::range(rhs, rhs_bytes, "linear_topk"));
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    return overlaps(lhs.data, lhs.bytes(), rhs.data, rhs.bytes());
}

void require_matrix(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t columns,
                    const char* label, std::uintptr_t alignment = 16) {
    if (tensor.dtype != dtype || tensor.ne[0] != rows || tensor.ne[1] != columns ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !common::operand::aligned(tensor.data, alignment)) {
        throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
    }
}

void validate_io(const Tensor& hidden, const Tensor& candidate_ids,
                 const Tensor& candidate_scores) {
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != detail::kLinearTopKHidden ||
        hidden.ne[1] <= 0 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || !hidden.is_contiguous() ||
        !common::operand::aligned(hidden.data, 16)) {
        throw std::invalid_argument("linear_topk: invalid hidden");
    }
    const std::int32_t columns = hidden.ne[1];
    const auto require_output  = [&](const Tensor& tensor, DType dtype, const char* label) {
        if (tensor.dtype != dtype || tensor.ne[0] != detail::kLinearTopK ||
            tensor.ne[1] != columns || tensor.ne[2] != 1 || tensor.ne[3] != 1 ||
            !tensor.is_contiguous() || !common::operand::aligned(tensor.data, 16)) {
            throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
        }
    };
    require_output(candidate_ids, DType::I32, "candidate_ids");
    require_output(candidate_scores, DType::FP32, "candidate_scores");
    if (overlaps(hidden, candidate_ids) || overlaps(hidden, candidate_scores) ||
        overlaps(candidate_ids, candidate_scores)) {
        throw std::invalid_argument("linear_topk: input and outputs must not overlap");
    }
}

void require_no_weight_overlap(const Weight& head, const Tensor& hidden,
                               const Tensor& candidate_ids, const Tensor& candidate_scores,
                               const Tensor* id_map, const detail::LinearTopKWorkspace& scratch) {
    const std::size_t code_bytes = static_cast<std::size_t>(head.n) * head.k;
    const std::size_t scale_bytes = static_cast<std::size_t>(head.n / 128) * (128 + head.k) * 2;
    const Tensor* tensors[]{&hidden,
                            &candidate_ids,
                            &candidate_scores,
                            &scratch.head_codes,
                            &scratch.head_scales,
                            &scratch.partial_keys,
                            &scratch.group_keys,
                            &scratch.secondary_keys,
                            &scratch.group_done,
                            id_map};
    for (const Tensor* tensor : tensors) {
        if (tensor == nullptr) { continue; }
        if (overlaps(head.qdata, code_bytes, tensor->data, tensor->bytes()) ||
            overlaps(head.scales, scale_bytes, tensor->data, tensor->bytes())) {
            throw std::invalid_argument("linear_topk: weight plane overlaps a live tensor");
        }
    }
}

void require_scratch_nonoverlap(const Tensor& hidden, const Tensor& candidate_ids,
                                const Tensor& candidate_scores, const Tensor* id_map,
                                const detail::LinearTopKWorkspace& scratch) {
    const Tensor* live[]{&hidden, &candidate_ids, &candidate_scores, id_map};
    const Tensor* work[]{&scratch.head_codes,
                            &scratch.head_scales,
                            &scratch.partial_keys, &scratch.group_keys, &scratch.secondary_keys,
                         &scratch.group_done};
    for (const Tensor* lhs : live) {
        if (lhs == nullptr) { continue; }
        for (const Tensor* rhs : work) {
            if (overlaps(*lhs, *rhs)) {
                throw std::invalid_argument("linear_topk: workspace overlaps a live tensor");
            }
        }
    }
}

} // namespace

void validate_topk_io(const Tensor& hidden, const Tensor& ids, const Tensor& scores) {
    validate_io(hidden, ids, scores);
}

void validate_topk_head(const Weight& head, LinearTopKProfile profile, const Tensor* id_map) {
    switch (profile) {
    case LinearTopKProfile::PquantFull:
        validate_pquant_weight(head);
        break;
    }
}

void validate_topk_storage(const Weight& head, const Tensor& hidden, const Tensor& ids,
                           const Tensor& scores, const Tensor* id_map,
                           const LinearTopKWorkspace& scratch) {
    if (id_map &&
        (overlaps(hidden, *id_map) || overlaps(ids, *id_map) || overlaps(scores, *id_map)))
        throw std::invalid_argument("linear_topk: id map overlaps input or output");
    require_scratch_nonoverlap(hidden, ids, scores, id_map, scratch);
    require_no_weight_overlap(head, hidden, ids, scores, id_map, scratch);
}
} // namespace shifter_native::ops::detail
