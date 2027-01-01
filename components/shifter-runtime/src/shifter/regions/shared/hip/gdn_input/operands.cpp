#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/regions/shared/hip/gdn_input/operands.h"
#include "shifter/kernels/hip/common/host/operands.h"

#include <initializer_list>
#include <stdexcept>
#include <string>

namespace shifter_native::ops::detail::gdn_input {
namespace {

void require_tensor(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                    std::uintptr_t alignment, const char* label) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != 1 ||
        !t.is_contiguous() || !common::operand::aligned(t.data, alignment))
        throw std::invalid_argument(std::string("GDN input: invalid ") + label);
}

void require_selector(const Tensor& t, std::int32_t batch, const char* label) {
    require_tensor(t, DType::I32, batch, 1, 1, alignof(std::int32_t), label);
}

} // namespace

WeightProfile describe_profile(const ProjectionProfile& weights) {
    if (weights.second) {
        const auto& a = weights.first;
        const auto& b = *weights.second;
        if(quant_library::is_type(a.qtype)&&quant_library::is_type(b.qtype)&&a.n==4096&&b.n==12288&&a.k==5120&&b.k==5120)return {Format::LibraryPair,{5120,6144},a.policy,b.policy};
        if(((a.qtype==QType::PQ_INT4_G8_INT4_BF16 && b.qtype==QType::PQ_INT5_G8_A1S1_BF16) || (a.qtype==QType::PQ_INT4_G8_A1S1_BF16 && b.qtype==QType::PQ_INT5_G8_A1S1_BF16) || (a.qtype==QType::PQ_INT4_G8_INT2_BF16 && (b.qtype==QType::PQ_INT5_G8_INT2_BF16 || b.qtype==QType::PQ_INT5_G8_A1S1_BF16 || b.qtype==QType::PQ_INT5_G16_A2S2_MSB_BF16)) || (a.qtype==QType::PQ_INT8_CHANNEL_BF16 && b.qtype==QType::PQ_INT8_CHANNEL_BF16) || (a.qtype==QType::PQ_INT4_G16_A2S2_MSB_BF16 && b.qtype==QType::PQ_INT5_G16_A2S2_MSB_BF16)) && a.n==4096 && a.k==5120 && b.n==12288 && b.k==5120)
            return {Format::PquantPair,{5120,6144},a.policy,b.policy};
        throw std::invalid_argument("GDN input: unsupported paired weight geometry");
    }
    const auto& w = weights.first;
    if (!valid_linear_policy(w.policy))
        throw std::invalid_argument("GDN input: invalid activation permission");
    if(quant_library::is_type(w.qtype)){
        if(w.n==12288&&w.k==2048)return {Format::Library,{2048,4096},w.policy};
        if(w.n==16384&&w.k==5120)return {Format::Library,{5120,6144},w.policy};
    }
    if(w.n==12288 && w.k==2048 && w.qtype==QType::PQ_INT8_CHANNEL_BF16) return {Format::PquantInt8,{2048,4096},w.policy,LinearPolicy::A16Only,w.signed_h512};
    if (w.n == 16384 && w.k == 5120) {
        if (w.qtype == QType::PQ_INT8_CHANNEL_BF16) return {Format::PquantInt8,{5120,6144},w.policy,LinearPolicy::A16Only,w.signed_h512};
    }
    throw std::invalid_argument("GDN input: unsupported single-parent weight geometry");
}

WeightOperands describe_weights(const ProjectionWeights& weights) {
    const auto profile = describe_profile(projection_profile(weights));
    if (const auto* single = std::get_if<SingleProjectionWeight>(&weights)) {
        return {profile, &single->weight, nullptr};
    }
    const auto& pair = std::get<PairedProjectionWeights>(weights);
    return {profile, &pair.first, &pair.second};
}

void validate_weights(const WeightOperands& weights) {
    switch (weights.format) {
    case Format::LibraryPair: library::validate(*weights.second);[[fallthrough]];
    case Format::Library: library::validate(*weights.first);break;
    case Format::PquantPair:
        validate_pquant_weight(*weights.first);validate_pquant_weight(*weights.second);break;
    case Format::PquantInt8:
        validate_pquant_weight(*weights.first);
        break;
    }
}

void validate_interval(std::int32_t first, std::int32_t last) {
    if (first <= 0 || last < first)
        throw std::invalid_argument("GDN input: invalid positive column interval");
}

void validate_batch_interval(Publication publication, std::int32_t batch, std::int32_t first,
                             std::int32_t last) {
    validate_interval(first, last);
    if (batch < 1 || batch > 8 || (batch > 1 && last > 16) ||
        (publication == Publication::Record && (first < 2 || last > 16)))
        throw std::invalid_argument("GDN convolution: unsupported batch/token interval");
}

Batch validate_convolution(const Tensor& x, const WeightOperands& weights,
                           const Tensor& convolution, const ConstStateFieldView& history,
                           const Tensor& valid_columns, const GdnConvOutputs& outputs,
                           Publication publication, const Tensor& destination) {
    const Batch batch{x.ne[1], x.ne[2]};
    validate_batch_interval(publication, batch.rows, batch.tokens, batch.tokens);
    const auto& g = weights.geometry;
    require_tensor(x, DType::BF16, g.input_rows, batch.tokens, batch.rows, 16, "x");
    require_tensor(convolution, DType::BF16, g.channels(), 4, 1, 16, "convolution weight");
    common::operand::state_field(history, DType::BF16, {g.channels(), 3}, 16, "GDN convolution",
                                 "history", x.device);
    if (history.field.layers != 1 || history.records.byte_offsets.ne[0] != batch.rows)
        throw std::invalid_argument("GDN convolution: source row count differs from batch");
    if (valid_columns.data) require_selector(valid_columns, batch.rows, "valid columns");
    require_tensor(outputs.query, DType::BF16, g.query_rows, batch.tokens, batch.rows, 16, "query");
    require_tensor(outputs.key, DType::BF16, g.key_rows, batch.tokens, batch.rows, 16, "key");
    require_tensor(outputs.value, DType::BF16, g.value_rows, batch.tokens, batch.rows, 16, "value");
    require_tensor(outputs.z, DType::BF16, g.value_rows, batch.tokens, batch.rows, 16, "z");
    if (publication == Publication::Snapshot)
        require_selector(destination, batch.rows, "snapshot bases");
    else if (publication == Publication::Record)
        require_tensor(destination, DType::BF16, g.channels(), batch.tokens, batch.rows, 16,
                       "convolution record");
    return batch;
}

void validate_storage(const WeightOperands& weights, std::span<const Tensor* const> tensors,
                      CudaExecutionView execution, MemorySpan scratch, const Tensor* alias_first,
                      const Tensor* alias_second) {
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const Tensor& t = *tensors[i];
        if (!t.data) continue;
        common::operand::device(t.device, execution.device(), "GDN input", "operand");
        for (std::size_t j = i + 1; j < tensors.size(); ++j) {
            if ((tensors[i] == alias_first && tensors[j] == alias_second) ||
                (tensors[j] == alias_first && tensors[i] == alias_second))
                continue;
            if (tensors[j]->data &&
                common::operand::overlaps(common::operand::blocks(t, "GDN input"),
                                          common::operand::blocks(*tensors[j], "GDN input")))
                throw std::invalid_argument("GDN input: tensor operands overlap");
        }
        if (common::operand::overlaps(
                common::operand::blocks(t, "GDN input"),
                common::operand::range(scratch.data, scratch.bytes, "GDN input")))
            throw std::invalid_argument("GDN input: tensor overlaps call-local scratch");
        for (const Weight* w : {weights.first, weights.second}) {
            if (w && common::operand::overlaps(
                         common::operand::blocks(t, "GDN input"),
                         common::operand::range(w->payload, w->payload_bytes, "GDN input")))
                throw std::invalid_argument("GDN input: tensor overlaps weight storage");
        }
    }
    if (scratch.bytes) {
        common::operand::device(scratch.device, execution.device(), "GDN input", "scratch");
    }
    for (const Weight* w : {weights.first, weights.second}) {
        if (w) common::operand::device(w->device, execution.device(), "GDN input", "weight");
        if (w && common::operand::overlaps(
                     common::operand::range(scratch.data, scratch.bytes, "GDN input"),
                     common::operand::range(w->payload, w->payload_bytes, "GDN input")))
            throw std::invalid_argument("GDN input: scratch overlaps weight storage");
    }
}

} // namespace shifter_native::ops::detail::gdn_input
