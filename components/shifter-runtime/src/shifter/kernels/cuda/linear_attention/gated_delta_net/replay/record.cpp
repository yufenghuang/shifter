#include "shifter/native/include/shifter_native/ops/gated_delta_net.h"
#include "shifter/kernels/cuda/common/host/operands.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/operands.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/replay/launch.h"
#include <array>
#include <span>

namespace shifter_native::ops {
namespace {
using detail::gated_delta_net::kStateDim;
using detail::gated_delta_net::kMaximumReplayRows;

void validate_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, ConstStateFieldView initial_state,
                            const Tensor& valid_columns, const Tensor& key_record,
                            const Tensor& value_record, const Tensor& gate_record,
                            const Tensor& out, Device device) {
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t width       = q.ne[2];
    const std::int32_t rows        = q.ne[3];
    const bool registered_heads    = (qk_heads == 16 && (value_heads == 48 || value_heads == 32)) ||
                                  (qk_heads == 8 && value_heads == 24);
    if (!registered_heads || width < 1 || width > detail::gated_delta_net::kMaximumReplayColumns || rows <= 0 || rows > kMaximumReplayRows) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }


    common::operand::tensor(q, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "q",
                            device);
    common::operand::tensor(k, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "k",
                            device);
    common::operand::tensor(v, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "v",
                            device);
    common::operand::tensor(g, DType::FP32, {value_heads, width, rows}, 4, kOp, "g", device);
    common::operand::tensor(beta, DType::FP32, {value_heads, width, rows}, 4, kOp, "beta", device);
    if (initial_state.field.layers != 1)
        throw std::invalid_argument("gated_delta_net_replay_record: select one state layer");
    common::operand::state_field(initial_state, DType::FP32, {kStateDim, kStateDim, value_heads},
                                 16, kOp, "initial state", device);
    common::operand::shape(initial_state.records.byte_offsets, {rows, 1, 1, 1}, kOp,
                           "initial state byte offsets");
    if (valid_columns.data != nullptr) {
        common::operand::tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns", device);
    }
    common::operand::tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp,
                            "key record", device);
    common::operand::tensor(value_record, DType::BF16, {kStateDim, value_heads, width, rows}, 2,
                            kOp, "value record", device);
    common::operand::tensor(gate_record, DType::FP32, {2, value_heads, width, rows}, 8, kOp,
                            "gate record", device);
    common::operand::tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out",
                            device);
    detail::gated_delta_net::require_scale(scale, kOp);

    const std::array<const Tensor*, 11> tensors{&q,
                                                &k,
                                                &v,
                                                &g,
                                                &beta,
                                                &valid_columns,
                                                &initial_state.records.byte_offsets,
                                                &key_record,
                                                &value_record,
                                                &gate_record,
                                                &out};
    std::array<common::operand::Blocks, 11> ranges{};
    std::size_t count = 0;
    for (const Tensor* tensor : tensors) {
        if (tensor->data != nullptr) ranges[count++] = common::operand::blocks(*tensor, kOp);
    }
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (common::operand::overlaps(ranges[i], ranges[j]))
                throw std::invalid_argument("gated_delta_net_replay_record: tensors overlap");
}

} // namespace

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   GdnRecurrenceRecords records, Tensor& out,
                                   CudaExecutionView execution, const WindowTreeRows* trees) {
    const auto stream = execution.stream();
    validate_replay_record(q, k, v, g, beta, scale, initial_state, valid_columns, records.key,
                           records.value, records.gate, out, execution.device());
    detail::gated_delta_net::launch_recurrent_record(q, k, v, g, beta, scale, initial_state,
                                                     valid_columns, records.key, records.value,
                                                     records.gate, out, stream, trees);
}

void gated_delta_net_replay_commit_and_record(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
    const Tensor& beta, float scale, StateFieldView state, const Tensor& valid_columns,
    GdnRecurrenceRecords previous, const Tensor& previous_offsets,
    const Tensor& committed_columns,
    GdnRecurrenceRecords records, Tensor& out, CudaExecutionView execution) {
    constexpr const char* op = "gated_delta_net_replay_commit_and_record";
    if (q.ne[1] != 16 || v.ne[1] != 48 || q.ne[2] != 4 || !valid_columns.data)
        throw std::invalid_argument(std::string(op) + ": unsupported verification geometry");
    const auto device = execution.device();
    validate_replay_record(q, k, v, g, beta, scale, state, valid_columns,
                           records.key, records.value, records.gate, out, device);
    common::operand::tensor(previous.key, DType::BF16, {128, 16, 4, q.ne[3]}, 8, op,
                            "previous key", device);
    common::operand::tensor(previous.value, DType::BF16, {128, 48, 4, q.ne[3]}, 2, op,
                            "previous value", device);
    common::operand::tensor(previous.gate, DType::FP32, {2, 48, 4, q.ne[3]}, 8, op,
                            "previous gate", device);
    common::operand::tensor(committed_columns, DType::I32, {q.ne[3]}, 4, op,
                            "committed columns", device);
    common::operand::tensor(previous_offsets, DType::I64, {q.ne[3]}, 8, op,
                            "previous state offsets", device);
    for (const auto* input : {&previous.key, &previous.value, &previous.gate}) {
        for (const auto* output : std::array<const Tensor*, 4>{
                 &records.key, &records.value, &records.gate, &out})
            common::operand::disjoint(common::operand::range(*input, op),
                                      common::operand::range(*output, op), op);
    }
    detail::gated_delta_net::launch_recurrent_commit_and_record(
        q, k, v, g, beta, scale, state, valid_columns, previous.key, previous.value,
        previous.gate, previous_offsets, committed_columns,
        records.key, records.value, records.gate, out,
        execution.stream());
}

} // namespace shifter_native::ops
