#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/embedding.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/kernels/hip/common/numeric/math.h"
#include "shifter/kernels/hip/embedding/kernel.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace shifter_native::ops {
namespace {
namespace kernels = detail::embedding;

void require_ids_shape(const Tensor& ids) {
    if (ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
        throw std::invalid_argument("embedding: ids must have shape [T]");
    }
}

void require_out_shape(const Tensor& ids, const Tensor& out) {
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("embedding: out must have shape [d,T]");
    }
    if (out.ne[1] != ids.ne[0]) {
        throw std::invalid_argument("embedding: out T dimension must match ids");
    }
}

void require_weight_2d(const Weight& table) {
    if (table.ndim != 2) { throw std::invalid_argument("embedding: table must be 2-D [vocab,d]"); }
    if (table.shape[0] <= 0 || table.shape[1] <= 0) {
        throw std::invalid_argument("embedding: table shape must be positive");
    }
}

void require_dense_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::Contiguous) {
        throw std::invalid_argument("embedding: BF16 table must be Contiguous");
    }
    require_weight_2d(table);
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: dense table d must match out.ne[0]");
    }
    if (table.qhigh != nullptr || table.high_plane_bytes != 0) {
        throw std::invalid_argument("embedding: dense table high plane must be null");
    }
    const std::uint64_t expected = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]),
                               static_cast<std::uint64_t>(table.shape[1]), "embedding"),
        2, "embedding");
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: dense payload is too small");
    }
}

bool is_empty_T(const Tensor& ids, const Tensor& out) { return ids.ne[0] == 0 || out.ne[1] == 0; }

void require_non_empty_tensors(const Tensor& ids, const Tensor& out) {
    if (!ids.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("embedding: ids/out must be contiguous");
    }
    if (ids.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("embedding: ids/out data must be non-null");
    }
}

using EmbeddingLaunch = void (*)(const Tensor&, const Weight&, Tensor&, hipStream_t);

constexpr int kBlock = 128;

int linear_grid(std::int64_t count) {
    return static_cast<int>(std::max<std::int64_t>(1, common::div_up(count, std::int64_t{kBlock})));
}

void launch_bf16_scalar(const Tensor& ids, const Weight& table, Tensor& out, hipStream_t stream) {
    kernels::embed_gather_dense_kernel<<<linear_grid(out.numel()), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const __hip_bfloat16*>(table.qdata),
        static_cast<__hip_bfloat16*>(out.data), out.ne[0], ids.ne[0]);
}

#if SHIFTER_NATIVE_TARGET_SPARK
void launch_bf16_d2560(const Tensor& ids, const Weight& table, Tensor& out, hipStream_t stream) {
    kernels::embed_gather_bf16_d2560_kernel<5, 64><<<ids.ne[0] * 5, 64, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const uint4*>(table.qdata),
        static_cast<uint4*>(out.data));
}
#endif

EmbeddingLaunch select_bf16(const Weight& table, const Tensor& out) {
#if SHIFTER_NATIVE_TARGET_SPARK
    if (out.ne[0] == 2560 && common::operand::aligned(table.qdata, 16) &&
        common::operand::aligned(out.data, 16))
        return launch_bf16_d2560;
#endif
    return launch_bf16_scalar;
}

} // namespace

void embedding(const Tensor& ids, const Weight& table, Tensor& out, CudaExecutionView execution) {
    if (ids.device != execution.device() || table.device != execution.device() ||
        out.device != execution.device()) {
        throw std::invalid_argument("embedding: operands must belong to the execution device");
    }
    const auto stream = execution.stream();
    if (ids.dtype != DType::I32) { throw std::invalid_argument("embedding: ids must be I32"); }
    if (out.dtype != DType::BF16) { throw std::invalid_argument("embedding: out must be BF16"); }

    (void)common::operand::numel(ids, "embedding");
    (void)common::operand::numel(out, "embedding");
    require_ids_shape(ids);
    require_out_shape(ids, out);

    if(table.qtype==QType::PQ_INT8_CHANNEL_BF16) {
        require_weight_2d(table);
        if(is_empty_T(ids,out))return;
        require_non_empty_tensors(ids,out);
        return detail::pquant_embedding(ids,table,out,stream);
    }
    switch (table.qtype) {
    case QType::BF16: {
        require_dense_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        if (table.qdata == nullptr) {
            throw std::invalid_argument("embedding: dense table data must be non-null");
        }
        select_bf16(table, out)(ids, table, out, stream);
    } break;
    default:
        throw std::invalid_argument("embedding: unsupported table qtype");
    }
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops
