#include "shifter/kernels/hip/linear/projection/bf16/bf16_dispatch.h"
#include "shifter/kernels/hip/linear/projection/bf16/bf16_shapes.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/native/hip_include/shifter_native/ops/bf16_matrix_product.h"
#include <array>
#include "shifter_quant/hip/blas_gemm.h"
#include <stdexcept>
#include <map>

namespace shifter_native::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
#if SHIFTER_NATIVE_TARGET_SPARK
    ShapeEntry{8192, 1024, select_bf16_n8192_k1024},
    ShapeEntry{1024, 4096, select_bf16_n1024_k4096},
    ShapeEntry{4096, 4096, select_bf16_n4096_k4096},
    ShapeEntry{20480, 4096, select_bf16_n20480_k4096},
    ShapeEntry{4096, 10240, select_bf16_n4096_k10240},
    ShapeEntry{1024, 1024, select_bf16_n1024_k1024},
    ShapeEntry{3072, 1024, select_bf16_n3072_k1024},
    ShapeEntry{1024, 1176, select_bf16_n1024_k1176},
    ShapeEntry{4096, 8192, select_bf16_n4096_k8192},
    ShapeEntry{16384, 1536, select_bf16_n16384_k1536},
    ShapeEntry{20480, 1536, select_bf16_n20480_k1536},
    ShapeEntry{1152, 2560, select_bf16_n1152_k2560},
    ShapeEntry{7296, 2560, select_bf16_n7296_k2560},
    ShapeEntry{640, 2560, select_bf16_n640_k2560},
    ShapeEntry{2560, 320, select_bf16_n2560_k320},
    ShapeEntry{77440, 4096, select_bf16_n77440_k4096},
    ShapeEntry{4096, 1024, select_bf16_n4096_k1024},
    ShapeEntry{2048, 4096, select_bf16_n2048_k4096},
    ShapeEntry{4096, 128, select_bf16_n4096_k128},
    ShapeEntry{288, 4096, select_bf16_n288_k4096},
    ShapeEntry{2560, 3072, select_bf16_n2560_k3072},
    ShapeEntry{124160, 2560, select_bf16_n124160_k2560},
#endif
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{48, 2560, select_bf16_n48_k2560},
    ShapeEntry{96, 2560, select_bf16_n96_k2560},
    ShapeEntry{1664, 2560, select_bf16_n1664_k2560},
    ShapeEntry{324, 10240, select_bf16_n324_k10240},
    ShapeEntry{320, 10240, select_bf16_n320_k10240},
    ShapeEntry{10240, 320, select_bf16_n10240_k320},
    ShapeEntry{12800, 2560, select_bf16_n12800_k2560},
    ShapeEntry{248320, 2560, select_bf16_n248320_k2560},
    ShapeEntry{13952, 2560, select_bf16_n13952_k2560},
    ShapeEntry{2560, 6144, select_bf16_n2560_k6144},
    ShapeEntry{2560, 2560, select_bf16_n2560_k2560},
    ShapeEntry{1152, 1536, select_bf16_n1152_k1536},
    ShapeEntry{3456, 1152, select_bf16_n3456_k1152},
    ShapeEntry{1152, 1152, select_bf16_n1152_k1152},
    ShapeEntry{4304, 1152, select_bf16_n4304_k1152},
    ShapeEntry{1152, 4304, select_bf16_n1152_k4304},
    ShapeEntry{4608, 4608, select_bf16_n4608_k4608},
    ShapeEntry{2560, 4608, select_bf16_n2560_k4608},
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
};
void check_blas(hipblasStatus_t status) {
    if(status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error(hipblasStatusToString(status));
}

// Handles retain the device selected when they were created. The execution
// context has already bound the current CUDA device before submitting work.
void launch_bf16_gemm(const void* weights, const Tensor& input, Tensor& output,
                      int n, int k, hipStream_t stream) {
    struct Handle {
        hipblasHandle_t value{};
        Handle() { check_blas(hipblasCreate(&value)); }
        ~Handle() { hipblasDestroy(value); }
    };
    thread_local std::map<int, Handle> handles;
    auto& handle = handles.try_emplace(input.device.index()).first->second;
    check_blas(hipblasSetStream(handle.value, stream));
    const auto output_type = output.dtype == DType::FP32 ? HIP_R_32F : HIP_R_16BF;
    check_blas(packed_blas::bf16_gemm(handle.value, weights, input.data, output.data,
                                     output_type, n, k, input.ne[1], n));
}

void dense_bf16_head(const Tensor& x, const Weight& weight, Tensor& out, hipStream_t stream) {
    launch_bf16_gemm(weight.qdata, x, out, weight.n, weight.k, stream);
}

} // namespace

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    if (n == 248320 && k == 5120) return dense_bf16_head;
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    throw std::invalid_argument("bf16 linear: unsupported shape");
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   hipStream_t stream) {
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace shifter_native::ops::detail


namespace shifter_native::ops {

void bf16_matrix_product(const Tensor& weight, const Tensor& input, Tensor& output,
                         CudaExecutionView execution) {
    const auto device = execution.device();
    const auto matrix = [&](const Tensor& t) {
        return t.data && t.device == device && t.is_contiguous() && t.ne[0] > 0 &&
            t.ne[1] > 0 && t.ne[2] == 1 && t.ne[3] == 1;
    };
    const auto overlaps_output = [&](const Tensor& source) {
        const auto a = reinterpret_cast<std::uintptr_t>(source.data);
        const auto b = reinterpret_cast<std::uintptr_t>(output.data);
        return a <= b ? b - a < source.bytes() : a - b < output.bytes();
    };
    if (!matrix(weight) || !matrix(input) || !matrix(output) ||
        weight.dtype != DType::BF16 || input.dtype != DType::BF16 ||
        (output.dtype != DType::FP32 && output.dtype != DType::BF16) ||
        weight.ne[0] != input.ne[0] || weight.ne[1] != output.ne[0] ||
        input.ne[1] != output.ne[1] || overlaps_output(weight) || overlaps_output(input))
        throw std::invalid_argument("invalid BF16 matrix product operands");

    detail::launch_bf16_gemm(weight.data, input, output, weight.ne[1], weight.ne[0],
                             execution.stream());
}

} // namespace shifter_native::ops
