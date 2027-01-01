#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/kernels/hip/linear/swiglu/dispatch.h"
#include <stdexcept>

namespace shifter_native::ops::detail {
void validate_swiglu_geometry(QType type, int rows, int k, bool clamped) {
    if (clamped) {
#if SHIFTER_NATIVE_TARGET_SPARK
        if (type == QType::BF16 && rows == 20480 && k == 4096) return;
        if (type == QType::BF16 && rows == 2048 && k == 4096)
            return;
#endif
        throw std::invalid_argument("linear_swiglu: unsupported clamped geometry");
    }
#if SHIFTER_NATIVE_TARGET_SPARK
    if (type == QType::BF16 && rows == 20480 && k == 4096) return;
    if (type == QType::BF16 && rows == 2048 && k == 4096) return;
#endif
    if (rows == 34816 && k == 5120 &&
        (type == QType::PQ_INT4_G16_A2S2_MSB_BF16 || type == QType::PQ_INT4_G8_INT4_BF16 || type == QType::PQ_INT4_G8_A1S1_BF16 || type == QType::PQ_INT4_G8_INT2_BF16 || type == QType::PQ_INT4_G4_INT2_H512_BF16 || type == QType::PQ_INT8_CHANNEL_BF16))
        return;
    throw std::invalid_argument("linear_swiglu: unsupported weight geometry");
}

void bf16_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out, float limit,
                                 bool clamped, hipStream_t stream) {
#if SHIFTER_NATIVE_TARGET_SPARK
    if (weight.n == 2048 && weight.k == 4096)
        return launch_bf16_swiglu_n2048_k4096(x, weight, out, limit, clamped, stream);
    if (weight.n == 20480 && weight.k == 4096)
        return launch_bf16_swiglu_n20480_k4096(x, weight, out, limit, clamped, stream);
#endif
    throw std::invalid_argument("linear_swiglu: unsupported BF16 geometry");
}

} // namespace shifter_native::ops::detail
