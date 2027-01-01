#include "shifter/kernels/hip/rope/kernels/axial64.cuh"
#include "shifter/recipes/types/hip/native/core/device.h"

namespace shifter_native::ops::detail {
void launch_normalized_axial64(AxialRope64Arguments a, hipStream_t stream) {
    launch_axial_rope64<true, 8>(a, stream);
    CUDA_CHECK(hipGetLastError());
}
} // namespace shifter_native::ops::detail
