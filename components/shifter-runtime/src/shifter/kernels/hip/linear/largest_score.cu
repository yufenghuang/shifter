#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/largest_score.h"

#include <cfloat>

namespace shifter_native::ops {
namespace {

constexpr int kThreads = 1024;

// The largest score and the first row that has it, valid in thread 0 of one block of kThreads threads.
struct Best { float value; int row; };

__device__ __forceinline__ Best best_score(const float* logits, int rows) {
    __shared__ float best_value[kThreads / 32];
    __shared__ int best_row[kThreads / 32];
    float value = -FLT_MAX;
    int row = 0x7fffffff;
    for (int i = threadIdx.x; i < rows; i += kThreads) {
        const float v = logits[i];
        if (v > value) { value = v; row = i; }   // ascending i per thread keeps the first index on ties
    }
    for (int offset = 16; offset; offset >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, value, offset);
        const int r = __shfl_down_sync(0xffffffffu, row, offset);
        if (v > value || (v == value && r < row)) { value = v; row = r; }
    }
    if ((threadIdx.x & 31) == 0) { best_value[threadIdx.x / 32] = value; best_row[threadIdx.x / 32] = row; }
    __syncthreads();
    if (threadIdx.x < 32) {
        value = threadIdx.x < kThreads / 32 ? best_value[threadIdx.x] : -FLT_MAX;
        row = threadIdx.x < kThreads / 32 ? best_row[threadIdx.x] : 0x7fffffff;
        for (int offset = 16; offset; offset >>= 1) {
            const float v = __shfl_down_sync(0xffffffffu, value, offset);
            const int r = __shfl_down_sync(0xffffffffu, row, offset);
            if (v > value || (v == value && r < row)) { value = v; row = r; }
        }
    }
    return {value, row};
}

__global__ void best_score_kernel(const float* logits, int rows, Best* out) {
    const Best best = best_score(logits, rows);
    if (threadIdx.x == 0) *out = best;
}

}  // namespace

hipError_t largest_score(const float* logits, int rows, void* out, hipStream_t stream) {
    best_score_kernel<<<1, kThreads, 0, stream>>>(logits, rows, static_cast<Best*>(out));
    return hipGetLastError();
}

}  // namespace shifter_native::ops
