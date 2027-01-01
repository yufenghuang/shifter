#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/short_convolution.h"

#include <hip/hip_bf16.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops {
namespace {
using Bf16 = __hip_bfloat16;
constexpr int block_width = 128;

template<bool Dynamic, bool Single, bool Deferred>
__global__ void convolve(const Bf16* input, const Bf16* taps, const Bf16* deltas,
                         Bf16* history, Bf16* output, int channels, int tokens,
                         int width, int heads, float scale, const Bf16* addend, bool add_existing, Bf16* staged_input) {
    const auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= std::int64_t(channels) * tokens) return;
    const int channel = index % channels;
    const int row = index / channels;
    const int head = channel / (channels / heads);
    float sum = 0.f;
    for (int tap = 0; tap < width; ++tap) {
        const int lag = Dynamic ? tap : width - 1 - tap;
        const int source = row - lag;
        const auto* rows = source < 0 ? history : input;
        const int source_row = source < 0 ? source + width - 1 : source;
        const float x = __bfloat162float(rows[std::int64_t(source_row) * channels + channel]);
        float w;
        if constexpr (Dynamic) {
            w = __bfloat162float(taps[std::int64_t(lag) * channels + channel]) +
                __bfloat162float(deltas[(std::int64_t(row) * heads + head) * width + tap]);
        } else {
            w = __bfloat162float(taps[std::int64_t(channel) * width + tap]);
        }
        sum = fmaf(x, w, sum);
    }
    const float convolved = (sum + __bfloat162float(input[index])) * scale;
    float residual = add_existing ? __bfloat162float(output[index]) : 0.f;
    if (addend) residual += __bfloat162float(addend[index]);
    output[index] = __float2bfloat16_rn(residual + convolved);
    if constexpr (Deferred) staged_input[index] = input[index];
    if constexpr (Single) {
        // This thread has finished reading the history for its channel.
        for (int row = 0; row < width - 2; ++row)
            history[std::int64_t(row) * channels + channel] =
                history[std::int64_t(row + 1) * channels + channel];
        history[std::int64_t(width - 2) * channels + channel] = input[channel];
    }
}

// One thread owns all history rows for its channel. Ascending row order keeps
// the source live when the chunk is shorter than the history.
__device__ void advance_channel(const Bf16* input, Bf16* history, int channels, int tokens,
                                int rows, int channel) {
    if (channel >= channels) return;
    for (int row = 0; row < rows; ++row) {
        const int source = row + tokens;
        const auto* buffer = source < rows ? history : input;
        const auto source_row = source < rows ? source : source - rows;
        history[std::int64_t(row) * channels + channel] =
            buffer[std::int64_t(source_row) * channels + channel];
    }
}

__global__ void advance_history(const Bf16* input, Bf16* history, int channels, int tokens,
                                int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    advance_channel(input, history, channels, tokens, rows, channel);
}

__global__ void advance_histories(const ShortConvolutionHistory* histories, int tokens) {
    const auto& state = histories[blockIdx.y];
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    advance_channel(static_cast<const Bf16*>(state.staged_input),
                    static_cast<Bf16*>(state.live_history), state.channels, tokens,
                    state.history_rows, channel);
}

bool tensor_is(const Tensor& tensor, Device device, int x, int y, int z = 1) {
    return tensor.data && tensor.device == device && tensor.dtype == DType::BF16 &&
        tensor.is_contiguous() && tensor.ne[0] == x && tensor.ne[1] == y && tensor.ne[2] == z && tensor.ne[3] == 1;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto first = reinterpret_cast<std::uintptr_t>(a.data);
    const auto second = reinterpret_cast<std::uintptr_t>(b.data);
    return first <= second ? second - first < a.bytes() : first - second < b.bytes();
}
} // namespace

void short_convolution(const Tensor& input, const Tensor& taps, const Tensor* deltas,
                       Tensor& history, Tensor& output, CudaExecutionView execution,
                       const Tensor* addend, bool add_existing, Tensor* staged_input) {
    const auto device = execution.device();
    const int channels = input.ne[0], tokens = input.ne[1];
    const int width = deltas ? taps.ne[1] : taps.ne[0];
    const int heads = deltas ? deltas->ne[1] : 1;
    const auto blocks = (std::int64_t(channels) * tokens + block_width - 1) / block_width;
    if (channels <= 0 || tokens <= 0 || width < 2 || heads <= 0 || channels % heads ||
        blocks > std::numeric_limits<int>::max() ||
        !tensor_is(input, device, channels, tokens) ||
        !tensor_is(output, device, channels, tokens) ||
        !tensor_is(history, device, channels, width - 1) ||
        (deltas && (!tensor_is(taps, device, channels, width) ||
                    !tensor_is(*deltas, device, width, heads, tokens))) ||
        (!deltas && !tensor_is(taps, device, width, channels)) ||
        overlaps(output, input) || overlaps(history, input) || overlaps(history, output) ||
        (addend && (!tensor_is(*addend, device, channels, tokens) ||
                    overlaps(output, *addend) || overlaps(history, *addend))) ||
        overlaps(output, taps) || overlaps(history, taps) ||
        (deltas && (overlaps(output, *deltas) || overlaps(history, *deltas))) ||
        (staged_input && (!tensor_is(*staged_input, device, channels, tokens) ||
                          overlaps(*staged_input, input) || overlaps(*staged_input, output) ||
                          overlaps(*staged_input, history) || overlaps(*staged_input, taps) ||
                          (addend && overlaps(*staged_input, *addend)) ||
                          (deltas && overlaps(*staged_input, *deltas)))))
        throw std::invalid_argument("invalid short convolution operands");

    const auto* x = static_cast<const Bf16*>(input.data);
    const auto* w = static_cast<const Bf16*>(taps.data);
    auto* state = static_cast<Bf16*>(history.data);
    auto* y = static_cast<Bf16*>(output.data);
    const auto stream = execution.stream();
    const float scale = 1.f / std::sqrt(float(width) * (deltas ? 2 : 1) + 1.f);
    const auto* residual = addend ? static_cast<const Bf16*>(addend->data) : nullptr;
    auto* staged = staged_input ? static_cast<Bf16*>(staged_input->data) : nullptr;
    const auto launch = [&]<bool Single, bool Deferred>() {
        if (deltas)
            convolve<true, Single, Deferred><<<blocks, block_width, 0, stream>>>(
                x, w, static_cast<const Bf16*>(deltas->data), state, y, channels, tokens, width,
                heads, scale, residual, add_existing, staged);
        else
            convolve<false, Single, Deferred><<<blocks, block_width, 0, stream>>>(
                x, w, nullptr, state, y, channels, tokens, width, heads, scale, residual, add_existing, staged);
    };
    if (staged) {
        launch.template operator()<false, true>();
    } else if (tokens == 1) {
        launch.template operator()<true, false>();
    } else {
        launch.template operator()<false, false>();
        CUDA_CHECK(hipGetLastError());
        advance_history<<<(std::int64_t(channels) + block_width - 1) / block_width,
                          block_width, 0, stream>>>(x, state, channels, tokens, width - 1);
    }
    CUDA_CHECK(hipGetLastError());
}
void advance_short_convolutions(MemorySpan histories, int count, int max_channels,
                                int accepted_rows, CudaExecutionView execution) {
    if (!histories.data || histories.device != execution.device() || count <= 0 || count > 65535 ||
        max_channels <= 0 || accepted_rows <= 0 ||
        histories.bytes < std::size_t(count) * sizeof(ShortConvolutionHistory))
        throw std::invalid_argument("invalid short convolution commit operands");
    const dim3 grid((std::int64_t(max_channels) + block_width - 1) / block_width, count);
    advance_histories<<<grid, block_width, 0, execution.stream()>>>(
        static_cast<const ShortConvolutionHistory*>(histories.data), accepted_rows);
    CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops
