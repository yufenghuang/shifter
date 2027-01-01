#pragma once

#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/kernels/cuda/linear/pquant/materialize.h"

namespace shifter_native::ops {

struct PackedMoeDecodeWeights {
    PackedRows routed_gate_up, routed_down;
    PackedRows shared_gate, shared_up, shared_down;
    PackedRowEncoding gate_encoding, shared_encoding;
    PackedRowEncoding down_encoding = PackedRowEncoding::SQ5;
};

// One to eight tokens, each with eight routed experts and one shared expert. Routed gate/up and
// down take any packed codec; the shared expert's three banks share one of SQ4, SQ5, SQ6, SQ8, SQ9.
// BF16 shared banks have only the INT8 projection below. The three
// scratch buffers hold 2 * width floats, 9 * intermediate BF16 values, and
// 9 * intermediate floats per token, respectively. When a route mask is supplied,
// provide one mask per token and a [tokens][9][width] result buffer.
cudaError_t project_packed_moe_a16(const PackedMoeDecodeWeights& weights, const void* input,
                                  const int* experts, const float* coefficients, const float* shared_coefficient,
                                  int width, int intermediate, float* gate_input, void* activated,
                                  float* down_input, void* output, cudaStream_t stream, bool dependent, int columns = 1,
                                  const unsigned* cpu_route_mask = nullptr, float* gpu_routes = nullptr);
cudaError_t project_packed_moe_a16(const PackedMoeDecodeWeights& weights, const void* input,
                                  const int* experts, const float* coefficients, const float* shared_coefficient,
                                  int width, int intermediate, float* gate_input, void* activated,
                                  float* down_input, void* output, cudaStream_t stream, bool dependent, int columns,
                                  const unsigned* cpu_route_mask, float* gpu_routes, unsigned unweighted_worker_routes,
                                  unsigned* worker_gate_done = nullptr);

// Join unweighted CPU misses with the weighted GPU contributions in route order.
cudaError_t join_packed_moe_a16(const float* gpu_routes, const float* cpu_output, const unsigned* cpu_mask,
                               const float* coefficients, int width, void* output, cudaStream_t stream, int columns = 1,
                               bool worker_sum = false, const unsigned* ready = nullptr,
                               const unsigned* done = nullptr);

// The same projection on INT8 tensor cores, with the A8 prefill activation quantizer: the window's
// tokens that share an expert read its weights once. An SQ9 or BF16 shared expert takes BF16 activations
// and floating-point tensor cores. Scratch: packed_a8_bytes(width, 4 * columns), 9 * intermediate BF16 values, and
// packed_a8_bytes(intermediate, 11 * columns).
// `local_routes`: 9 * width FP32 values a column, the weighted output of each route. With `worker_routes` they are the result;
// otherwise they are summed into `output`.
// `handover`: kMoeHandoverBytes of zeros (8-byte aligned), or nullptr. A dependent launch of at most eight columns prepares the down
// input from them while gate/up still runs, and leaves zeros. Launches that share them must not overlap.
inline constexpr std::size_t kMoeHandoverBytes = 8 * 9 * 512 * 2;
cudaError_t project_packed_moe_a8n(const PackedMoeDecodeWeights& weights, const void* input,
                                   const int* experts, const float* coefficients, const float* shared_coefficient,
                                   int width, int intermediate, void* gate_input, void* activated,
                                   void* down_input, void* output, cudaStream_t stream, bool dependent, int columns,
                                   bool prepared, const unsigned* worker_routes, float* local_routes, void* handover = nullptr);
// Where the quantized input goes, for a router launch that prepares it in blocks of its own (then prepared = true above).
struct PackedMoeGateInput {
    const std::int8_t *routed_signs = nullptr, *shared_signs = nullptr;
    ::shifter_native::ops::detail::PquantA8Workspace output{};
    int columns = 0;                   // 0: nothing to prepare
    bool shared_float = false;
};
PackedMoeGateInput packed_moe_gate_input(const PackedMoeDecodeWeights& weights, void* gate_input, int width, int columns);
// The INT8 projection's input quantization alone, for a stream that runs beside the router (then pass
// prepared = true above, after the main stream waits for this one).
cudaError_t prepare_packed_moe_a8n(const PackedMoeDecodeWeights& weights, const void* input, void* gate_input,
                                   int width, int columns, cudaStream_t stream);

} // namespace shifter_native::ops
