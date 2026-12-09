#pragma once

#include "shifter/kernels/cuda/linear/pquant/materialize.h"

namespace shifter_native::ops {

struct PackedMoeDecodeWeights {
    PackedRows routed_gate_up, routed_down;
    PackedRows shared_gate, shared_up, shared_down;
    PackedRowEncoding gate_encoding, shared_encoding;
    PackedRowEncoding down_encoding = PackedRowEncoding::SQ5;
};

// One to eight tokens, each with eight routed experts and one shared expert. Routed gate/up and
// down take any packed codec; the shared expert's three banks share one of SQ4, SQ5, SQ6, SQ8. The three
// scratch buffers hold 2 * width floats, 9 * intermediate BF16 values, and
// 9 * intermediate floats, respectively.
cudaError_t project_packed_moe_a16(const PackedMoeDecodeWeights& weights, const void* input,
                                  const int* experts, const float* coefficients, const float* shared_coefficient,
                                  int width, int intermediate, float* gate_input, void* activated,
                                  float* down_input, void* output, cudaStream_t stream, bool dependent, int columns = 1);

// The same projection on INT8 tensor cores, with the A8 prefill activation quantizer: the window's
// tokens that share an expert read its weights once. Scratch: packed_a8_bytes(width, 2 * columns),
// 9 * intermediate BF16 values, and packed_a8_bytes(intermediate, 9 * columns).
cudaError_t project_packed_moe_a8n(const PackedMoeDecodeWeights& weights, const void* input,
                                   const int* experts, const float* coefficients, const float* shared_coefficient,
                                   int width, int intermediate, void* gate_input, void* activated,
                                   void* down_input, void* output, cudaStream_t stream, bool dependent, int columns,
                                   bool prepared = false);
// The INT8 projection's input quantization alone, for a stream that runs beside the router (then pass
// prepared = true above, after the main stream waits for this one).
cudaError_t prepare_packed_moe_a8n(const PackedMoeDecodeWeights& weights, const void* input, void* gate_input,
                                   int width, int columns, cudaStream_t stream);

} // namespace shifter_native::ops
