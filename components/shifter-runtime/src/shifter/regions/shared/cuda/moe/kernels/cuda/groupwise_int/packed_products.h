#pragma once

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/include/shifter_native/ops/moe.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/device_capabilities.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <utility>

namespace shifter_native::ops {

inline constexpr bool supports_packed_routed_swiglu_a8(int width, int intermediate, int experts, int paths) {
    return width == 2048 && intermediate == 512 && experts == 256 && paths == 8;
}
constexpr int fused_moe_input_columns(int columns) { return 2 * columns; }
constexpr int fused_moe_expert_columns(int columns, int paths) { return (paths + 1) * columns; }

template<class Arena>
auto allocate_fused_moe_gate(Arena& arena, int width, int columns, bool a8) {
    const int inputs = fused_moe_input_columns(columns);
    // Two more columns a token hold the BF16 activation of an SQ9 shared expert.
    if (a8) return arena.alloc_bytes(packed_a8_bytes(width, inputs + 2 * columns));
    return arena.alloc_bytes(std::size_t(width) * inputs * sizeof(float));
}

template<class Arena>
auto allocate_fused_moe_down(Arena& arena, int intermediate, int columns, int paths, bool a8) {
    const int outputs = fused_moe_expert_columns(columns, paths);
    const auto activated = arena.alloc(DType::BF16, {intermediate, outputs});
    return std::pair{activated, a8
        ? arena.alloc_bytes(packed_a8_bytes(intermediate, outputs + 2 * columns))
        : arena.alloc_bytes(std::size_t(intermediate) * outputs * sizeof(float))};
}

struct PackedRoutedSchedule {
    int columns;
    bool direct;
    bool paired_gate_up;
};

PackedRoutedSchedule select_packed_routed_schedule(int tokens, PackedRowEncoding gate, PackedRowEncoding down,
                                                    int gate_tile, int down_tile, const DeviceCapabilities& device);
std::size_t packed_routed_swiglu_workspace(int tokens);

// A companion stream for the split direct down GEMM: the first half's combine runs there beside the second
// half's GEMM instead of after it. The caller owns both events; the call records them and ends with the
// execution stream waiting on the companion.
struct RoutedCombineCompanion {
    CudaExecutionView execution;
    CudaCompletionEvent* half_ready;
    CudaCompletionEvent* half_combined;
};

// A gated per-token addend (a shared expert) folded into the combine with the roundings of a separate pass:
// output = bf16(combined + bf16(values * bf16(gates[token]))). The combine waits on `ready`, which the caller
// records after the producer of values and gates.
struct RoutedAddend {
    const void* values;   // BF16 [hidden, tokens]
    const float* gates;   // FP32 [tokens]
    const CudaCompletionEvent* ready;
};

PackedRoutedSchedule packed_routed_swiglu_a8(const Tensor& input, const PackedRows& gate, PackedRowEncoding gate_format,
                            const PackedRows& down, PackedRowEncoding down_format,
                            const ExpertRoutes& routes, Tensor& output, MemoryArena& workspace,
                            CudaExecutionView execution, void* prepared_input = nullptr,
                            const RoutedCombineCompanion* companion = nullptr,
                            const RoutedAddend* addend = nullptr);

}
