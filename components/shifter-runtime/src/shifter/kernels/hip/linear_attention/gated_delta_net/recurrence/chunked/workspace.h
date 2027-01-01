#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/layout.h"
#include "shifter/kernels/hip/common/numeric/math.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/operands.h"
#include <hip/hip_bf16.h>

namespace shifter_native::ops::detail::gated_delta_net::chunked {
inline constexpr int kChunkSize = 16;
inline constexpr float kNormEps = 1.0e-6F;

// Ported from NInfer's RTX 5090 chunk path: Q/K packets and Gram products are formed once per Q/K
// head; solve/mqk use the TF32 A-fragment layout (control_fragment_index).
// Q/K are independent of value-head gates. One packet is shared by the entire Q/K group.
struct alignas(256) QkChunk {
    __hip_bfloat16 q[kChunkSize * kStateDim];
    __hip_bfloat16 k[kChunkSize * kStateDim];
};

struct alignas(256) ControlChunk {
    // With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i-G_j) dot(K_i,K_j), j<i:
    // solve = (I+L)^-1 diag(beta), mqk_ij = exp(G_i-G_j) dot(Q_i,K_j), j<=i.
    float solve[kChunkSize * kChunkSize];
    float mqk[kChunkSize * kChunkSize];
    float prefix[kChunkSize]; // exp(G_i)
    float suffix[kChunkSize];       // exp(G_last-G_i) times the packet's key normalization factor
    float key_prefix[kChunkSize];   // exp(G_i) times the remaining key normalization factor
    float query_prefix[kChunkSize]; // exp(G_i) times the remaining query normalization factor
};

static_assert(kChunkSize == 16);
static_assert(sizeof(QkChunk) == 8192);
static_assert(sizeof(ControlChunk) == 2304);

__host__ __device__ inline int chunk_count(int tokens) {
    return common::div_up(tokens, kChunkSize);
}

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kStateDim + (col ^ (row * 8));
}

__host__ __device__ constexpr int square_index(int row, int col) {
    return row * kChunkSize + (col ^ (((row >> 1) & 3) * 4));
}

struct WorkspaceLayout {
    TensorRegion qk;
    TensorRegion control;
    std::size_t total_bytes;
};

inline WorkspaceLayout workspace_layout(int qk_heads, int value_heads, int tokens) {
    LayoutBuilder builder;
    const int chunks = chunk_count(tokens);
    WorkspaceLayout layout;
    layout.qk =
        builder.add_tensor(DType::U8, {int(sizeof(QkChunk)), chunks, qk_heads}, 256, "gdn.qk");
    layout.control = builder.add_tensor(DType::U8, {int(sizeof(ControlChunk)), chunks, value_heads},
                                        256, "gdn.control");
    layout.total_bytes = builder.finish(256, "GDN chunk workspace");
    return layout;
}

} // namespace shifter_native::ops::detail::gated_delta_net::chunked
