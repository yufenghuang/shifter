#pragma once
// Kernels of a pre-norm vision transformer with fused QKV, 2-D rotary positions and a patch merger. Adapted from Basalt
// (MIT, Copyright (c) 2026 Jesús Gulfo), src/vision/vision_kernels.cu at 767b9367605d; the notice is in
// third_party/attribution/basalt-LICENSE. Changed here: runtime widths, byte patches, the exact GELU of the merger.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shifter_native::vision {

inline constexpr int kHead = 72, kHeadRow = 80;     // head width, and its row padded to whole 16-wide MMA steps

// The residual rows [n][width]: FP32, or FP16 beside INT8 arithmetic, whose rounding is far coarser.
struct Residual {
    void* rows;
    bool half;
};

// Patches are rows in merge order: the four patches of a merged cell follow each other. gx, gy: the grid in patches.
void patches_to_float(const std::uint8_t* pixels, float* out, std::size_t count, cudaStream_t);
void embed_finish(const float* patches, Residual x, const float* bias, const float* table, int side, int width, int n, int gx, int gy, cudaStream_t);
void rotary_table(float* table, int n, int gx, float theta, cudaStream_t);
void layer_norm(Residual x, const float* w, const float* b, __half* y, int n, int width, float eps, cudaStream_t);

// The result [n][columns] of a matrix product before its bias: FP32, or INT32 with the scales of its operands.
struct Product {
    const void* values;
    const float* bias;
    const float* scale = nullptr;       // of the INT8 weight rows, one an output column; null for an FP32 product
    const float* act = nullptr;         // of the INT8 activations, one a row
};
// The fused QKV product, q and k rotated, to head-major FP16 [heads][n][kHeadRow].
void split_qkv(const Product&, const float* rotary, __half* q, __half* k, __half* v, int n, int heads, cudaStream_t);
void attention(const __half* q, const __half* k, const __half* v, __half* out, int n, int heads, cudaStream_t);
// The same in INT8: q as codes [heads][n][kCodeRow] with a scale a row [heads][n]; k and v packed by tiles of 64 keys
// [heads][key_bytes(n)] and [heads][value_bytes(n)] with a scale a head.
inline constexpr int kCodeRow = 96;     // a head's row padded to whole 32-wide INT8 steps
struct HeadCodes {
    const std::int8_t* codes;
    const float* scale;
};
void quantize_queries(const __half* rows, std::int8_t* codes, float* scale, int n, int heads, cudaStream_t);
void quantize_keys(const __half* rows, std::int8_t* codes, float* scale, int n, int heads, cudaStream_t);
constexpr std::size_t key_bytes(std::size_t n) { return (n + 63) / 64 * 64 * kCodeRow; }
constexpr std::size_t value_bytes(std::size_t n) { return (n + 63) / 64 * 64 * kHead; }
void quantize_values(const __half* rows, std::int8_t* codes, const float* scale, int n, int heads, cudaStream_t);
void attention_int8(const HeadCodes& q, const HeadCodes& k, const HeadCodes& v, __half* out, int n, int heads, cudaStream_t);
void add_product(Residual x, const Product&, int n, int width, cudaStream_t);
void store_gelu(const Product&, __half* y, int n, int width, bool exact, cudaStream_t);
void store_product(const Product&, __nv_bfloat16* y, int n, int width, cudaStream_t);

// INT8 activations of a quantized matrix: each row in the matrix's signed Hadamard basis (blocks of 128, 256 or 512),
// scaled by its largest magnitude. `act` receives code -> value
// of each row, with the basis's norm.
struct Quantized {
    const float* signs;
    std::int8_t* codes;                 // [n][stride]: the width padded to whole blocks of 128 before the rotation
    float* act;                         // [n]
    int stride;
};
void quantize_norm(Residual x, const float* w, const float* b, const Quantized&, int n, float eps, cudaStream_t);  // 1152, 128
void quantize_rows(const __half* x, const Quantized&, int n, int width, cudaStream_t);          // 1152: 128, 4608: 512, 4304: 256
void quantize_gelu(const Product&, const Quantized&, int n, int width, cudaStream_t);           // 4304 tanh and 256, 4608 exact and 512

// Products of the language models' packed A8 tile (kernels/cuda/linear/pquant/fused_a8.cuh) that finish in one kernel.
struct Fused {
    const std::int8_t* activation;
    const float* act;
    const std::uint8_t *codes, *states;     // of the weights: INT8 and null, or packed SQ4 planes
    const float *scale, *bias;
    int n, rows, stride;
};
// The rows of the QKV weights are ordered by rotated pair: pair p of the 36 * heads * 3 is rows p / 8 * 16 + p % 8 and 8 more.
// `levels` [heads], unless null, receives the scales of V for `quantize_values`.
void fused_qkv(const Fused&, const float* rotary, __half* q, __half* k, __half* v, float* levels, int heads, cudaStream_t);
void fused_add(const Fused&, Residual x, cudaStream_t);
void fused_gelu(const Fused&, __half* y, bool exact, cudaStream_t);
void fused_store(const Fused&, __nv_bfloat16* y, cudaStream_t);

} // namespace shifter_native::vision
