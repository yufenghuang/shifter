#include "hip/hip_runtime.h"
#pragma once
// Kernels of a pre-norm vision transformer with fused QKV, 2-D rotary positions and a patch merger. Adapted from Basalt
// (MIT, Copyright (c) 2026 Jesús Gulfo), src/vision/vision_kernels.cu at 767b9367605d; the notice is in
// third_party/attribution/basalt-LICENSE. Changed here: runtime widths, byte patches, the exact GELU of the merger.
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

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
void patches_to_float(const std::uint8_t* pixels, float* out, std::size_t count, hipStream_t);
// The patch product with its bias: bytes [n][columns] become FP16 rows at `rows`, the weights are FP16, `out` [n][width] is FP32.
void fused_patches(const std::uint8_t* pixels, __half* rows, const std::uint8_t* weight, const float* bias, float* out, int n, int width,
                   int columns, hipStream_t);
// `bias`: null where the patches have theirs.
void embed_finish(const float* patches, Residual x, const float* bias, const float* table, int side, int width, int n, int gx, int gy, hipStream_t);
void rotary_table(float* table, int n, int gx, float theta, hipStream_t);
void layer_norm(Residual x, const float* w, const float* b, __half* y, int n, int width, float eps, hipStream_t);

// The result [n][columns] of a matrix product before its bias: FP32, or INT32 with the scales of its operands.
struct Product {
    const void* values;
    const float* bias;
    const float* scale = nullptr;       // of the INT8 weight rows, one an output column; null for an FP32 product
    const float* act = nullptr;         // of the INT8 activations, one a row
};
// The fused QKV product, q and k rotated, to head-major FP16 [heads][n][kHeadRow].
void split_qkv(const Product&, const float* rotary, __half* q, __half* k, __half* v, int n, int heads, hipStream_t);
// `tiles` [heads][tile_bytes(n)]: room for V in transposed tiles of 128 keys.
void attention(const __half* q, const __half* k, const __half* v, __half* tiles, __half* out, int n, int heads, hipStream_t);
constexpr std::size_t tile_rows(std::size_t n) { return (n + 127) / 128 * 128; }
constexpr std::size_t tile_bytes(std::size_t n) { return tile_rows(n) * kHeadRow * 2; }
// The same in INT8: codes of q [heads][n][80] with a scale a row, of k and v [heads][tile_rows(n)][80] with one a head.
struct HeadCodes {
    std::int8_t *q, *k, *v;
    float *act, *levels, *peaks, *scales;       // [heads][n]; [heads], of V, from `fused_qkv`; [heads][2]; [heads][4]
    static constexpr std::size_t code_bytes(std::size_t n, std::size_t heads) { return heads * kHeadRow * (n + 2 * tile_rows(n)); }
    static constexpr std::size_t scale_count(std::size_t n, std::size_t heads) { return heads * (n + 7); }
    HeadCodes(std::int8_t* codes, float* at, std::size_t n, std::size_t heads)
        : q(codes), k(q + heads * n * kHeadRow), v(k + heads * tile_rows(n) * kHeadRow), act(at), levels(act + heads * n), peaks(levels + heads),
          scales(peaks + 2 * heads) {}
};
void quantize_heads(const __half* q, const __half* k, const __half* v, const HeadCodes&, int n, int heads, hipStream_t);
void attention_int8(const HeadCodes&, __half* out, int n, int heads, hipStream_t);
void add_product(Residual x, const Product&, int n, int width, hipStream_t);
void store_gelu(const Product&, __half* y, int n, int width, bool exact, hipStream_t);
void store_product(const Product&, __hip_bfloat16* y, int n, int width, hipStream_t);

// INT8 activations of a quantized matrix: each row in the matrix's signed Hadamard basis (blocks of 128, 256 or 512),
// scaled by its largest magnitude. `act` receives code -> value
// of each row, with the basis's norm.
struct Quantized {
    const float* signs;
    std::int8_t* codes;                 // [n][stride]: the width padded to whole blocks of 128 before the rotation
    float* act;                         // [n]
    int stride;
};
void quantize_norm(Residual x, const float* w, const float* b, const Quantized&, int n, float eps, hipStream_t);  // 1152, 128
void quantize_rows(const __half* x, const Quantized&, int n, int width, hipStream_t);          // 1152: 128, 4608: 512, 4304: 256
void quantize_gelu(const Product&, const Quantized&, int n, int width, hipStream_t);           // 4304 tanh and 256, 4608 exact and 512

// Products that finish in one kernel (products.cuh).
struct Fused {
    const void* activation;                 // INT8 codes, or FP16 rows where `scale` is null
    const float* act;
    const std::uint8_t *codes, *states;     // of the weights: INT8 or FP16 and null, or packed SQ4 planes
    const float *scale, *bias;
    int n, rows, stride;
};
// The rows of the QKV weights are ordered by rotated pair: pair p of the 36 * heads * 3 is rows p / 8 * 16 + p % 8 and 8 more.
// `levels` [heads], unless null, receives the scales of V for `quantize_heads`.
void fused_qkv(const Fused&, const float* rotary, __half* q, __half* k, __half* v, float* levels, int heads, hipStream_t);
void fused_add(const Fused&, Residual x, hipStream_t);
void fused_gelu(const Fused&, __half* y, bool exact, hipStream_t);
void fused_store(const Fused&, __hip_bfloat16* y, hipStream_t);

} // namespace shifter_native::vision
