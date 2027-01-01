#pragma once
// One vision tower on one AMD GPU, independent of any language model's program: its own stream, weights and scratch,
// charged to the budget it is opened with.
#include "shifter/recipes/types/hip/native/core/allocation_budget.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace shifter_native::vision {

struct EncoderShape {
    int layers = 0, width = 0, heads = 0, hidden = 0, patch = 0, merge = 0, table = 0, output = 0;
    // Projection families that run in FP16 in every block, whatever the arithmetic of the others: attn_qkv, attn_out, ffn_up,
    // ffn_down, merger.
    std::set<std::string> exact;
    bool int8_scores = true;            // attention of large images in INT8 (queries, keys, weights, values), beside INT8 matrices
    float eps = 1e-6f, theta = 10000.0f;
};

// How the matrices of the blocks and the merger are multiplied. The patch embedding has FP16 operands and FP32 sums, in Int8Blas FP32.
// Float: FP16 operands and FP32 sums. Int8 and Packed: the arithmetic of SQ8 as in the language models, one dynamic scale an
// activation row and the whole sum in INT32, on INT8 codes or on the SQ4 planes as stored. All three run in the tile of
// products.cuh. Int8Blas: the same arithmetic in hipBLAS, a baseline for measurements.
enum class Arithmetic { Float, Int8, Packed, Int8Blas };

class Encoder {
public:
    // Weights of `shape`, and scratch for images of up to `patches` patches.
    static std::size_t weight_bytes(const EncoderShape&, Arithmetic);
    static std::size_t scratch_bytes(const EncoderShape&, Arithmetic, int patches);

    Encoder(const EncoderShape&, Arithmetic, int device, int patches, std::shared_ptr<AllocationBudget>);
    ~Encoder();

    // Weights by their names in the projector file: FP32 patch slices, norms, biases and the position table; FP16 matrices.
    // For INT8 products a matrix M is `M` (codes in its signed Hadamard basis), `M.scale` (FP32, a row) and `M.signs` (FP32, a
    // column); packed, `M` holds the 4-bit bases and `M.states` the states. Rows of all three are padded to a multiple of 128
    // columns, those of `ffn_down` before their rotation in blocks of 256.
    // The INT8 rows of a QKV matrix come in the order of `fused_qkv` (kernels.h); FP16 ones are put into it here.
    void load(const std::string& name, const void* data, std::size_t bytes);
    // Every weight has been loaded; wait for the uploads.
    void finish_loading();

    // One image: bytes [rows * columns][3 * patch * patch] in merge order. Writes BF16 [rows * columns / merge^2][output].
    void encode(const std::uint8_t* pixels, int rows, int columns, std::uint16_t* out);

    // For tests: also copy FP32 [n][width] after the patch embedding (layer -1) or a block.
    void tap(int layer, float* out) { tap_layer_ = layer; tap_ = out; }

    [[nodiscard]] double device_seconds() const noexcept { return seconds_; }   // of the last image
    // Seconds by step of the last image; collected only after profile(true), which synchronizes after every step.
    const std::map<std::string, double>& costs() const noexcept { return costs_; }
    void profile(bool on) noexcept { profiling_ = on; }
    [[nodiscard]] int patches() const noexcept { return patches_; }
    [[nodiscard]] std::size_t bytes() const noexcept;

private:
    struct Memory;
    EncoderShape shape_;
    Arithmetic arithmetic_;
    int device_, patches_, tap_layer_ = -2;
    float* tap_ = nullptr;
    double seconds_ = 0;
    std::map<std::string, double> costs_;
    bool profiling_ = false;
    std::unique_ptr<Memory> memory_;
};

} // namespace shifter_native::vision
