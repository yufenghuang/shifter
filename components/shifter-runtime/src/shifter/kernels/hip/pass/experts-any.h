#pragma once
// The launches of experts-any.hip: gate/up and down projections of routed or shared experts in any packed format, and dense rows in any format.
#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include <cstdint>

namespace shifter_native::ops::pass::any {

struct Rows {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* groups = nullptr;       // group states, SQ4 to SQ6
    const void* scales = nullptr;               // BF16, one a row
};
// Routed experts: device tables of 256 addresses each; a gate/up matrix is 512 gate rows, then 512 up rows. A shared expert: no tables, and
// its gate and up rows, or its down rows, in `one`.
struct Banks {
    const std::uint8_t* const* codes = nullptr;
    const std::uint8_t* const* groups = nullptr;
    const void* const* scales = nullptr;
    Rows one[2];
    bool tiled = false;                         // PackedRows::tile_columns == 128
};

// Up to four matrices behind the same activations, untiled; the rows of each a multiple of sixteen. Unused ones have no rows and come last.
inline constexpr int kDense = 4;
struct Dense {
    Rows bank[kDense];
    int rows[kDense] = {};
    void* output[kDense] = {};                  // BF16 [token][stride]
    int stride[kDense] = {};
};

bool supports(PackedRowEncoding code);
int emit_prepare(hipStream_t stream, const void* input, const std::int8_t* signs, std::int8_t* codes, float* scales, int rows);
int emit_rotate(hipStream_t stream, void* products, const std::int8_t* signs, int count);
int emit_gate_up(hipStream_t stream, PackedRowEncoding code, const std::int8_t* codes, const float* scales, const Banks& banks,
                 const std::int8_t* first, const std::int8_t* second, const int* sorted, const int* offsets, void* products, int routes);
// output = activations [tokens][2,048] in INT8 with their scales (emit_prepare), SQ4 to SQ6 and SQ8 rows.
int emit_dense(hipStream_t stream, PackedRowEncoding code, const std::int8_t* codes, const float* scales, const Dense& weights, int tokens);
// SQ9 or BF16 rows of 512, 2,048 or 4,096 columns times BF16 activations, of up to sixteen tokens. SQ9 rows take emit_rotate_rows' output.
int emit_float_dense(hipStream_t stream, PackedRowEncoding code, const void* activations, int columns, const Dense& weights, int tokens);
int emit_rotate_rows(hipStream_t stream, const void* input, const std::int8_t* signs, void* rotated, int columns, int rows);
int emit_down(hipStream_t stream, PackedRowEncoding code, const void* products, const Banks& banks, const std::int8_t* first,
              const std::int8_t* second, const int* sorted, const int* offsets, void* output, int routes);

} // namespace shifter_native::ops::pass::any
