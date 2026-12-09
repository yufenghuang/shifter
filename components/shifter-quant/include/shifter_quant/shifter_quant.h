/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SHIFTER_QUANT_H
#define SHIFTER_QUANT_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(SHIFTER_QUANT_SHARED)
#ifdef SHIFTER_QUANT_BUILDING
#define SHQ_API __declspec(dllexport)
#else
#define SHQ_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define SHQ_API __attribute__((visibility("default")))
#else
#define SHQ_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SHQ_ABI_VERSION 3u
#define SHQ_VERSION "0.2.0"

typedef enum shq_status {
    SHQ_OK = 0,
    SHQ_INVALID_ARGUMENT = 1,
    SHQ_UNSUPPORTED = 2,
    SHQ_BUFFER_TOO_SMALL = 3,
    SHQ_OUT_OF_RANGE = 4,
    SHQ_SIZE_OVERFLOW = 5,
    SHQ_NONFINITE = 6,
    SHQ_OUT_OF_MEMORY = 7
} shq_status;

/* Immutable library codec selectors; inspect numerical parameters with shq_get_format. */
typedef uint64_t shq_codec;
enum shq_named_codec {
    SHQ_SHI4_G8_V1 = 1,
    SHQ_SQ4_G8_A1S1_V1 = 2,
    SHQ_SQ5_G8_A1S1_V1 = 3,
    SHQ_SQ6_G8_A1S1_V1 = 4,
    SHQ_SQ4_G16_A2S2_MSB_V1 = 5,
    SHQ_SQ5_G16_A2S2_MSB_V1 = 6,
    SHQ_SHI2_G4_INT2_V1 = 7,
    SHQ_SHI3_G2_INT1_V1 = 8,
    SHQ_SHI4_G4_INT2_V1 = 9,
    SHQ_SHI5_G4_INT2_V1 = 10,
    SHQ_SHI6_G4_INT2_V1 = 11,
    SHQ_INT8_CHANNEL_V1 = 12
};

typedef struct shq_codec_info {
    size_t struct_size; /* Initialize to sizeof(shq_codec_info). */
    const char *name;   /* Static storage; never free. */
    uint32_t base_bits;
    uint32_t group_size;
    uint32_t group_bits;
    uint32_t group_signed;
    uint32_t block_elements;
    uint32_t block_bytes;
    uint32_t append_bits;
    uint32_t shift_bits;
    uint32_t drop_lsb_bits;
    uint32_t saturate;
    int32_t clamp_min;
    int32_t clamp_max;
} shq_codec_info;

/* Immutable parameterized codec. Base widths 2..6, power-of-two groups 1..4096,
 * append widths 0..4 and shift-selector widths 0..3 are supported. Signed shared
 * corrections require shift_bits==0. Reconstruction must fit INT8 after the
 * declared fixed low-bit reduction and optional saturation.
 */
typedef struct shq_format {
    size_t struct_size;
    uint32_t base_bits;
    uint32_t group_size;
    uint32_t append_bits;
    uint32_t shift_bits;
    uint32_t group_signed;
    uint32_t drop_lsb_bits;
    uint32_t saturate;
    int32_t clamp_min;
    int32_t clamp_max;
} shq_format;
#define SHQ_AUTO_DROP UINT32_MAX
SHQ_API shq_status shq_make_codec(const shq_format *format, shq_codec *codec);
SHQ_API shq_status shq_get_format(shq_codec codec, shq_format *format);

typedef enum shq_direction { SHQ_FORWARD = 0, SHQ_INVERSE = 1 } shq_direction;

typedef struct shq_scale_segment {
    size_t row_begin;
    size_t row_end; /* Exclusive. Segments must cover rows consecutively. */
    size_t scale_index;
} shq_scale_segment;

typedef struct shq_matrix_view {
    size_t struct_size; /* Initialize to sizeof(shq_matrix_view). */
    shq_codec codec;
    size_t rows;
    size_t columns;
    const uint8_t *data;
    size_t data_bytes;
    const uint16_t *scale_out; /* Exact BF16 words; rows elements. */
    size_t scale_out_count;
    const uint16_t *scale_in; /* Exact BF16 words; scale_in_rows * columns. */
    size_t scale_in_count;
    size_t scale_in_rows;
    const shq_scale_segment *segments;
    size_t segment_count;
    /* NULL with count 0 means identity; otherwise columns exact BF16 +/-1. */
    const uint16_t *signs;
    size_t signs_count;
} shq_matrix_view;

SHQ_API const char *shq_version(void);
SHQ_API uint32_t shq_abi_version(void);
SHQ_API const char *shq_status_string(shq_status status);
SHQ_API shq_status shq_get_codec_info(shq_codec codec, shq_codec_info *info);
SHQ_API shq_status shq_packed_size(shq_codec codec, size_t rows, size_t columns, size_t *bytes);

/* Dense row-major base codes and one group field per declared group of columns.
 * Integer code packing only: these functions do not fit floating-point weights.
 * Input counts are exact; output counts are capacities. Written output must not
 * overlap input; unpack destinations must be disjoint.
 * On error, output buffers are unchanged. All calls are synchronous host calls.
 */
SHQ_API shq_status shq_pack(shq_codec codec, size_t rows, size_t columns, const int8_t *base,
                            size_t base_count, const int8_t *groups, size_t group_count,
                            uint8_t *packed, size_t packed_bytes);
SHQ_API shq_status shq_unpack(shq_codec codec, size_t rows, size_t columns, const uint8_t *packed,
                              size_t packed_bytes, int8_t *base, size_t base_count, int8_t *groups,
                              size_t group_count);
SHQ_API shq_status shq_decode_i8(shq_codec codec, size_t rows, size_t columns,
                                 const uint8_t *packed, size_t packed_bytes, int8_t *output,
                                 size_t output_count);

/* Signed normalized H512 over consecutive columns, signs reused across rows.
 * Forward: signs then H512. Inverse: H512 then signs.
 * Exact input/output aliasing is supported; partial overlap is rejected.
 * FP32 butterflies and final FP32 normalization; finite operands required.
 */
SHQ_API shq_status shq_h512_f32(size_t rows, size_t columns, const float *input, size_t input_count,
                                const uint16_t *signs, size_t signs_count, float *output,
                                size_t output_count, shq_direction direction);

/* Reconstruct FP32 weights in the original basis: integer decode, output/input
 * scales, then inverse signed H512 if present. Does not simulate activation
 * quantization or a device GEMM epilogue. No input/output overlap is permitted.
 */
/* Validate codes/companions without allocating a full reconstructed matrix. */
SHQ_API shq_status shq_validate_matrix(const shq_matrix_view *matrix);
SHQ_API shq_status shq_dequantize_f32(const shq_matrix_view *matrix, float *output,
                                      size_t output_count);

#ifdef __cplusplus
}
#endif
#endif
