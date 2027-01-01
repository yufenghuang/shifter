/* HIP view of the Shifter Quant plan ABI (shifter_quant/cuda.h with HIP stream types). */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SHIFTER_QUANT_HIP_H
#define SHIFTER_QUANT_HIP_H
#include "shifter_quant.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct shq_cuda_plan shq_cuda_plan;
typedef enum shq_activation {
    SHQ_ACTIVATION_AUTO = 0,
    SHQ_ACTIVATION_A4 = 4,
    SHQ_ACTIVATION_A8 = 8,
    SHQ_ACTIVATION_A16 = 16
} shq_activation;
typedef enum shq_dtype { SHQ_F32 = 0, SHQ_F16 = 1, SHQ_BF16 = 2 } shq_dtype;
typedef struct shq_cuda_options {
    size_t struct_size;
    int device;
    shq_activation activation;
    float clipping_factor;   /* (0,1]; applied to the non-protected activation peak. */
    uint32_t protection_cap; /* Largest values above 6*RMS, up to this count. */
    uint32_t token_tile;     /* Positive tile size; numerical scaling remains per token. */
    uint32_t implementation; /* 0 auto, 1 A4 widening, 2 E0M3, 3 BLAS, 4 compact (<=4 tokens). */
    const float *clipping_factors; /* Optional host array, one per scale segment. */
    size_t clipping_count;
    uint32_t passes; /* A4: 1, 2 or 3 products. 0 selects 2P for SHI2 or SQ2-G8A3S1, 3P for SHI3/SHI4. */
    uint32_t activation_append_bits; /* Three-pass activation group append width; 0 = 2. */
} shq_cuda_options;
typedef struct shq_cuda_info {
    size_t struct_size;
    int device_major;
    int device_minor;
    shq_activation activation;
    const char *implementation; /* Valid until plan destruction. */
    size_t resident_bytes;
} shq_cuda_info;

/* No weight upload or model-sized allocation. A4 pass bits are 1<<(passes-1).
 * Specialization eligibility is a device/geometry condition; create performs
 * binary availability and instruction qualification before selecting it.
 */
typedef struct shq_cuda_support {
    size_t struct_size;
    int device_major, device_minor;
    uint32_t a4_pass_mask, a8, a16, specialization_eligible, workspace_alignment;
    const char *reason;
} shq_cuda_support;
SHQ_API shq_status shq_cuda_query(shq_codec, size_t rows, size_t columns, int device,
                                  shq_cuda_support *);

/* GPU weight-only fitting. Companions are returned as exact BF16 words.
 * Signs are NULL/count zero for identity; otherwise columns exact BF16 +/-1.
 * All arrays here are host buffers. No calibration data is consumed.
 */
SHQ_API shq_status shq_cuda_fit(shq_codec, size_t rows, size_t columns, const float *values,
                                size_t value_count, const uint16_t *signs, size_t signs_count,
                                unsigned iterations, int device, int8_t *base, size_t base_count,
                                int8_t *groups, size_t group_count, uint16_t *scale_out,
                                size_t scale_out_count, uint16_t *scale_in, size_t scale_in_count);
SHQ_API int shq_cuda_available(void);
SHQ_API shq_status shq_cuda_create(const shq_matrix_view *, const shq_cuda_options *,
                                   shq_cuda_plan **);
/* Phased plans share immutable codes, channel scales and transforms across
 * explicit A8/A16 calls. Creating with A4 additionally prepares its requested
 * SHI product count, retaining packed codes for A8/A16. No automatic threshold
 * or activation-policy selection is performed. Implementation must be AUTO.
 * A4 clipping factors apply only to A4; its A8 calls use unclipped token peaks.
 * Calls remain externally serialized and use caller-owned stream/scratch.
 */
SHQ_API shq_status shq_cuda_create_phased(const shq_matrix_view *, const shq_cuda_options *,
                                          shq_cuda_plan **);
SHQ_API shq_status shq_cuda_workspace_size_for(const shq_cuda_plan *, shq_activation, size_t, size_t *);
SHQ_API shq_status shq_cuda_execution_for(const shq_cuda_plan *, shq_activation, size_t, const char **);
SHQ_API shq_status shq_cuda_run_for(shq_cuda_plan *, shq_activation, const void *, shq_dtype, size_t,
                                    float *, void *, size_t, void *);
SHQ_API void shq_cuda_destroy(shq_cuda_plan *);
SHQ_API shq_status shq_cuda_get_info(const shq_cuda_plan *, shq_cuda_info *);
SHQ_API shq_status shq_cuda_execution(const shq_cuda_plan *, size_t tokens, const char **);
SHQ_API shq_status shq_cuda_workspace_size(const shq_cuda_plan *, size_t tokens, size_t *);
/* Device pointers; caller-owned scratch must remain valid until stream completes.
 * X is [tokens,K], output is contiguous FP32 [tokens,N]. stream is hipStream_t
 * represented as void*. Calls on a single plan must be externally serialized.
 */
SHQ_API shq_status shq_cuda_run(shq_cuda_plan *, const void *x, shq_dtype, size_t tokens,
                                float *output, void *workspace, size_t workspace_bytes,
                                void *stream);
/* Synchronous convenience call for host FP32 arrays; includes transfers. */
SHQ_API shq_status shq_cuda_run_host(shq_cuda_plan *, const float *, size_t tokens, float *);
SHQ_API shq_status shq_cuda_allocate(size_t bytes, void **);
SHQ_API shq_status shq_cuda_allocate_on_device(size_t bytes, int device, void **);
SHQ_API void shq_cuda_free(void *);
SHQ_API shq_status shq_cuda_copy_to_device(void *, const void *, size_t bytes);
SHQ_API shq_status shq_cuda_copy_to_host(void *, const void *, size_t bytes);
#ifdef __cplusplus
}
#endif
#endif
