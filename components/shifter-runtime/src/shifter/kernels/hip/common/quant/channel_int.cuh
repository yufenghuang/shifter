#pragma once
#include "shifter_quant/hip/channel_int.cuh"
#include "shifter/recipes/types/hip/native/core/weight.h"
#include <hip/hip_bf16.h>
namespace shifter_native::ops::detail {
__host__ __device__ inline bool g16_channel(QType q) {return q==QType::PQ_INT4_G16_A2S2_MSB_BF16 || q==QType::PQ_INT5_G16_A2S2_MSB_BF16;}
__host__ __device__ inline bool appended_channel(QType q) {
 return g16_channel(q) || q==QType::PQ_INT4_G8_A1S1_BF16 || q==QType::PQ_INT5_G8_A1S1_BF16 || q==QType::PQ_INT6_G8_A1S1_BF16;
}
inline bool shifted_channel(QType q) {
    return q==QType::PQ_INT4_G8_INT4_BF16 || appended_channel(q) || q==QType::PQ_INT4_G8_INT2_BF16 || q==QType::PQ_INT5_G8_INT2_BF16 || q==QType::PQ_INT6_G8_INT2_BF16;
}
inline int channel_bits(QType q) {
    return (q==QType::PQ_INT4_G8_INT4_BF16 || q==QType::PQ_INT4_G8_INT2_BF16 || q==QType::PQ_INT4_G8_A1S1_BF16 || q==QType::PQ_INT4_G16_A2S2_MSB_BF16) ? 4 : (q==QType::PQ_INT5_G8_INT2_BF16 || q==QType::PQ_INT5_G8_A1S1_BF16 || q==QType::PQ_INT5_G16_A2S2_MSB_BF16) ? 5 : (q==QType::PQ_INT6_G8_INT2_BF16 || q==QType::PQ_INT6_G8_A1S1_BF16) ? 6 : 8;
}
}
