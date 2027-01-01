#include "shifter/kernels/hip/linear/split/dispatch.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"

#include <algorithm>
#include <ranges>
#include <stdexcept>

namespace shifter_native::ops::detail::linear_split {
namespace {
const SplitShape& match(std::span<const SplitShape* const> shapes, ProjectionProfile weights,
                        const auto& rows) {
    for (const auto* shape : shapes)
        if (shape->first_rows == weights.first.n && shape->input_rows == weights.first.k &&
            shape->second_rows == (weights.second ? weights.second->n : 0) &&
            (!weights.second || weights.second->k == shape->input_rows) &&
            std::ranges::equal(shape->segments, rows))
            return *shape;
    throw std::invalid_argument("linear_split: unsupported parent geometry or output segmentation");
}

const SplitShape& select(ProjectionProfile weights, const auto& rows) {
    if (!valid_linear_policy(weights.first.policy))
        throw std::invalid_argument("linear_split: invalid activation permission");
    if (weights.second && ((weights.first.qtype==QType::PQ_INT4_G8_INT4_BF16 && weights.second->qtype==QType::PQ_INT5_G8_A1S1_BF16) || (weights.first.qtype==QType::PQ_INT4_G8_A1S1_BF16 && weights.second->qtype==QType::PQ_INT5_G8_A1S1_BF16) || (weights.first.qtype==QType::PQ_INT4_G8_INT2_BF16 && (weights.second->qtype==QType::PQ_INT5_G8_INT2_BF16 || weights.second->qtype==QType::PQ_INT5_G8_A1S1_BF16 || weights.second->qtype==QType::PQ_INT5_G16_A2S2_MSB_BF16)) || (weights.first.qtype==QType::PQ_INT8_CHANNEL_BF16 && weights.second->qtype==QType::PQ_INT8_CHANNEL_BF16) || (weights.first.qtype==QType::PQ_INT4_G16_A2S2_MSB_BF16 && weights.second->qtype==QType::PQ_INT5_G16_A2S2_MSB_BF16))) {
        static const SplitShape attention{7168,5120,kSplitRows<6144,1024,6144,1024>,
         [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,hipStream_t st){pquant_pair_split(x,w.first,*w.second,out,*ws,st,w.policy,w.second_policy);},
         [](LinearPolicy p,int first,int last){return pquant_pair_capacity(7168,7168,5120,first,last,allows_a4(p));},7168};
        static const SplitShape gdn{4096,5120,kSplitRows<10240,6144>,
         [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,hipStream_t st){pquant_pair_split(x,w.first,*w.second,out,*ws,st,w.policy,w.second_policy);},
         [](LinearPolicy p,int first,int last){return pquant_pair_capacity(4096,12288,5120,first,last,allows_a4(p));},12288};
        const std::array shapes{&attention,&gdn};return match(shapes,weights,rows);
    }
    if (weights.second)
        throw std::invalid_argument("linear_split: unsupported paired weight formats");
    switch (weights.first.qtype) {
    case QType::BF16: {
        const std::array shapes{
#if SHIFTER_NATIVE_TARGET_SPARK
            &kBf16SplitN20480K1536,
            &kBf16SplitN288K4096,
            &kBf16SplitN1152K2560,
            &kBf16SplitN7296K2560,
            &kBf16SplitN640K2560,
#endif
            &kBf16SplitN1152K2560ThreeOutput,
            &kBf16SplitN1664K2560,
            &kBf16SplitN13952K2560,
            &kBf16SplitN14336K5120};
        return match(shapes, weights, rows);
    }
    case QType::PQ_INT8_CHANNEL_BF16: {
        static const SplitShape attention{14336,5120,kSplitRows<6144,1024,6144,1024>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,hipStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy policy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,14336,5120,first,last);}};
        static const SplitShape gdn{16384,5120,kSplitRows<10240,6144>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,hipStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy policy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,16384,5120,first,last);}};
        static const SplitShape attention35{9216,2048,kSplitRows<4096,512,4096,512>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,hipStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,9216,2048,first,last);}};
        static const SplitShape gdn35{12288,2048,kSplitRows<8192,4096>,
          [](const Tensor& x,Weights w,std::span<const Tensor> out,MemoryArena* ws,hipStream_t stream){pquant_split(x,w.first,out,ws,stream,allows_a8(w.policy));},
          [](LinearPolicy,int first,int last){return pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,12288,2048,first,last);}};
        const std::array shapes{&attention,&gdn,&attention35,&gdn35};
        return match(shapes,weights,rows);
    }
    default:
        throw std::invalid_argument("linear_split: unsupported weight format");
    }
}
} // namespace

const SplitShape& select_split_shape(ProjectionProfile weights,
                                     std::span<const std::int32_t> output_rows) {
    return select(weights, output_rows);
}

const SplitShape& select_split_shape(ProjectionProfile weights, std::span<const Tensor> outputs) {
    return select(weights,
                  outputs | std::views::transform([](const Tensor& t) { return t.ne[0]; }));
}
} // namespace shifter_native::ops::detail::linear_split
