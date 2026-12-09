#pragma once
#include "shifter_quant/cuda/packed_a8_tma.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"
#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
namespace shifter_native::ops::detail {
template<class Output,class Epilogue>
void launch_pquant_s8_tma(PquantOperands p,PquantA8Workspace a,Output out,Epilogue ep,cudaStream_t stream) {
    const auto domains=pquant_domains(p.rows);
    const auto launch=[&]<class S>() {
        PquantS8TmaDescriptors descriptors{};
        for(int i=0;i<domains.count;++i)descriptors.activation[i]=tma_map_u8(
            reinterpret_cast<const std::uint8_t*>(a.codes)+std::int64_t(i)*p.tokens*p.k,
            p.tokens,p.k,S::kBlockTokens,S::kBlockK);
        descriptors.weight=tma_map_u8(p.codes,p.rows,p.k,S::kBlockRows,S::kBlockK);
        constexpr auto fn=pquant_s8_tma_kernel<S,Output,Epilogue>;
        constexpr int bytes=tma_scratch_bytes<S,Epilogue>+S::kBarrierBytes;
        (void)common::prepare_shared<bytes,fn,true>();
        fn<<<p.rows/S::kBlockRows*((p.tokens+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(descriptors,p,a,domains,out,ep);
    };
    if(!a.outliers.counts&&p.tokens>256&&p.rows%256==0)launch.template operator()<A8TmaMmaSchedule<128,256,128,2,4,2,1>>();
    else if(p.tokens>=128)launch.template operator()<A8TmaMmaSchedule<128,128,128,4,2,2,1>>();
 else launch.template operator()<A8TmaMmaSchedule<64,128,128,2,4,2,1>>();
    CUDA_CHECK(cudaGetLastError());
}
template<class Output>
void launch_pquant_s8_paired_tma(PquantOperands p,PquantA8Workspace a,Output out,cudaStream_t stream) {
 const auto launch=[&]<class S>() {
  PquantS8TmaDescriptors descriptors{};
  for(int i=0;i<2;++i)descriptors.activation[i]=tma_map_u8(reinterpret_cast<const std::uint8_t*>(a.codes)+std::int64_t(i)*p.tokens*p.k,p.tokens,p.k,S::kBlockTokens,S::kBlockK);
  descriptors.weight=tma_map_u8(p.codes,p.rows,p.k,S::kWarpRows/2,S::kBlockK);
  constexpr int storage=S::kStages*(2*S::kBlockTokens+S::kBlockRows)*S::kBlockK;
  constexpr int epi=SwiGluTokenMajorMmaEpilogue::kSharedBytes<S>;
  constexpr int bytes=((storage>epi?storage:epi)+127)/128*128+S::kBarrierBytes;
  constexpr auto fn=pquant_s8_paired_tma_kernel<S,Output>;
  (void)common::prepare_shared<bytes,fn,true>();
  fn<<<p.rows/S::kBlockRows*((p.tokens+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(descriptors,p,a,out);
 };
 if(p.tokens>=128)launch.template operator()<A8TmaMmaSchedule<128,128,128,4,2,2,1>>();
 else launch.template operator()<A8TmaMmaSchedule<64,128,128,2,4,2,1>>();
 CUDA_CHECK(cudaGetLastError());
}
} // namespace shifter_native::ops::detail
