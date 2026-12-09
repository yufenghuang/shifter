#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter/kernels/cuda/common/numeric/hadamard.cuh"
#include "shifter/kernels/cuda/linear/pquant/a16.cuh"
#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/kernels/cuda/common/host/launch.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#define SHQ_CUDA_ENABLE_PDL SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH
#include "shifter_quant/cuda/packed_a8_protection.cuh"
#undef SHQ_CUDA_ENABLE_PDL
namespace shifter_native::ops::detail {
namespace { thread_local bool prepared_protection=false; }
void set_pquant_int8_outlier_protection(bool value){prepared_protection=value;}
bool pquant_int8_outlier_protection(){return prepared_protection;}

void quantize_a1s1_pair(PquantOperands pa,PquantOperands pb,PquantA8Workspace aa,PquantA8Workspace ab,PquantDomains da,PquantDomains db,const __nv_bfloat16* sa,const __nv_bfloat16* sb,cudaStream_t stream){
 const int bytes=common::prepare_shared<sizeof(OutlierShared<5120,true>),quantize_a1s1_pair_kernel,true>();
 quantize_a1s1_pair_kernel<<<dim3(pa.tokens,da.count+db.count),256,bytes,stream>>>(pa,pb,aa,ab,da,db,sa,sb);CUDA_CHECK(cudaGetLastError());
}
void quantize_pquant_outliers(PquantOperands p,PquantA8Workspace a,PquantDomains domains,cudaStream_t stream) {
 const auto launch=[&]<int K>(){constexpr auto fn=quantize_a8_outliers<K>;const int bytes=common::prepare_shared<sizeof(OutlierShared<K,false>),fn,true>();fn<<<dim3(p.tokens,domains.count),256,bytes,stream>>>(p,a,domains,nullptr,nullptr);};
 switch(p.k){case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;
 default:launch.template operator()<0>();}
 CUDA_CHECK(cudaGetLastError());
}
void quantize_pquant_rotated_outliers(PquantOperands p,PquantA8Workspace a,PquantDomains domains,const __nv_bfloat16* signs,cudaStream_t stream){
 const auto launch=[&]<int K>(){constexpr auto fn=quantize_a8_outliers<K,false,true>;const int bytes=common::prepare_shared<sizeof(OutlierShared<K,true>),fn,true>();fn<<<dim3(p.tokens,domains.count),256,bytes,stream>>>(p,a,domains,nullptr,signs);};
 switch(p.k){case 512:launch.template operator()<512>();break;case 2048:launch.template operator()<2048>();break;case 4096:launch.template operator()<4096>();break;case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;default:throw std::invalid_argument("unsupported fused H512 extent");}
 CUDA_CHECK(cudaGetLastError());
}
void quantize_pquant_outliers_with_group_sums(PquantOperands p,PquantA8Workspace a,PquantDomains domains,short* sums,cudaStream_t stream){
 const auto launch=[&]<int K>(){constexpr auto fn=quantize_a8_outliers<K,true>;const int bytes=common::prepare_shared<sizeof(OutlierShared<K,false>),fn,true>();fn<<<dim3(p.tokens,domains.count),256,bytes,stream>>>(p,a,domains,sums,nullptr);};
 if(p.k==5120)launch.template operator()<5120>();else launch.template operator()<0>();
 CUDA_CHECK(cudaGetLastError());
}

}
