#pragma once
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/attention.h"
#include "shifter/kernels/sycl/common/bf16.h"
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>
namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace b70_xmx_probe {
namespace mx=sycl::ext::oneapi::experimental::matrix;
using BF=sycl::ext::oneapi::bfloat16;
using shifter_native::ops::sycl_backend::bf16_value;
using shifter_native::ops::sycl_backend::bf16_bits;
inline sycl::event run(sycl::queue& q,AttentionWindow input,Bf16KvCache cache,std::uint16_t* output,sycl::event dep,float scale) {
 constexpr int M=8,N=16,K=16,D=256,L=16;
 const int t=input.tokens,heads=input.query_heads,kvheads=input.kv_heads;
 if (!input.query || !input.gate || !cache.key || !cache.value || !output || t < 16 || t > 2048 || t % 16 ||
     input.frontier != 0 || input.selected || input.head_width != D || heads <= 0 || kvheads <= 0 || heads % kvheads)
     throw std::invalid_argument("Invalid matrix attention geometry");
 constexpr int batch = 2;
 const auto area=std::size_t(batch)*t*t;
 auto* scores=sycl::malloc_device<float>(area,q);auto* probs=sycl::malloc_device<BF>(area,q);
 if (!scores || !probs) {if(scores)sycl::free(scores,q);if(probs)sycl::free(probs,q);throw std::bad_alloc();}
 try {
 sycl::event done;
 for (int offset=0; offset<heads; offset+=batch) {
 const int count=std::min(batch,heads-offset);
 auto qk=q.submit([&](sycl::handler& h){shifter_native::ops::sycl_backend::depends(h, dep);
  sycl::local_accessor<BF> aa(sycl::range<1>{M*K},h),bb(sycl::range<1>{K*N},h);
  h.parallel_for(sycl::nd_range<3>{{std::size_t(count),std::size_t(t/M),std::size_t(t/N*L)},{1,1,L}},[=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(L)]] {
   auto sg=it.get_sub_group();int lane=it.get_local_linear_id(),head=it.get_group(0)+offset,local_head=it.get_group(0),row=it.get_group(1)*M,col=it.get_group(2)*N,kh=head/(heads/kvheads);
   mx::joint_matrix<sycl::sub_group,BF,mx::use::a,M,K,mx::layout::row_major> a;
   mx::joint_matrix<sycl::sub_group,BF,mx::use::b,K,N,mx::layout::ext_intel_packed> b;
   mx::joint_matrix<sycl::sub_group,float,mx::use::accumulator,M,N> c;mx::joint_matrix_fill(sg,c,0.f);
   for(int d=0;d<D;d+=K) {
    for(int i=lane;i<M*K;i+=L) aa[i]=BF(bf16_value(input.query[(std::size_t(row+i/K)*heads+head)*D+d+i%K]));
    for(int i=lane;i<K*N;i+=L){int column=(i/2)%N,depth=(i/(N*2))*2+i%2;bb[i]=BF(bf16_value(cache.key[(std::size_t(col+column)*kvheads+kh)*D+d+depth]));}
    sycl::group_barrier(sg);mx::joint_matrix_load(sg,a,aa.get_multi_ptr<sycl::access::decorated::no>(),K);
    mx::joint_matrix_load(sg,b,bb.get_multi_ptr<sycl::access::decorated::no>(),N*2);mx::joint_matrix_mad(sg,c,a,b,c);sycl::group_barrier(sg);
   }
   auto ptr=sycl::address_space_cast<sycl::access::address_space::global_space,sycl::access::decorated::no>(scores+(std::size_t(local_head)*t+row)*t+col);
   mx::joint_matrix_store(sg,c,ptr,t,mx::layout::row_major);
  });
 });
 auto soft=q.submit([&](sycl::handler& h){shifter_native::ops::sycl_backend::depends(h, qk);h.parallel_for(sycl::nd_range<1>{{std::size_t(count)*t*L},{L}},[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(L)]]{
  auto row=it.get_group_linear_id();int token=row%t,lane=it.get_local_linear_id();auto sg=it.get_sub_group();float maximum=-std::numeric_limits<float>::infinity();
  for(int col=lane;col<=token;col+=L)maximum=sycl::fmax(maximum,scores[row*t+col]*scale);
  maximum=sycl::reduce_over_group(sg,maximum,sycl::maximum<float>());float sum=0;
  for(int col=lane;col<=token;col+=L)sum+=sycl::exp(scores[row*t+col]*scale-maximum);
  sum=sycl::reduce_over_group(sg,sum,sycl::plus<float>());
  for(int col=lane;col<t;col+=L)probs[row*t+col]=BF(col<=token?sycl::exp(scores[row*t+col]*scale-maximum)/sum:0.f);
 });});
 done=q.submit([&](sycl::handler& h){shifter_native::ops::sycl_backend::depends(h, soft);
  sycl::local_accessor<BF> aa(sycl::range<1>{M*K},h),bb(sycl::range<1>{K*N},h);sycl::local_accessor<float> result(sycl::range<1>{M*N},h);
  h.parallel_for(sycl::nd_range<3>{{std::size_t(count),std::size_t(t/M),std::size_t(D/N*L)},{1,1,L}},[=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(L)]] {
   auto sg=it.get_sub_group();int lane=it.get_local_linear_id(),head=it.get_group(0)+offset,local_head=it.get_group(0),row=it.get_group(1)*M,col=it.get_group(2)*N,kh=head/(heads/kvheads);
   mx::joint_matrix<sycl::sub_group,BF,mx::use::a,M,K,mx::layout::row_major> a;
   mx::joint_matrix<sycl::sub_group,BF,mx::use::b,K,N,mx::layout::ext_intel_packed> b;
   mx::joint_matrix<sycl::sub_group,float,mx::use::accumulator,M,N> c;mx::joint_matrix_fill(sg,c,0.f);
   for(int d=0;d<t;d+=K){
    for(int i=lane;i<M*K;i+=L)aa[i]=probs[(std::size_t(local_head)*t+row+i/K)*t+d+i%K];
    for(int i=lane;i<K*N;i+=L){int column=(i/2)%N,depth=(i/(N*2))*2+i%2;bb[i]=BF(bf16_value(cache.value[(std::size_t(d+depth)*kvheads+kh)*D+col+column]));}
    sycl::group_barrier(sg);mx::joint_matrix_load(sg,a,aa.get_multi_ptr<sycl::access::decorated::no>(),K);
    mx::joint_matrix_load(sg,b,bb.get_multi_ptr<sycl::access::decorated::no>(),N*2);mx::joint_matrix_mad(sg,c,a,b,c);sycl::group_barrier(sg);
   }
   mx::joint_matrix_store(sg,c,result.get_multi_ptr<sycl::access::decorated::no>(),N,mx::layout::row_major);sycl::group_barrier(sg);
   for(int i=lane;i<M*N;i+=L){auto at=(std::size_t(row+i/N)*heads+head)*D+col+i%N;float gate=1.f/(1.f+sycl::exp(-bf16_value(input.gate[at])));output[at]=bf16_bits(bf16_value(bf16_bits(result[i]))*bf16_value(bf16_bits(gate)));}
  });
 });
 dep=done;
 }
 done.wait_and_throw();sycl::free(probs,q);sycl::free(scores,q);return done;
 } catch(...) {q.wait();sycl::free(probs,q);sycl::free(scores,q);throw;}
}
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
