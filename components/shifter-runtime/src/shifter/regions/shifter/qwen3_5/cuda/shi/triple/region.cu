// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/linear/pquant/a4.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/kernels/cuda/common/numeric/hadamard.cuh"
#include <cuda_bf16.h>
#include <stdexcept>
#include <cmath>
using bf=__nv_bfloat16;
#define SHI_ARGS const bf*,const bf*,const bf*,const unsigned char*,const unsigned char*,const float*,bf*,unsigned char*,float*,float*,float*,bf*,int,int,int,int,int,int,int,float*,float*,signed char*,int,int,cudaStream_t
extern "C" int shi_gate(SHI_ARGS,const bf*,float,float,float,float,bool);
extern "C" int shi_down(SHI_ARGS,float,float,bool,bool);
namespace shifter_native::ops::detail {
namespace {
__device__ int code(const unsigned char* p,int64_t i){int q=(p[i/2]>>((i&1)*4))&15;return max(-7,(q^8)-8);}
__device__ unsigned encode(int q){return abs(q)|(q<0?8:0);}
__device__ float reduction(float v,float* s,bool peak){
 int j=threadIdx.x;
 s[j]=v;__syncthreads();
 for(int d=128;d;d/=2){if(j<d)s[j]=peak?fmaxf(s[j],s[j+d]):s[j]+s[j+d];__syncthreads();}
 v=s[0];__syncthreads();return v;
}
// Derived group sums belong to the execution profile, not the quantized artifact.
// The base codes and all stored scales remain immutable.
__global__ void prepare_sums(const unsigned char* q,const unsigned char* r,const bf* channel,
 unsigned char* wc,float* sw,bf* ci,bf* pre,const bf* input_pre,int n,int k,int kc,int domains,bool compact){
 __shared__ float reduce[256],values[2176];
 int row=blockIdx.x,j=threadIdx.x,groups=k/8,nr=n/domains,d=row/nr,local=row%nr;
 float peak=0;
 for(int g=j;g<groups;g+=256){int sum=0;for(int h=0;h<8;++h)sum+=code(q,int64_t(row)*k+g*8+h);float v=16*sum+8*code(r,int64_t(row)*groups+g);values[g]=v;peak=fmaxf(peak,fabsf(v));}
 peak=reduction(peak,reduce,true);float best=INFINITY,scale=1;
 for(int a=0;a<5;++a){float sc=fmaxf(__fmul_rn(__fmul_rn(peak,.5f+.125f*a),1.f/7.f),1e-30f),loss=0;
  for(int g=j;g<groups;g+=256){int v=max(-7,min(7,__float2int_rn(values[g]/sc)));float e=values[g]-v*sc;loss=__fadd_rn(loss,__fmul_rn(e,e));}
  loss=reduction(loss,reduce,false);if(loss<best){best=loss;scale=sc;}}
 for(int g=2*j;g<kc;g+=512){unsigned a=0,b=0,c=0,e=0;
  if(g<groups){a=encode(code(r,int64_t(row)*groups+g));b=encode(code(r,int64_t(row)*groups+g+1));c=encode(max(-7,min(7,__float2int_rn(values[g]/scale))));e=encode(max(-7,min(7,__float2int_rn(values[g+1]/scale))));}
  wc[int64_t(row)*kc+g/2]=a|(b<<4);wc[int64_t(row)*kc+kc/2+g/2]=c|(e<<4);}
 if(j==0){float co=__bfloat162float(channel[compact?row:int64_t(row/128)*(128+k)+row%128]);auto p=sw+int64_t(d)*nr*4+local;p[0]=co;p[nr]=co;p[2*nr]=co*scale;p[3*nr]=1.f/scale;}
 if(local==0)for(int i=j;i<k;i+=256){
  const auto pre_index = compact ? int64_t(2*d)*k : int64_t(row/128)*k;
  ci[d*k+i] = compact ? input_pre[pre_index-k+i] : channel[int64_t(row/128)*(128+k)+128+i];
  if(input_pre)pre[d*k+i]=input_pre[pre_index+i];
 }
}
template<int K>
__global__ void rotate_balanced(const bf* x,const bf* signs,const bf* pre,bf* out,int tokens){
 const int lane=threadIdx.x%32, group=blockIdx.x*8+threadIdx.x/32, token=blockIdx.y, domain=blockIdx.z;
 if(group>=K/512)return;
 const int col=group*512;
 float values[16];
 signed_h512_warp<512>([&](int offset){
  return __bfloat162float(x[int64_t(token)*K+col+offset])*__bfloat162float(pre[domain*K+col+offset]);
 },signs+col,values);
 #pragma unroll
 for(int j=0;j<16;++j)
  out[(int64_t(domain)*tokens+token)*K+col+j*32+lane]=__float2bfloat16_rn(values[j]);
}
template<class Arena> void layout(Arena& arena,int n,int k,int t,int mode,bool balanced,const Tensor* x=nullptr,const Weight* w=nullptr,Tensor* y=nullptr,cudaStream_t stream=nullptr,float base_clip=0.f,float sum_clip=0.f){
 int domains=mode==2?2:1,nr=n/domains,kc=(k/8+127)/128*128,kt=k+2*kc;
 auto alloc=[&](size_t size){return arena.alloc_bytes(size,256).data;};
 auto rot=(bf*)alloc(size_t(balanced?domains:1)*t*k*2);auto a=(unsigned char*)alloc(size_t(domains)*t*kt/2);
 auto scales=(float*)alloc(size_t(domains)*5*t*4);auto gate=(float*)alloc(mode==2&&t>64&&t<256?size_t(t)*nr*4:256);
 if(!x)return;
 auto wc=(const unsigned char*)w->shi_three_aux;auto sw=(const float*)(wc+size_t(n)*kc);auto ci=(const bf*)(sw+size_t(n)*4);
 const bf* pre=w->pre_rotation_scales?ci+domains*k:nullptr;
 if(pre){
  const auto* input=static_cast<const bf*>(x->data);
  const auto* signs=static_cast<const bf*>(w->rotation_signs);
  if(mode==2)rotate_balanced<5120><<<dim3(2,t,2),256,0,stream>>>(input,signs,pre,rot,t);
  else rotate_balanced<17408><<<dim3(5,t,1),256,0,stream>>>(input,signs,pre,rot,t);
 }
 const int tile=mode==1?(t<=32?16:t<=64?32:t<=128?64:t>=768?256:128):(t<=16?16:t<=32?32:t<=64?64:128);
#define SHI_LAUNCH_ARGS (const bf*)x->data,(const bf*)w->rotation_signs,ci,(const unsigned char*)w->qdata,wc,sw,rot,a,scales,nullptr,gate,(bf*)y->data,t,8,tile,t<=128?64:128,t>128?2:3,128,0,nullptr,nullptr,nullptr,0,t>=128?256:512,stream
 const bool tiled=w->layout==kBalancedTiledLayout;
 int rc=mode==2 ? shi_gate(SHI_LAUNCH_ARGS,pre,w->shi_three_base_clip[0],w->shi_three_sum_clip[0],
                           w->shi_three_base_clip[1],w->shi_three_sum_clip[1],tiled)
                : shi_down(SHI_LAUNCH_ARGS,base_clip,sum_clip,pre!=nullptr,tiled);
#undef SHI_LAUNCH_ARGS
 if(rc)throw std::runtime_error("SHI three-product kernel launch failed: "+std::to_string(rc));
}
}
bool shi4_three_plane_operands(const Weight& w, int operation) {
    const bool shape = (operation == 2 && w.n == 34816 && w.k == 5120) ||
                       (operation == 1 && w.n == 5120 && w.k == 17408);
    const int domain_rows = operation == 2 ? w.n / 2 : w.n;
    const bool supported_scales = (w.scale_nb[1] == 256 && w.scale_ne[3] == domain_rows) ||
                                  (w.scale_nb[1] == 2LL * (128 + w.k) && w.scale_ne[3] == 1);
    return shape && w.qtype == QType::PQ_INT4_G8_INT4_BF16 &&
           w.layout == QuantLayout::PquantChannelM128 && w.scale_dtype == DType::BF16 &&
           supported_scales && w.pre_rotation_scales && w.rotation_signs;
}
DeviceBuffer shi4_three_prepare(const Weight& w,cudaStream_t stream){
 if(w.qtype!=QType::PQ_INT4_G8_INT4_BF16||!((w.n==34816&&w.k==5120)||(w.n==5120&&w.k==17408))||!w.rotation_signs)throw std::invalid_argument("unsupported three-product projection geometry");
 int kc=(w.k/8+127)/128*128,domains=w.n==34816?2:1;
 DeviceBuffer buffer(w.device,size_t(w.n)*kc+size_t(w.n)*16+domains*w.k*(w.pre_rotation_scales?4:2));
 auto wc=(unsigned char*)buffer.data();auto sw=(float*)(wc+size_t(w.n)*kc);auto ci=(bf*)(sw+size_t(w.n)*4);
 prepare_sums<<<w.n,256,0,stream>>>((const unsigned char*)w.qdata,(const unsigned char*)w.qhigh,(const bf*)w.scales,wc,sw,ci,ci+domains*w.k,(const bf*)w.pre_rotation_scales,w.n,w.k,kc,domains,w.scale_nb[1]==256);
 CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaStreamSynchronize(stream));return buffer;
}
size_t shi4_three_workspace_bytes(int n,int k,int t){
 WorkspaceLayoutBuilder b;layout(b,n,k,t,n==34816?2:1,true);size_t bytes=b.peak_bytes();
 if(n==34816&&t>=255){WorkspaceLayoutBuilder edge;layout(edge,n,k,255,2,true);bytes=std::max(bytes,edge.peak_bytes());}return bytes+256;
}
void shi4_three_projection_with_clipping(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& ws,cudaStream_t stream,int operation,float base_clip,float sum_clip){
 if (!std::isfinite(base_clip)||!std::isfinite(sum_clip)||base_clip<0||base_clip>1||sum_clip<0||sum_clip>1||
     (operation!=1&&(base_clip>0||sum_clip>0))) throw std::invalid_argument("invalid down-projection clipping factors");
 if(!w.shi_three_aux||operation==0)throw std::invalid_argument("three-product projection requires prepared fused gate/up or down");
 auto scope=ws.scope();layout(ws,w.n,w.k,int(x.ne[1]),operation,w.pre_rotation_scales!=nullptr,&x,&w,&y,stream,base_clip,sum_clip);
}
void shi4_three_projection(const Tensor& x,const Weight& w,Tensor& y,MemoryArena& ws,cudaStream_t stream,int operation){
 shi4_three_projection_with_clipping(x,w,y,ws,stream,operation,operation==1?w.shi_three_base_clip[0]:0.f,
                                      operation==1?w.shi_three_sum_clip[0]:0.f);
}
}
