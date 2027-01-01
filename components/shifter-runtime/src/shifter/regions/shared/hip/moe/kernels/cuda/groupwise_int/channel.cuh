#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/pquant/materialize.h"
#pragma once
#include "shifter/kernels/hip/linear/pquant/verifier_schedule.h"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter/kernels/hip/common/cuda/memory.cuh"
#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include "shifter/kernels/hip/common/quant/channel_int.cuh"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/launch.h"
#include "shifter/regions/shared/hip/moe/kernels/cuda/output.cuh"
#include "shifter/kernels/hip/common/numeric/math.cuh"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/channel_a8.cuh"
#include "shifter/kernels/hip/linear/pquant/channel_quant.cuh"
namespace shifter_native::ops::detail::moe_cuda::groupwise_int {
struct ChannelMatrix {
 const unsigned char *q,*r;const __hip_bfloat16* scales;bool append=false;bool g16=false;const __hip_bfloat16* signs=nullptr;
 int tile_columns=0;
 __device__ int element(int row,int col,int k) const {
  if (!tile_columns || tile_columns == k) return row*k+col;
  const int mask = tile_columns-1;
  return (row & ~15)*k + (col & ~mask)*16 + (row & 15)*tile_columns + (col & mask);
 }
 __device__ float value(int row,int col,int k,int bits) const {return float(code(row,col,k,bits,append,g16))*
    __bfloat162float(scales[std::int64_t(row/128)*(128+k)+row%128])*
    __bfloat162float(scales[std::int64_t(row/128)*(128+k)+128+col]);}
 __device__ int code(int row,int col,int k,int bits,bool a,bool g) const {
  return channel_code(q,r,0,element(row,col,k),k,bits,a,g);
 }
 __device__ uint2 eight(int row,int col,int k,int bits,bool a,bool g) const {
  return channel_eight(q,r,0,element(row,col,k),k,bits,a,g);
 }
};
__device__ inline ChannelMatrix channel_matrix(ExpertMatrixDeviceView v,int expert) {
 if (v.slots) {
  const auto& slots = *v.slots;
  const int slot = slots.slots[expert];
  if (slot >= 0) {
   v.codes = reinterpret_cast<const std::byte*>(slots.codes + slot * slots.code_stride);
   if (v.high) v.high = reinterpret_cast<const std::byte*>(slots.groups + slot * slots.group_stride);
   v.scales = reinterpret_cast<const std::byte*>(slots.scales + slot * slots.scale_stride);
   expert = 0;
  }
 }
 const auto offset=v.offsets?v.offsets[expert]:0;
 return {reinterpret_cast<const unsigned char*>(v.codes)+(v.offsets?offset:expert*v.code_stride),
         v.high ? reinterpret_cast<const unsigned char*>(v.high)+(v.offsets?offset:expert*v.high_stride) : nullptr,
         reinterpret_cast<const __hip_bfloat16*>(reinterpret_cast<const unsigned char*>(v.scales)+(v.offsets?offset:expert*v.scale_stride)),appended_channel(v.format),g16_channel(v.format),reinterpret_cast<const __hip_bfloat16*>(v.rotation_signs),v.tile_columns};
}
inline ChannelMatrix channel_matrix(const Weight& w) {return {static_cast<const unsigned char*>(w.qdata),static_cast<const unsigned char*>(w.qhigh),static_cast<const __hip_bfloat16*>(w.scales),appended_channel(w.qtype),g16_channel(w.qtype),static_cast<const __hip_bfloat16*>(w.rotation_signs)};}

} // namespace shifter_native::ops::detail::moe_cuda::groupwise_int

#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/channel_token_groups.cuh"

namespace shifter_native::ops::detail::moe_cuda::groupwise_int {

// Each CTA processes 256 columns at once. Transpose the three warp-index
// bits into lane positions to perform strides 32, 64 and 128 with shuffles.
template<int K,class Value>
__device__ inline void channel_h512(Value value,const __hip_bfloat16* signs,
                                    float* shared,float (&v)[K/256]) {
 const int t=threadIdx.x;
 const int transpose=(t%8)*32+t/8;
 const int local=t^(t/32),remote=transpose^(transpose/32);
 #pragma unroll
 for(int i=0;i<K/256;++i){
  v[i]=value(i*256+t)*__bfloat162float(signs[i*256+t]);
  #pragma unroll
  for(int step=1;step<32;step*=2){
   float other=__shfl_xor_sync(0xffffffffu,v[i],step);
   v[i]=(t&step)?other-v[i]:v[i]+other;
  }
  shared[i*256+local]=v[i];
 }
 __syncthreads();
 #pragma unroll
 for(int i=0;i<K/256;++i){
  v[i]=shared[i*256+remote];
  #pragma unroll
  for(int step=1;step<8;step*=2){
   float other=__shfl_xor_sync(0xffffffffu,v[i],step,8);
   v[i]=(t&step)?other-v[i]:v[i]+other;
  }
 }
 __syncthreads();
 #pragma unroll
 for(int i=0;i<K/256;i+=2){
  const float a=v[i],b=v[i+1];
  shared[i*256+remote]=(a+b)*0.04419417382415922f;
  shared[(i+1)*256+remote]=(a-b)*0.04419417382415922f;
 }
 __syncthreads();
 #pragma unroll
 for(int i=0;i<K/256;++i)v[i]=shared[i*256+local];
}
template<bool Down,bool Dependent=false>
__global__ void channel_token_quantize(const __hip_bfloat16* x,const float* act,const int* ids,ExpertMatrixDeviceView bank,ChannelMatrix shared,PquantA8Workspace a,int tokens,int4* groups) {
 constexpr int K=Down?512:2048,Paths=Down?9:10;const int assignment=blockIdx.x,token=assignment/Paths,path=assignment%Paths;
 if constexpr(Dependent){if(!threadIdx.x)pdl::trigger_dependents();if constexpr(Down)pdl::wait_for_dependencies();}
 if constexpr (!Down) {
  if (groups && token == tokens) {
   if constexpr (Dependent) pdl::wait_for_dependencies();
   group_expert_assignments(ids,groups,tokens*9);
   return;
  }
 }
 // Gate/up input and rotation signs precede routing. Only expert selection and
 // input scales consume router output; overlap the independent transform.
 const auto raw=[&](int c){return Down?act[(std::int64_t(token)*9+path)*K+c]:__bfloat162float(x[std::int64_t(token)*K+c]);};
 const auto* signs=path<8?reinterpret_cast<const __hip_bfloat16*>(bank.rotation_signs):shared.signs;
 __shared__ float rotated[K];float values[K/256];
 if(signs)channel_h512<K>(raw,signs,rotated,values);
 if constexpr(Dependent&&!Down)pdl::wait_for_dependencies();
 const auto m=path<8?channel_matrix(bank,ids[token*8+path]):shared;
 const int row=!Down&&path==9?512:0;const auto* ci=m.scales+std::int64_t(row/128)*(128+K)+128;
 const auto value=[&](int c){return (signs?values[c/256]:raw(c))*__bfloat162float(ci[c]);};
 channel_quantize_values<K>(value,a,assignment);
}

__device__ inline float channel_sum(float v) {for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffffu,v,d);return v;}
template<bool Down>
__global__ void prepare_channel_a16_input(const __hip_bfloat16* x, const float* activation,
                                           const __hip_bfloat16* routed_signs,
                                           const __hip_bfloat16* shared_signs, float* output,
                                           int paths, int routed_paths) {
    constexpr int K = Down ? 512 : 2048;
    const int slot = blockIdx.x;
    const int lane = threadIdx.x;
    const auto* signs = (Down ? slot % paths < routed_paths : slot % 2 == 0)
        ? routed_signs : shared_signs;
    const auto read = [&](int col) {
        if constexpr (Down) return activation[std::int64_t(slot) * K + col];
        else return __bfloat162float(x[std::int64_t(slot / 2) * K + col]);
    };
    float rotated[K / 32];
    if (signs) signed_h512_warp<K>(read, signs, rotated);
    for (int col = lane; col < K; col += 32)
        output[std::int64_t(slot) * K + col] = signs ? rotated[col / 32] : read(col);
}

template<bool Cached=false,int MinBlocks=12,bool Append=false,bool G16=false,bool Decomposed=false,int RowPairs=1,bool RawA16=false>
static __global__ __launch_bounds__(128,MinBlocks) void channel_gu(const __hip_bfloat16* x,const int* ids,ExpertMatrixDeviceView bank,ChannelMatrix shared,float* act,int paths,int routed_paths,const int* mask,int member,bool a8,PquantA8Workspace cached={}, const float* prepared=nullptr) {
 if constexpr(Cached){pdl::wait_for_dependencies();if(!threadIdx.x)pdl::trigger_dependents();}
 const int row=blockIdx.x*(4*RowPairs)+(threadIdx.x>>5)*RowPairs,lane=threadIdx.x&31,path=blockIdx.y%paths,token=blockIdx.y/paths;
 const bool routed=path<routed_paths;const int expert=routed?ids[token*8+path]:0;
 const bool active=!routed||!mask||mask[expert]==member;
 const auto m=routed?channel_matrix(bank,expert):shared;
 if constexpr(Cached){
  if(routed){
   float pair[2*RowPairs]={};
   if(active)channel_cached_dot_bits<2048,2*RowPairs,4,512,32,Append,G16,Decomposed,RowPairs>(m,row,token*10+path,cached,pair);
   if(!lane)for(int j=0;j<RowPairs;++j)act[(std::int64_t(token)*paths+path)*512+row+j]=common::silu(pair[2*j])*pair[2*j+1];
  }else{
   float g[RowPairs]={},u[RowPairs]={};
   if(active){channel_cached_dot_bits<2048,RowPairs,8,1,32,false,false>(m,row,token*10+path,cached,g);
    channel_cached_dot_bits<2048,RowPairs,8,1,32,false,false>(m,row+512,token*10+9,cached,u);}
   if(!lane)for(int j=0;j<RowPairs;++j)act[(std::int64_t(token)*paths+path)*512+row+j]=common::silu(g[j])*u[j];
  }
  return;
 }
 static_assert(Cached||RowPairs==1);
 float g=0,u=0;
 if constexpr (RawA16) {
    if (active) {
        constexpr int K = 2048;
        constexpr int I = 512;
        const auto* input = prepared + (std::int64_t(token) * 2 + !routed) * K;
        const auto* gate = reinterpret_cast<const signed char*>(m.q) + row * K;
        const auto* up = gate + I * K;
        const auto* gate_scales = m.scales + (row / 128) * (128 + K);
        const auto* up_scales = gate_scales + (I / 128) * (128 + K);
        const float gate_scale = __bfloat162float(gate_scales[row % 128]);
        const float up_scale = __bfloat162float(up_scales[row % 128]);
        #pragma unroll 4
        for (int col = lane; col < K; col += 32) {
            const float a = input[col];
            const float gate_weight = (float(gate[col]) * gate_scale) * __bfloat162float(gate_scales[128 + col]);
            const float up_weight = (float(up[col]) * up_scale) * __bfloat162float(up_scales[128 + col]);
            g = fmaf(a, gate_weight, g);
            u = fmaf(a, up_weight, u);
        }
    }
 } else {
 float rotated[2048/32];if(!prepared && m.signs)signed_h512_warp<2048>([&](int c){return __bfloat162float(x[std::int64_t(token)*2048+c]);},m.signs,rotated);
 if(a8) {
  float gv[1]={},uv[1]={};
  if(active){
   if(cached.codes){if(routed){float pair[2]={};channel_cached_dot<2048,2,512>(m,row,4,token*10+path,cached,pair);gv[0]=pair[0];uv[0]=pair[1];}else{channel_cached_dot<2048,1>(m,row,8,token*10+path,cached,gv);channel_cached_dot<2048,1>(m,row+512,8,token*10+9,cached,uv);}}
   else {channel_a8_dot<2048,1>(m,row,x+std::int64_t(token)*2048,routed?4:8,gv);channel_a8_dot<2048,1>(m,row+512,x+std::int64_t(token)*2048,routed?4:8,uv);}
  }
  if(!lane)act[(std::int64_t(token)*paths+path)*512+row]=common::silu(gv[0])*uv[0];
  return;
 }
 const int bits = routed && bank.format != QType::PQ_INT8_CHANNEL_BF16 ? 4 : 8;
 if(active)for(int col=lane;col<2048;col+=32){const float a=prepared?prepared[(std::int64_t(token)*2+!routed)*2048+col]:m.signs?rotated[col/32]:__bfloat162float(x[std::int64_t(token)*2048+col]);g=fmaf(a,m.value(row,col,2048,bits),g);u=fmaf(a,m.value(row+512,col,2048,bits),u);}
 }
 g=channel_sum(g);u=channel_sum(u);
 if(!lane)act[(std::int64_t(token)*paths+path)*512+row]=common::silu(g)*u;
}
template<class Output,bool Cached=false,int Rows=4,int Bits=5,bool Append=false,bool G16=false,bool Decomposed=false,bool RawA16=false>
__global__ void channel_dn(const int* ids,const float* coeff,const float* beta,ExpertMatrixDeviceView bank,ChannelMatrix shared,const float* act,Output out,int bits,int paths,int routed_paths,const int* mask,int member,bool a8,const float* routed_sum=nullptr,PquantA8Workspace cached={},MoeExecutionHints hints={}, const float* prepared=nullptr) {
 if constexpr(Cached)pdl::wait_for_dependencies();
 const int row=blockIdx.x*Rows,lane=threadIdx.x&31,path=threadIdx.x>>5,token=blockIdx.y;
 __shared__ float partial[9][Rows];
 const bool routed=path<routed_paths;const int expert=routed?ids[token*8+path]:0;
 const bool active=!routed||!mask||mask[expert]==member;
 const auto m=routed?channel_matrix(bank,expert):shared;
 float sums[Rows]={};
 float rotated[512/32];if constexpr(!Cached && !RawA16)if(!prepared && m.signs)signed_h512_warp<512>([&](int c){return act[(std::int64_t(token)*paths+path)*512+c];},m.signs,rotated);
 if constexpr(Cached){
  float values[Rows]={};
  if(active){if(routed)channel_cached_dot_bits<512,Rows,Bits,1,32,Append,G16,Decomposed>(m,row,token*9+path,cached,values);
   else channel_cached_dot_bits<512,Rows,8,1,32,false,false>(m,row,token*9+path,cached,values);}

  if(!lane)for(int j=0;j<Rows;++j)partial[path][j]=values[j]*(routed?coeff[token*8+path]:beta[token]);
 } else if constexpr (RawA16) {
    constexpr int K = 512;
    const auto* input = prepared + (std::int64_t(token) * paths + path) * K;
    const auto* codes = reinterpret_cast<const signed char*>(m.q) + row * K;
    const auto* scales = m.scales + (row / 128) * (128 + K);
    if (active) {
        #pragma unroll 4
        for (int col = lane; col < K; col += 32) {
            const float value = input[col] * __bfloat162float(scales[128 + col]);
            #pragma unroll
            for (int j = 0; j < Rows; ++j)
                sums[j] = fmaf(value, float(codes[j * K + col]), sums[j]);
        }
    }
    const float coefficient = routed ? coeff[token * 8 + path] : beta[token];
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        const float sum = channel_sum(sums[j]);
        if (!lane) partial[path][j] = sum * __bfloat162float(scales[(row + j) % 128]) * coefficient;
    }
 } else if(a8) {
  float values[Rows]={};
  if(active){if(cached.codes)channel_cached_dot<512,Rows>(m,row,routed?bits:8,token*9+path,cached,values);else channel_a8_dot<512,Rows>(m,row,act+(std::int64_t(token)*paths+path)*512,routed?bits:8,values);}
  if(!lane)for(int j=0;j<Rows;++j)partial[path][j]=values[j]*(routed?coeff[token*8+path]:beta[token]);
 } else {
 if(active)for(int col=lane;col<512;col+=32) {
  const auto base=(std::int64_t(token)*paths+path)*512;
  const float x=prepared?prepared[base+col]:m.signs?rotated[col/32]:act[base+col];
  const auto* scale=m.scales+std::int64_t(row/128)*(128+512);
  const float v=x*__bfloat162float(scale[128+col]);
  #pragma unroll
  for(int j=0;j<Rows;++j)sums[j]=fmaf(v,float(m.code(row+j,col,512,routed?bits:8,m.append,m.g16)),sums[j]);
 }
 #pragma unroll
 for(int j=0;j<Rows;++j){sums[j]=channel_sum(sums[j]);if(!lane){
  const auto* scale=m.scales+std::int64_t((row+j)/128)*(128+512);
  partial[path][j]=sums[j]*__bfloat162float(scale[(row+j)%128])*(routed?coeff[token*8+path]:beta[token]);}}
 }
 // Reuse the framework-owned next-projection hint; no weight materialization.
 if(blockIdx.y==0)for(std::size_t offset=(std::size_t(blockIdx.x)*blockDim.x+threadIdx.x)*128;
     offset<hints.read_ahead_bytes;offset+=std::size_t(gridDim.x)*blockDim.x*128)
  common::prefetch_l2(hints.read_ahead,hints.read_ahead_bytes,offset);
 __syncthreads();
 if(threadIdx.x<Rows){float sum=0;for(int p=0;p<paths;++p)sum+=partial[p][threadIdx.x];const auto i=std::int64_t(token)*2048+row+threadIdx.x;out.store(i,out.initial(i)+sum+(routed_sum?routed_sum[i]:0.f));}
}

inline void launch_channel(const Tensor& x,const RoutedSwiGLUProfile& p,const CudaSwiGLUExperts& e,const ExpertRoutes& routes,ExpertSubset subset,const ScaledSwiGLUTerm* shared,MoeEpilogue ep,Tensor& out,const ExpertStorage& storage,CudaExecutionView execution,const MoeExecutionHints& hints) {
 const int routed_paths=subset.kind==ExpertSubsetKind::None?0:8;
 const int paths=routed_paths+int(shared!=nullptr);
 if(!paths){if(ep==MoeEpilogue::Write)launch_zero(out,execution);return;}
 const auto* mask=subset.kind==ExpertSubsetKind::MaskOnes||subset.kind==ExpertSubsetKind::MaskZeros?static_cast<const int*>(subset.mask.data):nullptr;
 const int member=subset.kind==ExpertSubsetKind::MaskOnes?1:0;
 const auto gu=shared?channel_matrix(shared->weights.gate_up.weight):ChannelMatrix{};
 const auto dn=shared?channel_matrix(shared->weights.down.weight):ChannelMatrix{};
 const bool gu_a8=routed_paths?allows_a8(p.ffn.gate_up_policy):allows_a8(shared->weights.gate_up.policy);
 const bool dn_a8=routed_paths?allows_a8(p.ffn.down_policy):allows_a8(shared->weights.down.policy);
 const bool cache=storage.channel_token_inputs&&routed_paths==8&&shared&&gu_a8&&dn_a8;
 auto gu_cache=cache?channel_quant_storage(storage.channel_token_inputs,10*x.ne[1],2048):PquantA8Workspace{};
 auto dn_cache=cache?channel_quant_storage(storage.channel_token_down_inputs,9*x.ne[1],512):PquantA8Workspace{};
 const int tokens = x.ne[1];
 const auto* ids = static_cast<const int*>(routes.ids.data);
 auto* prepared = storage.channel_a16_input;
 const auto flat_a16 = [&](ExpertMatrixDeviceView bank, const Weight* shared_weight,
                           int columns, bool a8) {
    return prepared && !a8 &&
           (!routed_paths || (bank.format == QType::PQ_INT8_CHANNEL_BF16 &&
            (!bank.tile_columns || bank.tile_columns == columns))) &&
           (!shared_weight || shared_weight->qtype == QType::PQ_INT8_CHANNEL_BF16);
 };
 if (prepared && !gu_a8) {
    prepare_channel_a16_input<false><<<2*tokens,32,0,execution.stream()>>>(
        static_cast<const __hip_bfloat16*>(x.data), nullptr,
        reinterpret_cast<const __hip_bfloat16*>(e.bank.gate_up.rotation_signs), gu.signs,
        prepared, paths, routed_paths);
    CUDA_CHECK(hipGetLastError());
 }

 const bool group_shape = tokens >= 3 && tokens <= kGroupedExpertTokenLimit;
 const bool group_gate = cache &&
     subset.kind == ExpertSubsetKind::All && storage.channel_token_groups && group_shape &&
     p.ffn.gate_up_type == QType::PQ_INT4_G8_A1S1_BF16;
 const bool group_down = group_gate && storage.channel_token_partials &&
     (p.ffn.down_type == QType::PQ_INT5_G8_A1S1_BF16 ||
      p.ffn.down_type == QType::PQ_INT6_G8_A1S1_BF16);
 auto* groups = group_gate ? storage.channel_token_groups : nullptr;
 if(cache)CUDA_CHECK(pdl::launch_dependent({dim3(10*tokens+int(group_gate)),dim3(256),0,execution.stream()},channel_token_quantize<false,true>,static_cast<const __hip_bfloat16*>(x.data),nullptr,ids,e.bank.gate_up,gu,gu_cache,tokens,groups));
 if(group_gate) {
    const auto launch_gate = [&]<int Width>() {
        expert_group_gate_up<Width><<<dim3(512 / (128 / Width), tokens * paths),
                                      128, 0, execution.stream()>>>(
            ids, groups, e.bank.gate_up, gu, gu_cache, storage.token_activation);
    };
    if (tokens == 8 && verifier_schedule().sparse_expert_gate) launch_gate.template operator()<16>();
    else launch_gate.template operator()<32>();
    CUDA_CHECK(hipGetLastError());
 }else if(cache){const auto run=[&]<bool Append,bool G16,bool Decomposed=false>(){
  const auto tile=[&]<int RowPairs>(){CUDA_CHECK(pdl::launch_dependent({dim3(128/RowPairs,x.ne[1]*paths),dim3(128),0,execution.stream()},channel_gu<true,8,Append,G16,Decomposed,RowPairs>,static_cast<const __hip_bfloat16*>(x.data),static_cast<const int*>(routes.ids.data),e.bank.gate_up,gu,storage.token_activation,paths,routed_paths,mask,member,gu_a8,gu_cache,static_cast<const float*>(nullptr)));};
  // Keep the paired-row schedule in the PDL pipeline. In the portable
  // schedule, a smaller register footprint lets more CTAs hide the latency
  // of reading separate expert rows.
  if constexpr (SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH) {
    if(x.ne[1]>=4&&x.ne[1]<=8)tile.template operator()<2>();
    else tile.template operator()<1>();
  } else {
    tile.template operator()<1>();
  }
 };
 if(g16_channel(p.ffn.gate_up_type))run.template operator()<true,true>();
 else if(appended_channel(p.ffn.gate_up_type)){if(x.ne[1]>2)run.template operator()<true,false,true>();else run.template operator()<true,false>();}
 else run.template operator()<false,false>();
 }
 else if (flat_a16(e.bank.gate_up, shared ? &shared->weights.gate_up.weight : nullptr, 2048, gu_a8))
    channel_gu<false, 8, false, false, false, 1, true>
        <<<dim3(128, tokens * paths), 128, 0, execution.stream()>>>(
            static_cast<const __hip_bfloat16*>(x.data), ids, e.bank.gate_up, gu,
            storage.token_activation, paths, routed_paths, mask, member, false, {}, prepared);
 else channel_gu<<<dim3(128,x.ne[1]*paths),128,0,execution.stream()>>>(static_cast<const __hip_bfloat16*>(x.data),static_cast<const int*>(routes.ids.data),e.bank.gate_up,gu,storage.token_activation,paths,routed_paths,mask,member,gu_a8,gu_cache,prepared);
 if (prepared && !dn_a8) {
    prepare_channel_a16_input<true><<<paths*tokens,32,0,execution.stream()>>>(
        nullptr, storage.token_activation,
        reinterpret_cast<const __hip_bfloat16*>(e.bank.down.rotation_signs), dn.signs,
        prepared, paths, routed_paths);
    CUDA_CHECK(hipGetLastError());
 }
 if(cache)CUDA_CHECK(pdl::launch_dependent({dim3(9*tokens),dim3(256),0,execution.stream()},channel_token_quantize<true,true>,nullptr,storage.token_activation,ids,e.bank.down,dn,dn_cache,tokens,nullptr));
 if (group_down) {
  using Shape = SwiGLUH2048I512E256K8;
  const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
  const auto* beta = static_cast<const float*>(shared->coefficients.data);
  auto* partial = storage.channel_token_partials;
  constexpr int Warps = 8, Width = 16;
  const auto launch = [&]<int Bits>() {
   expert_group_down<Bits,Warps,Width><<<dim3(Shape::hidden/(Warps*4),tokens*paths),
       Warps*32,0,execution.stream()>>>(ids,groups,e.bank.down,dn,dn_cache,coefficients,beta,partial);
  };
  if (channel_bits(p.ffn.down_type)==5) launch.template operator()<5>();
  else launch.template operator()<6>();
  with_output(out,ep,[&](auto result) {
   expert_group_down_sum<<<dim3(Shape::hidden/128,tokens),128,0,execution.stream()>>>(
       partial,result,hints);
  });
  CUDA_CHECK(hipGetLastError());
  return;
 }
 with_output(out,ep,[&](auto result){if(cache){
 const auto run=[&]<int Bits,bool Append,bool G16,bool Decomposed=false>(){CUDA_CHECK(pdl::launch_dependent({dim3(2048/4,x.ne[1]),dim3(paths*32),0,execution.stream()},channel_dn<decltype(result),true,4,Bits,Append,G16,Decomposed>,static_cast<const int*>(routes.ids.data),static_cast<const float*>(routes.coefficients.data),shared?static_cast<const float*>(shared->coefficients.data):nullptr,e.bank.down,dn,storage.token_activation,result,channel_bits(p.ffn.down_type),paths,routed_paths,mask,member,dn_a8,routed_paths?nullptr:storage.routed_sum,dn_cache,hints,static_cast<const float*>(nullptr)));};
 const auto codec=[&]<int Bits>(){
  if(g16_channel(p.ffn.down_type))run.template operator()<Bits,true,true>();
  else if(appended_channel(p.ffn.down_type)){if(x.ne[1]>2)run.template operator()<Bits,true,false,true>();else run.template operator()<Bits,true,false>();}
  else run.template operator()<Bits,false,false>();
 };
 if(channel_bits(p.ffn.down_type)==5)codec.template operator()<5>();else codec.template operator()<6>();

 } else if (flat_a16(e.bank.down, shared ? &shared->weights.down.weight : nullptr, 512, dn_a8)) {
    channel_dn<decltype(result), false, 4, 8, false, false, false, true>
        <<<dim3(512, tokens), paths * 32, 0, execution.stream()>>>(
            ids, static_cast<const float*>(routes.coefficients.data),
            shared ? static_cast<const float*>(shared->coefficients.data) : nullptr,
            e.bank.down, dn, storage.token_activation, result, 8, paths, routed_paths, mask,
            member, false, routed_paths ? nullptr : storage.routed_sum, {}, hints, prepared);
 }else channel_dn<<<dim3(512,x.ne[1]),paths*32,0,execution.stream()>>>(static_cast<const int*>(routes.ids.data),static_cast<const float*>(routes.coefficients.data),shared?static_cast<const float*>(shared->coefficients.data):nullptr,e.bank.down,dn,storage.token_activation,result,channel_bits(p.ffn.down_type),paths,routed_paths,mask,member,dn_a8,routed_paths?nullptr:storage.routed_sum,dn_cache,hints,prepared);});
 CUDA_CHECK(hipGetLastError());
}
}
