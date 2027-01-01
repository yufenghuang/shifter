#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/pquant/float_rows.h"
#include "shifter/kernels/hip/linear/pquant/a1s1_s8_sliced.cuh"
#include "shifter/kernels/hip/linear/pquant/a1s1_simt.cuh"
#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include <cstdlib>
#include "shifter/kernels/hip/linear/pquant/g16_native_q4_mma.cuh"
#include "shifter/kernels/hip/linear/pquant/a16_matrix.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/a16_sliced.cuh"
#include "shifter/kernels/hip/common/numeric/math.cuh"
#include "shifter_quant/hip/packed_a16_prepare.cuh"
namespace shifter_native::ops::detail {
void rotate_pquant_input(const Tensor&,const Weight&,float*,hipStream_t);
namespace {
struct FloatOut {
    float* data;int rows;
    __device__ void store(int row,int token,float x)const{data[std::int64_t(token)*rows+row]=x;}
};
struct UpSwiGlu {
    const float* gates;int rows;
    __device__ float apply(int row,int token,float up)const{return common::silu(gates[std::int64_t(token)*rows+row])*up;}
};
#include "shifter/kernels/hip/linear/pquant/shi_small.cuh"
// Same sliced-K contraction and reduction; select the prepared CI domain per CTA.
using DomainSlicedSchedule=A16SlicedKMmaSchedule<8,8,2>;
template<class Schedule=DomainSlicedSchedule,class Output=LinearBf16Output>
__global__ __launch_bounds__(Schedule::kThreads,Schedule::kMinBlocksPerSm)
void domain_sliced_projection(PquantOperands p,PquantDomains domains,Output output){
 p.x+=std::int64_t(domains.index(blockIdx.x*16))*p.tokens*p.k;
 pquant_a16_sliced_body<false,Schedule,Output,LinearIdentityEpilogue,PquantIdentityRows>(
     p,output,{}, {},0,blockIdx.x);
}
struct DomainOutput {
 __hip_bfloat16* data[4]{};int begin[4]{},rows[4]{},count=0;
 template<int TileRows> __device__ auto bind_tile(int row)const {
  int domain=0;for(int d=1;d<4;++d)if(d<count&&row>=begin[d])domain=d;
  return LinearBf16StridedOutput{data[domain],rows[domain],-begin[domain]};
 }
};
template<class Output>
void launch_domain_projection(PquantOperands p,PquantDomains domains,Output output,hipStream_t stream){
 const auto launch=[&]<int Tokens,int Warps=8>(){
  const auto kernel=[&]<int K>(){
   // Two stages fit the portable 48 KiB shared-memory budget here. The
   // second stage overlaps the packed S8 row load with the BF16 contraction
   // without changing which K elements each warp accumulates.
   constexpr int stages = ((K == 5120 && Tokens <= 16) || (K == 2048 && Tokens == 8)) ? 2 : 1;
   using Base=A16SlicedKMmaSchedule<Warps,Tokens,2,Cache::ca,Cache::cg,
                                    SlicedActivationStage::ActiveOnly,stages>;
   using S=std::conditional_t<K==0,Base,ScheduleInstance<Base,K>>;
   static_assert(S::kSharedBytes<=48*1024);
   domain_sliced_projection<S><<<dim3(p.rows/16,(p.tokens+Tokens-1)/Tokens),S::kThreads,0,stream>>>(p,domains,output);
  };
  if (p.k == 5120) kernel.template operator()<5120>();
  else if (p.k == 2048 && p.tokens >= 5 && p.tokens <= 8) kernel.template operator()<2048>();
  else kernel.template operator()<0>();
 };
 if(p.tokens<=8)launch.template operator()<8>();
 else if(p.tokens<=16)launch.template operator()<16>();
 else if(p.k==2048&&domains.count==2)launch.template operator()<32,4>();
 else launch.template operator()<32>();
}
template<bool Compact,int TileTokens,int KWarps=8,int StaticK=0,class Output,class Epilogue>
void launch_tile(PquantOperands p,const __hip_bfloat16* input,int row_begin,int rows,Output out,Epilogue ep,hipStream_t stream) {
    p.x=input;p.codes+=std::int64_t(row_begin)*p.k/(Compact?2:1);
    if constexpr(Compact)p.high+=std::int64_t(row_begin)*p.k/16;
    p.scales+=std::int64_t(row_begin/128)*(128+p.k);p.rows=rows;
    constexpr int stages = !Compact && StaticK == 5120 && TileTokens <= 16 ? 2 : 1;
    using Base=A16SlicedKMmaSchedule<KWarps,TileTokens,2,Cache::ca,Cache::cg,SlicedActivationStage::ActiveOnly,stages>;
    using S=std::conditional_t<StaticK==0,Base,ScheduleInstance<Base,StaticK>>;
    // This schedule uses statically declared shared storage.
    static_assert(S::kSharedBytes<=48*1024);
    const auto run=[&]<class Rows>(){
        constexpr auto fn=pquant_a16_sliced_kernel<Compact,S,Output,Epilogue,Rows>;
        for(int token=0;token<p.tokens;token+=TileTokens)
            fn<<<rows/16,S::kThreads,0,stream>>>(p,out,ep,Rows{},token);
    };
    if(p.tiled) {
        // Only the short prompts of the linear attention's input projection come here with tiles.
        if constexpr(!Compact&&TileTokens==32&&KWarps==4&&!StaticK&&std::is_same_v<Output,LinearBf16Output>&&std::is_same_v<Epilogue,LinearIdentityEpilogue>)
            return run.template operator()<PquantTiledRows>();
        throw std::invalid_argument("this projection does not read tiled codes");
    }
    run.template operator()<PquantIdentityRows>();
}
template<bool Compact,class Output,class Epilogue>
void launch(PquantOperands p,const __hip_bfloat16* input,int row_begin,int rows,Output out,Epilogue ep,hipStream_t stream) {
    // Known geometry permits the same fixed-K unrolling as the native schedules.
    if constexpr(!Compact)if(p.k==5120){
        if(p.tokens<=8)launch_tile<false,8,8,5120>(p,input,row_begin,rows,out,ep,stream);
        else if(p.tokens<=16)launch_tile<false,16,8,5120>(p,input,row_begin,rows,out,ep,stream);
        else launch_tile<false,32,8,5120>(p,input,row_begin,rows,out,ep,stream);
        return;
    }
    // Reuse weight tiles across live columns for every supported inner width.
    if(!Compact && p.tokens>16 && p.k==2048 && pquant_domain_count(p.rows)==2)
        launch_tile<Compact,32,4>(p,input,row_begin,rows,out,ep,stream);
    else if(!Compact && p.tokens>16)
        launch_tile<Compact,32>(p,input,row_begin,rows,out,ep,stream);
    else if(!Compact && p.tokens>8)
        launch_tile<Compact,16>(p,input,row_begin,rows,out,ep,stream);
    else launch_tile<Compact,8>(p,input,row_begin,rows,out,ep,stream);
}
template<class Output,class Epilogue>
void contract(bool compact,PquantOperands p,const __hip_bfloat16* x,int begin,int rows,Output out,Epilogue ep,hipStream_t stream) {
    if(compact)launch<true>(p,x,begin,rows,out,ep,stream);
    else launch<false>(p,x,begin,rows,out,ep,stream);
}
__hip_bfloat16* prepare_input(const Tensor& x,const Weight& w,MemoryArena& ws,PquantOperands& p,hipStream_t stream) {
    const int domains=pquant_domain_count(w.n);
    auto input=ws.alloc_bytes(std::size_t(domains)*x.ne[1]*w.k*2,256);
    auto* ptr=static_cast<__hip_bfloat16*>(input.data);
    if(w.rotation_signs){
        if(w.qtype==QType::PQ_INT4_G8_INT4_BF16)rotate_prepare<<<dim3(w.k/512,x.ne[1]),512,0,stream>>>(p,pquant_domains(w.n),static_cast<const __hip_bfloat16*>(w.rotation_signs),ptr);
        else rotate_prepare_a1s1<<<dim3(w.k/512,x.ne[1]),512,0,stream>>>(p,pquant_domains(w.n),static_cast<const __hip_bfloat16*>(w.rotation_signs),ptr);
    } else if(w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16) {
        const auto* signs=reinterpret_cast<const __hip_bfloat16*>(static_cast<const unsigned char*>(w.payload)+w.payload_bytes-2LL*w.k);
        rotate_prepare<<<dim3(w.k/512,x.ne[1]),512,0,stream>>>(p,pquant_domains(w.n),signs,ptr);
    } else prepare<<<dim3((std::int64_t(x.ne[1])*w.k+2047)/2048,domains),256,0,stream>>>(p,pquant_domains(w.n),ptr);
    return ptr;
}
}
namespace {
template<int Bits,int T,class Output,class Epilogue>
void g16_sliced_launch(PquantOperands p,const __hip_bfloat16* input,int begin,int rows,Output out,Epilogue ep,hipStream_t stream){
    p.x=input;p.codes+=std::int64_t(begin)*p.k*Bits/8;p.high+=std::int64_t(begin)*p.k/32;
    p.scales+=std::int64_t(begin/128)*(128+p.k);p.rows=rows;
    const auto launch=[&]<int W,int MinBlocks,int Stages=1,int StaticK=0>(){
        using Base=A16SlicedKMmaSchedule<W,T,MinBlocks,Cache::ca,Cache::cg,SlicedActivationStage::ActiveOnly,Stages>;
        using S=std::conditional_t<StaticK==0,Base,ScheduleInstance<Base,StaticK,T>>;
        constexpr auto fn=pquant_a16_sliced_kernel<false,S,Output,Epilogue,PquantIdentityRows,Bits>;
        const int dynamic=common::prepare_shared<S::kSharedBytes,fn>();
        fn<<<dim3(rows/16,(p.tokens+T-1)/T),S::kThreads,dynamic,stream>>>(p,out,ep,PquantIdentityRows{},0);
    };
    if constexpr(T<=16 && Bits==5){
        if constexpr(T<=8){if(p.k>=8192){launch.template operator()<16,1>();return;}}
        if(p.k==6144)launch.template operator()<8,1,2,6144>();
        else if(p.k>=8192)launch.template operator()<8,1,2>();
        else launch.template operator()<8,(T<=8?2:1)>();
    }
    else if constexpr(T<=16)launch.template operator()<8,1>();
    else if constexpr(T<=24)launch.template operator()<8,2>();
    else launch.template operator()<4,(T<=32?2:1)>();

}
}
void pquant_a16_g16(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,int operation){
    validate_pquant_weight(w);auto scope=ws.scope();auto p=pquant_operands(x,w);
    auto* input=prepare_input(x,w,ws,p,stream);const auto domains=pquant_domains(w.n);
    const int rows=w.n/2;float* gates=operation==2?static_cast<float*>(ws.alloc_bytes(std::size_t(rows)*x.ne[1]*4,256).data):nullptr;
    const auto launch=[&]<int Bits,int T>(){
        for(int d=0;d<domains.count;++d){const int begin=domains.begin[d],end=d+1<domains.count?domains.begin[d+1]:w.n;const auto* a=input+std::int64_t(d)*x.ne[1]*w.k;
            if(operation==2){if(!d)g16_sliced_launch<Bits,T>(p,a,begin,rows,FloatOut{gates,rows},LinearIdentityEpilogue{},stream);
                else g16_sliced_launch<Bits,T>(p,a,begin,rows,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),rows},UpSwiGlu{gates,rows},stream);}
            else {LinearBf16StridedOutput output{static_cast<__hip_bfloat16*>(out.data),w.n,begin};
                if(operation==1)g16_sliced_launch<Bits,T>(p,a,begin,end-begin,output,LinearResidualAddEpilogue{{static_cast<const __hip_bfloat16*>(out.data),w.n,begin}},stream);
                else g16_sliced_launch<Bits,T>(p,a,begin,end-begin,output,LinearIdentityEpilogue{},stream);}
        }
    };
    const auto bits=[&]<int B>(){if(x.ne[1]<=8)launch.template operator()<B,8>();else if(x.ne[1]<=16)launch.template operator()<B,16>();else if(x.ne[1]<=24)launch.template operator()<B,24>();else if(x.ne[1]<=32)launch.template operator()<B,32>();else launch.template operator()<B,64>();};  // gfx12: 64 KiB LDS caps the token tile at 64
    if(channel_bits(w.qtype)==4)bits.template operator()<4>();else bits.template operator()<5>();
    CUDA_CHECK(hipGetLastError());
}
namespace {
template<class Base,int Extra>struct PquantPackedSchedule:Base{static constexpr int kSharedBytes=Base::kSharedBytes+Extra;};
template<int Bits,int T,class Output,class Epilogue>
void a1s1_sliced_launch(PquantOperands p,const __hip_bfloat16* input,int begin,int rows,Output out,Epilogue ep,hipStream_t stream,bool tiled){
 p.x=input;
 if(tiled) {
    using Layout=A1s1TileLayout<Bits>;
    p.codes+=Layout::tile_offset(begin/Layout::rows,0,p.k);
 } else {
    p.codes+=std::int64_t(begin)*p.k*Bits/8;
    p.high+=std::int64_t(begin)*p.k/32;
 }
 p.scales+=std::int64_t(begin/128)*(128+p.k);p.rows=rows;
 const auto launch=[&]<int W,int Stages,bool Packed,bool Tiled=false,bool OffsetBytes=false>() {
 using Base=A16SlicedKMmaSchedule<W,T,(T<=16?2:1),Cache::ca,Cache::cg,SlicedActivationStage::ActiveOnly,Stages>;
 using S=PquantPackedSchedule<Base,Packed?Base::kStages*16*(Base::kBlockK*Bits/8+((Base::kBlockK/32+15)/16)*16):0>;
 constexpr auto fn=pquant_a16_sliced_kernel<false,S,Output,Epilogue,PquantIdentityRows,Bits,true,Packed,Tiled,OffsetBytes>;
 const int shared=common::prepare_shared<S::kSharedBytes,fn>();
 fn<<<dim3(rows/16,(p.tokens+T-1)/T),S::kThreads,shared,stream>>>(p,out,ep,PquantIdentityRows{},0);
 };
 // Packed asynchronous staging wins in the bandwidth-dominated short tile.
 // Larger tiles retain the lower shared-memory footprint of direct decoding.
 if constexpr (Bits == 4 && T == 8) {
    if (tiled && p.tokens == 4 && p.k == 5120 && rows == 17408) {
        using Base = A16SlicedKMmaSchedule<8, 8, 2>;
        using Exact = ScheduleInstance<Base, 5120, 4, true>;
        constexpr int packed_bytes = 16 * (Base::kBlockK / 2 + Base::kBlockK / 32);
        constexpr int inactive_bytes = 8 * 4 * Base::kTileKPerWarp * sizeof(__hip_bfloat16);
        using Schedule = PquantPackedSchedule<Exact, packed_bytes - inactive_bytes>;
        constexpr auto fn = pquant_a16_sliced_kernel<false, Schedule, Output, Epilogue,
            PquantIdentityRows, 4, true, true, true, true>;
        const int shared = common::prepare_shared<Schedule::kSharedBytes, fn>();
        fn<<<rows / 16, Schedule::kThreads, shared, stream>>>(p, out, ep, PquantIdentityRows{}, 0);
        return;
    }
 }
 if constexpr(T<=8) {
    if(tiled)launch.template operator()<8,2,true,true,(Bits <= 5)>();
    else launch.template operator()<8,2,true>();
 }
 else launch.template operator()<(T<=24?8:4),1,false>();
}
}
namespace {
struct PairOutput{LinearBf16StridedOutput first,second;int boundary;__device__ void store(int r,int t,float v)const{if(r<boundary)first.store(r,t,v);else second.store(r-boundary,t,v);}};
template<int T,int W>
__global__ __launch_bounds__(128,4) void a1s1_pair_simt_joint(PquantOperands a,PquantOperands b,PquantDomains ad,PquantDomains bd,PairOutput ao,PairOutput bo){
 __shared__ float shared[4*T];const int first=a.rows/(4/W);
 if(blockIdx.x<unsigned(first))a1s1_a16_simt_body<4,T,W,0,true>(a,ao,LinearIdentityEpilogue{},ad,blockIdx.x,shared);
 else a1s1_a16_simt_body<5,T,W,0,true>(b,bo,LinearIdentityEpilogue{},bd,blockIdx.x-first,shared);
}
template<int Bits,class Schedule,bool Tiled,bool OffsetBytes>
__global__ __launch_bounds__(Schedule::kThreads,Schedule::kMinBlocksPerSm) void a1s1_pair_mma(PquantOperands p,PquantDomains ds,PairOutput out){
 p.x+=std::int64_t(ds.index(blockIdx.x*16))*p.tokens*p.k;
 pquant_a16_sliced_body<false,Schedule,PairOutput,LinearIdentityEpilogue,PquantIdentityRows,Bits,true,true,Tiled,OffsetBytes>(p,out,{}, {},0,blockIdx.x);
}
using JointPairBase = A16SlicedKMmaSchedule<8, 8, 2, Cache::ca, Cache::cg,
                                            SlicedActivationStage::ActiveOnly, 2>;

template<int Bits, bool ExactFour>
struct JointPairSchedule {
    using Rows = std::conditional_t<ExactFour,
        ScheduleInstance<JointPairBase, 5120, 4, true>, JointPairBase>;
    static constexpr int kStateBytes = ((JointPairBase::kBlockK / 32 + 15) / 16) * 16;
    static constexpr int kPackedBytes = JointPairBase::kStages * JointPairBase::kBlockRows *
        (JointPairBase::kBlockK * Bits / 8 + kStateBytes);
    static constexpr int kInactiveActivationBytes = ExactFour
        ? JointPairBase::kStages * JointPairBase::kKWarps * 4 *
            JointPairBase::kTileKPerWarp * sizeof(__hip_bfloat16)
        : 0;
    using Type = PquantPackedSchedule<Rows, kPackedBytes - kInactiveActivationBytes>;
};

// Keep each projection's CTA contraction and share the final launch wave.
template<bool ExactFour>
__global__ __launch_bounds__(JointPairBase::kThreads, JointPairBase::kMinBlocksPerSm)
void a1s1_pair_mma_joint(PquantOperands a, PquantOperands b, PquantDomains ad,
                         PquantDomains bd, PairOutput ao, PairOutput bo) {
    using AS = typename JointPairSchedule<4, ExactFour>::Type;
    using BS = JointPairSchedule<5, false>::Type;
    static_assert(AS::kSharedBytes <= BS::kSharedBytes && BS::kSharedBytes <= 48 * 1024);
    __shared__ __align__(16) unsigned char storage[BS::kSharedBytes];
    const int split = a.rows / JointPairBase::kBlockRows;
    const int block = static_cast<int>(blockIdx.x);
    if (block < split) {
        a.x += std::int64_t(ad.index(block * JointPairBase::kBlockRows)) * a.tokens * a.k;
        pquant_a16_sliced_body<false, AS, PairOutput, LinearIdentityEpilogue,
                               PquantIdentityRows, 4, true, true, true, true, true>(
            a, ao, {}, {}, 0, block, storage);
    } else {
        const int row = block - split;
        b.x += std::int64_t(bd.index(row * JointPairBase::kBlockRows)) * b.tokens * b.k;
        pquant_a16_sliced_body<false, BS, PairOutput, LinearIdentityEpilogue,
                               PquantIdentityRows, 5, true, true, true, true, true>(
            b, bo, {}, {}, 0, row, storage);
    }
}

template<int Bits>
void launch_a1s1_pair(PquantOperands p,PquantDomains ds,PairOutput out,hipStream_t stream,bool tiled){
 if(p.tokens<=2){const auto launch=[&]<int T,int W>(){a1s1_a16_simt<Bits,T,W,0,true><<<p.rows/(4/W),128,0,stream>>>(p,out,LinearIdentityEpilogue{},ds);};
  if(p.tokens==1)launch.template operator()<1,4>();else launch.template operator()<2,2>();return;
 }
 const auto launch=[&]<int W,int Stages,bool Tiled,bool OffsetBytes=false>(){using Base=A16SlicedKMmaSchedule<W,8,2,Cache::ca,Cache::cg,SlicedActivationStage::ActiveOnly,Stages>;
  using S=PquantPackedSchedule<Base,Base::kStages*16*(Base::kBlockK*Bits/8+((Base::kBlockK/32+15)/16)*16)>;constexpr auto fn=a1s1_pair_mma<Bits,S,Tiled,OffsetBytes>;const int shared=common::prepare_shared<S::kSharedBytes,fn>();
  fn<<<dim3(p.rows/16,1),S::kThreads,shared,stream>>>(p,ds,out);
 };
 if(tiled)launch.template operator()<8,2,true,true>();
 else launch.template operator()<8,2,false>();
}
}
void quantize_a1s1_pair(PquantOperands,PquantOperands,PquantA8Workspace,PquantA8Workspace,PquantDomains,PquantDomains,const __hip_bfloat16*,const __hip_bfloat16*,hipStream_t);
std::size_t pquant_a1s1_pair_bytes(int n,int m,int k,int first,int last){
 if(first>kA1s1S8TokenLimit)return 0;const int t=std::min(last,kA1s1S8TokenLimit),domains=n==4096?2:3;WorkspaceLayoutBuilder layout;
 if(t>8){allocate_pquant_a8(layout,n,k,t,true,domains,true);allocate_pquant_a8(layout,m,k,t,true,domains,true);}
 const auto bf16=std::size_t(domains)*2*std::min(t,8)*k*2+512;
 return std::max(layout.peak_bytes(),bf16);
}
void pquant_a1s1_pair(const Tensor& x,const Weight& a,const Weight& b,std::span<const Tensor> out,MemoryArena& ws,hipStream_t stream){
 validate_pquant_weight(a);validate_pquant_weight(b);auto scope=ws.scope();auto pa=pquant_operands(x,a),pb=pquant_operands(x,b);
 const PquantDomains ad=a.n==4096?PquantDomains{2,{0,2048,0,0}}:PquantDomains{3,{0,6144,6656,0}};
 const PquantDomains bd=a.n==4096?PquantDomains{2,{0,6144,0,0}}:PquantDomains{3,{0,6144,6656,0}};
 if(x.ne[1]>8){
  auto aa=allocate_pquant_a8(ws,a.n,a.k,x.ne[1],true,ad.count,true),ab=allocate_pquant_a8(ws,b.n,b.k,x.ne[1],true,bd.count,true);
  quantize_a1s1_pair(pa,pb,aa,ab,ad,bd,static_cast<const __hip_bfloat16*>(a.rotation_signs),static_cast<const __hip_bfloat16*>(b.rotation_signs),stream);
  const auto view=[&](int i,int off){return LinearBf16StridedOutput{static_cast<__hip_bfloat16*>(out[i].data),out[i].ne[0],off};};
  const auto launch=[&]<int Bits>(PquantOperands p,PquantA8Workspace aw,PquantDomains ds,PairOutput dest){launch_a1s1_s8_tile<Bits,true>(p,aw,dest,LinearIdentityEpilogue{},0,p.rows,stream,ds);};
  if(a.n==4096){launch.template operator()<4>(pa,aa,ad,{view(0,0),view(0,0),4096});launch.template operator()<5>(pb,ab,bd,{view(0,4096),view(1,0),6144});}
  else {launch.template operator()<4>(pa,aa,ad,{view(0,0),view(1,0),6144});launch.template operator()<5>(pb,ab,bd,{view(2,0),view(3,0),6144});}
  CUDA_CHECK(hipGetLastError());return;
 }
 auto* ax=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(ad.count)*x.ne[1]*a.k*2,256).data);
 auto* bx=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(bd.count)*x.ne[1]*b.k*2,256).data);
 rotate_prepare_a1s1_pair<<<dim3(a.k/512,x.ne[1],2),512,0,stream>>>(pa,pb,ad,bd,static_cast<const __hip_bfloat16*>(a.rotation_signs),static_cast<const __hip_bfloat16*>(b.rotation_signs),ax,bx);
 pa.x=ax;pb.x=bx;
 const auto view=[&](int i,int off){return LinearBf16StridedOutput{static_cast<__hip_bfloat16*>(out[i].data),out[i].ne[0],off};};
 const PairOutput ao = a.n == 4096 ? PairOutput{view(0,0),view(0,0),4096}
                                   : PairOutput{view(0,0),view(1,0),6144};
 const PairOutput bo = a.n == 4096 ? PairOutput{view(0,4096),view(1,0),6144}
                                   : PairOutput{view(2,0),view(3,0),6144};
 if(x.ne[1]<=2){
  if(x.ne[1]==1)a1s1_pair_simt_joint<1,4><<<a.n+b.n,128,0,stream>>>(pa,pb,ad,bd,ao,bo);
  else a1s1_pair_simt_joint<2,2><<<(a.n+b.n)/2,128,0,stream>>>(pa,pb,ad,bd,ao,bo);
  CUDA_CHECK(hipGetLastError());return;
 }
 const bool tiled_a = a1s1_tiled(a), tiled_b = a1s1_tiled(b);
 const bool narrow_qkv = a.n == 4096 && b.n == 12288;
 const bool narrow_mixer = a.n == 7168 && b.n == 7168;
 if (x.ne[1] == 4 && a.k == 5120 && b.k == 5120 && tiled_a && tiled_b &&
     (narrow_qkv || narrow_mixer) && verifier_schedule().joint_qkv) {
     const int blocks = (a.n + b.n) / JointPairBase::kBlockRows;
     if (narrow_qkv)
         a1s1_pair_mma_joint<true>
             <<<blocks, JointPairBase::kThreads, 0, stream>>>(pa, pb, ad, bd, ao, bo);
     else
         a1s1_pair_mma_joint<false>
             <<<blocks, JointPairBase::kThreads, 0, stream>>>(pa, pb, ad, bd, ao, bo);
     CUDA_CHECK(hipGetLastError());
     return;
 }
 launch_a1s1_pair<4>(pa,ad,ao,stream,tiled_a);
 launch_a1s1_pair<5>(pb,bd,bo,stream,tiled_b);
 CUDA_CHECK(hipGetLastError());
}
void pquant_a16_a1s1(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,int operation){
 validate_pquant_weight(w);auto scope=ws.scope();auto p=pquant_operands(x,w);
 if(a1s1_tiled(w) && x.ne[1]>8)throw std::invalid_argument("tiled A1S1 A16 requires a short token tile");
 auto* input=prepare_input(x,w,ws,p,stream);auto domains=pquant_domains(w.n);
 if(operation==2 && domains.count!=2)throw std::invalid_argument("A1S1 SwiGLU requires paired domains");
 const int rows=w.n/2;float* gates=operation==2?static_cast<float*>(ws.alloc_bytes(std::size_t(rows)*x.ne[1]*4,256).data):nullptr;
 const bool tiled = a1s1_tiled(w);
 const auto launch=[&]<int Bits,int T>(){
  for(int d=0;d<domains.count;++d){const int begin=domains.begin[d],end=d+1<domains.count?domains.begin[d+1]:w.n;const auto* a=input+std::int64_t(d)*x.ne[1]*w.k;
   if(operation==2){if(!d)a1s1_sliced_launch<Bits,T>(p,a,begin,rows,FloatOut{gates,rows},LinearIdentityEpilogue{},stream,tiled);
    else a1s1_sliced_launch<Bits,T>(p,a,begin,rows,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),rows},UpSwiGlu{gates,rows},stream,tiled);}
   else {LinearBf16StridedOutput output{static_cast<__hip_bfloat16*>(out.data),w.n,begin};
    if(operation==1)a1s1_sliced_launch<Bits,T>(p,a,begin,end-begin,output,LinearResidualAddEpilogue{{static_cast<const __hip_bfloat16*>(out.data),w.n,begin}},stream,tiled);
    else a1s1_sliced_launch<Bits,T>(p,a,begin,end-begin,output,LinearIdentityEpilogue{},stream,tiled);}
  }
 };
 const auto bits=[&]<int B>(){if(x.ne[1]<=8)launch.template operator()<B,8>();else if(x.ne[1]<=16)launch.template operator()<B,16>();else if(x.ne[1]<=24)launch.template operator()<B,24>();else launch.template operator()<B,32>();};
 if(channel_bits(w.qtype)==4)bits.template operator()<4>();else if(channel_bits(w.qtype)==5)bits.template operator()<5>();else bits.template operator()<6>();
 CUDA_CHECK(hipGetLastError());
}
namespace {
__global__ void g16_materialized_swiglu(const float* x,__hip_bfloat16* y,int n,int tokens){
 const auto i=std::int64_t(blockIdx.x)*256+threadIdx.x;if(i>=std::int64_t(n/2)*tokens)return;
 const int t=i/(n/2),row=i%(n/2);y[i]=__float2bfloat16_rn(common::silu(x[std::int64_t(t)*n+row])*x[std::int64_t(t)*n+row+n/2]);
}
}
void pquant_native_q4_swiglu(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream){
 validate_pquant_weight(w);auto scope=ws.scope();auto p=pquant_operands(x,w);const int cols=std::min(int(x.ne[1]),128);
 auto* input=prepare_input(x,w,ws,p,stream);auto* temp=static_cast<float*>(ws.alloc_bytes(std::size_t(w.n)*cols*4,256).data);
 const auto launch=[&]<class S>(){
  g16_native_q4_mma_kernel<S,false><<<dim3(w.n/S::kBlockRows,(cols+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,0,stream>>>(input,p.codes,p.high,p.scales,pquant_domains(w.n),FloatOut{temp,w.n},LinearIdentityEpilogue{},w.n,w.k,cols,w.k,0,x.ne[1]);
 };
 if(cols<=80)launch.template operator()<int4_instances::MmaR64T80K64Wr16Wt40S2A2B1>();
 else if(cols<=96)launch.template operator()<int4_instances::MmaR64T96K64Wr32Wt16S2A2B1>();
 else launch.template operator()<int4_instances::MmaR64T128K64Wr64Wt32S2A2B1>();
 g16_materialized_swiglu<<<(std::int64_t(w.n/2)*cols+255)/256,256,0,stream>>>(temp,static_cast<__hip_bfloat16*>(out.data),w.n,cols);
 if(x.ne[1]>cols){auto tail_x=x.slice(1,cols,x.ne[1]-cols);auto tail_y=out.slice(1,cols,x.ne[1]-cols);pquant_a16_g16(tail_x,w,tail_y,ws,stream,2);}
 CUDA_CHECK(hipGetLastError());
}
void pquant_a16_matrix(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,int operation) {
    validate_pquant_weight(w);auto scope=ws.scope();auto p=pquant_operands(x,w);
    auto* input=prepare_input(x,w,ws,p,stream);const auto domains=pquant_domains(w.n);
    const int rows=w.n/domains.count;const bool compact=w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16||w.qtype==QType::PQ_INT4_G8_INT4_BF16;
    if(w.qtype==QType::PQ_INT4_G8_INT4_BF16&&operation==2&&p.k==5120&&p.tokens<=4){
      p.x=input;
      shi4_paired_bf16_tc<<<rows/16,256,0,stream>>>(p,static_cast<__hip_bfloat16*>(out.data));
      CUDA_CHECK(hipGetLastError());return;
    }
    if(!compact&&operation==0&&domains.count>1&&(p.tokens<=8||w.k>=5120||p.tokens<=16)){
      p.x=input;
      launch_domain_projection(p,domains,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},stream);
      CUDA_CHECK(hipGetLastError());return;
    }
    float* gates=nullptr;if(operation==2)gates=static_cast<float*>(ws.alloc_bytes(std::size_t(rows)*x.ne[1]*4,256).data);
    for(int d=0;d<domains.count;++d) {
        const int begin=domains.begin[d],end=d+1<domains.count?domains.begin[d+1]:w.n;
        const auto* a=input+std::int64_t(d)*x.ne[1]*w.k;
        if(operation==2) {
            if(!d)contract(compact,p,a,begin,rows,FloatOut{gates,rows},LinearIdentityEpilogue{},stream);
            else contract(compact,p,a,begin,rows,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),rows},UpSwiGlu{gates,rows},stream);
        } else {
            LinearBf16StridedOutput output{static_cast<__hip_bfloat16*>(out.data),w.n,begin};
            if(operation==1)contract(compact,p,a,begin,end-begin,output,LinearResidualAddEpilogue{{static_cast<const __hip_bfloat16*>(out.data),w.n,begin}},stream);
            else contract(compact,p,a,begin,end-begin,output,LinearIdentityEpilogue{},stream);
        }
    }
    CUDA_CHECK(hipGetLastError());
}
void pquant_a16_split(const Tensor& x,const Weight& w,std::span<const Tensor> out,MemoryArena& ws,hipStream_t stream) {
    if (float_rows_weight(w)) return float_split(x, w, out, &ws, stream);
    validate_pquant_weight(w,w.n==12288&&w.k==2048&&x.ne[1]>32);auto scope=ws.scope();auto p=pquant_operands(x,w);
    if (w.n == 9216 && w.k == 2048 && w.unit_pquant_input_scales && out.size() == 3 &&
        out[0].ne[0] == 8192 && out[1].ne[0] == 512 && out[2].ne[0] == 512) {
        // Q, K, and V use the same rotated activation. Write their native
        // strides directly instead of copying slices of a joined output.
        if (w.rotation_signs) {
            auto rotated = ws.alloc_bytes(std::size_t(x.ne[1]) * w.k * sizeof(__hip_bfloat16), 256);
            auto* input = static_cast<__hip_bfloat16*>(rotated.data);
            rotate_prepare_a1s1<<<dim3(w.k / 512, x.ne[1]), 512, 0, stream>>>(
                p, PquantDomains{}, static_cast<const __hip_bfloat16*>(w.rotation_signs), input);
            p.x = input;
        }
        LinearBf16SegmentedOutput<8192,512,512> output{{static_cast<__hip_bfloat16*>(out[0].data),
            static_cast<__hip_bfloat16*>(out[1].data), static_cast<__hip_bfloat16*>(out[2].data)}};
        launch_domain_projection(p, PquantDomains{}, output, stream);
        CUDA_CHECK(hipGetLastError());
        return;
    }
    if (w.n == 12288 && w.k == 2048 && w.unit_pquant_input_scales &&
        !w.rotation_signs && !w.pre_rotation_scales && out.size() == 2 &&
        out[0].ne[0] == 8192 && out[1].ne[0] == 4096 && p.tokens <= 32) {
        const LinearBf16SegmentedOutput<8192,4096> output{{
            static_cast<__hip_bfloat16*>(out[0].data), static_cast<__hip_bfloat16*>(out[1].data)}};
        if (p.tokens == 4) {
            using Base = A16SlicedKMmaSchedule<8,8,2,Cache::ca,Cache::cg,
                                               SlicedActivationStage::PaddedZero,2>;
            using Schedule = ScheduleInstance<Base,2048,4,true>;
            domain_sliced_projection<Schedule><<<p.rows/16, Schedule::kThreads, 0, stream>>>(
                p, PquantDomains{}, output);
        } else {
            launch_domain_projection(p, PquantDomains{}, output, stream);
        }
        CUDA_CHECK(hipGetLastError());
        return;
    }
    auto* input=prepare_input(x,w,ws,p,stream);const auto domains=pquant_domains(w.n);
    const bool four_column_tile = w.k == 2048 && x.ne[1] == 4 && domains.count == 2;
    if(w.k<5120 && !four_column_tile){
        for(int d=0;d<domains.count;++d){const int begin=domains.begin[d],end=d+1<domains.count?domains.begin[d+1]:w.n;
            contract(false,p,input+std::int64_t(d)*x.ne[1]*w.k,begin,end-begin,
                LinearBf16Output{static_cast<__hip_bfloat16*>(out[d].data),end-begin},LinearIdentityEpilogue{},stream);
        }
        CUDA_CHECK(hipGetLastError());return;
    }
    DomainOutput output{};output.count=domains.count;
    for(int d=0;d<domains.count;++d){
        output.begin[d]=domains.begin[d];
        output.rows[d]=(d+1<domains.count?domains.begin[d+1]:w.n)-domains.begin[d];
        output.data[d]=static_cast<__hip_bfloat16*>(out[d].data);
    }
    p.x=input;
    if (four_column_tile) {
        // Both projection domains use the same four input columns. One launch
        // covers both output ranges while preserving each domain's input scale.
        using Base = A16SlicedKMmaSchedule<8,8,2,Cache::ca,Cache::cg,
                                           SlicedActivationStage::PaddedZero,2>;
        using Schedule = ScheduleInstance<Base,2048,4,true>;
        static_assert(Schedule::kSharedBytes <= 48*1024);
        domain_sliced_projection<Schedule><<<p.rows/16, Schedule::kThreads, 0, stream>>>(p, domains, output);
    } else {
        launch_domain_projection(p,domains,output,stream);
    }
    CUDA_CHECK(hipGetLastError());
}
void prepare_pquant_a16_input(const Tensor& x,const Weight& w,void* scratch,hipStream_t stream) {
    const auto p=pquant_operands(x,w);
    prepare<<<dim3((std::int64_t(x.ne[1])*w.k+2047)/2048,pquant_domain_count(w.n)),256,0,stream>>>(p,pquant_domains(w.n),static_cast<__hip_bfloat16*>(scratch));
}
namespace {
__global__ void decode_dense_bf16(PquantOperands p,__hip_bfloat16* output,int bits,bool wide) {
    const auto i=(std::int64_t(blockIdx.x)*256+threadIdx.x)*4;
    if(i>=std::int64_t(p.rows)*p.k)return;
    if(p.offsets){
        const int row=i/p.k;const auto* scales=p.scales+std::int64_t(row/128)*(128+p.k);
        const float main=__bfloat162float(scales[row%128])*(wide?16.f:4.f),corr=__bfloat162float(p.correction_scales[row]),offset=__bfloat162float(p.offsets[row]);
        for(int j=0;j<4;++j){const int col=i%p.k+j;
            const int uq=(p.codes[std::int64_t(row)*p.k/2+col/2]>>(4*(col&1)))&15;
            const int rb=wide?4:2,group=col/8,ur=(p.high[std::int64_t(row)*p.k/(wide?16:32)+group/(8/rb)]>>(rb*(group%(8/rb))))&((1<<rb)-1);
            output[i+j]=__float2bfloat16_rn(main*((uq^8)-8)+corr*((ur^(1<<(rb-1)))-(1<<(rb-1)))+offset);
        }return;
    }
    const unsigned codes=channel_four(p.codes,p.high,i/p.k,i%p.k,p.k,bits,true,true);
    auto* dst=reinterpret_cast<unsigned*>(output+i);
    dst[0]=pquant_s8_pair_to_bf16(codes&65535u);
    dst[1]=pquant_s8_pair_to_bf16(codes>>16);
}
__global__ void dense_bf16_finish(PquantOperands p,const float* accum,__hip_bfloat16* out,int operation) {
    const auto i=std::int64_t(blockIdx.x)*256+threadIdx.x;
    const int rows=operation==2?p.rows/2:p.rows;
    if(i>=std::int64_t(rows)*p.tokens)return;
    const int row=i%rows,token=i/rows;
    const auto co=[&](int r){return p.offsets?1.f:__bfloat162float(p.scales[std::int64_t(r/128)*(128+p.k)+r%128]);};
    float value=accum[std::int64_t(token)*p.rows+row]*co(row);
    if(operation==2) value=common::silu(value)*(accum[std::int64_t(token)*p.rows+row+rows]*co(row+rows));
    else if(operation==1)value+=__bfloat162float(out[i]);
    out[i]=__float2bfloat16_rn(value);
}
}
void pquant_bf16_blas(const __hip_bfloat16*,const __hip_bfloat16*,float*,int,int,int,int,void*,hipStream_t);
void pquant_a16_dense(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,int operation) {
    validate_pquant_weight(w);auto scope=ws.scope();const auto p=pquant_operands(x,w);
    auto domains=pquant_domains(w.n);if(w.a4_offsets && operation==2){domains.count=2;domains.begin[0]=0;domains.begin[1]=w.n/2;}
    auto* input=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(domains.count)*x.ne[1]*w.k*2,256).data);
    auto* weights=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(w.n)*w.k*2,256).data);
    auto* accum=static_cast<float*>(ws.alloc_bytes(std::size_t(w.n)*x.ne[1]*4,256).data);
    void* library=ws.alloc_bytes(4<<20,256).data;
    prepare<<<dim3((std::int64_t(x.ne[1])*w.k+2047)/2048,domains.count),256,0,stream>>>(p,domains,input);
    decode_dense_bf16<<<(std::int64_t(w.n)*w.k+1023)/1024,256,0,stream>>>(p,weights,channel_bits(w.qtype),w.qtype==QType::PQ_INT4_G8_INT4_BF16);
    for(int d=0;d<domains.count;++d) {
        const int begin=domains.begin[d],end=d+1<domains.count?domains.begin[d+1]:w.n;
        pquant_bf16_blas(weights+std::int64_t(begin)*w.k,input+std::int64_t(d)*x.ne[1]*w.k,
            accum+begin,end-begin,w.k,x.ne[1],w.n,library,stream);
    }
    const int rows=operation==2?w.n/2:w.n;
    dense_bf16_finish<<<(std::int64_t(rows)*x.ne[1]+255)/256,256,0,stream>>>(p,accum,static_cast<__hip_bfloat16*>(out.data),operation);
    CUDA_CHECK(hipGetLastError());
}
void pquant_a16_gdn(const Tensor& x,const Weight& w,Tensor& qkv,Tensor& z,void* scratch,hipStream_t stream) {
    auto p=pquant_operands(x,w);auto* input=static_cast<__hip_bfloat16*>(scratch);
    const auto domains=pquant_domains(w.n);
    const int first=domains.begin[1],second=w.n-first;
    if(domains.count!=2 || qkv.ne[0]!=first || z.ne[0]!=second)throw std::invalid_argument("pquant GDN: invalid projection segments");
    // For a short tile, the joint launch and the separate launches use
    // the same K partitions. Keep the established wider-tile reductions.
    const bool joint = w.k >= 5120 || (w.shared_pquant_input_scales && p.tokens <= 16);
    const auto activation_domains = pquant_domains(w.n, joint && w.shared_pquant_input_scales);
    prepare<<<dim3((std::int64_t(x.ne[1])*w.k+2047)/2048,activation_domains.count),256,0,stream>>>(
        p,activation_domains,input);
    if(!joint){
        contract(false,p,input,0,first,LinearBf16Output{static_cast<__hip_bfloat16*>(qkv.data),first},LinearIdentityEpilogue{},stream);
        contract(false,p,input+std::int64_t(x.ne[1])*w.k,first,second,LinearBf16Output{static_cast<__hip_bfloat16*>(z.data),second},LinearIdentityEpilogue{},stream);
        CUDA_CHECK(hipGetLastError());return;
    }
    DomainOutput output{};output.count=2;
    output.data[0]=static_cast<__hip_bfloat16*>(qkv.data);output.data[1]=static_cast<__hip_bfloat16*>(z.data);
    output.begin[1]=first;output.rows[0]=first;output.rows[1]=second;
    p.x=input;launch_domain_projection(p,activation_domains,output,stream);
    CUDA_CHECK(hipGetLastError());
}
} // namespace shifter_native::ops::detail
