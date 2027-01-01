#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/activation_policy.h"
#include "shifter/native/include/shifter_native/ops/projection_phase.h"
#include "shifter/kernels/hip/linear/pquant/float_rows.h"
#include "shifter/kernels/hip/linear/pquant/verifier_schedule.h"
#include "shifter/kernels/hip/common/cuda/memory.cuh"
#include "shifter/kernels/hip/linear/pquant/products/products.h"
#include "shifter/kernels/hip/linear/pquant/products/compact_sq2.cuh"
#include "shifter/kernels/hip/linear/pquant/balanced_three.h"
#include "shifter/kernels/hip/linear/pquant/balanced_a8.cuh"
#include "shifter/kernels/hip/linear/pquant/balanced_a16.cuh"
#include "shifter/kernels/hip/linear/pquant/balanced_tile_s8.cuh"
#include "shifter/kernels/hip/linear/pquant/balanced_schedule.h"
#include "shifter/kernels/hip/linear/pquant/rmsnorm_swiglu.h"
#include "shifter/kernels/hip/linear/pquant/a1s1_grouped_a8.cuh"
#include "shifter/kernels/hip/linear/pquant/a1s1_s8_sliced.cuh"
#include "shifter/kernels/hip/linear/pquant/a1s1_tile_layout.cuh"
#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include "shifter/kernels/hip/linear/pquant/g16_small_a8.cuh"
#include "shifter/kernels/hip/linear/pquant/g16_pair_native.cuh"
#include "shifter/kernels/hip/linear/pquant/g16_split.cuh"
#include "shifter/kernels/hip/common/host/operands.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/packed_tiling.h"
#include "shifter/kernels/hip/linear/pquant/a8.cuh"
#include "shifter/kernels/hip/linear/pquant/hc_down_igemm.cuh"
#include "shifter/kernels/hip/linear/pquant/a16_gemv.cuh"
#include "shifter/kernels/hip/linear/pquant/rotate_link.cuh"
#include "shifter/kernels/hip/linear/pquant/g16_pair.cuh"
#include "shifter/kernels/hip/linear/pquant/channel.cuh"
#include "shifter/kernels/hip/linear/pquant/a4.h"
#include "shifter/kernels/hip/linear/pquant/a16_matrix.h"
#include "shifter/kernels/hip/linear/pquant/a16_policy.h"
#include "shifter/recipes/types/hip/native/core/arena.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#define SHQ_CUDA_ENABLE_PDL SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH
#include "shifter_quant/hip/packed_a8_prepare.cuh"
#undef SHQ_CUDA_ENABLE_PDL
namespace shifter_native::ops::detail {
void quantize_pquant_outliers(PquantOperands,PquantA8Workspace,PquantDomains,hipStream_t);
void quantize_pquant_rotated_outliers(PquantOperands,PquantA8Workspace,PquantDomains,const __hip_bfloat16*,hipStream_t);
void validate_pquant_weight(const Weight& w, bool reads_tiles) {
    const bool compact=w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16 || shifted_channel(w.qtype);
    const auto aligned=[](const void* p,int a){return p && reinterpret_cast<std::uintptr_t>(p)%a==0;};
    const bool tiled = a1s1_tiled(w) && appended_channel(w.qtype) && !g16_channel(w.qtype);
    const bool balanced_tiled = w.layout == kBalancedTiledLayout &&
        w.qtype == QType::PQ_INT4_G8_INT4_BF16 && w.pre_rotation_scales && w.shi_three_aux;
    const bool packed_balanced = packed_balanced_layout(w.layout) &&
        w.qtype == QType::PQ_INT8_CHANNEL_BF16 && w.pre_rotation_scales;
    const bool valid_planes = packed_balanced ? aligned(w.qhigh,4)
                             : a1s1_tiled(w) ? tiled && !w.qhigh
                             : compact ? aligned(w.qhigh,16) : !w.qhigh;
    if(!is_pquant(w.qtype)||(w.layout!=QuantLayout::PquantChannelM128 && !(reads_tiles && w.layout==QuantLayout::PquantChannelM128Tiles) && !tiled && !balanced_tiled && !packed_balanced)||w.ndim!=2||
       w.n<=0||w.k<=0||w.n%128||w.k%512||w.shape[0]!=w.n||w.shape[1]!=w.k||
       w.padded_shape[0]!=w.n||w.padded_shape[1]!=w.k||w.scale_dtype!=DType::BF16||
       (w.scale_nb[1]!=2LL*(128+w.k) && !(w.pre_rotation_scales && w.qtype==QType::PQ_INT4_G8_INT4_BF16 && w.scale_nb[1]==256))||!aligned(w.qdata,16)||!aligned(w.scales,16)||
       !valid_planes)
        throw std::invalid_argument("pquant: invalid integer-channel weight representation");
    if(w.pre_rotation_scales && (!aligned(w.pre_rotation_scales,16)||!aligned(w.rotation_signs,16)))throw std::invalid_argument("balanced H512 requires aligned pre-scales and signs");
    if(bool(w.a4_correction_scales)!=bool(w.a4_offsets) ||
       (w.a4_offsets && ((w.qtype!=QType::PQ_INT4_G8_INT2_BF16 && w.qtype!=QType::PQ_INT4_G8_INT4_BF16) || !aligned(w.a4_offsets,16) || !aligned(w.a4_correction_scales,16))))
        throw std::invalid_argument("pquant: invalid double-S4 affine parameters");
}
void prepare_a1s1_tiled_weight(Weight& w, void* scratch, std::size_t scratch_bytes,
                               hipStream_t stream) {
    validate_pquant_weight(w);
    const auto bits=channel_bits(w.qtype);
    const auto elements=std::size_t(w.n)*w.k;
    const auto code_bytes=elements*bits/8;
    const auto bytes=code_bytes+elements/32;
    const auto* codes=static_cast<const unsigned char*>(w.qdata);
    const auto* states=static_cast<const unsigned char*>(w.qhigh);
    if (a1s1_tiled(w) || !appended_channel(w.qtype) || g16_channel(w.qtype) ||
        w.qdata != w.payload || states != codes+code_bytes || w.payload_bytes < bytes ||
        !scratch || scratch_bytes < bytes)
        throw std::invalid_argument("tiled A1S1 requires a complete contiguous packed weight");
    const auto launch=[&]<int Bits>() {
        using Layout=A1s1TileLayout<Bits>;
        a1s1_convert_tile_layout<Bits,true><<<dim3(w.n/Layout::rows,w.k/Layout::columns),256,0,stream>>>(
            codes,states,static_cast<unsigned char*>(scratch),nullptr,w.k);
    };
    if (bits==4) launch.template operator()<4>();
    else if (bits==5) launch.template operator()<5>();
    else launch.template operator()<6>();
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipMemcpyAsync(const_cast<unsigned char*>(codes),scratch,bytes,
                               hipMemcpyDeviceToDevice,stream));
    w.qhigh=nullptr;
    w.layout=kA1s1TiledLayout;
}
static std::size_t pquant_capacity_base(QType type,int rows,int k,int first,int last,bool allow_a4) {
    if(!is_pquant(type)||rows<=0||rows%128||k<=0||k%512||first<=0||last<first)
        throw std::invalid_argument("pquant: unsupported geometry/token interval");
    if(shifted_channel(type)) {
        auto bytes=std::size_t(rows)*k+256+pquant_capacity(QType::PQ_INT8_CHANNEL_BF16,rows,k,first,last,false);
        if((type==QType::PQ_INT4_G8_INT2_BF16 || type==QType::PQ_INT4_G8_INT4_BF16) || (g16_channel(type)&&last>=32))bytes=std::max(bytes,pquant_a16_dense_bytes(rows,k,last));
        if(g16_channel(type)&&first<=128&&last>=17){
            const int t=std::min(last,128);
            if(t>=first)bytes=std::max(bytes,pquant_a8_bytes(rows,k,t,true)+std::size_t(rows)*t*4*sizeof(int)+512);
        }
        if(g16_channel(type)&&first<=32&&last>=17&&k%1024==0){
            const int t=std::min(last,32);
            bytes=std::max(bytes,pquant_a8_bytes(rows,k,t,true)+std::size_t(rows)*t*8*sizeof(int)+512);
        }
        if((type==QType::PQ_INT4_G8_INT2_BF16 || type==QType::PQ_INT4_G8_INT4_BF16) && allow_a4 && k==5120 && last>=17)bytes=std::max(bytes,pquant_g8_double_bytes(rows,k,last)+256);
        if(type==QType::PQ_INT4_G8_INT4_BF16 && (k==5120||k==17408))bytes=std::max({bytes,shi4_static_workspace_bytes(rows,k,last),shi4_three_workspace_bytes(rows,k,last)});
        if(type==QType::PQ_INT4_G8_INT4_BF16 && allow_a4)bytes=std::max(bytes,balanced_three_workspace_bytes(rows,k,last));
        return bytes;
    }
    const auto rotation=type==QType::PQ_INT4_G4_INT2_H512_BF16 ? std::size_t(last)*k*sizeof(float) : 0;
    auto compute=last>=1 ? pquant_a16_matrix_bytes(rows,k,last)+256 : 0;
    if(last>=1)compute=std::max(compute,pquant_a8_bytes(rows,k,last,type==QType::PQ_INT8_CHANNEL_BF16)+256);
    if(allow_a4&&type==QType::PQ_INT4_G4_INT2_H512_BF16&&last>=17)
        compute=std::max(compute,pquant_a4_bytes(rows,k,last)+256);
    return rotation+compute;
}
std::size_t pquant_capacity(QType type,int rows,int k,int first,int last,bool allow_a4) {
    const auto existing = (type==QType::PQ_INT4_G8_INT4_BF16 ? size_t(rows/128)*(128+k)*2+256 : 0)+std::max(pquant_capacity_base(type,rows,k,first,last,allow_a4)+std::size_t(last)*k*2+256,first<=2?a1s1_grouped_a8_bytes(rows,k,std::min(last,2)):std::size_t(0));
    if (type != QType::PQ_INT8_CHANNEL_BF16 && type != QType::PQ_INT4_G8_INT4_BF16)
        return existing;
    // Some balanced SHI views carry two compact scale domains in the layout.
    const int domains = std::max(2, pquant_domain_count(rows));
    return std::max(existing, std::size_t(domains) * last * k * sizeof(__hip_bfloat16) + 255);
}
void quantize_pquant_a8(const Tensor& x,const Weight& w,const float* rotated,PquantA8Workspace a,hipStream_t stream) {
    const auto domains=pquant_domains(w.n,a.shared_input_scales);
    if(a.outliers.counts){
        if(w.rotation_signs)quantize_pquant_rotated_outliers(pquant_operands(x,w,rotated),a,domains,static_cast<const __hip_bfloat16*>(w.rotation_signs),stream);
        else quantize_pquant_outliers(pquant_operands(x,w,rotated),a,domains,stream);return;
    }
    const auto launch=[&]<int K>() {
        if(a.residual)quantize_integer_pairs<K,true><<<dim3(x.ne[1],domains.count),256,0,stream>>>(pquant_operands(x,w,rotated),a,domains);
        else quantize_integer_pairs<K,false><<<dim3(x.ne[1],domains.count),256,0,stream>>>(pquant_operands(x,w,rotated),a,domains);
    };
    switch(w.k) {
    case 5120:launch.template operator()<5120>();break;
    case 6144:launch.template operator()<6144>();break;
    case 17408:launch.template operator()<17408>();break;
    default:quantize_a8_kernel<<<dim3(x.ne[1],domains.count),512,0,stream>>>(pquant_operands(x,w,rotated),a,domains);
    }
}
namespace {
// Each warp owns a row in the shared-scale, unprotected A8 binding.
template<bool Overlap>
__global__ __launch_bounds__(128) void flat_int8_gemv(PquantOperands p,
    PquantA8Workspace a, __hip_bfloat16* output) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    const int vectors = p.k / 16;
    const auto* weights = reinterpret_cast<const int4*>(p.codes) + std::int64_t(row) * vectors;
    if constexpr (Overlap) {
        const auto* row_start = reinterpret_cast<const char*>(weights);
        for (int byte = lane * 128; byte < p.k; byte += 32 * 128)
            ((void)(row_start + byte));
        pdl::wait_for_dependencies();
    }
    const auto* activation = reinterpret_cast<const int4*>(a.codes);
    int even = 0, odd = 0;
    for (int i = lane; i < vectors; i += 32) {
        const auto w = weights[i], x = activation[i];
        even = __dp4a(w.x,x.x,even);
        odd = __dp4a(w.y,x.y,odd);
        even = __dp4a(w.z,x.z,even);
        odd = __dp4a(w.w,x.w,odd);
    }
    int sum = even + odd;
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffff,sum,offset);
    if (!lane) {
        const float weight_scale = __bfloat162float(*pquant_output_scales(p,row));
        output[row] = __float2bfloat16_rn((float(sum) * a.scales[0]) * weight_scale);
    }
}

template<int Tokens>
__global__ __launch_bounds__(128) void flat_int8_narrow_batch(PquantOperands p,
    PquantA8Workspace a, __hip_bfloat16* output) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    const int vectors = p.k / 16;
    const auto* weights = reinterpret_cast<const int4*>(p.codes) + std::int64_t(row) * vectors;
    const auto* activation = reinterpret_cast<const int4*>(a.codes);
    int sum[Tokens]{}, alternate[Tokens]{};
    for (int i = lane; i < vectors; i += 32) {
        const auto w = weights[i];
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto x = activation[t * vectors + i];
            sum[t] = __dp4a(w.x, x.x, sum[t]);
            alternate[t] = __dp4a(w.y, x.y, alternate[t]);
            sum[t] = __dp4a(w.z, x.z, sum[t]);
            alternate[t] = __dp4a(w.w, x.w, alternate[t]);
        }
    }
    const float wscale = __bfloat162float(*pquant_output_scales(p,row));
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        int product = sum[t] + alternate[t];
        for (int offset = 16; offset; offset /= 2)
            product += __shfl_down_sync(0xffffffff, product, offset);
        if (!lane)
            output[std::int64_t(t) * p.rows + row] =
                __float2bfloat16_rn((float(product) * a.scales[t]) * wscale);
    }
}

// Each warp reads both rows in aligned 16-byte groups. The final 256
// coefficients stand for a pair of identical signed INT8 operands.
__global__ __launch_bounds__(256,2) void repeated_tail_gemv(PquantOperands p,
    PquantA8Workspace a, __hip_bfloat16* output) {
    const int lane = threadIdx.x % 32;
    const int first_row = blockIdx.x * 16 + 2 * (threadIdx.x / 32);
    const int vectors = p.k / 16, prefix = vectors - 32, limit = vectors - 16;
    const auto* activation = reinterpret_cast<const int4*>(a.codes);
    int sums[2]{}, tails[2]{};
    for (int i=lane; i<limit; i+=32) {
        const auto x = activation[i];
        #pragma unroll
        for (int r=0; r<2; ++r) {
            const auto* row = reinterpret_cast<const int4*>(p.codes) + std::int64_t(first_row+r)*vectors;
            const auto w = row[i];
            int dot = __dp4a(w.x,x.x,0);
            dot = __dp4a(w.y,x.y,dot);
            dot = __dp4a(w.z,x.z,dot);
            dot = __dp4a(w.w,x.w,dot);
            if (i < prefix) sums[r] += dot;
            else tails[r] += dot;
        }
    }
    #pragma unroll
    for (int r=0; r<2; ++r) {
        int sum = sums[r] + 2*tails[r];
        for (int offset=16; offset; offset/=2)
            sum += __shfl_down_sync(0xffffffff,sum,offset);
        if (!lane) {
            const int row = first_row+r;
            const float scale = __bfloat162float(*pquant_output_scales(p,row));
            output[row] = __float2bfloat16_rn(float(sum) * a.scales[0] * scale);
        }
    }
}

__device__ int4 streaming_head_load(const int4* pointer, std::uint64_t policy) {
    int4 value;
    ([&] { const uint4 v_ = shifter_hip_compat::load<uint4>((pointer), false); (value.x) = v_.x; (value.y) = v_.y; (value.z) = v_.z; (value.w) = v_.w; }());
    return value;
}

__device__ int head_dot4(int4 weight, int4 input, int sum) {
    sum=__dp4a(weight.x,input.x,sum);
    sum=__dp4a(weight.y,input.y,sum);
    sum=__dp4a(weight.z,input.z,sum);
    return __dp4a(weight.w,input.w,sum);
}

// Bias the vocabulary scan toward early L2 eviction so subsequent model
// operations can reuse the cache.
template<int Tokens>
__global__ __launch_bounds__(256,2) void repeated_tail_streaming_gemv(PquantOperands p,
    PquantA8Workspace a, __hip_bfloat16* output) {
    constexpr int vectors = 2560/16, prefix = 2048/16;
    const int lane = threadIdx.x % 32;
    const int first_row = blockIdx.x * 16 + 2 * (threadIdx.x / 32);
    const auto* activation = reinterpret_cast<const int4*>(a.codes);
    const auto policy = common::l2_streaming_policy();
    const auto* first = reinterpret_cast<const int4*>(p.codes) + std::int64_t(first_row)*vectors;
    int sums[2][Tokens]{};
    const auto accumulate = [&]<bool Tail>(int i) {
        const int4 weights[2] = {
            streaming_head_load(first+i,policy),
            streaming_head_load(first+vectors+i,policy),
        };
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto x = activation[t*vectors+i];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if constexpr (Tail) sums[r][t] += 2*head_dot4(weights[r],x,0);
                else sums[r][t] = head_dot4(weights[r],x,sums[r][t]);
            }
        }
    };
    #pragma unroll
    for (int i=lane; i<prefix; i+=32) accumulate.template operator()<false>(i);
    if (lane < 16) accumulate.template operator()<true>(prefix+lane);
    #pragma unroll
    for (int r=0; r<2; ++r) {
        const int row=first_row+r;
        const float scale=__bfloat162float(*pquant_output_scales(p,row));
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            int sum=sums[r][t];
            for (int offset=16; offset; offset/=2)
                sum+=__shfl_down_sync(0xffffffff,sum,offset);
            if (!lane) output[std::int64_t(t)*p.rows+row]=
                __float2bfloat16_rn(float(sum)*a.scales[t]*scale);
        }
    }
}

template<class F> void rotated_projection(const Tensor& x,const Weight& w,MemoryArena& ws,hipStream_t stream,F run) {
    auto scope=ws.scope();auto input=ws.alloc(DType::BF16,{w.k,x.ne[1]},256);
    rotate_pquant_bf16_input(x,w,input,stream);
    Weight plain=w;plain.rotation_signs=nullptr;run(input,plain);CUDA_CHECK(hipGetLastError());
}
template<class Output,class Epilogue,class RowPolicy=PquantIdentityRows>
void contract(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena* ws,
              hipStream_t stream,RowPolicy rows={},bool allow_a8=false) {
    validate_pquant_weight(w);
    const auto limit = allow_a8 ? LinearPolicy::AllowA8 : LinearPolicy::A16Only;
    const int a8_minimum = x.ne[1] == 1 ||
        (w.head_int8_activations && w.qtype != QType::PQ_INT4_G4_INT2_H512_BF16) ? 1 : 17;
    const auto mode = select_projection_activation(limit, x.ne[1], a8_minimum);
    if(w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16) {
        if(!ws)throw std::invalid_argument("pquant H512 requires caller-owned workspace");
        auto scope=ws->scope();
        auto scratch=ws->alloc_bytes(std::size_t(x.ne[1])*w.k*sizeof(float),256);
        auto* rotated=static_cast<float*>(scratch.data);
        auto* signs=reinterpret_cast<const __hip_bfloat16*>(static_cast<const unsigned char*>(w.payload)+w.payload_bytes-2LL*w.k);
        rotate_h512<<<dim3(w.k/512,x.ne[1]),512,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),signs,rotated,w.k);
        const auto p=pquant_operands(x,w,rotated);
        if(mode == ProjectionActivation::A8) {
            auto a=allocate_pquant_a8(*ws,w.n,w.k,x.ne[1]);
            quantize_pquant_a8(x,w,rotated,a,stream);
            launch_pquant_a8<true>(p,a,out,ep,stream,rows);
        } else if(x.ne[1]==1)launch_pquant_a16<true,1>(p,out,ep,stream,rows);
        else launch_pquant_a16<true,4>(p,out,ep,stream,rows);
    } else {
        const auto p=pquant_operands(x,w);
        if(channel_bf16_gemv_supported(w,x.ne[1])) {
            launch_channel_bf16_gemv(p,out,ep,stream,rows,w.unit_pquant_input_scales,channel_window_mma_supported(w,x.ne[1]));
        } else if(mode == ProjectionActivation::A8) {
            if(!ws)throw std::invalid_argument("pquant A8 requires caller-owned workspace");
            auto scope=ws->scope();
            const bool prepared_blas = pquant_vocabulary_transpose(p.codes, p.tokens);
            const auto offset = reinterpret_cast<std::uintptr_t>(p.codes) -
                                reinterpret_cast<std::uintptr_t>(ws->storage().data);
            const bool staged_weights = offset < ws->used();
            auto a = allocate_pquant_a8(*ws, w.n, w.k, x.ne[1], true, -1, prepared_blas,
                                        A8Protection::Eligible, staged_weights);
            if (prepared_blas)
                a.blas_workspace = ws->alloc_bytes(4 * 1024 * 1024, 256).data;
            const bool protected_slices = w.qtype==QType::PQ_INT8_CHANNEL_BF16 &&
                pquant_int8_outlier_protection() && x.ne[1]>=17 && x.ne[1]<=32 &&
                (w.k==2048 || w.k==4096) && w.n<=16384;
            a.shared_input_scales = w.shared_pquant_input_scales && !protected_slices;
            quantize_pquant_a8(x,w,nullptr,a,stream);
            if(protected_slices)
                launch_a1s1_s8_sliced<8>(p,a,out,ep,rows,stream);
            else launch_pquant_a8<false>(p,a,out,ep,stream,rows);
        } else if(x.ne[1]==1)launch_pquant_a16<false,1>(p,out,ep,stream,rows);
        else launch_pquant_a16<false,4>(p,out,ep,stream,rows);
    }
    CUDA_CHECK(hipGetLastError());
}
__global__ void embedding_kernel(const int* ids,PquantOperands p,__hip_bfloat16* out,int count,
                                 const unsigned int* panels) {
    const auto i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=std::int64_t(count)*p.k)return;
    const int row=ids[i/p.k],col=i%p.k;
    const auto* s=p.scales+std::int64_t(row/128)*(128+p.k);
    int code;
    if (panels) {
        const unsigned quad = extended_channel_four<3,8,2,2>(
            p.codes + (panels[row / 128] >> 2), (row % 128) * p.k + (col & ~3));
        const unsigned byte = (quad >> (8 * (col % 4))) & 255u;
        code = int(byte ^ 128u) - 128;
    } else {
        code = reinterpret_cast<const signed char*>(p.codes)[std::int64_t(row) * p.k + col];
    }
    out[i]=__float2bfloat16_rn(float(code)*__bfloat162float(s[row%128])*__bfloat162float(s[128+col]));
}
}
void rotate_pquant_bf16_input(const Tensor& x, const Weight& w, Tensor& out, hipStream_t stream) {
    constexpr int rot_threads=256;
    if(x.ne[1]>=17) {
        shifter_native::pdl::chain::begin(stream);
        rotate_h512_warp_bf16<<<(x.ne[1]*(w.k/512)+rot_threads/32-1)/(rot_threads/32),rot_threads,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),static_cast<const __hip_bfloat16*>(w.rotation_signs),static_cast<__hip_bfloat16*>(out.data),w.k,x.ne[1]);
    } else CUDA_CHECK(shifter_native::pdl::launch_dependent({dim3(w.k/512,x.ne[1]),dim3(512),0,stream},rotate_h512_bf16_link,
        static_cast<const __hip_bfloat16*>(x.data),static_cast<const __hip_bfloat16*>(w.rotation_signs),static_cast<__hip_bfloat16*>(out.data),w.k));
    CUDA_CHECK(hipGetLastError());
}
void rotate_pquant_input(const Tensor& x,const Weight& w,float* out,hipStream_t stream) {
    auto* signs=reinterpret_cast<const __hip_bfloat16*>(static_cast<const unsigned char*>(w.payload)+w.payload_bytes-2LL*w.k);
    rotate_h512<<<dim3(w.k/512,x.ne[1]),512,0,stream>>>(static_cast<const __hip_bfloat16*>(x.data),signs,out,w.k);
}
namespace {
bool packed_balanced(const Weight& weight) {
    return packed_balanced_layout(weight.layout);
}

__global__ void expand_balanced_panels(const unsigned char* codes, const unsigned int* panels,
                                      int columns, bool interleaved_sq2, signed char* output) {
    const int begin = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int count = 128 * columns;
    if (begin >= count) return;
    auto* dst = output + std::int64_t(blockIdx.y) * count + begin;
    *reinterpret_cast<unsigned*>(dst) = packed_channel_four(
        codes, panels, columns, blockIdx.y*128+begin/columns, begin%columns, interleaved_sq2);
}

void expand_balanced_rows(const Weight& w, int first, int rows, signed char* codes,
                          hipStream_t stream) {
    if (!rows) return;
    expand_balanced_panels<<<dim3((128 * w.k + 1023) / 1024, rows / 128), 256, 0, stream>>>(
        static_cast<const unsigned char*>(w.qdata),
        static_cast<const unsigned int*>(w.qhigh) + first / 128, w.k,
        w.layout == QuantLayout::PquantChannelM128CompactProductsH512, codes);
    CUDA_CHECK(hipGetLastError());
}

template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void expanded_balanced_contract(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena* ws,hipStream_t stream,bool allow_a8,Rows rows={},
                                SignedProductDecodeOperand product={}) {
    validate_pquant_weight(w);
    if(!ws || !allow_a8)throw std::invalid_argument("balanced H512 projection requires A8 permission and caller-owned workspace");
    auto scope=ws->scope();
    const bool packed = packed_balanced(w);
    const auto decoded_bytes = std::size_t(w.n) * w.k;
    // Wide batches reuse the staged codes across all columns of the dense GEMM.
    // Keep the fused packed kernel for narrow batches and constrained arenas.
    const bool staged = packed && x.ne[1] >= kPackedBalancedDenseMinTokens &&
        ws->capacity() - ws->used() >= decoded_bytes + 256 + pquant_a8_bytes(w.n,w.k,x.ne[1],true,A8Protection::Disabled);
    auto a=allocate_pquant_a8(*ws,w.n,w.k,x.ne[1],!packed || staged,-1,false,A8Protection::Disabled);
    auto p=pquant_operands(x,w);
    if (staged) {
        auto decoded = ws->alloc_bytes(decoded_bytes, 256);
        expand_balanced_rows(w, 0, w.n, static_cast<signed char*>(decoded.data), stream);
        p.codes = static_cast<const unsigned char*>(decoded.data);
        p.high = nullptr;
    } else if (packed) {
        // In the packed kernel this flag denotes interleaved SQ2 panels.
        p.balanced_tiled = w.layout == QuantLayout::PquantChannelM128CompactProductsH512;
    }
    const auto domains=pquant_domains(w.n);
    const auto launch = [&]<int K>() {
        const dim3 grid(x.ne[1], domains.count);
        const auto* signs = static_cast<const __hip_bfloat16*>(w.rotation_signs);
        const auto* pre = static_cast<const __hip_bfloat16*>(w.pre_rotation_scales);
        const bool narrow = packed && !product.codes && x.ne[1] >= 2 && x.ne[1] <= 4;
        const bool vectorized = narrow && reinterpret_cast<std::uintptr_t>(x.data) % 8 == 0;
        if (vectorized) {
            BalancedA8Transforms transforms{};
            for (int d = 0; d < domains.count; ++d) {
                const int panel = domains.begin[d] / 128;
                transforms.values[d] = {signs, pre + std::int64_t(panel) * K,
                                       p.scales + std::int64_t(panel) * (128 + K) + 128};
            }
            if (!launch_balanced_h512_a8_cooperative<K>(p.x,p.tokens,a,domains.count,transforms,*ws,stream))
                quantize_balanced_h512_a8_registers<K, 512, true><<<grid, 512, 0, stream>>>(p,a,domains,signs,pre,0);
        }
        else if (narrow)
            quantize_balanced_h512_a8_registers<K, 512><<<grid, 512, 0, stream>>>(p,a,domains,signs,pre,0);
        else
            quantize_balanced_h512_a8<K><<<grid, 256, 0, stream>>>(p,a,domains,signs,pre,0);
    };
    switch(w.k){case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;default:throw std::invalid_argument("balanced H512 A8: unsupported input width");}
    if constexpr (std::is_same_v<Output, LinearBf16Output> && !Rows::kPaired) {
        if (product.codes) {
            constexpr int warps = 16;
            packed_signed_product_a8_decode_mma<warps><<<w.n / kPackedA8DecodeRows, warps * 32, 0, stream>>>(
                p, a, domains, out, ep, product);
            CUDA_CHECK(hipGetLastError());
            return;
        }
    }
    if (packed && !staged) launch_packed_channel_a8(p,a,domains,out,ep,stream,rows);
    else launch_pquant_a8<false>(p,a,out,ep,stream,rows);
    CUDA_CHECK(hipGetLastError());
}
template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void g16_small_contract(const Tensor& x,const Weight& w,Output out,Epilogue ep,
                        MemoryArena& ws,hipStream_t stream,bool allow_a8,Rows rows={}) {
    validate_pquant_weight(w);auto scope=ws.scope();const auto p=pquant_operands(x,w);
    const auto launch=[&]<int Bits>() {
        const bool simt_output=!Rows::kPaired&&w.n==5120&&(w.k==6144||w.k==17408);
        if(allow_a8&&!simt_output&&x.ne[1]==1) {
            auto a=allocate_pquant_a8(ws,w.n,w.k,1,true);
            quantize_pquant_a8(x,w,nullptr,a,stream);
            g16_a8_gemv<Bits,Rows::kPaired>
                <<<w.n/16,256,0,stream>>>(p,a,pquant_domains(w.n),out,ep,rows);
        } else if constexpr(!Rows::kPaired) {
            auto* input=static_cast<__hip_bfloat16*>(ws.alloc_bytes(std::size_t(pquant_domain_count(w.n))*w.k*2,256).data);
            prepare_pquant_a16_input(x,w,input,stream);
            if(simt_output)g16_a16_gemv<Bits,1><<<w.n/8,256,0,stream>>>(p,input,pquant_domains(w.n),out,ep);
            else if(w.n>=6144)g16_a16_gemv<Bits,2><<<w.n/4,256,0,stream>>>(p,input,pquant_domains(w.n),out,ep);
            else g16_a16_gemv<Bits,4><<<w.n/2,256,0,stream>>>(p,input,pquant_domains(w.n),out,ep);
        } else {
            pquant_a16_kernel<false,1,Bits,true,true><<<w.n/16,256,0,stream>>>(p,out,ep,rows);
        }
    };
    if(channel_bits(w.qtype)==4)launch.template operator()<4>();else launch.template operator()<5>();
    CUDA_CHECK(hipGetLastError());
}
template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void g16_a8_tile(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena& ws,hipStream_t stream,Rows rows={}){
    validate_pquant_weight(w);auto scope=ws.scope();const auto p=pquant_operands(x,w);
    auto a=allocate_pquant_a8(ws,w.n,w.k,x.ne[1],true,-1,true);quantize_pquant_a8(x,w,nullptr,a,stream);
    const auto launch=[&]<int Bits,int BT,int BR,int BK,int Stages>(){
        constexpr auto fn=pquant_a8_mma_kernel<false,Rows::kPaired,BT,BR,BK,Stages,Bits,Output,Epilogue>;
        const int bytes=common::prepare_shared<sizeof(PquantA8MmaShared<Rows::kPaired,BT,BR,BK,Stages>),fn,true>();
        fn<<<dim3(w.n/BR,(x.ne[1]+BT-1)/BT),BT/8*32,bytes,stream>>>(p,a,pquant_domains(w.n),out,ep);
    };
    const auto bits=[&]<int B>(){
        if constexpr(!Rows::kPaired){
            const auto split=[&]<int BT,int Split>(){
                auto* partial=static_cast<int*>(ws.alloc_bytes(std::size_t(w.n)*x.ne[1]*Split*sizeof(int),256).data);
                pquant_g16_split_kernel<false,false,BT,32,128,1,B,Split><<<dim3(w.n/32,(x.ne[1]+BT-1)/BT,Split),BT/8*32,0,stream>>>(p,a,pquant_domains(w.n),out,ep,partial);
                pquant_g16_split_finish<B,Split,false,2><<<(std::int64_t(w.n)*x.ne[1]*2+255)/256,256,0,stream>>>(p,a,pquant_domains(w.n),partial,out,ep);
            };
            if(x.ne[1]<=32){if(w.k%1024==0)split.template operator()<32,8>();else split.template operator()<32,4>();}
            else split.template operator()<64,4>();
        }else if(x.ne[1]<=32){
            auto* partial=static_cast<int*>(ws.alloc_bytes(std::size_t(w.n)*x.ne[1]*4*4,256).data);
            if(w.k%1024==0)pquant_g16_split_kernel<false,true,32,64,256,1,B,4><<<dim3(w.n/64,1,4),128,0,stream>>>(p,a,pquant_domains(w.n),out,ep,partial);
            else pquant_g16_split_kernel<false,true,32,64,128,1,B,4><<<dim3(w.n/64,1,4),128,0,stream>>>(p,a,pquant_domains(w.n),out,ep,partial);
            pquant_g16_split_finish<B,4,true,2><<<(std::int64_t(w.n/2)*x.ne[1]*2+255)/256,256,0,stream>>>(p,a,pquant_domains(w.n),partial,out,ep);
        }else if(x.ne[1]>=65){
            auto* partial=static_cast<int*>(ws.alloc_bytes(std::size_t(w.n)*x.ne[1]*4*4,256).data);
            pquant_g16_split_kernel<false,true,32,128,128,1,B,4><<<dim3(w.n/128,(x.ne[1]+31)/32,4),128,0,stream>>>(p,a,pquant_domains(w.n),out,ep,partial);
            pquant_g16_split_finish<B,4,true,2><<<(std::int64_t(w.n/2)*x.ne[1]*2+255)/256,256,0,stream>>>(p,a,pquant_domains(w.n),partial,out,ep);
        }else launch.template operator()<B,64,64,256,1>();
    };
    if(channel_bits(w.qtype)==4)bits.template operator()<4>();else bits.template operator()<5>();
    CUDA_CHECK(hipGetLastError());
}
bool a1s1_a16_supported(const Weight& w,int tokens) {
 if(tokens<2||tokens>32||!appended_channel(w.qtype)||g16_channel(w.qtype))return false;
 Weight flat=w;flat.qtype=QType::PQ_INT8_CHANNEL_BF16;
 return !channel_bf16_gemv_supported(flat,tokens);
}
bool a1s1_gemv_supported(const Weight& w,int tokens,bool allow_a8) {
 if(!allow_a8||tokens!=1||!appended_channel(w.qtype)||g16_channel(w.qtype)||!pquant_int8_outlier_protection())return false;
 Weight flat=w;flat.qtype=QType::PQ_INT8_CHANNEL_BF16;
 return !channel_bf16_gemv_supported(flat,tokens);
}
template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void a1s1_gemv(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena& ws,hipStream_t stream,Rows rows={}) {
 validate_pquant_weight(w);auto scope=ws.scope();const auto p=pquant_operands(x,w);
 auto a=allocate_pquant_a8(ws,w.n,w.k,x.ne[1],true);
 quantize_pquant_a8(x,w,nullptr,a,stream);
 const auto launch=[&]<int Bits>(){
  constexpr int threads=128;
  pquant_a8_gemv_kernel<false,Rows::kPaired,false,Bits,true,false><<<w.n/(threads/16),threads,0,stream>>>(p,a,pquant_domains(w.n),out,ep,rows);
 };
 if(channel_bits(w.qtype)==4)launch.template operator()<4>();else if(channel_bits(w.qtype)==5)launch.template operator()<5>();else launch.template operator()<6>();
 CUDA_CHECK(hipGetLastError());
}
template<class Function>
void decoded_channel(const Tensor& x,const Weight& w,MemoryArena& workspace,hipStream_t stream,Function&& function) {
    validate_pquant_weight(w);
    auto scope=workspace.scope();
    auto decoded=workspace.alloc_bytes(std::size_t(w.n)*w.k,256);
    if(w.qtype==QType::PQ_INT4_G8_INT4_BF16)channel_decode_g8_int4<<<(std::int64_t(w.n)*w.k+1023)/1024,256,0,stream>>>(pquant_operands(x,w),static_cast<signed char*>(decoded.data));
    else if(g16_channel(w.qtype)) {
        if(channel_bits(w.qtype)==4)channel_decode_g16<4><<<(std::int64_t(w.n)*w.k+4095)/4096,256,0,stream>>>(pquant_operands(x,w),static_cast<signed char*>(decoded.data));
        else channel_decode_g16<5><<<(std::int64_t(w.n)*w.k+4095)/4096,256,0,stream>>>(pquant_operands(x,w),static_cast<signed char*>(decoded.data));
    } else if(appended_channel(w.qtype)) {
        const auto launch=[&]<int Bits>() {
            if (a1s1_tiled(w)) {
                using Layout = A1s1TileLayout<Bits>;
                a1s1_decode_tiled<Bits><<<dim3(w.n/Layout::rows,w.k/Layout::columns),256,0,stream>>>(
                    static_cast<const unsigned char*>(w.qdata), static_cast<signed char*>(decoded.data), w.k);
                CUDA_CHECK(hipGetLastError());
            } else {
                channel_decode_a1s1<Bits><<<(std::int64_t(w.n)*w.k+2047)/2048,256,0,stream>>>(
                    pquant_operands(x,w),static_cast<signed char*>(decoded.data));
            }
        };
        if(channel_bits(w.qtype)==4)launch.template operator()<4>();else if(channel_bits(w.qtype)==5)launch.template operator()<5>();else launch.template operator()<6>();
    } else channel_decode<<<(std::int64_t(w.n)*w.k+1023)/1024,256,0,stream>>>(pquant_operands(x,w),static_cast<signed char*>(decoded.data),channel_bits(w.qtype),appended_channel(w.qtype),g16_channel(w.qtype));
    Weight flat=w;flat.qtype=QType::PQ_INT8_CHANNEL_BF16;flat.qdata=decoded.data;
    flat.qhigh=nullptr;flat.high_plane_bytes=0;flat.group=flat.group_size=w.k;
    flat.layout=QuantLayout::PquantChannelM128;
    function(flat);
}
template<class Output, class Epilogue, class Rows>
bool try_balanced_bf16_projection(const Tensor& x, const Weight& w, Output out, Epilogue ep,
                             MemoryArena* ws, hipStream_t stream, bool allow_a8, Rows rows) {
    const auto limit = allow_a8 ? LinearPolicy::AllowA8 : LinearPolicy::A16Only;
    // The existing A8 route is qualified at decode widths. BF16 is available
    // for explicit A16 limits while the automatic crossover is qualified.
    if (select_projection_activation(limit, x.ne[1], 1) != ProjectionActivation::BF16)
        return false;
    if (!ws || x.ne[1] < 1 || (w.qtype != QType::PQ_INT8_CHANNEL_BF16 &&
                                w.qtype != QType::PQ_INT4_G8_INT4_BF16))
        return false;
    validate_pquant_weight(w);
    auto p = pquant_operands(x, w);
    auto domains = pquant_domains(w.n);
    const int compact_rows = w.scale_nb[1] == 256 ? w.scale_ne[3] : 0;
    if (compact_rows) {
        if (w.n == compact_rows) domains = {};
        else if (w.n == 2 * compact_rows) domains = {2, {0, compact_rows, 0, 0}};
        else return false;
    }
    const auto bytes = std::size_t(domains.count) * p.tokens * p.k * sizeof(__hip_bfloat16);
    if (ws->capacity() - ws->used() < bytes + 255) return false;
    auto scope = ws->scope();
    auto* buffer = static_cast<__hip_bfloat16*>(ws->alloc_bytes(bytes, 256).data);
    p.compact_output_scales = compact_rows != 0;
    p.balanced_tiled = w.layout == kBalancedTiledLayout ||
                      w.layout == QuantLayout::PquantChannelM128CompactProductsH512;
    prepare_balanced_a16<<<dim3((w.k / 512 + 3) / 4, p.tokens, domains.count), 128, 0, stream>>>(
        p, domains, static_cast<const __hip_bfloat16*>(w.rotation_signs),
        static_cast<const __hip_bfloat16*>(w.pre_rotation_scales), compact_rows, buffer);
    const int output_rows = Rows::kPaired ? p.rows / 2 : p.rows;
    const auto launch = [&]<BalancedWeightStorage Storage>() {
        balanced_bf16_projection<Storage><<<dim3(output_rows / 8, p.tokens), 256, 0, stream>>>(
            p, domains, buffer, out, ep, rows);
    };
    if (packed_balanced(w)) launch.template operator()<BalancedWeightStorage::PackedPanels>();
    else if (w.qtype == QType::PQ_INT4_G8_INT4_BF16) launch.template operator()<BalancedWeightStorage::Shi4>();
    else launch.template operator()<BalancedWeightStorage::Int8>();
    CUDA_CHECK(hipGetLastError());
    return true;
}

template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void balanced_contract(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena* ws,hipStream_t stream,bool allow_a8,Rows rows={}) {
    if (try_balanced_bf16_projection(x,w,out,ep,ws,stream,allow_a8,rows)) return;
    if(w.qtype == QType::PQ_INT8_CHANNEL_BF16)
        return expanded_balanced_contract(x,w,out,ep,ws,stream,allow_a8,rows);
    validate_pquant_weight(w);
    if(!ws || !allow_a8)throw std::invalid_argument("balanced H512 projection requires A8 permission and caller-owned workspace");
    auto scope=ws->scope();
    if(w.qtype!=QType::PQ_INT4_G8_INT4_BF16)throw std::invalid_argument("balanced H512 requires packed SHI4 weights");
    const int compact_domain_rows=w.scale_nb[1]==256 ? w.scale_ne[3] : 0;
    auto domains=pquant_domains(w.n);
    if(compact_domain_rows) {
        domains={};
        if(w.n>compact_domain_rows) {
            if(w.n!=2*compact_domain_rows)throw std::invalid_argument("invalid balanced SHI4 domain geometry");
            domains={2,{0,compact_domain_rows,0,0}};
        }
    }
    const auto schedule=balanced_schedule(x.ne[1]);
    auto a=allocate_pquant_a8(*ws,w.n,w.k,x.ne[1],schedule==BalancedSchedule::DenseGemm,domains.count,false,A8Protection::Disabled);
    if constexpr(Rows::kPaired) {
        // The existing capacity reserves at least rows*K bytes for shifted weights;
        // this bounded <=32-token INT32 plane uses rows*128 bytes, with K>=512.
        if(schedule==BalancedSchedule::SlicedS8)
            a.accum=static_cast<int*>(ws->alloc_bytes(std::size_t(w.n)*x.ne[1]*sizeof(int),256).data);
    }
    auto p=pquant_operands(x,w);
    p.compact_output_scales=compact_domain_rows!=0;
    p.balanced_tiled=w.layout==kBalancedTiledLayout;
    if(schedule==BalancedSchedule::DenseGemm) {
        // Per-operation scratch, never a second resident weight bank. Large
        // batches amortize this work; decode/verification avoid it entirely.
        auto decoded=ws->alloc_bytes(std::size_t(w.n)*w.k,256);
        channel_decode_g8_int4<<<(std::int64_t(w.n)*w.k+1023)/1024,256,0,stream>>>(p,static_cast<signed char*>(decoded.data));
        p.codes=static_cast<const unsigned char*>(decoded.data);
    }
    const auto launch = [&]<int K>() {
        const dim3 grid(x.ne[1], domains.count);
        const auto* signs = static_cast<const __hip_bfloat16*>(w.rotation_signs);
        const auto* pre = static_cast<const __hip_bfloat16*>(w.pre_rotation_scales);
        if (schedule == BalancedSchedule::SlicedS8)
            quantize_balanced_h512_a8_registers<K, 512><<<grid, 512, 0, stream>>>(p, a, domains, signs, pre, compact_domain_rows);
        else
            quantize_balanced_h512_a8<K><<<grid, 256, 0, stream>>>(p, a, domains, signs, pre, compact_domain_rows);
    };
    switch(w.k){case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;default:throw std::invalid_argument("balanced H512 A8: unsupported input width");}
    if(schedule==BalancedSchedule::DenseGemm) {
        pquant_s8_blas(p,a,stream,&domains);
        const auto grid=(std::int64_t(Rows::kPaired?p.rows/2:p.rows)*p.tokens+1023)/1024;
        if constexpr(!Rows::kPaired && requires { out.store_vector(0,0,uint4{}); ep.apply(0,0,0.f); })
            pquant_s8_flat_vector_finish<true><<<grid,128,0,stream>>>(p,a,domains,out,ep);
        else pquant_s8_blas_finish<Rows::kPaired,false,true,0,true><<<grid,256,0,stream>>>(p,a,domains,out,ep);
    } else if(schedule==BalancedSchedule::SlicedS8) {
        if (p.balanced_tiled) {
            const auto launch_tiled = [&]<int Tokens>() {
                balanced_tile_s8<Tokens, Rows::kPaired><<<
                    dim3(p.rows/BalancedTile::Rows, (p.tokens+Tokens-1)/Tokens), 256, 0, stream>>>(
                        p, a, domains, out, ep);
            };
            if (p.tokens <= 8) launch_tiled.template operator()<8>();
            else if (p.tokens <= 16) launch_tiled.template operator()<16>();
            else launch_tiled.template operator()<32>();
            if constexpr (Rows::kPaired)
                pquant_s8_blas_finish<true,false,false,0,true><<<
                    (std::int64_t(p.rows/2)*p.tokens+1023)/1024,256,0,stream>>>(p,a,domains,out,ep);
        } else {
            launch_balanced_s8_sliced(p,a,domains,out,ep,rows,stream);
        }
    } else if(schedule==BalancedSchedule::Gemv) {
        pquant_a8_gemv_kernel<false,Rows::kPaired,false,0,false,false,false,true>
            <<<p.rows/16,256,0,stream>>>(p,a,domains,out,ep,rows);
    } else {
        const auto product=[&]<int BT,int BR>() {
            constexpr int BK=128,Stages=2;
            constexpr auto fn=pquant_a8_mma_kernel<false,Rows::kPaired,BT,BR,BK,Stages,0,Output,Epilogue,true>;
            const int bytes=common::prepare_shared<sizeof(PquantA8MmaShared<Rows::kPaired,BT,BR,BK,Stages>),fn,true>();
            fn<<<dim3(p.rows/BR,(p.tokens+BT-1)/BT),BT/8*32,bytes,stream>>>(p,a,domains,out,ep);
        };
        product.template operator()<32,128>();
    }
    CUDA_CHECK(hipGetLastError());
}
bool fused_rotation_supported(const Weight& w,int tokens,bool allow_a8){
 if(tokens>=9&&tokens<=kA1s1S8TokenLimit&&w.rotation_signs&&allow_a8&&pquant_int8_outlier_protection()&&appended_channel(w.qtype)&&!g16_channel(w.qtype)&&(w.k==5120||w.k==6144||w.k==17408))return true;
 return w.rotation_signs && allow_a8 &&
  pquant_int8_outlier_protection() && appended_channel(w.qtype) && !g16_channel(w.qtype) &&
  (tokens==1 || tokens>=33) && (w.k==5120 || w.k==6144 || w.k==17408);
}
bool supports_wide_tiled_a1s1(const Weight& weight, int tokens, bool allow_a8) {
    const int bits = channel_bits(weight.qtype);
    return verifier_schedule().wide_tiled && tokens == 32 && (bits == 4 || bits == 5) &&
           fused_rotation_supported(weight, tokens, allow_a8);
}

bool tiled_fallback_required(const Weight& w, int tokens, bool allow_a8) {
    if (a1s1_tiled(w) && supports_wide_tiled_a1s1(w, tokens, allow_a8)) return false;
    return a1s1_tiled(w) && tokens <= kA1s1S8TokenLimit &&
           (tokens > 8 || !a1s1_a16_supported(w, tokens) ||
            a1s1_grouped_a8_supported(w, tokens, allow_a8) ||
            fused_rotation_supported(w, tokens, allow_a8));
}

std::size_t a1s1_row_major_bytes(QType type, int rows, int columns) {
    const auto elements = std::size_t(rows) * columns;
    return elements * channel_bits(type) / 8 + elements / 32;
}

template<class Function>
decltype(auto) with_row_major_a1s1(const Weight& w, MemoryArena& ws,
                                    hipStream_t stream, Function&& function) {
    validate_pquant_weight(w);
    auto scope=ws.scope();
    const auto elements = std::size_t(w.n)*w.k;
    const auto low_bytes = elements*channel_bits(w.qtype)/8;
    auto* low = static_cast<unsigned char*>(
        ws.alloc_bytes(a1s1_row_major_bytes(w.qtype, w.n, w.k), 256).data);
    auto* high = low+low_bytes;
    const auto launch = [&]<int Bits>() {
        using Layout = A1s1TileLayout<Bits>;
        a1s1_convert_tile_layout<Bits,false><<<dim3(w.n/Layout::rows,w.k/Layout::columns),256,0,stream>>>(
            static_cast<const unsigned char*>(w.qdata),nullptr,low,high,w.k);
    };
    const int bits=channel_bits(w.qtype);
    if (bits==4) launch.template operator()<4>();
    else if (bits==5) launch.template operator()<5>();
    else launch.template operator()<6>();
    CUDA_CHECK(hipGetLastError());
    Weight plain=w;
    plain.qdata=low;
    plain.qhigh=high;
    plain.layout=QuantLayout::PquantChannelM128;
    return function(plain);
}

template<class Output,class Epilogue,class Rows=PquantIdentityRows>
void rotated_a1s1_contract(const Tensor& x,const Weight& w,Output out,Epilogue ep,MemoryArena& ws,hipStream_t stream,Rows rows={}){
 if(x.ne[1]==1)return a1s1_gemv(x,w,out,ep,ws,stream,rows);
 if(x.ne[1]>=9&&x.ne[1]<=kA1s1S8TokenLimit){auto scope=ws.scope();auto p=pquant_operands(x,w);auto a=allocate_pquant_a8(ws,w.n,w.k,x.ne[1],true,-1,true);quantize_pquant_a8(x,w,nullptr,a,stream);
 const auto run=[&]<int Bits>(){launch_a1s1_s8_sliced<Bits>(p,a,out,ep,rows,stream);};if(channel_bits(w.qtype)==4)run.template operator()<4>();else if(channel_bits(w.qtype)==5)run.template operator()<5>();else run.template operator()<6>();CUDA_CHECK(hipGetLastError());return;}

 decoded_channel(x,w,ws,stream,[&](const Weight& flat){contract(x,flat,out,ep,&ws,stream,rows,true);});
}
}
namespace {
thread_local VerifierSchedule active_verifier_schedule;
}

VerifierScheduleScope::VerifierScheduleScope(VerifierSchedule schedule)
    : previous_(active_verifier_schedule) {
    active_verifier_schedule = schedule;
}

VerifierScheduleScope::~VerifierScheduleScope() {
    active_verifier_schedule = previous_;
}

VerifierSchedule verifier_schedule() { return active_verifier_schedule; }

bool signed_products_use_a4(const Weight& weight, int columns) {
    const auto phase = ProjectionPhaseScope::current();
    if (phase == ProjectionPhase::PrefillA4) return columns >= 2;
    if (phase != ProjectionPhase::VerifyA4) return false;
    // A verifier round must not stage a complete weight operand. Keep
    // directly readable A4 layouts eligible and use the packed base otherwise.
    return !signed_product_a4_weight_scratch(weight);
}

std::size_t pquant_vocabulary_workspace_bytes(int rows, int columns) {
    WorkspaceLayoutBuilder layout;
    allocate_pquant_a8(layout, rows, columns, 32, true, -1, true);
    layout.alloc_bytes(4 * 1024 * 1024, 256);
    return layout.peak_bytes();
}

bool supports_direct_packed_a1s1_projection(const Weight& weight, int columns) {
    return direct_packed_verifier_width(columns) && a1s1_a16_supported(weight, columns);
}

namespace {
SignedProductDecodeOperand direct_signed_product_decode(const Weight& weight, int tokens, bool allow_a8) {
    if (!verifier_schedule().signed_product_register_unpack || !allow_a8 ||
        tokens < 2 || tokens > 4 || !weight.pre_rotation_scales ||
        !packed_balanced(weight) || weight.signed_product_count != 1)
        return {};
    const auto& slice = weight.signed_products[0];
    // This contraction can use the prepared planes directly when its
    // complete row range belongs to one noncompact signed-product slice.
    if (slice.rows != weight.n || signed_product_row(weight, slice) != 0 ||
        signed_product_preserves_base(slice))
        return {};
    return {static_cast<const unsigned char*>(slice.codes), slice.products, slice.radix,
            static_cast<int>(signed_product_group_stride(weight.k)),
            signed_product_flags_offset(slice.rows, weight.k, slice.products)};
}

template<class Function>
void with_signed_product_int8(const Weight& weight, MemoryArena& arena, hipStream_t stream,
                              Function&& execute) {
    auto plain = weight;
    plain.signed_products = nullptr;
    plain.signed_product_count = 0;
    // Canonical product operands keep an A8-readable backing for decode.
    if (std::all_of(weight.signed_products, weight.signed_products + weight.signed_product_count,
            signed_product_preserves_base)) {
        execute(plain);
        return;
    }

    auto scope = arena.scope();
    auto* output = static_cast<unsigned char*>(
        arena.alloc_bytes(std::size_t(weight.n) * weight.k).data);
    std::size_t cursor = 0;
    const auto copy_gap = [&](std::size_t end) {
        expand_balanced_rows(weight, cursor / weight.k, (end - cursor) / weight.k,
                             reinterpret_cast<signed char*>(output + cursor), stream);
    };
    for (std::size_t i = 0; i < weight.signed_product_count; ++i) {
        const auto& slice = weight.signed_products[i];
        if (signed_product_preserves_base(slice)) continue;
        const auto offset = std::size_t(signed_product_row(weight, slice)) * weight.k;
        copy_gap(offset);
        expand_signed_product_int8(slice, weight.k, output + offset, stream);
        cursor = offset + std::size_t(slice.rows) * weight.k;
    }
    copy_gap(std::size_t(weight.n) * weight.k);
    plain.qdata = output;
    plain.layout = QuantLayout::PquantChannelM128;
    plain.qhigh = nullptr;
    execute(plain);
}

Weight signed_product_rows(const Weight& parent, int begin, int rows) {
    Weight w = parent;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.qhigh = static_cast<const unsigned int*>(parent.qhigh) + begin / 128;
    w.scales = static_cast<const __hip_bfloat16*>(parent.scales)
             + std::int64_t(begin / 128) * (128 + w.k);
    w.pre_rotation_scales = static_cast<const __hip_bfloat16*>(parent.pre_rotation_scales)
                          + std::int64_t(begin / 128) * w.k;
    return w;
}

void signed_product_segment(const Tensor& x, const Weight& w, Tensor& out,
                            int begin, int rows, int dst_offset, bool allow_a8,
                            MemoryArena& arena, hipStream_t stream) {
    const auto domains = pquant_domains(w.n);
    int cursor = begin;
    const int end = begin + rows;
    const auto fill_gap = [&](int stop) {
        while (cursor < stop) {
            const int domain = domains.index(cursor);
            const int last = domain + 1 < domains.count ? std::min(stop, domains.begin[domain + 1]) : stop;
            auto scope = arena.scope();
            auto slice = signed_product_rows(w, cursor, last - cursor);
            slice.signed_products = nullptr;
            slice.signed_product_count = 0;
            auto temp = arena.alloc(DType::BF16, {slice.n, int(x.ne[1])});
            pquant_linear(x, slice, temp, &arena, stream, allow_a8, false);
            auto* destination = static_cast<__hip_bfloat16*>(out.data) + dst_offset + cursor - begin;
            CUDA_CHECK(hipMemcpy2DAsync(destination, out.ne[0] * 2, temp.data, slice.n * 2,
                                         slice.n * 2, x.ne[1], hipMemcpyDeviceToDevice, stream));
            cursor = last;
        }
    };
    for (std::size_t i = 0; i < w.signed_product_count; ++i) {
        const auto& slice = w.signed_products[i];
        const int row = signed_product_row(w, slice);
        if (row >= end || row + slice.rows <= begin) continue;
        if (row < begin || row + slice.rows > end)
            throw std::invalid_argument("output split crosses a signed product slice");
        fill_gap(row);
        run_signed_product(x, w, out, slice, row, 0, nullptr, arena, stream, dst_offset - begin);
        cursor = row + slice.rows;
    }
    fill_gap(end);
}

void signed_product_fused(const Tensor& x, const Weight& w, Tensor& out, int operation,
                          MemoryArena& arena, hipStream_t stream) {
    if (operation == 2 && w.signed_product_count == 2 &&
        run_paired_signed_products(x, w, out, w.signed_products[0], w.signed_products[1], arena, stream))
        return;
    auto scope = arena.scope();
    float* pair = operation == 2 ? static_cast<float*>(
        arena.alloc_bytes(std::size_t(w.n) * x.ne[1] * sizeof(float)).data) : nullptr;
    int cursor = 0;
    for (std::size_t i = 0; i < w.signed_product_count; ++i) {
        const auto& slice = w.signed_products[i];
        const int row = signed_product_row(w, slice);
        if (row != cursor || (operation == 2 && row < w.n / 2 && row + slice.rows > w.n / 2))
            throw std::invalid_argument("incomplete signed product operands for fused projection");
        run_signed_product(x, w, out, slice, row, operation, pair, arena, stream);
        cursor += slice.rows;
    }
    if (cursor != w.n)
        throw std::invalid_argument("incomplete signed product operands for fused projection");
}
} // namespace

bool try_flat_h512_a8(const Tensor& x, const Weight& w, Tensor& out, MemoryArena& ws,
                      hipStream_t stream) {
    if (!w.rotation_signs || x.ne[1] != 1 || w.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
        !w.shared_pquant_input_scales || w.pre_rotation_scales || w.shi_clipping[0] > 0 ||
        w.k > 4096 || w.k % 512 || w.k == 512 || w.k == 2048 || w.k == 4096 ||
        pquant_int8_outlier_protection() || channel_bf16_gemv_supported(w,1) ||
        pquant_prefer_mid_a16(w.n,w.k,1))
        return false;
    validate_pquant_weight(w);
    auto scope=ws.scope();
    auto a=allocate_pquant_a8(ws,w.n,w.k,1,false,1);
    a.shared_input_scales=true;
    auto p=pquant_operands(x,w);
    const bool narrow_rows = w.n <= 8192 && w.n % 4 == 0;
    bool overlap = false;
#if SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH
    if (narrow_rows) {
        hipStreamCaptureStatus status;
        CUDA_CHECK(hipStreamIsCapturing(stream,&status));
        overlap = status == hipStreamCaptureStatusActive;
    }
#endif
    quantize_flat_h512_a8<<<1,256,0,stream>>>(
        p,a,static_cast<const __hip_bfloat16*>(w.rotation_signs),x.ne[0],overlap);
    if (overlap)
        CUDA_CHECK(pdl::launch_dependent({dim3(w.n/4),dim3(128),0,stream},
            flat_int8_gemv<true>,p,a,static_cast<__hip_bfloat16*>(out.data)));
    else if (narrow_rows)
        flat_int8_gemv<false><<<w.n/4,128,0,stream>>>(p,a,static_cast<__hip_bfloat16*>(out.data));
    else
        launch_pquant_a8<false>(p,a,
            LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},
            LinearIdentityEpilogue{},stream,PquantIdentityRows{});
    CUDA_CHECK(hipGetLastError());
    return true;
}

static bool protected_rotation_prefill(const Weight& w,int tokens,bool allow_a8) {
    return allow_a8 && tokens>=128 && (w.k==2048 || w.k==4096) &&
        w.qtype==QType::PQ_INT8_CHANNEL_BF16 && w.rotation_signs &&
        w.shared_pquant_input_scales && !w.a4_offsets && !w.pre_rotation_scales &&
        !packed_balanced(w) && !pquant_prefer_mid_a16(w.n,w.k,tokens);
}
// One warp owns an H512 segment. Each lane keeps 16 adjacent channels, so
// four butterfly stages stay in registers and INT8 output uses a vector store.
static __global__ void quantize_unit_h512_rows(PquantOperands p, PquantA8Workspace a,
                                               const __hip_bfloat16* signs) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = warp * 512 + lane * 16;
    const auto offset = std::int64_t(blockIdx.x) * p.k + col;
    float values[16];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const auto x = reinterpret_cast<const uint4*>(p.x + offset)[half];
        const auto sign = reinterpret_cast<const uint4*>(signs + col)[half];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            values[8 * half + i] = float(reinterpret_cast<const __hip_bfloat16*>(&x)[i]) *
                                   float(reinterpret_cast<const __hip_bfloat16*>(&sign)[i]);
    }
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) if ((i & step) == 0) {
            const float low = values[i], high = values[i + step];
            values[i] = low + high;
            values[i + step] = low - high;
        }
    }
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        #pragma unroll
        for (auto& value : values) {
            const float other = __shfl_xor_sync(0xffffffffu, value, step);
            value = (lane & step) ? other - value : value + other;
        }
    }
    float peak = 0.f;
    #pragma unroll
    for (auto& value : values) {
        value = float(__float2bfloat16_rn(value * 0.04419417382415922f));
        peak = fmaxf(peak, fabsf(value));
    }
    const auto warp_peak = [](float v) {
        return __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(v)));
    };
    __shared__ float peaks[32];
    peak = warp_peak(peak);
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    const float scale = fmaxf(warp_peak(lane < blockDim.x / 32 ? peaks[lane] : 0.f) / 127.f, 1.e-30f);
    if (!threadIdx.x) a.scales[blockIdx.x] = scale;
    uint4 packed;
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        reinterpret_cast<signed char*>(&packed)[i] = max(-127, min(127, __float2int_rn(values[i] / scale)));
    *reinterpret_cast<uint4*>(a.codes + offset) = packed;
}

namespace {
struct HcScaleSiluEpilogue {
    __device__ __forceinline__ float apply(int, int, float value) const {
        const float rounded = __bfloat162float(__float2bfloat16_rn(value));
        const float a = __bfloat162float(__float2bfloat16_rn(rounded * 0.25f));
        return a * (1.0f / (1.0f + expf(-a)));
    }
};
} // namespace

void hc_down_a8(const Weight& w, int tokens, MemoryArena& ws, Tensor& out, hipStream_t stream,
                const std::function<void(std::int8_t*, float*)>& prepare) {
    if (w.qtype != QType::PQ_INT8_CHANNEL_BF16 || !w.rotation_signs || !w.shared_pquant_input_scales ||
        w.a4_offsets || pquant_int8_outlier_protection() || w.n % 128 || w.k % 512 || tokens < 33)
        throw std::invalid_argument("unsupported hyperconnection down projection");
    validate_pquant_weight(w);
    auto scope = ws.scope();
    auto a = allocate_pquant_a8(ws, w.n, w.k, tokens, true, 1);
    a.shared_input_scales = true;
    if (!a.accum || a.outliers.counts) throw std::logic_error("hyperconnection down projection requires dense products");
    prepare(a.codes, a.scales);
    const PquantOperands p{nullptr, nullptr, static_cast<const unsigned char*>(w.qdata),
        static_cast<const unsigned char*>(w.qhigh), static_cast<const __hip_bfloat16*>(w.scales), w.n, w.k, tokens};
    launch_pquant_a8<false>(p, a, LinearBf16Output{static_cast<__hip_bfloat16*>(out.data), w.n},
                            HcScaleSiluEpilogue{}, stream, PquantIdentityRows{});
    CUDA_CHECK(hipGetLastError());
}

bool hc_down_a8_encoded(const Weight& w, int tokens, MemoryArena& ws, std::int8_t* codes, float* scales, hipStream_t stream,
                        const std::function<void(std::int8_t*, float*)>& prepare) {
#if !SHIFTER_NATIVE_HAS_TMA
    if (w.qtype != QType::PQ_INT8_CHANNEL_BF16 || !w.rotation_signs || !w.shared_pquant_input_scales ||
        w.a4_offsets || pquant_int8_outlier_protection() || w.n != HcDownShape::kRows || w.k != 8192 || tokens < 33)
        return false;
    validate_pquant_weight(w);
    auto scope = ws.scope();
    auto a = allocate_pquant_a8(ws, w.n, w.k, tokens, true, 1);
    if (!a.accum || a.outliers.counts) throw std::logic_error("hyperconnection down projection requires dense products");
    prepare(a.codes, a.scales);
    hc_down_igemm<8192><<<(tokens + HcDownShape::kTokens - 1) / HcDownShape::kTokens, HcDownShape::kThreads, 0, stream>>>(
        reinterpret_cast<const signed char*>(w.qdata), static_cast<const __hip_bfloat16*>(w.scales), a.codes, a.scales,
        tokens, reinterpret_cast<signed char*>(codes), scales);
    CUDA_CHECK(hipGetLastError());
    return true;
#else
    return false;
#endif
}

void pquant_linear(const Tensor& x,const Weight& w,Tensor& out,MemoryArena* ws,hipStream_t stream,bool allow_a8,bool allow_a4) {
    if (float_rows_weight(w)) return float_split(x, w, {&out, 1}, ws, stream);
    if (w.signed_product_count && !signed_products_use_a4(w, x.ne[1])) {
        const auto product = direct_signed_product_decode(w, x.ne[1], allow_a8);
        if (product.codes)
            return expanded_balanced_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},
                LinearIdentityEpilogue{},ws,stream,allow_a8,PquantIdentityRows{},product);
        return with_signed_product_int8(w, *ws, stream, [&](const Weight& plain) {
            pquant_linear(x, plain, out, ws, stream, allow_a8, false);
        });
    }
    if (w.signed_product_count)
        return signed_product_segment(x, w, out, 0, w.n, 0, allow_a8, *ws, stream);
    if(a1s1_tiled(w) && !ws)throw std::invalid_argument("tiled A1S1 requires workspace");
    if(tiled_fallback_required(w,x.ne[1],allow_a8))
        return with_row_major_a1s1(w,*ws,stream,[&](const Weight& plain){
            pquant_linear(x,plain,out,ws,stream,allow_a8,allow_a4);
        });
    if (w.pre_rotation_scales && w.shi_three_aux && allow_a4 && x.ne[1] >= 128) {
        if (w.shi_three_plane)
            throw std::logic_error("RTX 5090 SHI4 preparation requires a fused projection");
        if (!ws) throw std::invalid_argument("balanced 3P requires workspace");
        return balanced_three_projection(x, w, out, *ws, stream, 0);
    }
    if(w.pre_rotation_scales)return balanced_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},ws,stream,allow_a8);
    if(w.shi_clipping[0]>0){if(!ws)throw std::invalid_argument("SHI4 requires prepared scratch");if(allow_a4&&x.ne[1]>=5)return shi4_static_projection(x,w,out,*ws,stream,0);return pquant_a16_matrix(x,w,out,*ws,stream,0);}

    if(ws&&a1s1_grouped_a8_supported(w,x.ne[1],allow_a8))return launch_a1s1_grouped_a8(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},*ws,stream);
    if(ws&&fused_rotation_supported(w,x.ne[1],allow_a8))return rotated_a1s1_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},*ws,stream);
    if(ws&&w.rotation_signs&&a1s1_a16_supported(w,x.ne[1]))return pquant_a16_a1s1(x,w,out,*ws,stream,0);
    // One warp per H512 group. Large batches amortize one block per token.
    if (ws && allow_a8 && x.ne[1] >= 128 && w.k > 4096 && w.k <= 8192 &&
        w.k % 512 == 0 && x.ne[0] == w.k && w.rotation_signs &&
        w.qtype == QType::PQ_INT8_CHANNEL_BF16 && w.shared_pquant_input_scales &&
        !w.a4_offsets && !pquant_int8_outlier_protection() &&
        !pquant_prefer_mid_a16(w.n,w.k,x.ne[1])) {
        validate_pquant_weight(w);
        auto scope = ws->scope();
        auto a = allocate_pquant_a8(*ws,w.n,w.k,x.ne[1],true,1);
        a.shared_input_scales = true;
        auto p = pquant_operands(x,w);
        if (w.unit_pquant_input_scales)
            quantize_unit_h512_rows<<<x.ne[1],(w.k/512)*32,0,stream>>>(p,a,
                static_cast<const __hip_bfloat16*>(w.rotation_signs));
        else
            quantize_flat_h512_a8<<<x.ne[1],(w.k/512)*32,0,stream>>>(
            p,a,static_cast<const __hip_bfloat16*>(w.rotation_signs),w.k,false);
        launch_pquant_a8<false>(p,a,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},
            LinearIdentityEpilogue{},stream,PquantIdentityRows{});
        CUDA_CHECK(hipGetLastError());
        return;
    }
    if (ws && allow_a8 && try_flat_h512_a8(x,w,out,*ws,stream)) return;
    if(ws && protected_rotation_prefill(w,x.ne[1],allow_a8))
        return contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},
            LinearIdentityEpilogue{},ws,stream,PquantIdentityRows{},true);
    if(w.rotation_signs){if(!ws)throw std::invalid_argument("H512 projection requires scratch");return rotated_projection(x,w,*ws,stream,[&](const Tensor& input,const Weight& plain){pquant_linear(input,plain,out,ws,stream,allow_a8,allow_a4);});}
    if(ws&&a1s1_gemv_supported(w,x.ne[1],allow_a8))return a1s1_gemv(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},*ws,stream);
    if(ws&&a1s1_a16_supported(w,x.ne[1]))return pquant_a16_a1s1(x,w,out,*ws,stream,0);

    if((w.qtype==QType::PQ_INT4_G8_INT2_BF16 || w.qtype==QType::PQ_INT4_G8_INT4_BF16) && allow_a4 && w.k==5120 && x.ne[1]>=17){if(!ws)throw std::invalid_argument("G8 double E0M3 requires workspace");validate_pquant_weight(w);return pquant_g8_double(x,w,out,*ws,stream,0);}

    if(w.a4_offsets){if(!ws)throw std::invalid_argument("affine projection requires scratch");return pquant_a16_dense(x,w,out,*ws,stream,0);}

    if(g16_channel(w.qtype)&&ws&&allow_a8&&x.ne[1]>=25&&x.ne[1]<=128)
        return g16_a8_tile(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},*ws,stream);
    if(g16_channel(w.qtype)&&ws&&x.ne[1]==1)
        return g16_small_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},*ws,stream,allow_a8);
    if(g16_channel(w.qtype)&&ws&&x.ne[1]>1&&(x.ne[1]<=32||(!allow_a8&&x.ne[1]<=128)))
        return pquant_a16_g16(x,w,out,*ws,stream,0);
    if(g16_channel(w.qtype)&&ws&&!allow_a8&&x.ne[1]>=32)
        return pquant_a16_dense(x,w,out,*ws,stream,0);
    if(shifted_channel(w.qtype)) {
        if(!ws){validate_pquant_weight(w);return channel_linear(x,w,out,stream);}
        if(allow_a8 && x.ne[1]==1 && w.qtype==QType::PQ_INT6_G8_INT2_BF16 &&
           (w.k==2048 || w.k==512 || w.k==4096 || pquant_int8_outlier_protection())) {
            validate_pquant_weight(w);auto scope=ws->scope();
            auto a=allocate_pquant_a8(*ws,w.n,w.k,1,true);
            auto p=pquant_operands(x,w);
            quantize_pquant_outliers(p,a,pquant_domains(w.n),stream);
            pquant_a8_gemv_kernel<false,false,false,6><<<w.n/16,256,0,stream>>>(p,a,pquant_domains(w.n),LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},PquantIdentityRows{});
            CUDA_CHECK(hipGetLastError());return;
        }
        return decoded_channel(x,w,*ws,stream,[&](const Weight& flat){pquant_linear(x,flat,out,ws,stream,allow_a8,false);});
    }
    const bool head_a8=allow_a8 && w.qtype==QType::PQ_INT8_CHANNEL_BF16 && w.n==248320 &&
                        w.k==5120 && w.head_int8_activations;
    if(allow_a4&&w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16&&x.ne[1]>=17) {
        if(!ws)throw std::invalid_argument("pquant A4 requires caller-owned workspace");
        return pquant_a4(x,w,out,*ws,stream,0);
    }
    if(ws&&!head_a8&&x.ne[1]>=1&&(!allow_a8||(x.ne[1]<17&&x.ne[1]!=1)||(w.qtype==QType::PQ_INT8_CHANNEL_BF16&&pquant_prefer_mid_a16(w.n,w.k,x.ne[1])))&&!channel_bf16_gemv_supported(w,x.ne[1]))
        return pquant_a16_matrix(x,w,out,*ws,stream,0);
    contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearIdentityEpilogue{},ws,stream,PquantIdentityRows{},allow_a8);
}
bool pquant_rmsnorm_swiglu(const Tensor& x,const Tensor& norm,float eps,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,bool allow_a8){
 if(w.pre_rotation_scales)return false;
 if(w.k!=5120||!a1s1_grouped_a8_supported(w,x.ne[1],allow_a8)||a1s1_activation_group()!=512)return false;
 if(a1s1_tiled(w))return with_row_major_a1s1(w,ws,stream,[&](const Weight& plain){
    return pquant_rmsnorm_swiglu(x,norm,eps,plain,out,ws,stream,allow_a8);
 });
 launch_a1s1_grouped_a8(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},ws,stream,SwiGluBranchRows<1,0>{},&norm,eps);return true;
}
void pquant_add(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,bool allow_a8,bool allow_a4) {
    if (w.signed_product_count && !signed_products_use_a4(w, x.ne[1])) {
        const auto product = direct_signed_product_decode(w, x.ne[1], allow_a8);
        if (product.codes) {
            auto* data = static_cast<__hip_bfloat16*>(out.data);
            return expanded_balanced_contract(x,w,LinearBf16Output{data,w.n},LinearResidualAddEpilogue{{data,w.n}},
                &ws,stream,allow_a8,PquantIdentityRows{},product);
        }
        return with_signed_product_int8(w, ws, stream, [&](const Weight& plain) {
            pquant_add(x, plain, out, ws, stream, allow_a8, false);
        });
    }
    if (w.signed_product_count)
        return signed_product_fused(x, w, out, 1, ws, stream);
    if(tiled_fallback_required(w,x.ne[1],allow_a8))
        return with_row_major_a1s1(w,ws,stream,[&](const Weight& plain){
            pquant_add(x,plain,out,ws,stream,allow_a8,allow_a4);
        });
    if (w.pre_rotation_scales && w.shi_three_aux && allow_a4 && x.ne[1] >= 128) {
        if (w.shi_three_plane)
            return shi4_three_projection(x, w, out, ws, stream, 1);
        return balanced_three_projection(x, w, out, ws, stream, 1);
    }
    if(w.pre_rotation_scales)return balanced_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearResidualAddEpilogue{{static_cast<__hip_bfloat16*>(out.data),w.n}},&ws,stream,allow_a8);
    if(w.shi_three_aux&&allow_a4&&x.ne[1]>=8)return shi4_three_projection(x,w,out,ws,stream,1);
    if(w.shi_clipping[0]>0){if(allow_a4&&x.ne[1]>=8)return shi4_static_projection(x,w,out,ws,stream,1);return pquant_a16_matrix(x,w,out,ws,stream,1);}

    if(a1s1_grouped_a8_supported(w,x.ne[1],allow_a8))return launch_a1s1_grouped_a8(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearResidualAddEpilogue{{static_cast<__hip_bfloat16*>(out.data),w.n}},ws,stream);
    if(fused_rotation_supported(w,x.ne[1],allow_a8))return rotated_a1s1_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearResidualAddEpilogue{{static_cast<__hip_bfloat16*>(out.data),w.n}},ws,stream);
    if(w.rotation_signs&&a1s1_a16_supported(w,x.ne[1]))return pquant_a16_a1s1(x,w,out,ws,stream,1);
    if(w.rotation_signs)return rotated_projection(x,w,ws,stream,[&](const Tensor& input,const Weight& plain){pquant_add(input,plain,out,ws,stream,allow_a8,allow_a4);});
    if(a1s1_gemv_supported(w,x.ne[1],allow_a8))return a1s1_gemv(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n},LinearResidualAddEpilogue{{static_cast<__hip_bfloat16*>(out.data),w.n}},ws,stream);
    if(a1s1_a16_supported(w,x.ne[1]))return pquant_a16_a1s1(x,w,out,ws,stream,1);

    if((w.qtype==QType::PQ_INT4_G8_INT2_BF16 || w.qtype==QType::PQ_INT4_G8_INT4_BF16) && allow_a4 && w.k==5120 && x.ne[1]>=17){validate_pquant_weight(w);return pquant_g8_double(x,w,out,ws,stream,1);}

    if(w.a4_offsets){return pquant_a16_dense(x,w,out,ws,stream,1);}

    if(g16_channel(w.qtype)&&channel_bits(w.qtype)==5&&w.n==5120&&w.k>=6144&&x.ne[1]==2)return pquant_g16_small_add(x,w,out,ws,stream);
    if(g16_channel(w.qtype)&&allow_a8&&x.ne[1]>=25&&x.ne[1]<=128){auto* data=static_cast<__hip_bfloat16*>(out.data);return g16_a8_tile(x,w,LinearBf16Output{data,w.n},LinearResidualAddEpilogue{{data,w.n}},ws,stream);}
    if(g16_channel(w.qtype)&&x.ne[1]==1) {
        auto* data=static_cast<__hip_bfloat16*>(out.data);
        return g16_small_contract(x,w,LinearBf16Output{data,w.n},LinearResidualAddEpilogue{{data,w.n}},ws,stream,allow_a8);
    }

    if(g16_channel(w.qtype)&&x.ne[1]>1&&(x.ne[1]<=32||(!allow_a8&&x.ne[1]<=128)))return pquant_a16_g16(x,w,out,ws,stream,1);
    if(g16_channel(w.qtype)&&!allow_a8&&x.ne[1]>=32)return pquant_a16_dense(x,w,out,ws,stream,1);
    if(shifted_channel(w.qtype))return decoded_channel(x,w,ws,stream,[&](const Weight& flat){pquant_add(x,flat,out,ws,stream,allow_a8,false);});
    if(allow_a4&&w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16&&x.ne[1]>=17) {
        return pquant_a4(x,w,out,ws,stream,1);
    }
    if(x.ne[1]>=1&&(!allow_a8||(x.ne[1]<17&&x.ne[1]!=1)||(w.qtype==QType::PQ_INT8_CHANNEL_BF16&&pquant_prefer_mid_a16(w.n,w.k,x.ne[1])))&&!channel_bf16_gemv_supported(w,x.ne[1]))
        return pquant_a16_matrix(x,w,out,ws,stream,1);
    auto* data=static_cast<__hip_bfloat16*>(out.data);
    contract(x,w,LinearBf16Output{data,w.n},LinearResidualAddEpilogue{{data,w.n}},&ws,stream,PquantIdentityRows{},allow_a8);
}
void pquant_swiglu(const Tensor& x,const Weight& w,Tensor& out,MemoryArena& ws,hipStream_t stream,bool allow_a8,bool allow_a4) {
    if (w.signed_product_count && !signed_products_use_a4(w, x.ne[1]))
        return with_signed_product_int8(w, ws, stream, [&](const Weight& plain) {
            pquant_swiglu(x, plain, out, ws, stream, allow_a8, false);
        });
    if (w.signed_product_count)
        return signed_product_fused(x, w, out, 2, ws, stream);
    if(tiled_fallback_required(w,x.ne[1],allow_a8))
        return with_row_major_a1s1(w,ws,stream,[&](const Weight& plain){
            pquant_swiglu(x,plain,out,ws,stream,allow_a8,allow_a4);
        });
    if (w.pre_rotation_scales && w.shi_three_aux && allow_a4 && x.ne[1] >= 128) {
        if (w.shi_three_plane)
            return shi4_three_projection(x, w, out, ws, stream, 2);
        return balanced_three_projection(x, w, out, ws, stream, 2);
    }
    if(w.pre_rotation_scales)return balanced_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},&ws,stream,allow_a8,SwiGluBranchRows<1>{});
    if(w.shi_three_aux&&allow_a4&&x.ne[1]>=5)return shi4_three_projection(x,w,out,ws,stream,2);
    if(w.shi_clipping[0]>0){if(allow_a4&&x.ne[1]>=5)return shi4_static_projection(x,w,out,ws,stream,2);return pquant_a16_matrix(x,w,out,ws,stream,2);}

    if(a1s1_grouped_a8_supported(w,x.ne[1],allow_a8))return launch_a1s1_grouped_a8(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},ws,stream,SwiGluBranchRows<1>{});
    if(fused_rotation_supported(w,x.ne[1],allow_a8))return rotated_a1s1_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},ws,stream,SwiGluBranchRows<1>{});
    if(w.rotation_signs&&a1s1_a16_supported(w,x.ne[1]))return pquant_a16_a1s1(x,w,out,ws,stream,2);
    if(w.rotation_signs)return rotated_projection(x,w,ws,stream,[&](const Tensor& input,const Weight& plain){pquant_swiglu(input,plain,out,ws,stream,allow_a8,allow_a4);});
    if(a1s1_gemv_supported(w,x.ne[1],allow_a8))return a1s1_gemv(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},ws,stream,SwiGluBranchRows<1>{});
    if(a1s1_a16_supported(w,x.ne[1]))return pquant_a16_a1s1(x,w,out,ws,stream,2);

    if((w.qtype==QType::PQ_INT4_G8_INT2_BF16 || w.qtype==QType::PQ_INT4_G8_INT4_BF16) && allow_a4 && w.k==5120 && x.ne[1]>=17){validate_pquant_weight(w);return pquant_g8_double(x,w,out,ws,stream,2);}

    if(w.a4_offsets){return pquant_a16_dense(x,w,out,ws,stream,2);}

    if(g16_channel(w.qtype)&&channel_bits(w.qtype)==4&&allow_a8&&pquant_int8_outlier_protection()){
        if(x.ne[1]==1)return pquant_g16_small_swiglu_a8<1>(x,w,out,ws,stream);
        if(x.ne[1]==2)return pquant_g16_small_swiglu_a8<2>(x,w,out,ws,stream);
    }
    if(g16_channel(w.qtype)&&channel_bits(w.qtype)==4&&allow_a8&&x.ne[1]>=65&&x.ne[1]<=160)return pquant_native_q4_swiglu(x,w,out,ws,stream);
    if(g16_channel(w.qtype)&&allow_a8&&x.ne[1]>=17&&x.ne[1]<=128)
        return g16_a8_tile(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},ws,stream,SwiGluBranchRows<1>{});
    if(g16_channel(w.qtype)&&x.ne[1]==1)
        return g16_small_contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},ws,stream,allow_a8,SwiGluBranchRows<1>{});
    if(g16_channel(w.qtype)&&x.ne[1]>1&&(x.ne[1]<=32||(!allow_a8&&x.ne[1]<=128)))return pquant_a16_g16(x,w,out,ws,stream,2);
    if(g16_channel(w.qtype)&&!allow_a8&&x.ne[1]>=32)return pquant_a16_dense(x,w,out,ws,stream,2);
    if(shifted_channel(w.qtype))return decoded_channel(x,w,ws,stream,[&](const Weight& flat){pquant_swiglu(x,flat,out,ws,stream,allow_a8,false);});
    if(allow_a4&&w.qtype==QType::PQ_INT4_G4_INT2_H512_BF16&&x.ne[1]>=17) {
        return pquant_a4(x,w,out,ws,stream,2);
    }
    if(x.ne[1]>=1&&(!allow_a8||(x.ne[1]<17&&x.ne[1]!=1)||(w.qtype==QType::PQ_INT8_CHANNEL_BF16&&pquant_prefer_mid_a16(w.n,w.k,x.ne[1])))&&!channel_bf16_gemv_supported(w,x.ne[1]))
        return pquant_a16_matrix(x,w,out,ws,stream,2);
    contract(x,w,LinearBf16Output{static_cast<__hip_bfloat16*>(out.data),w.n/2},SwiGluPairEpilogue{},&ws,stream,SwiGluBranchRows<1>{},allow_a8);
}
void pquant_split(const Tensor& x,const Weight& w,std::span<const Tensor> outputs,MemoryArena* ws,hipStream_t stream,bool allow_a8) {
    if (float_rows_weight(w)) return float_split(x, w, outputs, ws, stream);
    if (w.signed_product_count && !signed_products_use_a4(w, x.ne[1]))
        return with_signed_product_int8(w, *ws, stream, [&](const Weight& plain) {
            pquant_split(x, plain, outputs, ws, stream, allow_a8);
        });
    if (w.signed_product_count) {
        int begin = 0;
        for (auto output : outputs) {
            signed_product_segment(x, w, output, begin, output.ne[0], 0, allow_a8, *ws, stream);
            begin += output.ne[0];
        }
        return;
    }
    if(w.qtype!=QType::PQ_INT8_CHANNEL_BF16)throw std::invalid_argument("pquant split requires channel INT8");
    if(!packed_balanced(w)&&ws&&x.ne[1]>=1&&(!allow_a8||(x.ne[1]<17&&x.ne[1]!=1)||(w.qtype==QType::PQ_INT8_CHANNEL_BF16&&pquant_prefer_mid_a16(w.n,w.k,x.ne[1])))&&!channel_bf16_gemv_supported(w,x.ne[1]))
        return pquant_a16_split(x,w,outputs,*ws,stream);
    if(w.rotation_signs && !w.pre_rotation_scales && !protected_rotation_prefill(w,x.ne[1],allow_a8)) {
        if(!ws)throw std::invalid_argument("H512 split projection requires scratch");
        return rotated_projection(x,w,*ws,stream,[&](const Tensor& input,const Weight& plain){
            pquant_split(input,plain,outputs,ws,stream,allow_a8);
        });
    }
    const auto project = [&](auto out) {
        if (packed_balanced(w))
            return balanced_contract(x,w,out,LinearIdentityEpilogue{},ws,stream,allow_a8);
        contract(x,w,out,LinearIdentityEpilogue{},ws,stream,PquantIdentityRows{},allow_a8);
    };
    if(w.n==9216&&w.k==2048&&outputs.size()==4) {
        LinearBf16SegmentedOutput<4096,512,4096,512> out{{static_cast<__hip_bfloat16*>(outputs[0].data),static_cast<__hip_bfloat16*>(outputs[1].data),static_cast<__hip_bfloat16*>(outputs[2].data),static_cast<__hip_bfloat16*>(outputs[3].data)}};
        project(out);return;
    }
    if(w.n==14336&&w.k==5120&&outputs.size()==4) {
        LinearBf16SegmentedOutput<6144,1024,6144,1024> out{{static_cast<__hip_bfloat16*>(outputs[0].data),static_cast<__hip_bfloat16*>(outputs[1].data),static_cast<__hip_bfloat16*>(outputs[2].data),static_cast<__hip_bfloat16*>(outputs[3].data)}};
        project(out);return;
    }
    if(w.n==12288&&w.k==2048&&outputs.size()==2) {
        LinearBf16SegmentedOutput<8192,4096> out{{static_cast<__hip_bfloat16*>(outputs[0].data),static_cast<__hip_bfloat16*>(outputs[1].data)}};
        project(out);return;
    }
    if(w.n==16384&&w.k==5120&&outputs.size()==2) {
        LinearBf16SegmentedOutput<10240,6144> out{{static_cast<__hip_bfloat16*>(outputs[0].data),static_cast<__hip_bfloat16*>(outputs[1].data)}};
        project(out);return;
    }
    throw std::invalid_argument("pquant split: unsupported segmentation");
}
void pquant_embedding(const Tensor& ids,const Weight& w,Tensor& out,hipStream_t stream) {
    validate_pquant_weight(w);
    if(w.qtype!=QType::PQ_INT8_CHANNEL_BF16||w.k!=out.ne[0])throw std::invalid_argument("pquant embedding: invalid shape/format");
    embedding_kernel<<<(std::int64_t(ids.ne[0])*w.k+255)/256,256,0,stream>>>(static_cast<const int*>(ids.data),pquant_operands(out,w),static_cast<__hip_bfloat16*>(out.data),ids.ne[0],
        packed_balanced(w) ? static_cast<const unsigned int*>(w.qhigh) : nullptr);
    CUDA_CHECK(hipGetLastError());
}

std::size_t pquant_pair_capacity(int n,int m,int k,int first,int last,bool allow_a4) {
 auto bytes=std::max({pquant_capacity(QType::PQ_INT4_G8_INT2_BF16,n,k,first,last,allow_a4),pquant_capacity(QType::PQ_INT5_G8_INT2_BF16,m,k,first,last),pquant_capacity(QType::PQ_INT5_G16_A2S2_MSB_BF16,m,k,first,last)});
 if(last>=32)bytes=std::max({bytes,pquant_a16_dense_bytes(n,k,last),pquant_a16_dense_bytes(m,k,last)});
 return std::max(std::size_t(n+m)*last*2+1024+bytes,pquant_a1s1_pair_bytes(n,m,k,first,last));
}
std::size_t pquant_pair_repack_capacity(QType type, int rows, int columns, int first, int last) {
    if (!appended_channel(type) || g16_channel(type) ||
        (direct_packed_verifier_width(first) && direct_packed_verifier_width(last)))
        return 0;
    return a1s1_row_major_bytes(type, rows, columns) + 255;
}
__global__ void pair_publish(const __hip_bfloat16* input,__hip_bfloat16* output,int width,int stride,int offset,int columns,int out_stride,int out_offset) {
 auto i=std::int64_t(blockIdx.x)*256+threadIdx.x;
 if(i<std::int64_t(width)*columns)output[(i/width)*out_stride+out_offset+i%width]=input[(i/width)*stride+offset+i%width];
}
namespace {
struct BalancedA8Slice {
    const Weight& weight;
    int begin;
    int width;
    const Tensor& output;
    int output_offset;
};

bool try_packed_balanced_pair(const Tensor& x, std::span<const BalancedA8Slice, 4> slices,
                              MemoryArena& ws, hipStream_t stream) {
    constexpr int Columns = 5120, Threads = 512;
    const int tokens = x.ne[1];
    if (tokens < 2 || tokens > 4 || pquant_int8_outlier_protection() ||
        reinterpret_cast<std::uintptr_t>(x.data) % 8 != 0) return false;
    const auto eligible = [](const Weight& w) {
        return w.k == Columns && packed_balanced(w) && w.qtype == QType::PQ_INT8_CHANNEL_BF16 &&
               w.rotation_signs && w.pre_rotation_scales && !w.signed_product_count;
    };
    for (const auto& slice : slices)
        if (!eligible(slice.weight)) return false;

    validate_pquant_weight(slices.front().weight);
    validate_pquant_weight(slices.back().weight);

    struct Projection {
        PquantOperands operands;
        PquantDomains domains;
        int first_domain;
    };
    Projection projections[4];
    BalancedA8Transforms transforms{};
    int domain_count = 0;
    for (int i = 0; i < 4; ++i) {
        const auto& slice = slices[i];
        const int panel = slice.begin / 128;
        auto p = pquant_operands(x, slice.weight);
        p.rows = slice.width;
        p.high += panel * sizeof(unsigned);
        p.scales += std::int64_t(panel) * (128 + Columns);
        p.balanced_tiled = slice.weight.layout == QuantLayout::PquantChannelM128CompactProductsH512;
        const auto domains = pquant_domains(slice.width);
        projections[i] = {p, domains, domain_count};
        if (domain_count + domains.count > std::size(transforms.values)) return false;
        for (int d = 0; d < domains.count; ++d) {
            const int domain_panel = domains.begin[d] / 128;
            transforms.values[domain_count++] = {
                static_cast<const __hip_bfloat16*>(slice.weight.rotation_signs),
                static_cast<const __hip_bfloat16*>(slice.weight.pre_rotation_scales) +
                    (panel + domain_panel) * Columns,
                p.scales + std::int64_t(domain_panel) * (128 + Columns) + 128,
            };
        }
    }
    WorkspaceLayoutBuilder layout;
    allocate_pquant_a8(layout, 0, Columns, tokens, false, domain_count);
    if (ws.capacity() - ws.used() < layout.peak_bytes() + 255) return false;
    auto scope = ws.scope();
    const auto prepared = allocate_pquant_a8(ws, 0, Columns, tokens, false, domain_count);
    const auto* input = static_cast<const __hip_bfloat16*>(x.data);
    if (!launch_balanced_h512_a8_cooperative<Columns>(input,tokens,prepared,domain_count,transforms,ws,stream))
        quantize_grouped_balanced_a8<Columns, Threads><<<dim3(tokens, domain_count), Threads, 0, stream>>>(
            input, tokens, prepared, transforms);
    constexpr int Warps = 16;
    PackedA8DecodeSlices<4> grouped{};
    int tiles = 0;
    for (int i = 0; i < 4; ++i) {
        const auto& slice = slices[i];
        const auto& p = projections[i];
        const int first = p.first_domain * tokens;
        const PquantA8Workspace a8{prepared.codes + first * Columns, prepared.scales + first};
        const LinearBf16StridedOutput dst{static_cast<__hip_bfloat16*>(slice.output.data),
                                          slice.output.ne[0], slice.output_offset};
        tiles += p.operands.rows / kPackedA8DecodeRows;
        grouped.values[i] = {p.operands, a8, p.domains, dst, tiles};
    }
    packed_a8_decode_group_mma<Warps><<<tiles, Warps * 32, 0, stream>>>(grouped);
    CUDA_CHECK(hipGetLastError());
    return true;
}
} // namespace

void pquant_pair_split(const Tensor& x,const Weight& a,const Weight& b,std::span<const Tensor> out,MemoryArena& ws,hipStream_t stream,LinearPolicy first_policy,LinearPolicy second_policy) {
 if (!signed_products_use_a4(a, x.ne[1]) || !signed_products_use_a4(b, x.ne[1])) {
  if (a.signed_product_count)
   return with_signed_product_int8(a, ws, stream, [&](const Weight& plain) {
    pquant_pair_split(x, plain, b, out, ws, stream, first_policy, second_policy);
   });
  if (b.signed_product_count)
   return with_signed_product_int8(b, ws, stream, [&](const Weight& plain) {
    pquant_pair_split(x, a, plain, out, ws, stream, first_policy, second_policy);
   });
 }
 // The paired MMA reads tiled parents directly. Preserve the original SIMT and
 // wide-token routes by restoring only the tiled parents in caller-owned scratch.
 const bool wide_direct = a.qtype == QType::PQ_INT4_G8_A1S1_BF16 &&
     b.qtype == QType::PQ_INT5_G8_A1S1_BF16 &&
     supports_wide_tiled_a1s1(a, x.ne[1], allows_a8(first_policy)) &&
     supports_wide_tiled_a1s1(b, x.ne[1], allows_a8(second_policy));
 if(!direct_packed_verifier_width(x.ne[1]) && !wide_direct) {
  if(a1s1_tiled(a))return with_row_major_a1s1(a,ws,stream,[&](const Weight& plain){
   pquant_pair_split(x,plain,b,out,ws,stream,first_policy,second_policy);
  });
  if(a1s1_tiled(b))return with_row_major_a1s1(b,ws,stream,[&](const Weight& plain){
   pquant_pair_split(x,a,plain,out,ws,stream,first_policy,second_policy);
  });
 }
 if(x.ne[1]<=kA1s1S8TokenLimit&&(x.ne[1]<=8||(allows_a8(first_policy)&&allows_a8(second_policy)&&pquant_int8_outlier_protection()))&&a.rotation_signs&&b.rotation_signs&&a.qtype==QType::PQ_INT4_G8_A1S1_BF16&&b.qtype==QType::PQ_INT5_G8_A1S1_BF16)return pquant_a1s1_pair(x,a,b,out,ws,stream);
 if(!a.rotation_signs&&!b.rotation_signs&&(x.ne[1]>=2&&x.ne[1]<=160)&&g16_channel(a.qtype)&&g16_channel(b.qtype))return pquant_g16_pair_native(x,a,b,out,ws,stream);
 if(!a.rotation_signs&&!b.rotation_signs&&x.ne[1]==1&&g16_channel(a.qtype)&&g16_channel(b.qtype))return pquant_g16_pair_gemv(x,a,b,out,ws,stream);
 const bool gdn = a.n == 4096;
 const BalancedA8Slice slices[4] = {
   {a,0,gdn?2048:6144,out[0],0},
   {a,gdn?2048:6144,gdn?2048:1024,out[gdn?0:1],gdn?2048:0},
   {b,0,6144,out[gdn?0:2],gdn?4096:0},
   {b,6144,gdn?6144:1024,out[gdn?1:3],0},
 };
 if (((gdn && b.n == 12288) || (a.n == 7168 && b.n == 7168)) &&
     allows_a8(first_policy) && allows_a8(second_policy) &&
     try_packed_balanced_pair(x,slices,ws,stream)) return;
 auto scope=ws.scope();auto first=ws.alloc(DType::BF16,{a.n,x.ne[1]},256);auto second=ws.alloc(DType::BF16,{b.n,x.ne[1]},256);
 const auto project=[&](const Weight& parent,int offset,int width,Tensor dst,int dst_offset){
  const auto policy = (&parent == &a) ? first_policy : second_policy;
  if (parent.signed_product_count)
      return signed_product_segment(x, parent, dst, offset, width, dst_offset, allows_a8(policy), ws, stream);
  Weight w=parent;const int bits=channel_bits(w.qtype);w.n=w.shape[0]=w.padded_shape[0]=width;
  if (packed_balanced(parent)) {
   w.qhigh=static_cast<const unsigned int*>(parent.qhigh)+offset/128;
  } else {
   w.qdata=static_cast<const unsigned char*>(parent.qdata)+std::int64_t(offset)*w.k*bits/8;
   w.qhigh=parent.qhigh ? static_cast<const unsigned char*>(parent.qhigh)+std::int64_t(offset)*w.k/(w.qtype==QType::PQ_INT4_G8_INT4_BF16?16:32) : nullptr;
  }
  w.scales=static_cast<const __hip_bfloat16*>(parent.scales)+std::int64_t(offset/128)*(128+w.k);
  if(parent.pre_rotation_scales)w.pre_rotation_scales=static_cast<const __hip_bfloat16*>(parent.pre_rotation_scales)+std::int64_t(offset/128)*w.k;
  if(parent.a4_offsets){w.a4_offsets=static_cast<const __hip_bfloat16*>(parent.a4_offsets)+offset;w.a4_correction_scales=static_cast<const __hip_bfloat16*>(parent.a4_correction_scales)+offset;}
  if(!w.rotation_signs&&g16_channel(w.qtype)&&x.ne[1]==1){
   g16_small_contract(x,w,LinearBf16StridedOutput{static_cast<__hip_bfloat16*>(dst.data),dst.ne[0],dst_offset},LinearIdentityEpilogue{},ws,stream,false);return;
  }
  Tensor tmp(width<=a.n?first.data:second.data,x.device,DType::BF16,{width,x.ne[1]});
  pquant_linear(x,w,tmp,&ws,stream,allows_a8(policy),allows_a4(policy));
  pair_publish<<<(std::int64_t(width)*x.ne[1]+255)/256,256,0,stream>>>(static_cast<const __hip_bfloat16*>(tmp.data),static_cast<__hip_bfloat16*>(dst.data),width,width,0,x.ne[1],dst.ne[0],dst_offset);
 };
 for (const auto& slice : slices)
  project(slice.weight,slice.begin,slice.width,slice.output,slice.output_offset);
 CUDA_CHECK(hipGetLastError());
}

} // namespace shifter_native::ops::detail


namespace shifter_native::ops::detail {
bool try_narrow_h512_a8(const Tensor& input, const Weight& weight, Tensor& output,
    MemoryArena& workspace, CudaExecutionView execution) {
    const int tokens = input.ne[1];
    if (tokens < 2 || tokens > 4 || input.ne[0] > weight.k || weight.k > 4096 ||
        weight.k % 512 || weight.n % 128 || weight.k == 512 || weight.k == 2048 || weight.k == 4096 ||
        weight.qtype != QType::PQ_INT8_CHANNEL_BF16 || !weight.rotation_signs ||
        !weight.shared_pquant_input_scales || weight.pre_rotation_scales || weight.a4_offsets ||
        weight.shi_clipping[0] > 0 || pquant_int8_outlier_protection() ||
        channel_bf16_gemv_supported(weight,1) || pquant_prefer_mid_a16(weight.n,weight.k,1))
        return false;
    validate_pquant_weight(weight);
    const auto device = execution.device();
    if (input.device != device || output.device != device || weight.device != device ||
        workspace.device() != device || input.dtype != DType::BF16 || output.dtype != DType::BF16 ||
        !input.data || !output.data || !input.is_contiguous() || !output.is_contiguous() ||
        input.ne[2] != 1 || input.ne[3] != 1 || output.ne[0] != weight.n ||
        output.ne[1] != tokens || output.ne[2] != 1 || output.ne[3] != 1)
        throw std::invalid_argument("invalid narrow H512 operands");
    auto scope = workspace.scope();
    auto a = allocate_pquant_a8(workspace, weight.n, weight.k, tokens, false, 1);
    const auto p = pquant_operands(input, weight);
    const auto stream = execution.stream();
    quantize_flat_h512_a8<<<tokens,256,0,stream>>>(p,a,
        static_cast<const __hip_bfloat16*>(weight.rotation_signs), input.ne[0], false);
    const auto run = [&]<int Width>() {
        flat_int8_narrow_batch<Width><<<weight.n/4,128,0,stream>>>(
            p,a,static_cast<__hip_bfloat16*>(output.data));
    };
    if (tokens == 2) run.template operator()<2>();
    else if (tokens == 3) run.template operator()<3>();
    else run.template operator()<4>();
    CUDA_CHECK(hipGetLastError());
    return true;
}

bool try_repeated_tail_h512_a8(const Tensor& input, const Weight& weight, Tensor& output,
    MemoryArena& workspace, const DeviceContext& context) {
    const int tokens=input.ne[1];
    const bool streaming=context.compute_capability()==120 && weight.k==2560 && weight.n>=65536;
    if (tokens < 1 || tokens > (streaming ? 4 : 1) || input.ne[0]+256 != weight.k || weight.n < 8192 || weight.n%128 ||
        weight.k%512 || weight.k>4096 || weight.k==2048 || weight.k==4096 || weight.k==512 ||
        weight.qtype!=QType::PQ_INT8_CHANNEL_BF16 || !weight.rotation_signs ||
        !weight.shared_pquant_input_scales || weight.pre_rotation_scales || weight.a4_offsets ||
        weight.shi_clipping[0] > 0 ||
        pquant_int8_outlier_protection() || channel_bf16_gemv_supported(weight,1) ||
        pquant_prefer_mid_a16(weight.n,weight.k,1))
        return false;
    validate_pquant_weight(weight);
    const auto device=context.device();
    if (input.device!=device || output.device!=device || weight.device!=device ||
        workspace.device()!=device || input.dtype!=DType::BF16 || output.dtype!=DType::BF16 ||
        !input.data || !output.data || !input.is_contiguous() || !output.is_contiguous() ||
        input.ne[2]!=1 || input.ne[3]!=1 || output.ne[0]!=weight.n ||
        output.ne[1]!=tokens || output.ne[2]!=1 || output.ne[3]!=1)
        throw std::invalid_argument("invalid repeated-tail H512 operands");
    auto scope=workspace.scope();
    auto a=allocate_pquant_a8(workspace,weight.n,weight.k,tokens,false,1);
    const auto p=pquant_operands(input,weight);
    const auto stream=context.stream();
    quantize_flat_h512_a8<<<tokens,256,0,stream>>>(p,a,
        static_cast<const __hip_bfloat16*>(weight.rotation_signs),input.ne[0],false);
    auto* logits=static_cast<__hip_bfloat16*>(output.data);
    if (streaming) {
        const auto run = [&]<int Width>() {
            repeated_tail_streaming_gemv<Width><<<weight.n/16,256,0,stream>>>(p,a,logits);
        };
        switch (tokens) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        }
    } else {
        repeated_tail_gemv<<<weight.n/16,256,0,stream>>>(p,a,logits);
    }
    CUDA_CHECK(hipGetLastError());
    return true;
}
} // namespace shifter_native::ops::detail
