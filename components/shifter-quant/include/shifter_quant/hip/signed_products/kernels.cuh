#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
using bf = __hip_bfloat16;
constexpr int threads = 256;
constexpr int minimum_a4 = SHQ_CUDA_ENABLE_E0M3 ? -7 : -8;
__device__ int quant(float value) { return max(minimum_a4, min(7, __float2int_rn(value))); }
#include "shifter_quant/hip/signed_products/product.cuh"

template<bool Peak> __device__ float reduce_weight(float value, float* scratch) {
    for (int offset = 16; offset; offset >>= 1) {
        const float peer = __shfl_down_sync(0xffffffffu, value, offset);
        value = Peak ? fmaxf(value, peer) : value + peer;
    }
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int i = 0; i < threads / 32; ++i)
            total = Peak ? fmaxf(total, scratch[i]) : total + scratch[i];
        scratch[0] = total;
    }
    __syncthreads();
    const float total = scratch[0];
    __syncthreads();
    return total;
}
__device__ int signed_nibble(const unsigned char* p,long col){
    return int(((p[col/2]>>(4*(col%2)))&15)^8)-8;
}

// Preserve the distinction between signed nibbles that share the same E0M3 encoding.
__global__ void save_int8_reconstruction(const unsigned char* raw, unsigned char* flags,
                                         int rows, int columns) {
    const int row = blockIdx.x, groups = columns / 8;
    const auto* main = raw + std::size_t(row) * columns / 2;
    const auto* correction = raw + std::size_t(rows) * columns / 2
                                  + std::size_t(row) * groups / 2;
    auto* main_flags = flags + std::size_t(row) * groups;
    auto* correction_flags = flags + std::size_t(rows) * groups + std::size_t(row) * (groups / 8);
    for (int byte = threadIdx.x; byte < groups / 8; byte += blockDim.x) {
        unsigned correcs = 0;
        for (int bit = 0; bit < 8; ++bit) {
            const int group = byte * 8 + bit;
            const int corr = signed_nibble(correction, group);
            unsigned mains = 0;
            correcs |= unsigned(corr == -8) << bit;
            for (int i = 0; i < 8; ++i) {
                const int col = group * 8 + i;
                const int value = signed_nibble(main, col);
                mains |= unsigned(value == -8) << i;
            }
            main_flags[group] = static_cast<unsigned char>(mains);
        }
        correction_flags[byte] = static_cast<unsigned char>(correcs);
    }
}

__device__ int decode_product_nibble(unsigned value) {
#if SHQ_CUDA_ENABLE_E0M3
    return (value & 8) ? -int(value & 7) : int(value & 7);
#else
    return int(value ^ 8) - 8;
#endif
}

__global__ void expand_int8(const unsigned char* packed, signed char* output, int rows,
                            int columns, int terms, int radix, int stride, std::size_t flags_offset) {
    const int row = blockIdx.x, groups = columns / 8;
    const auto* main = reinterpret_cast<const unsigned*>(
        packed + std::size_t(row) * columns / 2);
    const auto* correction = packed + std::size_t(rows) * columns / 2 +
        std::size_t(row) * (terms - 1) * stride / 2;
    const auto* flags = packed + flags_offset;
    const auto* main_flags = flags + std::size_t(row) * groups;
    const auto* correction_flags = flags + std::size_t(rows) * groups + std::size_t(row) * (groups / 8);
    auto* dst = reinterpret_cast<uint2*>(output + std::size_t(row) * columns);
    for (int group = threadIdx.x; group < groups; group += blockDim.x) {
        const unsigned code = main[group], mask = main_flags[group];
        const int corr = (correction_flags[group / 8] >> (group % 8)) & 1 ? -8
            : decode_product_nibble((correction[group / 2] >> (4 * (group % 2))) & 15);
        uint2 values{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int base = (mask >> i) & 1 ? -8 : decode_product_nibble((code >> (i * 4)) & 15);
            const auto value = unsigned(max(-128, min(127, radix * base + corr))) & 255;
            if (i < 4) values.x |= value << (i * 8);
            else values.y |= value << ((i - 4) * 8);
        }
        dst[group] = values;
    }
}

constexpr int one_threads = 256;

template<int K, int Threads = one_threads, int Vector = 2, bool E0M3 = false>
__global__ __launch_bounds__(Threads)
void prepare_one(const bf* input, const bf* signs, const bf* pre, const bf* ci,
                 unsigned char* codes, float* steps, float clip) {
    __shared__ __align__(16) bf rotated[K];
    __shared__ float scratch[16];
    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    const int token = blockIdx.x;
    if (thread >= Threads / 32 && thread < 16) scratch[thread] = 0;
    for (int base = warp * 512; base < K; base += Threads / 32 * 512) {
        float values[16];
        signed_h512_warp<512>([&](int c) {
            return __bfloat162float(input[std::size_t(token) * K + base + c]) *
                   __bfloat162float(pre[base + c]);
        }, signs + base, values);
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            rotated[base + i * 32 + lane] = __float2bfloat16_rn(values[i]);
    }
    __syncthreads();
    constexpr int vectors = K / Vector;
    constexpr int items = (vectors + Threads - 1) / Threads;
    static_assert(Threads % 32 == 0 && Threads <= 512 && K % Vector == 0);
    // Preserve the adjacent code order while using wider memory accesses on tuned tiles.
    using Load = std::conditional_t<Vector == 8, uint4,
        std::conditional_t<Vector == 4, uint2, __hip_bfloat162>>;
    using Store = std::conditional_t<Vector == 8, unsigned,
        std::conditional_t<Vector == 4, unsigned short, unsigned char>>;
    float2 values[items][Vector / 2];
    float peak = 0;
    const auto* paired = reinterpret_cast<const Load*>(rotated);
    const auto* input_scales = reinterpret_cast<const Load*>(ci);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int index = i * Threads + thread;
        if (index >= vectors) continue;
        const auto x = paired[index];
        const auto scale = input_scales[index];
        #pragma unroll
        for (int j = 0; j < Vector / 2; ++j) {
            const auto xv = __bfloat1622float2(reinterpret_cast<const __hip_bfloat162*>(&x)[j]);
            const auto sv = __bfloat1622float2(reinterpret_cast<const __hip_bfloat162*>(&scale)[j]);
            values[i][j] = {xv.x * sv.x, xv.y * sv.y};
            peak = fmaxf(peak, fmaxf(fabsf(values[i][j].x), fabsf(values[i][j].y)));
        }
    }
    const float step = fmaxf(balanced_three::reduce_warps<true>(peak, scratch) * clip / 7.f, 1.e-30f);
    const float inverse = balanced_three::fit_reciprocal(step);
    const auto quantize = [&](float value) {
        const float quotient = value * inverse;
        int q = __float2int_rn(quotient);
        // Retain RN division whenever a reciprocal approximation could change a tie.
        if (!(fabsf(quotient) <= 16.f && fabsf(quotient - float(q)) < .49998f))
            q = __float2int_rn(value / step);
        if constexpr (E0M3) return enc(max(-7, min(7, q)));
        return unsigned(max(-8, min(7, q))) & 15;
    };
    auto* output = reinterpret_cast<Store*>(codes + std::size_t(token) * K / 2);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int index = i * Threads + thread;
        if (index >= vectors) continue;
        unsigned packed = 0;
        #pragma unroll
        for (int j = 0; j < Vector / 2; ++j) {
            const auto v = values[i][j];
            const unsigned byte = quantize(v.x) | (quantize(v.y) << 4);
            packed |= byte << (j * 8);
        }
        output[index] = static_cast<Store>(packed);
    }
    if (thread == 0) steps[token] = step;
}

#if SHQ_CUDA_ENABLE_E0M3
// Convert a transient tile of G4 weight codes to the same symmetric
// sign-magnitude operands used by the other E0M3 products.
__device__ __forceinline__ unsigned g4_e0m3_word(unsigned codes) {
    constexpr unsigned sign_bits = 0x88888888u;
    const unsigned sign = codes & sign_bits;
    const unsigned ones = sign >> 3;
    const unsigned negative = sign - ones;
    const unsigned magnitude = ((codes ^ negative) & 0x77777777u) + ones;
    const unsigned overflow = magnitude & sign_bits;
    return sign | (magnitude & 0x77777777u) | (overflow - (overflow >> 3));
}

template<int K>
__global__ void prepare_g4_e0m3_weights(const unsigned char* compact, const bf* scales,
                                       uint4* encoded, float* output_scales) {
    constexpr int vectors = K / 32;
    const int row = blockIdx.x;
    if (threadIdx.x == 0)
        output_scales[row] = __bfloat162float(scales[std::size_t(row / 128) * (128 + K) + row % 128]);
    for (int index = threadIdx.x; index < vectors; index += blockDim.x) {
        const auto w = compact_products::load_interleaved_g4<K>(compact, row, index);
        encoded[std::size_t(row) * vectors + index] = make_uint4(
            g4_e0m3_word(w.x), g4_e0m3_word(w.y), g4_e0m3_word(w.z), g4_e0m3_word(w.w));
    }
}
#endif

template<int K>
void launch_prepare_one(const bf* input, const bf* signs, const bf* pre, const bf* ci,
                        unsigned char* codes, float* steps, float clip, int tokens,
                        SignedProductSchedule schedule, hipStream_t stream) {
#if SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS
    if constexpr (K == 5120 || K == 17408) {
        if (schedule == SignedProductSchedule::WideTiles && tokens == 2048) {
            constexpr int threads = 320;
            constexpr int codes_per_store = K == 5120 ? 8 : 4;
            prepare_one<K, threads, codes_per_store><<<tokens, threads, 0, stream>>>(
                input, signs, pre, ci, codes, steps, clip);
            return;
        }
    }
#endif
    prepare_one<K><<<tokens, one_threads, 0, stream>>>(input, signs, pre, ci, codes, steps, clip);
}

__global__ void expand_compact_g4(const unsigned char* bank, signed char* output, int columns) {
    const int row = blockIdx.x;
    auto* dst = reinterpret_cast<unsigned*>(output + std::size_t(row) * columns);
    for (int column = threadIdx.x * 4; column < columns; column += blockDim.x * 4)
        dst[column / 4] = compact_products::interleaved_g4_int8_quad(bank, columns, row, column);
}

__global__ void expand_compact_sq2(const unsigned char* bank, signed char* output, int columns) {
    const int row = blockIdx.x;
    const auto* panel = bank + std::size_t(row / 128) * (128 * columns * 10 / 32);
    auto* dst = reinterpret_cast<unsigned*>(output + std::size_t(row) * columns);
    for (int column = threadIdx.x * 4; column < columns; column += blockDim.x * 4)
        dst[column / 4] = compact_products::sq2_int8_quad(panel, columns, row % 128, column);
}

__global__ void gather_product_panels(const unsigned char* packed, unsigned char* raw,
                                      int rows, int columns, std::size_t panel_bytes) {
    const int row = blockIdx.x;
    const auto* input = reinterpret_cast<const unsigned*>(packed + (row/128)*panel_bytes + 4 +
                                                           (row%128)*columns*9/16);
    auto* main = reinterpret_cast<unsigned*>(raw + std::size_t(row)*columns/2);
    auto* correction = reinterpret_cast<unsigned*>(raw + std::size_t(rows)*columns/2 +
                                                   std::size_t(row)*columns/16);
    for (int i = threadIdx.x; i < columns/8; i += blockDim.x)
        main[i] = input[i];
    for (int i = threadIdx.x; i < columns/64; i += blockDim.x)
        correction[i] = input[columns/8+i];
}

template<bool Triple>
__global__ void pack_weights(const unsigned char* raw,const bf* sc,unsigned char* packed,
                            float* ratios,int n,int k,int kc,int multiplier,int total_rows,int row_begin) {
    const int row=blockIdx.x,j=threadIdx.x,g=k/8;
    const auto* q=raw+long(row)*k/2;
    const auto* r=raw+long(n)*k/2+long(row)*g/2;
    const int dst_row=row+row_begin;
    auto* main=packed+long(dst_row)*k/2;
    auto* corrections=packed+long(total_rows)*k/2+long(dst_row)*kc*(Triple?2:1)/2;
    __shared__ float sums[2176],scratch[threads/32];
    for(int i=j;i<k/2;i+=threads)
        main[i]=enc(max(minimum_a4,signed_nibble(q,2*i)))|(enc(max(minimum_a4,signed_nibble(q,2*i+1)))<<4);
    for(int i=j;i<kc/2;i+=threads){
        unsigned value=0;
        if(i<g/2)value=enc(max(minimum_a4,signed_nibble(r,2*i)))|(enc(max(minimum_a4,signed_nibble(r,2*i+1)))<<4);
        corrections[i]=value;
    }
    float step=1;
    if constexpr(Triple){
        float peak=0;
        for(int i=j;i<g;i+=threads){
            int sum=0;
            for(int at=0;at<8;++at)sum+=max(minimum_a4,signed_nibble(q,8*i+at));
            sums[i]=multiplier*sum+8*max(minimum_a4,signed_nibble(r,i));
            peak=fmaxf(peak,fabsf(sums[i]));
        }
        peak=reduce_weight<true>(peak,scratch);
        float best=INFINITY;
        for(int trial=0;trial<5;++trial){
            const float cand=fmaxf(peak*(.5f+.125f*trial)/7,1.e-30f);
            float cost=0;
            for(int i=j;i<g;i+=threads){
                const int code=max(minimum_a4,min(7,__float2int_rn(sums[i]/cand)));
                const float e=sums[i]-code*cand;
                cost+=e*e;
            }
            cost=reduce_weight<false>(cost,scratch);
            if(cost<best){best=cost;step=cand;}
        }
        for(int i=j;i<kc/2;i+=threads){
            unsigned value=0;
            if(i<g/2){
                int lo=max(minimum_a4,min(7,__float2int_rn(sums[2*i]/step)));
                int hi=max(minimum_a4,min(7,__float2int_rn(sums[2*i+1]/step)));
                value=enc(lo)|(enc(hi)<<4);
            }
            corrections[kc/2+i]=value;
        }
    }
    if(!j){
        const float co=__bfloat162float(sc[long(row/128)*(128+k)+row%128]);
        ratios[dst_row]=1;
        ratios[total_rows+dst_row]=Triple?1/step:co;
        if(Triple)ratios[2*total_rows+dst_row]=co*step;
    }
}

#if SHQ_CUDA_ENABLE_E0M3
inline constexpr int short_tile = 256;
#endif

template<int K>
inline constexpr int two_threads =
    K==17408 ? 512 : 320;

// One block per token and scale domain. Dynamic main clipping follows the
// five existing candidates. 2P quantizes the pre-quantization activation sums
// with the saved path's max-abs group-sum scale.
template<int K>
__global__ void prepare_two(const bf* input,const bf* signs,const bf* pre,const bf* sc,
                            unsigned char* packed,float* ratios,int t,int kc,int panel_stride,float clip) {
    constexpr int G=K/8, block=two_threads<K>;
    const int j=threadIdx.x,token=blockIdx.x,domain=blockIdx.y;
    const auto* local_pre=pre+long(domain)*panel_stride*K;
    const auto* ci=sc+long(domain)*panel_stride*(128+K)+128;
    const int stride=(K+kc)/2;
    auto* dst=packed+(long(domain)*t+token)*stride;
    __shared__ bf rotated[K];
    __shared__ float reduce_tmp[16],sums[G];
    const int warp=j/32,lane=j%32;
    if(j<16 && j>=block/32)reduce_tmp[j]=0;
    for(int base=warp*512;base<K;base+=block/32*512){
        float v[16];
        signed_h512_warp<512>([&](int c){
            return __bfloat162float(input[long(token)*K+base+c])*__bfloat162float(local_pre[base+c]);
        },signs+base,v);
        #pragma unroll
        for(int i=0;i<16;++i)rotated[base+i*32+lane]=__float2bfloat16_rn(v[i]);
    }
    __syncthreads();
    const auto value=[&](int col){return __bfloat162float(rotated[col])*__bfloat162float(ci[col]);};
    float peak=0;
    #pragma unroll
    for(int col=0;col<(G+block-1)/block;++col){
        const int g=j+col*block;
        if(g<G){
            float sum=0;
            #pragma unroll
            for(int i=0;i<8;++i){
                const float x=value(g*8+i);
                sum+=x;
                peak=fmaxf(peak,fabsf(x));
            }
            sums[g]=sum;
        }
    }
    peak=reduce<true>(peak,reduce_tmp);
    float step=fmaxf(peak*clip/7.f,1.e-30f);
    float sum_peak=0;
    for(int g=j;g<G;g+=block){
        float sum=0;
        unsigned word=0;
        #pragma unroll
        for(int col=0;col<8;++col){
            const float x=value(g*8+col);
            word|=enc(quant(x/step))<<(4*col);
        }
        reinterpret_cast<unsigned*>(dst)[g]=word;
        sum=sums[g];
        sum_peak=fmaxf(sum_peak,fabsf(sum));
    }
    sum_peak=reduce<true>(sum_peak,reduce_tmp);
    const float sum_step=fmaxf(sum_peak/7,1.e-30f);
    for(int at=j;at<kc/2;at+=block){
        unsigned code=0;
        if(at<G/2)code=enc(quant(sums[2*at]/sum_step))|
                         (enc(quant(sums[2*at+1]/sum_step))<<4);
        dst[K/2+at]=code;
    }
    if(!j){ratios[(2*domain)*t+token]=8*step/sum_step;ratios[(2*domain+1)*t+token]=sum_step;}
}

#include "shifter_quant/hip/signed_products/prepare_two.cuh"

__global__ void fold_scales(float* steps,int t,int p,int multiplier){
    const int at=blockIdx.x*blockDim.x+threadIdx.x;
    if(at>=t)return;
    // Three-product preparation emits 16*S for SHI4 and S means the
    // decoded main activation step. Replace 16 with the SQ multiplier.
    const float group=steps[t+at];
    steps[at]=steps[at]*(p==3?multiplier/16.f:float(multiplier))/group;
    if(p==3)steps[t+at]=group/steps[2*t+at];
}


#if SHQ_CUDA_ENABLE_E0M3
struct PairOutput { bf* data; int rows; };
struct PairFinish {
    template<class S>static constexpr int kSharedBytes=0;
    template<class S,bool Full,class O> __device__ void finish_tile(
        O out,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const {
        const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid%32;
        #pragma unroll
        for(int mt=0;mt<S::kMmaTokens;++mt){
            #pragma unroll
            for(int mr=0;mr<S::kMmaRows/2;++mr){
                #pragma unroll
                for(int j=0;j<4;j+=2){
                    const int t=tb+warp/S::kWarpsRows*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
                    const int r=rb+warp%S::kWarpsRows*(S::kWarpRows/2)+mr*8+2*(lane&3);
                    if(t>=tokens)continue;
                    const float gate=v[mt][mr][j],gate2=v[mt][mr][j+1];
                    const float a=gate/(1.f+expf(-gate))*v[mt][mr+S::kMmaRows/2][j];
                    const float b=gate2/(1.f+expf(-gate2))*v[mt][mr+S::kMmaRows/2][j+1];
                    *reinterpret_cast<__hip_bfloat162*>(out.data+long(t)*out.rows+r)=__floats2bfloat162_rn(a,b);
                }
            }
        }
    }
};

#else
#include "shifter_quant/hip/signed_products/signed_mma.cuh"
#endif
#include "shifter_quant/hip/signed_products/tiled_signed_mma.cuh"
