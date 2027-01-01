#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/relative_attention.h"

#include "shifter/kernels/hip/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/hip/common/cuda/memory.cuh"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include <hip/hip_bf16.h>
#include <hip/hip_math_constants.h>
#include <cmath>
#include <stdexcept>

namespace shifter_native::ops {
namespace {

using Bf16 = __hip_bfloat16;
constexpr int warp = 32;
constexpr int warps_per_block = 8;
constexpr int max_dim = 128;

__device__ float sigmoid(float value) {
    return 1.f / (1.f + expf(-value));
}

struct RelativeAttention {
    const Bf16 *query, *key, *value, *bias, *sink, *gate;
    const int* positions;
    const Bf16 *prefix_key, *prefix_value;
    const std::int64_t* page_offsets;
    Bf16* output;
    int dim, query_heads, kv_heads, extent, window, tokens, splits;
    float* split_scratch;
};

template<int Warps, int FixedDim = 0>
__global__ void attend(RelativeAttention a) {
    const int dim = FixedDim ? FixedDim : a.dim;
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x % warp;
    const int group = threadIdx.x / warp;
    const int kv_head = head / (a.query_heads / a.kv_heads);
    const int prefix = a.positions[0];
    const int position = a.positions[row];
    const int lower = a.window ? max(0, position - a.window + 1) : 0;
    const int split = blockIdx.z;
    const int total = position - lower + 1;
    const int span = (total + a.splits - 1) / a.splits;
    const int first = lower + split * span;
    const int last = min(position + 1, first + span);
    const std::int64_t qh = head + std::int64_t(row) * a.query_heads;

    float q[max_dim / warp]{};
    float acc[max_dim / warp]{};
    #pragma unroll
    for (int i = 0; i < max_dim / warp; ++i) {
        const int d = i * warp + lane;
        if (d < dim) q[i] = __bfloat162float(a.query[qh * dim + d]);
    }

    // The sink has a zero value and contributes exactly once to the denominator.
    const bool has_sink = group == 0 && split == 0;
    float peak = has_sink ? __bfloat162float(a.sink[qh]) : -HIP_INF_F;
    float mass = has_sink ? 1.f : 0.f;
    const float qk_scale = rsqrtf(float(dim));
    for (int token = first + group; token < last; token += Warps) {
        const Bf16* k;
        const Bf16* v;
        if (token < prefix) {
            const auto record = detail::kv::lookup_page(a.page_offsets, token);
            const auto offset = record / static_cast<std::int64_t>(sizeof(Bf16)) + std::int64_t(dim) *
                (kv_head * kPagedKVPageSize + (token & detail::kv::kPageMask));
            k = a.prefix_key + offset;
            v = a.prefix_value + offset;
        } else {
            const auto offset = std::int64_t(dim) *
                (kv_head + std::int64_t(token - prefix) * a.kv_heads);
            k = a.key + offset;
            v = a.value + offset;
        }

        float score = 0.f;
        #pragma unroll
        for (int i = 0; i < max_dim / warp; ++i) {
            const int d = i * warp + lane;
            if (d < dim) score = fmaf(q[i], __bfloat162float(k[d]), score);
        }
        for (int step = warp / 2; step; step /= 2)
            score += __shfl_xor_sync(0xffffffff, score, step);
        score = __shfl_sync(0xffffffff, score, 0) * qk_scale;
        const int distance = position - token;
        if (distance < a.extent) score += __bfloat162float(a.bias[qh * a.extent + distance]);
        const float next = fmaxf(peak, score);
        const float previous = expf(peak - next);
        const float weight = expf(score - next);
        mass = fmaf(mass, previous, weight);
        #pragma unroll
        for (int i = 0; i < max_dim / warp; ++i) {
            const int d = i * warp + lane;
            if (d < dim)
                acc[i] = fmaf(weight, __bfloat162float(v[d]), acc[i] * previous);
        }
        peak = next;
    }

    __shared__ float partial[Warps][max_dim];
    __shared__ float peaks[Warps];
    __shared__ float masses[Warps];
    if (lane == 0) {
        peaks[group] = peak;
        masses[group] = mass;
    }
    #pragma unroll
    for (int i = 0; i < max_dim / warp; ++i)
        partial[group][i * warp + lane] = acc[i];
    __syncthreads();
    __shared__ float weights[Warps];
    __shared__ float merged_peak;
    const int d = threadIdx.x;
    if (d < Warps) {
        float maximum = peaks[0];
        #pragma unroll
        for (int i = 1; i < Warps; ++i) maximum = fmaxf(maximum, peaks[i]);
        const float scale = masses[d] == 0.f ? 0.f : expf(peaks[d] - maximum);
        weights[d] = scale;
        if (!d) merged_peak = maximum;
    }
    __syncthreads();
    if (d < a.dim) {
        const float maximum = merged_peak;
        float numerator = 0.f, denominator = 0.f;
        #pragma unroll
        for (int i = 0; i < Warps; ++i) {
            numerator = fmaf(partial[i][d], weights[i], numerator);
            denominator = fmaf(masses[i], weights[i], denominator);
        }
        if (a.split_scratch) {
            auto* row = a.split_scratch + (std::int64_t(split) * a.tokens * a.query_heads + qh) *
                                           (dim + 2);
            row[d] = numerator;
            if (d == 0) {
                row[dim] = maximum;
                row[dim + 1] = denominator;
            }
        } else {
            const auto index = qh * dim + d;
            a.output[index] = __float2bfloat16_rn(
                numerator / denominator * sigmoid(__bfloat162float(a.gate[index])));
        }
    }
}

constexpr int prefill_queries = 8;
constexpr int prefill_keys = 16;

// One warp evaluates each query. All warps share the same staged K/V tile.
__global__ void attend_tiled(RelativeAttention a) {
    const int head=blockIdx.x, first_row=blockIdx.y*prefill_queries;
    const int row=first_row+threadIdx.x/warp, lane=threadIdx.x%warp;
    const int kv_head=head/(a.query_heads/a.kv_heads);
    const int prefix=a.positions[0];
    const int last=a.positions[min(first_row+prefill_queries,a.tokens)-1]+1;
    const int first=a.window ? max(0,a.positions[first_row]-a.window+1) : 0;
    const bool valid=row<a.tokens;
    const int position=valid ? a.positions[row] : 0;
    const int lower=a.window ? max(0,position-a.window+1) : 0;
    const std::int64_t qh=head+std::int64_t(row)*a.query_heads;

    float q[max_dim/warp]{}, acc[max_dim/warp]{};
    #pragma unroll
    for(int i=0;i<max_dim/warp;++i)
        if(valid) q[i]=__bfloat162float(a.query[qh*max_dim+i*warp+lane]);

    float peak=valid ? __bfloat162float(a.sink[qh]) : 0.f, mass=1.f;
    constexpr float qk_scale=0.08838834764831845f;
    __shared__ alignas(16) Bf16 keys[prefill_keys][max_dim];
    __shared__ alignas(16) Bf16 values[prefill_keys][max_dim];
    constexpr int vectors=max_dim/8;
    for(int base=first;base<last;base+=prefill_keys) {
        const int token=base+threadIdx.x/vectors;
        const int component=(threadIdx.x%vectors)*8;
        if(token<last) {
            const bool cached=token<prefix;
            const auto offset=cached
                ? detail::kv::lookup_page(a.page_offsets,token)/static_cast<std::int64_t>(sizeof(Bf16))+std::int64_t(max_dim)*
                    (kv_head*kPagedKVPageSize+(token&detail::kv::kPageMask))
                : std::int64_t(max_dim)*(kv_head+std::int64_t(token-prefix)*a.kv_heads);
            const auto* k=(cached?a.prefix_key:a.key)+offset+component;
            const auto* v=(cached?a.prefix_value:a.value)+offset+component;
            auto* key=reinterpret_cast<int4*>(&keys[threadIdx.x/vectors][component]);
            auto* value=reinterpret_cast<int4*>(&values[threadIdx.x/vectors][component]);
            *key=*reinterpret_cast<const int4*>(k);
            *value=*reinterpret_cast<const int4*>(v);
        }
        __syncthreads();
        if(valid) {
            const int begin=max(0,lower-base), end=min(prefill_keys,position+1-base);
            float scores[prefill_keys];
            float tile_peak=peak;
            #pragma unroll
            for (int i=0;i<prefill_keys;++i) {
                float score=-HIP_INF_F;
                if(i>=begin && i<end) {
                    score=0.f;
                    #pragma unroll
                    for(int j=0;j<max_dim/warp;++j)
                        score=fmaf(q[j],__bfloat162float(keys[i][j*warp+lane]),score);
                    for(int step=warp/2;step;step/=2)
                        score+=__shfl_xor_sync(0xffffffff,score,step);
                    score=__shfl_sync(0xffffffff,score,0)*qk_scale;
                    const int distance=position-base-i;
                    if(distance<a.extent) score+=__bfloat162float(a.bias[qh*a.extent+distance]);
                }
                tile_peak=fmaxf(tile_peak,score);
                scores[i]=score;
            }
            const float factor=expf(peak-tile_peak);
            mass*=factor;
            #pragma unroll
            for(int j=0;j<max_dim/warp;++j) acc[j]*=factor;
            #pragma unroll
            for(int i=0;i<prefill_keys;++i) if(i>=begin && i<end) {
                const float weight=expf(scores[i]-tile_peak);
                mass+=weight;
                #pragma unroll
                for(int j=0;j<max_dim/warp;++j)
                    acc[j]=fmaf(weight,__bfloat162float(values[i][j*warp+lane]),acc[j]);
            }
            peak=tile_peak;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<max_dim/warp;++i) if(valid) {
        const auto index=qh*max_dim+i*warp+lane;
        a.output[index]=__float2bfloat16_rn(acc[i]/mass*sigmoid(__bfloat162float(a.gate[index])));
    }
}

// Four warps share a K/V tile. Each warp computes 16 queries and keeps their
// output accumulators in registers across the key tiles.
constexpr int mma_prefill_warps = 4;
constexpr int mma_queries_per_block = mma_prefill_warps * 16;
__global__ __launch_bounds__(mma_prefill_warps * 32) void attend_mma(RelativeAttention a) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
    constexpr int Warps = mma_prefill_warps, KeyTile = 16;
    const int lane=threadIdx.x&31, warp_id=threadIdx.x/32;
    const int head=blockIdx.x, kv_head=head/(a.query_heads/a.kv_heads);
    const int first_row=blockIdx.y*16*Warps, warp_row=first_row+warp_id*16;
    const int prefix=a.positions[0];
    const int end=a.positions[min(first_row+16*Warps,a.tokens)-1]+1;
    const int begin=a.window?max(0,a.positions[first_row]-a.window+1):0;
    __shared__ alignas(16) Bf16 q[Warps][16][128], k[KeyTile][128], v[KeyTile][128];
    __shared__ alignas(16) Bf16 weights[Warps][16][KeyTile];
    __shared__ alignas(16) Bf16 residual[Warps][16][KeyTile];
    for(int i=threadIdx.x;i<16*Warps*16;i+=Warps*32) {
        const int row=first_row+i/16;
        *reinterpret_cast<int4*>(&q[0][0][0]+i*8)= row<a.tokens ?
            *reinterpret_cast<const int4*>(a.query+(std::int64_t(row)*a.query_heads+head)*128+(i%16)*8):
            make_int4(0,0,0,0);
    }
    const int top_row=warp_row+lane/4, bot_row=top_row+8, col=(lane&3)*2;
    const bool top_valid=top_row<a.tokens, bot_valid=bot_row<a.tokens;
    const int top_position=top_valid?a.positions[top_row]:-1;
    const int bot_position=bot_valid?a.positions[bot_row]:-1;
    const int top_begin=a.window?max(0,top_position-a.window+1):0;
    const int bot_begin=a.window?max(0,bot_position-a.window+1):0;
    const auto top_head=std::int64_t(top_row)*a.query_heads+head;
    const auto bot_head=std::int64_t(bot_row)*a.query_heads+head;
    float top_max=top_valid?__bfloat162float(a.sink[top_head]):0;
    float bot_max=bot_valid?__bfloat162float(a.sink[bot_head]):0;
    float top_sum=1,bot_sum=1;
    float acc[16][4]{};
    __syncthreads();
    for(int at=begin;at<end;at+=KeyTile) {
        for(int i=threadIdx.x;i<KeyTile*16;i+=Warps*32) {
            const int token=at+i/16, feature=(i%16)*8;
            int4 keys{},values{};
            if(token<end) {
                const bool cached=token<prefix;
                const auto offset=cached
                    ? detail::kv::lookup_page(a.page_offsets,token)/static_cast<std::int64_t>(sizeof(Bf16))
                        +std::int64_t(128)*(kv_head*kPagedKVPageSize+(token&detail::kv::kPageMask))
                    : std::int64_t(128)*(kv_head+std::int64_t(token-prefix)*a.kv_heads);
                keys=*reinterpret_cast<const int4*>((cached?a.prefix_key:a.key)+offset+feature);
                values=*reinterpret_cast<const int4*>((cached?a.prefix_value:a.value)+offset+feature);
            }
            *reinterpret_cast<int4*>(&k[i/16][feature])=keys;
            *reinterpret_cast<int4*>(&v[i/16][feature])=values;
        }
        __syncthreads();
        float score[KeyTile/8][4]{};
        for(int c=0;c<128;c+=16) {
            unsigned a0,a1,a2,a3;
            common::ldmatrix_x4(a0,a1,a2,a3,common::smem_addr(&q[warp_id][lane&15][c+lane/16*8]));
            #pragma unroll
            for(int tile=0;tile<KeyTile/8;++tile) {
                unsigned b0,b1;
                common::ldmatrix_x2(b0,b1,common::smem_addr(&k[tile*8+(lane&7)][c+((lane>>3)&1)*8]));
                auto& s=score[tile];
                common::mma_bf16(s[0],s[1],s[2],s[3],a0,a1,a2,a3,b0,b1);
            }
        }
        float new_top=top_max, new_bot=bot_max;
        #pragma unroll
        for(int tile=0;tile<KeyTile/8;++tile) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                const bool lower=j>=2;
                const int token=at+tile*8+col+j%2;
                const int pos=lower?bot_position:top_position;
                const int distance=pos-token;
                auto& s=score[tile][j];
                if(token<(lower?bot_begin:top_begin) || token>pos) s=-HIP_INF_F;
                else {
                    s*=0.08838834764831845f;
                    if(distance<a.extent) s+=__bfloat162float(a.bias[(lower?bot_head:top_head)*a.extent+distance]);
                }
                if(lower)new_bot=fmaxf(new_bot,s);
                else new_top=fmaxf(new_top,s);
            }
        }
        for(int i=2;i;i/=2) {
            new_top=fmaxf(new_top,__shfl_xor_sync(0xffffffff,new_top,i));
            new_bot=fmaxf(new_bot,__shfl_xor_sync(0xffffffff,new_bot,i));
        }
        const float top_factor=expf(top_max-new_top),bot_factor=expf(bot_max-new_bot);
        float top_mass=0,bot_mass=0;
        #pragma unroll
        for(int tile=0;tile<KeyTile/8;++tile) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                const float p=expf(score[tile][j]-(j<2?new_top:new_bot));
                auto hi=__float2bfloat16_rn(p);
                const int r=lane/4+j/2*8, c=tile*8+col+j%2;
                weights[warp_id][r][c]=hi;
                // Split the FP32 probability so BF16 MMA retains the low bits.
                residual[warp_id][r][c]=__float2bfloat16_rn(p-__bfloat162float(hi));
                if(j<2)top_mass+=p;else bot_mass+=p;
            }
        }
        for(int i=2;i;i/=2) {
            top_mass+=__shfl_xor_sync(0xffffffff,top_mass,i);
            bot_mass+=__shfl_xor_sync(0xffffffff,bot_mass,i);
        }
        top_sum=fmaf(top_sum,top_factor,top_mass);bot_sum=fmaf(bot_sum,bot_factor,bot_mass);
        top_max=new_top;bot_max=new_bot;
        __syncwarp();
        #pragma unroll
        for(int keys=0;keys<KeyTile;keys+=16) {
            unsigned a0,a1,a2,a3;
            common::ldmatrix_x4(a0,a1,a2,a3,common::smem_addr(&weights[warp_id][lane&15][keys+lane/16*8]));
            unsigned low0,low1,low2,low3;
            common::ldmatrix_x4(low0,low1,low2,low3,common::smem_addr(&residual[warp_id][lane&15][keys+lane/16*8]));
            #pragma unroll
            for(int c=0;c<16;++c) {
                unsigned b0,b1;
                common::ldmatrix_x2_t(b0,b1,common::smem_addr(&v[keys+(lane&15)][c*8]));
                auto& s=acc[c];
                if(keys==0){s[0]*=top_factor;s[1]*=top_factor;s[2]*=bot_factor;s[3]*=bot_factor;}
                common::mma_bf16(s[0],s[1],s[2],s[3],a0,a1,a2,a3,b0,b1);
                common::mma_bf16(s[0],s[1],s[2],s[3],low0,low1,low2,low3,b0,b1);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int c=0;c<16;++c) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            if(j<2?top_valid:bot_valid) {
                const auto at=(j<2?top_head:bot_head)*128+c*8+col+j%2;
                a.output[at]=__float2bfloat16_rn(acc[c][j]/(j<2?top_sum:bot_sum)*sigmoid(__bfloat162float(a.gate[at])));
            }
        }
    }
#endif
}

// A decode CTA stages one KV tile for the query heads in its group.
constexpr int decode_tile = 16;
constexpr int decode_warps = 4;
template<bool MmaScores>
__global__ void attend_grouped_decode(RelativeAttention a) {
    const int lane = threadIdx.x % warp, group_head = threadIdx.x / warp;
    const int kv_head = blockIdx.x, row = blockIdx.y, split = blockIdx.z;
    const int group = a.query_heads / a.kv_heads;
    const int head = kv_head * group + min(group_head, group - 1);
    const auto query_row = std::int64_t(row) * a.query_heads + head;
    const int position = a.positions[row], prefix = a.positions[0];
    const int lower = a.window ? max(0, position - a.window + 1) : 0;
    const int span = (position - lower + a.splits) / a.splits;
    const int begin = lower + split * span;
    const int end = min(position + 1, begin + span);
    __shared__ __align__(16) Bf16 keys[2][decode_tile][max_dim];
    __shared__ __align__(16) Bf16 values[2][decode_tile][max_dim];

    __shared__ __align__(16) Bf16 query_tile[8][max_dim];
    __shared__ float scores[decode_tile][8];
    float query[max_dim / warp], accumulator[max_dim / warp]{};
    if constexpr (MmaScores) {
        constexpr int vectors = max_dim / 8;
        for (int i = threadIdx.x; i < 8 * vectors; i += blockDim.x) {
            const int q = i / vectors, vector = i % vectors;
            const auto query_index = std::int64_t(row) * a.query_heads + kv_head * group + q;
            reinterpret_cast<uint4*>(query_tile[q])[vector] = q < group
                ? reinterpret_cast<const uint4*>(a.query + query_index * max_dim)[vector]
                : make_uint4(0,0,0,0);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < max_dim / warp; ++i)
            query[i] = __bfloat162float(a.query[query_row * max_dim + lane + i * warp]);
    }
    float peak = split == 0 ? __bfloat162float(a.sink[query_row]) : -HIP_INF_F;
    float mass = split == 0 ? 1.f : 0.f;
    const float scale = rsqrtf(float(max_dim));
    const auto stage = [&](int first, int buffer) {
        const int count = min(decode_tile, end - first);
        constexpr int vectors_per_row = max_dim / 8;
        for (int i = threadIdx.x; i < count * vectors_per_row; i += blockDim.x) {
            const int key_row = i / vectors_per_row, vector = i % vectors_per_row;
            const int token = first + key_row;
            std::int64_t offset;
            const Bf16 *k, *v;
            if (token < prefix) {
                const auto record = detail::kv::lookup_page(a.page_offsets, token);
                offset = record / sizeof(Bf16) + std::int64_t(max_dim) *
                    (kv_head * kPagedKVPageSize + (token & detail::kv::kPageMask));
                k = a.prefix_key;
                v = a.prefix_value;
            } else {
                offset = std::int64_t(max_dim) *
                    (kv_head + std::int64_t(token - prefix) * a.kv_heads);
                k = a.key;
                v = a.value;
            }
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
            common::cp_async<16,Cache::cg>(reinterpret_cast<uint4*>(keys[buffer][key_row]) + vector,k + offset + vector * 8);
            common::cp_async<16,Cache::cg>(reinterpret_cast<uint4*>(values[buffer][key_row]) + vector,v + offset + vector * 8);
#else
            reinterpret_cast<uint4*>(keys[buffer][key_row])[vector] =
                reinterpret_cast<const uint4*>(k + offset)[vector];
            reinterpret_cast<uint4*>(values[buffer][key_row])[vector] =
                reinterpret_cast<const uint4*>(v + offset)[vector];
#endif
        }
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
        common::cp_commit();
#endif
        if constexpr (MmaScores) {
            for (int i = threadIdx.x + count * vectors_per_row; i < decode_tile * vectors_per_row;
                 i += blockDim.x)
                reinterpret_cast<uint4*>(keys[buffer][i / vectors_per_row])[i % vectors_per_row] =
                    make_uint4(0,0,0,0);
        }
    };
    unsigned query_lo[max_dim / 16], query_hi[max_dim / 16];
    int buffer = 0;
    if (begin < end) stage(begin,buffer);
    for (int first = begin; first < end; first += decode_tile, buffer ^= 1) {
        const int count = min(decode_tile,end-first);
        const bool has_next = first + decode_tile < end;
        if (has_next) stage(first+decode_tile,buffer ^ 1);
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
        if (has_next) common::cp_wait<1>();
        else common::cp_wait<0>();
#endif
        __syncthreads();
        float selected = -HIP_INF_F;
        if constexpr (MmaScores) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
            if (group_head == 0) {
                // Rows of the accumulator are keys. Columns are query heads.
                float score[4]{};
                #pragma unroll
                for (int feature = 0; feature < max_dim; feature += 16) {
                    unsigned k0,k1,k2,k3;
                    common::ldmatrix_x4(k0,k1,k2,k3,
                        common::smem_addr(&keys[buffer][lane & 15][feature + (lane / 16) * 8]));
                    const int fragment = feature / 16;
                    if (first == begin)
                        common::ldmatrix_x2(query_lo[fragment],query_hi[fragment],
                            common::smem_addr(&query_tile[lane & 7][feature + ((lane / 8) & 1) * 8]));
                    common::mma_bf16(score[0],score[1],score[2],score[3],k0,k1,k2,k3,
                                    query_lo[fragment],query_hi[fragment]);
                }
                const int key = lane / 4, query_head = (lane % 4) * 2;
                scores[key][query_head] = score[0];
                scores[key][query_head + 1] = score[1];
                scores[key + 8][query_head] = score[2];
                scores[key + 8][query_head + 1] = score[3];
            }
            __syncthreads();
            if (lane < count) {
                const int distance = position - first - lane;
                selected = scores[lane][group_head] * scale;
                if (distance < a.extent)
                    selected += __bfloat162float(a.bias[query_row * a.extent + distance]);
            }
#endif
        } else {
            #pragma unroll
            for (int j = 0; j < decode_tile; ++j) {
                if (j >= count) break;
                float score = 0.f;
                #pragma unroll
                for (int i = 0; i < max_dim / warp; ++i)
                    score = fmaf(query[i], __bfloat162float(keys[buffer][j][lane + i * warp]), score);
                for (int step = warp / 2; step; step /= 2)
                    score += __shfl_xor_sync(0xffffffff, score, step);
                if (lane == j) {
                    const int distance = position - first - j;
                    selected = score * scale;
                    if (distance < a.extent)
                        selected += __bfloat162float(a.bias[query_row * a.extent + distance]);
                }
            }
        }
        float maximum = selected;
        for (int step = warp / 2; step; step /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, step));
        maximum = fmaxf(maximum, peak);
        const float previous = mass == 0.f ? 0.f : expf(peak - maximum);
        const float weight = lane < count ? expf(selected - maximum) : 0.f;
        float tile_mass = weight;
        for (int step = warp / 2; step; step /= 2)
            tile_mass += __shfl_xor_sync(0xffffffff, tile_mass, step);
        mass = fmaf(mass, previous, tile_mass);
        peak = maximum;
        #pragma unroll
        for (int i = 0; i < max_dim / warp; ++i) accumulator[i] *= previous;
        #pragma unroll
        for (int j = 0; j < decode_tile; ++j) {
            if (j >= count) break;
            const float factor = __shfl_sync(0xffffffff, weight, j);
            #pragma unroll
            for (int i = 0; i < max_dim / warp; ++i)
                accumulator[i] = fmaf(factor, __bfloat162float(values[buffer][j][lane + i * warp]),
                                      accumulator[i]);
        }
        __syncthreads();
    }
    if (group_head >= group) return;
    auto* result = a.split_scratch + (std::int64_t(split) * a.tokens * a.query_heads + query_row) *
                                      (max_dim + 2);
    #pragma unroll
    for (int i = 0; i < max_dim / warp; ++i) result[lane + i * warp] = accumulator[i];
    if (lane == 0) {
        result[max_dim] = peak;
        result[max_dim + 1] = mass;
    }
}

__global__ void merge_splits(RelativeAttention a) {
    const auto row = std::int64_t(blockIdx.y) * a.query_heads + blockIdx.x;
    const int d = threadIdx.x, lane = d % warp;
    const auto stride = std::int64_t(a.tokens) * a.query_heads * (a.dim + 2);
    const auto* first = a.split_scratch + row * (a.dim + 2);
    const auto* own = d < a.splits ? first + d * stride : first;
    const bool active = d < a.splits && own[a.dim + 1] != 0.f;
    float peak = active ? own[a.dim] : -HIP_INF_F;
    for (int step = warp / 2; step; step /= 2)
        peak = fmaxf(peak,__shfl_down_sync(0xffffffff,peak,step));
    __shared__ float maxima[max_dim / warp];
    __shared__ float weights[max_dim];
    __shared__ float masses[max_dim / warp];
    if (!lane) maxima[d / warp] = peak;
    __syncthreads();
    float maximum = maxima[0];
    #pragma unroll
    for (int i = 1; i < max_dim / warp; ++i) maximum = fmaxf(maximum,maxima[i]);
    const float weight = active ? expf(own[a.dim] - maximum) : 0.f;
    weights[d] = weight;
    float mass = active ? own[a.dim + 1] * weight : 0.f;
    for (int step = warp / 2; step; step /= 2)
        mass += __shfl_down_sync(0xffffffff,mass,step);
    if (!lane) masses[d / warp] = mass;
    __syncthreads();
    if (d >= a.dim) return;
    float denominator = masses[0], numerator = 0.f;
    #pragma unroll
    for (int i = 1; i < max_dim / warp; ++i) denominator += masses[i];
    for (int i = 0; i < a.splits; ++i)
        if (weights[i] != 0.f)
            numerator = fmaf(first[i * stride + d],weights[i],numerator);
    const auto index = row * a.dim + d;
    a.output[index] = __float2bfloat16_rn(
        numerator / denominator * sigmoid(__bfloat162float(a.gate[index])));
}

bool tensor_is(const Tensor& t, Device device, DType dtype, int x, int y, int z) {
    return t.data && t.device == device && t.dtype == dtype && t.is_contiguous() &&
        t.ne[0] == x && t.ne[1] == y && t.ne[2] == z && t.ne[3] == 1;
}

bool valid_plane(const ConstPagedPlaneView& view, Device device, int dim, int heads) {
    const auto& table = view.records.page_offsets;
    return view.data() && view.device() == device && view.dtype() == DType::BF16 &&
        view.records.page_tokens == kPagedKVPageSize &&
        tensor_is(table, device, DType::I64, table.ne[0], 1, 1) && table.ne[0] > 0 &&
        view.shape() == std::array<std::int32_t, 4>{dim, kPagedKVPageSize, heads, 1} &&
        view.head_stride_bytes() == std::size_t(dim) * kPagedKVPageSize * sizeof(Bf16);
}

} // namespace

void relative_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                        const Tensor& bias, const Tensor& sink, const Tensor& gate,
                        const Tensor& positions, const ConstPagedPlaneView& prefix_key,
                        const ConstPagedPlaneView& prefix_value, int window,
                        Tensor& output, CudaExecutionView execution, Tensor* split_scratch) {
    const auto device = execution.device();
    const int dim = query.ne[0], heads = query.ne[1], tokens = query.ne[2];
    const int kv_heads = key.ne[1], extent = bias.ne[0];
    const auto bf16 = DType::BF16;
    const int splits = split_scratch ? split_scratch->ne[3] : 1;
    if (dim <= 0 || dim > max_dim || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        tokens <= 0 || tokens > 65535 || extent <= 0 || window < 0 ||
        !tensor_is(query, device, bf16, dim, heads, tokens) ||
        !tensor_is(key, device, bf16, dim, kv_heads, tokens) ||
        !tensor_is(value, device, bf16, dim, kv_heads, tokens) ||
        !tensor_is(gate, device, bf16, dim, heads, tokens) ||
        !tensor_is(output, device, bf16, dim, heads, tokens) ||
        !tensor_is(bias, device, bf16, extent, heads, tokens) ||
        !tensor_is(sink, device, bf16, heads, tokens, 1) ||
        !tensor_is(positions, device, DType::I32, tokens, 1, 1) ||
        !valid_plane(prefix_key, device, dim, kv_heads) ||
        !valid_plane(prefix_value, device, dim, kv_heads) ||
        prefix_key.records.page_offsets.data != prefix_value.records.page_offsets.data ||
        (split_scratch && (!split_scratch->data || split_scratch->device != device ||
            split_scratch->dtype != DType::FP32 || !split_scratch->is_contiguous() ||
            split_scratch->ne[0] != dim + 2 || split_scratch->ne[1] != heads ||
            split_scratch->ne[2] != tokens || splits < 2 || splits > 64)))
        throw std::invalid_argument("invalid relative attention operands or BF16 prefix layout");

    RelativeAttention args{
        static_cast<const Bf16*>(query.data), static_cast<const Bf16*>(key.data),
        static_cast<const Bf16*>(value.data), static_cast<const Bf16*>(bias.data),
        static_cast<const Bf16*>(sink.data), static_cast<const Bf16*>(gate.data),
        static_cast<const int*>(positions.data), static_cast<const Bf16*>(prefix_key.data()),
        static_cast<const Bf16*>(prefix_value.data()),
        static_cast<const std::int64_t*>(prefix_key.records.page_offsets.data),
        static_cast<Bf16*>(output.data), dim, heads, kv_heads, extent, window, tokens, splits,
        split_scratch ? static_cast<float*>(split_scratch->data) : nullptr,
    };
    const auto operand_addresses = reinterpret_cast<std::uintptr_t>(args.query) |
        reinterpret_cast<std::uintptr_t>(args.key) |
        reinterpret_cast<std::uintptr_t>(args.value) |
        reinterpret_cast<std::uintptr_t>(args.prefix_key) |
        reinterpret_cast<std::uintptr_t>(args.prefix_value);
    const bool tiled = dim == max_dim && tokens >= 128 && !split_scratch && operand_addresses % 16 == 0;
    const bool grouped = split_scratch && dim == max_dim && heads / kv_heads <= decode_warps &&
                         operand_addresses % 16 == 0;
    int major = 0;
    if (tiled || grouped) major = shifter_native::current_cuda_capability() / 10;
    if (tiled && major >= 8) {
        attend_mma<<<dim3(heads, (tokens + mma_queries_per_block - 1) / mma_queries_per_block),
            mma_prefill_warps * warp, 0, execution.stream()>>>(args);
    } else if (tiled) {
        attend_tiled<<<dim3(heads, (tokens + prefill_queries - 1) / prefill_queries),
            prefill_queries * warp, 0, execution.stream()>>>(args);
    } else if (grouped) {
        const auto grid = dim3(kv_heads,tokens,splits);
        if (major >= 8)
            attend_grouped_decode<true><<<grid,decode_warps * warp,0,execution.stream()>>>(args);
        else
            attend_grouped_decode<false><<<grid,decode_warps * warp,0,execution.stream()>>>(args);
    } else if (tokens == 1 && splits == 1 && dim == max_dim) {
        attend<32,max_dim><<<dim3(heads,tokens,splits),32*warp,0,execution.stream()>>>(args);
    } else {
        attend<warps_per_block><<<dim3(heads,tokens,splits),warps_per_block*warp,0,
                                 execution.stream()>>>(args);
    }
    CUDA_CHECK(hipGetLastError());
    if (split_scratch) {
        merge_splits<<<dim3(heads, tokens), max_dim, 0, execution.stream()>>>(args);
        CUDA_CHECK(hipGetLastError());
    }
}

} // namespace shifter_native::ops
