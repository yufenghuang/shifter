#pragma once
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <vector>
#include <cstdint>
#include <cstring>
#include <bit>
#include <array>

namespace shifter_native::expert_simd {
using byte=unsigned char;
struct Table {
    // Expand the codebook once. The actual expert weights stay packed.
    std::vector<int> words;
    bool init(int bits,const byte* book,const byte* second) {
        if (bits != 14 && bits != 17) return false;
        words.resize(1u << bits);
        for (int i=0;i<(1<<bits);++i) {
            int8_t vals[4];
            if(bits==17) {
                std::memcpy(vals,book+2*(i&255),2);
                std::memcpy(vals+2,second+2*(i>>8),2);
            } else {
                for(int k=0;k<4;++k) {
                    int v=int8_t(book[4*(i&((1<<(bits-4))-1))+k]);
                    if (v==-128) { words.clear(); return false; }
                    vals[k]=((i>>(bits-4+k))&1)?-v:v;
                }
            }
            std::memcpy(&words[i],vals,4);
        }
        return true;
    }
};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("unroll-loops")
#if __GNUC__ >= 12
#pragma GCC target("avx2,fma,tune=alderlake")
#else
#pragma GCC target("avx2,fma")
#endif
#define SHIFTER_EXPERT_TARGET
#else
#define SHIFTER_EXPERT_TARGET [[gnu::target("avx2,fma")]]
#endif
// Each 17-byte group is read with two overlapping 16-byte loads.
// CUDA permutes indices before the gather to match its even/odd lanes.

template<int B,bool RD> SHIFTER_EXPERT_TARGET inline __m256i expand(const byte* p,const int* table,const byte* state) {
    if constexpr(B==4){
        auto a=_mm_loadu_si128((const __m128i*)p);
        auto lo=_mm_and_si128(a,_mm_set1_epi8(15)),hi=_mm_and_si128(_mm_srli_epi16(a,4),_mm_set1_epi8(15));
        auto q=_mm256_set_m128i(_mm_unpackhi_epi8(lo,hi),_mm_unpacklo_epi8(lo,hi));
        q=_mm256_sub_epi8(_mm256_xor_si256(q,_mm256_set1_epi8(8)),_mm256_set1_epi8(8));
        auto s=_mm256_srlv_epi32(_mm256_set1_epi32(state[0]+256*state[1]),_mm256_setr_epi32(0,2,4,6,8,10,12,14));
        auto bit=_mm256_set1_epi32(1);
        auto bias=_mm256_shuffle_epi8(_mm256_and_si256(s,bit),_mm256_setr_epi32(0,0x4040404,0x8080808,0xc0c0c0c,0,0x4040404,0x8080808,0xc0c0c0c));
        auto twice=_mm256_sub_epi32(_mm256_setzero_si256(),_mm256_and_si256(_mm256_srli_epi32(s,1),bit));
        auto y=_mm256_add_epi8(_mm256_add_epi8(q,q),bias);
        return _mm256_add_epi8(y,_mm256_and_si256(y,twice));
    } else {
        __m256i w;
        if constexpr(B==17){
            const auto a=_mm_loadu_si128((const __m128i*)p);
            const auto b=_mm_loadu_si128((const __m128i*)(p+1));
            const auto v=_mm256_set_m128i(b,a);
            if constexpr(!RD) {
                w=_mm256_shuffle_epi8(v,_mm256_setr_epi8(0,1,2,-1,4,5,6,-1,8,9,10,-1,12,13,14,-1,
                    1,2,3,-1,5,6,7,-1,9,10,11,-1,13,14,15,-1));
                w=_mm256_srlv_epi32(w,_mm256_setr_epi32(0,2,4,6,1,3,5,7));
            } else {
            w=_mm256_shuffle_epi8(v,_mm256_setr_epi8(0,1,2,-1,2,3,4,-1,4,5,6,-1,6,7,8,-1,
                7,8,9,-1,9,10,11,-1,11,12,13,-1,13,14,15,-1));
            w=_mm256_srlv_epi32(w,_mm256_setr_epi32(0,1,2,3,4,5,6,7));
            }
        }else{
            auto v=_mm256_set_m128i(_mm_loadl_epi64((const __m128i*)(p+6)),_mm_loadl_epi64((const __m128i*)p));
            w=_mm256_shuffle_epi8(v,_mm256_setr_epi8(0,1,-1,-1,1,2,3,-1,3,4,5,-1,5,6,-1,-1,
                1,2,-1,-1,2,3,4,-1,4,5,6,-1,6,7,-1,-1));
            w=_mm256_srlv_epi32(w,_mm256_setr_epi32(0,6,4,2,0,6,4,2));
        }
        return _mm256_i32gather_epi32(table,_mm256_and_si256(w,_mm256_set1_epi32((1<<B)-1)),4);
    }
}
// Preserve each backend's FMA order and reduction tree. RD uses
// adjacent-lane pairs. CUDA starts its warp reduction at distance 16.
template<bool RD> SHIFTER_EXPERT_TARGET inline float reduce(const __m256* a){
    if constexpr(RD){
        __m128 tmp[4];
        for(int k=0;k<4;k++) {
            __m128 u[4];
            for(int j=0;j<4;j++){
                auto v=a[4*k+j];
                auto w=_mm256_add_ps(v,_mm256_permute_ps(v,0x4e));
                auto y=_mm256_add_ps(w,_mm256_permute_ps(w,0xb1));
                u[j]=_mm_add_ps(_mm256_castps256_ps128(y),_mm256_extractf128_ps(y,1));
            }
            tmp[k]=_mm_add_ps(_mm_add_ps(u[0],u[1]),_mm_add_ps(u[2],u[3]));
        }
        return _mm_cvtss_f32(_mm_add_ps(_mm_add_ps(tmp[0],tmp[1]),_mm_add_ps(tmp[2],tmp[3])));
    } else {
        auto v0=_mm256_hadd_ps(a[0],a[1]),v1=_mm256_hadd_ps(a[2],a[3]);
        auto v2=_mm256_hadd_ps(a[4],a[5]),v3=_mm256_hadd_ps(a[6],a[7]);
        auto v=_mm256_add_ps(_mm256_add_ps(v0,v2),_mm256_add_ps(v1,v3));
        v=_mm256_add_ps(v,_mm256_permute_ps(v,0x4e));
        auto x=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        return _mm_cvtss_f32(_mm_add_ss(x,_mm_shuffle_ps(x,x,1)));
    }
}
template<bool RD,int B> SHIFTER_EXPERT_TARGET inline void add(__m256* a,__m256i q,const float* x){
    if constexpr(!RD){
        if constexpr(B!=17) q=_mm256_permutevar8x32_epi32(q,_mm256_setr_epi32(0,2,4,6,1,3,5,7));
        q=_mm256_shuffle_epi8(q,_mm256_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15,0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15));
    }
    auto left=_mm256_castsi256_si128(q),right=_mm256_extracti128_si256(q,1);
    __m128i parts[]{left,_mm_srli_si128(left,8),right,_mm_srli_si128(right,8)};
    for(int i=0;i<4;i++){
        auto& s=a[RD?i:0];
        s=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[i])),_mm256_loadu_ps(x+8*i),s);
    }
}
template<bool RD> SHIFTER_EXPERT_TARGET inline void arrange(float* x,int n){
    if constexpr(!RD) for(int j=0;j<n;j+=32){
        auto a=_mm256_loadu_ps(x+j),b=_mm256_loadu_ps(x+j+8),c=_mm256_loadu_ps(x+j+16),d=_mm256_loadu_ps(x+j+24);
        auto p=_mm256_shuffle_ps(a,b,0x44), q=_mm256_shuffle_ps(a,b,0xee);
        auto r=_mm256_shuffle_ps(c,d,0x44), t=_mm256_shuffle_ps(c,d,0xee);
        _mm256_storeu_ps(x+j,_mm256_permute2f128_ps(p,r,0x20));
        _mm256_storeu_ps(x+j+8,_mm256_permute2f128_ps(q,t,0x20));
        _mm256_storeu_ps(x+j+16,_mm256_permute2f128_ps(p,r,0x31));
        _mm256_storeu_ps(x+j+24,_mm256_permute2f128_ps(q,t,0x31));
    }
}
template<int B,bool RD,bool Tile=false> SHIFTER_EXPERT_TARGET inline float dot(const byte* p,const int* table,const float* x,int n,const byte* states=nullptr) {
    __m256 a[RD?16:8]{};
    for(int j=0;j<n;j+=32) {
        const int block = Tile ? j/128*64+j/32%4 : j/32;
        const auto* src = p + block*(B==4 ? (RD?18:16) : B);
        const byte* state = nullptr;
        if constexpr(B==4) state = RD ? src+16 : states+block*2;
        add<RD,B>(a+(RD?(j/32%4)*4:j/32%8),expand<B,RD>(src,table,state),x+j);
    }
    return reduce<RD>(a);
}
template<bool RD> SHIFTER_EXPERT_TARGET inline void rotate(float* x,int n,const byte* signs){
    if (!signs) { arrange<RD>(x,n); return; }
    for(int j=0;j<n;j+=8) {
        auto sign=_mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(signs+j))),24);
        auto y=_mm256_xor_ps(_mm256_loadu_ps(x+j),_mm256_castsi256_ps(_mm256_and_si256(sign,_mm256_set1_epi32(int(0x80000000)))));
        auto e=_mm256_moveldup_ps(y),o=_mm256_movehdup_ps(y);
        y=_mm256_blend_ps(_mm256_add_ps(e,o),_mm256_sub_ps(e,o),0xaa);
        e=_mm256_permute_ps(y,0x44);o=_mm256_permute_ps(y,0xee);
        y=_mm256_blend_ps(_mm256_add_ps(e,o),_mm256_sub_ps(e,o),0xcc);
        e=_mm256_permute2f128_ps(y,y,0);o=_mm256_permute2f128_ps(y,y,0x11);
        _mm256_storeu_ps(x+j,_mm256_blend_ps(_mm256_add_ps(e,o),_mm256_sub_ps(e,o),0xf0));
    }
    for(int j=0;j<n;j+=512)
      for(int k=8;k<512;k*=2)
        for(int l=j;l<j+512;l+=2*k)
          for(int i=l;i<l+k;i+=8){
            auto a=_mm256_loadu_ps(x+i),b=_mm256_loadu_ps(x+i+k);
            _mm256_storeu_ps(x+i,_mm256_add_ps(a,b));
            _mm256_storeu_ps(x+i+k,_mm256_sub_ps(a,b));
          }
    for(int j=0;j<n;j+=8){
        auto v=_mm256_mul_ps(_mm256_loadu_ps(x+j),_mm256_set1_ps(0.04419417382415922f));
        if constexpr(RD){
            auto u=_mm256_castps_si256(v);
            auto rnd=_mm256_add_epi32(_mm256_set1_epi32(32767),_mm256_and_si256(_mm256_srli_epi32(u,16),_mm256_set1_epi32(1)));
            auto rounded=_mm256_castsi256_ps(_mm256_and_si256(_mm256_add_epi32(u,rnd),_mm256_set1_epi32(-65536)));
            auto finite=_mm256_cmpgt_epi32(_mm256_set1_epi32(0x7f800000),_mm256_and_si256(u,_mm256_set1_epi32(0x7fffffff)));
            v=_mm256_blendv_ps(v,rounded,_mm256_castsi256_ps(finite));
        }
        _mm256_storeu_ps(x+j,v);
    }
    arrange<RD>(x,n);
}

#undef SHIFTER_EXPERT_TARGET
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif
}
