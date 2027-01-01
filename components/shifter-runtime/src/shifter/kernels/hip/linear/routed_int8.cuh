#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include <hip/hip_bf16.h>
#include <cstdint>

namespace shifter_native::ops::routed_int8 {
using Bf16 = __hip_bfloat16;
inline constexpr int tile_tokens = 64;
inline constexpr int wide_shi4_tile_tokens = 128;
inline constexpr int tile_rows = 128;
inline constexpr int tile_k = 64;

// Prepared weights are [expert][N/8][K/16][8][16], with one byte per code.
__device__ inline std::int64_t code_index(int row, int k, int width) {
    return std::int64_t(row & ~7) * width + (k / 16) * 128 + (row % 8) * 16 + k % 16;
}

// SHI4 places eight existing 18-byte records together for each K32.
__device__ inline std::int64_t shi4_record_index(int row, int k, int width) {
    return std::int64_t(row & ~7) * width * 9 / 16 + (k / 32) * 144 + (row % 8) * 18;
}

__device__ inline unsigned shi4_four(const unsigned char* record, int k) {
    const unsigned main = reinterpret_cast<const unsigned short*>(record)[k / 4];
    const int group = k / 8;
    const int residual = (record[16 + group / 2] >> (4 * (group % 2))) & 15;
    const unsigned add = static_cast<unsigned>((residual ^ 8) - 8) & 255u;
    const unsigned high = __byte_perm(main << 4, main, 0x5140) & 0xf0f0f0f0u;
    // Bias each byte so a negative correction can decrement the high
    // nibble without borrowing into a neighboring byte. At -128, clear
    // the correction instead of decrementing, preserving saturation.
    constexpr unsigned sign = 0x80808080u, nibble = 0x0f0f0f0fu, one = 0x01010101u;
    const unsigned biased = high ^ sign;
    const unsigned negative = (add >> 7) * 0x10101010u;
    const unsigned can_borrow = (((biased >> 4) + nibble) & 0x10101010u);
    const unsigned decrement = negative & can_borrow;
    const unsigned invalid = ((negative & ~can_borrow) >> 4) * 15u;
    return ((biased - decrement) ^ sign) | (((add & 15u) * one) & ~invalid);
}

struct Operands {
    const unsigned char* codes;
    const std::int8_t* activation;
    const int* rows;
    const int* tiles;
    Bf16* output;
    int k, n, experts, routes, fan, logical_k;
    const int* expert_ids = nullptr;
};

// Each block reuses the same activation tile across its output row warps.
template<int Tile, int KStep, int Rows, bool Packed4>
__device__ __forceinline__ void stage_operands(Operands op, const int* slots, int active, int expert,
                     int row, int k, int4* weight, int4* activation, int direct_slot,
                     bool wait_for_activation = false) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
    constexpr int halfs=KStep/16;
    constexpr int vectors_per_group = Packed4 ? KStep / 32 * 9 : halfs * 8;
    for (int i=threadIdx.x;i<Rows/8*vectors_per_group;i+=Rows*2) {
        const int r = expert*op.n + row + i/vectors_per_group*8;
        const auto offset = Packed4 ? shi4_record_index(r,k,op.k) : code_index(r,k,op.k);
        common::cp_async<16,Cache::cg>(weight+i,op.codes+offset+(i%vectors_per_group)*16);
    }
    if (wait_for_activation) shifter_native::pdl::wait_for_dependencies();
    for (int i=threadIdx.x;i<Tile*halfs;i+=Rows*2) {
        const int half=i/Tile, t=i%Tile;
        const int slot=t<active ? (direct_slot>=0 ? direct_slot : slots[t])/op.fan : 0;
        common::cp_async_zfill<16>(activation+i,op.activation+std::int64_t(slot)*op.k+k+half*16,
                                     t<active?16:0);
    }
    common::cp_commit();
#endif
}

template<int Tile, int KStep, int Rows, bool Packed4, bool FoldTail, bool Narrow = false, bool PairedOutput = false, bool Overlap = false, class Epilogue>
__global__ __launch_bounds__(Rows*2) void staged_matrix(Operands op, const int* count, Epilogue epilogue) {
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
    const int work=blockIdx.x;
    int expert, active, direct_slot=-1;
    const int* slots=nullptr;
    if constexpr (Narrow) {
        expert=op.expert_ids[work];
        if (op.rows) {
            const int* group=op.rows+work*(Tile+1);
            active=group[0];
            if (!active) {
                if constexpr (Overlap) shifter_native::pdl::wait_for_dependencies();
                return;
            }
            slots=group+1;
        } else {
            active=1;
            direct_slot=work;
        }
    } else {
        if (work>=op.tiles[op.experts]) return;
        expert=0;
        int hi=op.experts;
        while (expert+1<hi) {
            const int mid=(hi+expert)/2;
            if (op.tiles[mid]<=work) expert=mid;
            else hi=mid;
        }
        const int start=(work-op.tiles[expert])*Tile;
        active=min(Tile,count[expert]-start);
        slots=op.rows+std::int64_t(expert)*op.routes+start;
    }
    constexpr int wh=Packed4 ? Rows/8*(KStep/32)*9 : Rows*KStep/16;
    constexpr int ah=Tile*KStep/16;
    union Scratch {
        struct { int4 weights[2][wh], activations[2][ah]; } operands;
        unsigned short output[Rows*Tile];
    };
    __shared__ Scratch scratch;
    auto& sw=scratch.operands.weights;
    auto& sa=scratch.operands.activations;
    const int row=blockIdx.y*Rows, warp=threadIdx.x/32, lane=threadIdx.x%32;
    int sums[Tile/8][4]{};
    const int groups=(active+7)/8;
    // For a zero-padded H512 block with an exact repeated weight tail,
    // evaluate the tail once, then add the other K blocks in INT32.
    const int repeat = FoldTail ? 512/(op.logical_k%512) : 1;
    const int prefix = FoldTail ? op.logical_k/512*512 : 0;
    const int tail = FoldTail ? (op.logical_k-prefix)/KStep : 0;
    const int steps = (FoldTail ? op.logical_k : op.k)/KStep;
    const auto feature_offset = [=](int step) {
        return (step < tail ? prefix+step*KStep : (step-tail)*KStep);
    };
    stage_operands<Tile,KStep,Rows,Packed4>(op,slots,active,expert,row,feature_offset(0),sw[0],sa[0],direct_slot,Overlap);
    int buf=0;
    for(int step=0;step<steps;++step,buf^=1) {
        if(step+1<steps) {
            stage_operands<Tile,KStep,Rows,Packed4>(op,slots,active,expert,row,feature_offset(step+1),sw[buf^1],sa[buf^1],direct_slot);
            common::cp_wait<1>();
        } else common::cp_wait<0>();
        __syncthreads();
        #pragma unroll
        for(int s=0;s<KStep/32;++s) {
            unsigned a0,a1,a2,a3;
            if constexpr (Packed4) {
                const auto* packed=reinterpret_cast<const unsigned char*>(sw[buf]);
                const int row_in_group=lane/4, feature=(lane%4)*4;
                const auto* first=packed+((2*warp)*(KStep/32)+s)*144+row_in_group*18;
                const auto* second=first+(KStep/32)*144;
                a0=shi4_four(first,feature);
                a1=shi4_four(second,feature);
                a2=shi4_four(first,feature+16);
                a3=shi4_four(second,feature+16);
            } else {
                const int group=lane/8;
                const auto* wr=sw[buf]+(2*warp+(group%2))*(KStep/16*8)+(2*s+group/2)*8+lane%8;
                common::ldmatrix_x4(a0,a1,a2,a3,common::smem_addr(wr));
            }
            #pragma unroll
            for(int g=0;g<Tile/8;++g) {
                if(g<groups) {
                    unsigned b0,b1;
                    const auto* ar=sa[buf]+(2*s+((lane/8)&1))*Tile+g*8+lane%8;
                    common::ldmatrix_x2(b0,b1,common::smem_addr(ar));
                    auto& acc=sums[g];
                    common::mma_s8(acc[0],acc[1],acc[2],acc[3],a0,a1,a2,a3,b0,b1);
                }
            }
        }
        if constexpr (FoldTail) {
            if(step+1==tail) {
                #pragma unroll
                for(int g=0;g<Tile/8;++g) {
                    #pragma unroll
                    for(int i=0;i<4;++i) sums[g][i]*=repeat;
                }
            }
        }
        __syncthreads();
    }
    const int local_r=16*warp+lane/4, r=row+local_r;
    auto* output=reinterpret_cast<Bf16*>(scratch.output);

    #pragma unroll
    for(int g=0;g<Tile/8;++g) {
        #pragma unroll
        for(int j=0;j<2;++j) {
            int t=g*8+(lane%4)*2+j;
            if(t<active) {
                const int slot=direct_slot>=0 ? direct_slot : slots[t];
                output[t*Rows+local_r] = epilogue(slot, expert, r, sums[g][j]);
                output[t*Rows+local_r+8] = epilogue(slot, expert, r+8, sums[g][j+2]);
            }
        }
    }
    __syncthreads();
    if constexpr (PairedOutput) {
        constexpr int pairs = Rows / 2;
        for (int i = threadIdx.x; i < active * pairs; i += Rows * 2) {
            const int token = i / pairs, pair = i % pairs;
            const int slot = direct_slot >= 0 ? direct_slot : slots[token];
            op.output[std::int64_t(slot) * (op.n / 2) + row / 2 + pair] =
                epilogue.pair(slot,output + token * Rows + 2 * pair);
        }
    } else {
        for (int i=threadIdx.x;i<active*Rows/8;i+=Rows*2) {
            const int slot=direct_slot>=0 ? direct_slot : slots[i/(Rows/8)];
            const int out_row=row+(i%(Rows/8))*8;
            auto* dest=reinterpret_cast<int4*>(op.output+std::int64_t(slot)*op.n+out_row);
            *dest=reinterpret_cast<const int4*>(output)[i];
        }
    }
#endif
}
} // namespace shifter_native::ops::routed_int8
