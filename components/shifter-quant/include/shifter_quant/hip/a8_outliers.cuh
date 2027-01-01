#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/packed_projection_operands.cuh"
#include "shifter_quant/hip/packed_activation_operands.h"
#include "shifter_quant/hip/channel_int.cuh"

namespace shifter_native::ops::detail {
template<int Bits=0>
__device__ __forceinline__ float pquant_outlier_dot(PquantOperands p,PquantA8Workspace a,int domain,int row,int token) {
    if(!a.outliers.counts||token>=p.tokens)return 0.f;
    const int at=domain*p.tokens+token;float result=0.f;
    for(int i=0;i<a.outliers.counts[at];++i){const int pos=at*kPquantOutlierSlots+i;const int col=a.outliers.columns[pos];result=fmaf(float((Bits?channel_code(p.codes,p.high,row,col,p.k,Bits,true,true):reinterpret_cast<const signed char*>(p.codes)[std::int64_t(row)*p.k+col])),a.outliers.values[pos],result);}
    return result;
}

// Reuse the completed MMA staging area for token lists. Finish all list reads
// before the native epilogue reuses this memory for its output tile.
struct PquantOutlierTile { int* counts; int* columns; float* values; };
template<int BT,int Threads>
__device__ __forceinline__ PquantOutlierTile pquant_stage_outliers(PquantOperands p,PquantA8Workspace a,unsigned char* mem,int tb,int domain,int tid) {
    PquantOutlierTile tile{reinterpret_cast<int*>(mem),reinterpret_cast<int*>(mem)+BT,reinterpret_cast<float*>(mem)+BT+BT*kPquantOutlierSlots};
    for(int i=tid;i<BT;i+=Threads)tile.counts[i]=tb+i<p.tokens?a.outliers.counts[domain*p.tokens+tb+i]:0;
    shifter_named_barrier(1, Threads);
    for(int i=tid;i<BT*kPquantOutlierSlots;i+=Threads){int t=i/kPquantOutlierSlots,j=i%kPquantOutlierSlots,at=(domain*p.tokens+tb+t)*kPquantOutlierSlots+j;bool valid=j<tile.counts[t];tile.columns[i]=valid?a.outliers.columns[at]:0;tile.values[i]=valid?a.outliers.values[at]:0.f;}
    shifter_named_barrier(1, Threads);return tile;
}
template<int Bits=0>
__device__ __forceinline__ float pquant_tile_outlier_dot(PquantOperands p,PquantOutlierTile tile,int row,int token) {
    float result=0.f;const int begin=token*kPquantOutlierSlots,count=tile.counts[token];
    for(int i=0;i<count;++i)result=fmaf(float((Bits?channel_code(p.codes,p.high,row,tile.columns[begin+i],p.k,Bits,true,true):reinterpret_cast<const signed char*>(p.codes)[std::int64_t(row)*p.k+tile.columns[begin+i]])),tile.values[begin+i],result);
    return result;
}
}
