// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>

namespace shifter_native::ops::detail {
struct PquantA8Outliers { int* columns=nullptr;float* values=nullptr;int* counts=nullptr; };
inline constexpr int kPquantOutlierSlots=32;
struct PquantA8Workspace { signed char* codes; float* scales; signed char* residual=nullptr; PquantA8Outliers outliers{}; int* accum=nullptr; signed char* transposed=nullptr; void* blas_workspace=nullptr; bool shared_input_scales=false; };
struct PquantDomains {
    int count=1;
    int begin[4]={0,0,0,0};
    #if defined(__HIPCC__)
    __host__ __device__
    #endif
    int index(int row) const {
        int result=0;
        for(int i=1;i<4;++i)if(i<count&&row>=begin[i])result=i;
        return result;
    }
};
}
