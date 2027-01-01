// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/hip/linear/library/region.h"
namespace shifter_native::ops::library {
struct Plan {
    Owner* owner=nullptr;
    shq_cuda_plan* handle=nullptr;
    quant_library::Header policy;
    int n=0,k=0,max_columns=0;
    LinearPolicy prepared_policy=LinearPolicy::A16Only;
    bool bounded=false;
    bool a4=false,a8=false;
    ~Plan();
};
}
