// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter_quant/hip.h"
#include <string>
#include <string_view>
#include <vector>
namespace shifter_native::quant_library {
struct Api {
    decltype(&shq_abi_version) abi;
    decltype(&shq_get_codec_info) info;
    decltype(&shq_packed_size) packed_size;
    decltype(&shq_cuda_create_phased) create;
    decltype(&shq_cuda_destroy) destroy;
    decltype(&shq_cuda_workspace_size_for) workspace;
    decltype(&shq_cuda_run_for) run;
    decltype(&shq_cuda_get_info) plan_info;
};
void initialize(const std::string& path);
const Api& api();
inline bool is_type(QType type){return static_cast<unsigned>(type)>=0x8000;}
QType parse(std::string_view name);
std::string_view name(QType type);
shq_codec codec(QType type);
shq_codec_info info(QType type);
// Backend preparation header, not the portable tensor codec. The numerical
// descriptor is carried by the format name; all codes retain library packing.
struct Header {
    uint64_t magic=0x31504c515348ULL;
    uint32_t products=2, protection=0, a8_min_tokens=5, a4_min_tokens=256;
    uint32_t reserved[26]{};
};
static_assert(sizeof(Header)==128);
}
