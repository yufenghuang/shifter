#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/hip/linear/library/region.h"
#include "shifter/kernels/hip/linear/library/state.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace shifter_native::ops::library {
namespace {
thread_local Owner* active=nullptr;
void check(shq_status status,const char* where){if(status!=SHQ_OK)throw std::runtime_error(std::string(where)+": shifter-quant status "+std::to_string(int(status)));}
}
Owner::Owner(Device d,int t):device(d),max_tokens(t){if(d.type()!=DeviceType::CUDA||t<=0)throw std::invalid_argument("invalid library preparation device/capacity");}
Owner::~Owner()=default;
Plan::~Plan(){if(handle)quant_library::api().destroy(handle);}
Preparation::Preparation(Owner& owner):previous(active){active=&owner;}
Preparation::~Preparation(){active=previous;}
void prepare(Weight& w, LinearPolicy policy, int max_columns) {
    if (!active) throw std::logic_error("generic weight requires model preparation scope");
    active->prepare(w, policy, max_columns);
}
void validate(const Weight& w){if(!quant_library::is_type(w.qtype)||!w.library_plan||w.device.type()!=DeviceType::CUDA)throw std::invalid_argument("unprepared generic weight");}
void Owner::prepare(Weight& w,LinearPolicy policy,int max_columns){
    if(finalized||!quant_library::is_type(w.qtype)||w.device!=Device::cpu()||!w.payload||!w.scales||!w.qhigh)
        throw std::invalid_argument("generic preparation requires immutable host payload");
    quant_library::Header header;std::memcpy(&header,w.payload,sizeof(header));
    if(header.magic!=quant_library::Header{}.magic||header.products<1||header.products>3||header.protection>256||header.a8_min_tokens<1||header.a4_min_tokens<header.a8_min_tokens)
        throw std::invalid_argument("invalid generic projection policy");
    const auto block = header.reserved[0];
    if (block && (block < 2 || block > 4096 || (block & (block-1)) != 0 || w.k % block ||
                  w.rotation_signs))
        throw std::invalid_argument("invalid generic input Hadamard block");
    for (std::size_t i = 1; i < std::size(header.reserved); ++i)
        if (header.reserved[i]) throw std::invalid_argument("unsupported generic projection header extension");
    if (max_columns < 0 || max_columns > max_tokens)
        throw std::invalid_argument("invalid generic projection column limit");
    const int columns = max_columns ? max_columns : max_tokens;
    if (block) rotated_input_bytes = std::max(rotated_input_bytes, size_t(w.k)*columns*2);
    auto owner=std::make_unique<Plan>();auto& plan=*owner;plan.owner=this;plan.policy=header;plan.n=w.n;plan.k=w.k;
    plan.max_columns = columns;
    plan.prepared_policy = policy;
    plan.bounded = max_columns != 0;
    const auto descriptor=quant_library::info(w.qtype);
    bool a4=allows_a4(policy)&&descriptor.base_bits<=4&&descriptor.shift_bits==0;
    plan.a4=a4;plan.a8=allows_a8(policy);
    std::vector<uint16_t> co(w.n),ci;
    std::vector<shq_scale_segment> segments;std::vector<float> clips;
    const auto* panels=static_cast<const uint16_t*>(w.scales);const auto* factors=static_cast<const float*>(w.qhigh);
    for(int row=0;row<w.n;row+=128){
        if(!std::isfinite(factors[row/128])||factors[row/128]<=0||factors[row/128]>1)throw std::invalid_argument("invalid clipping factor");
        auto* panel=panels+size_t(row/128)*(128+w.k);
        std::copy_n(panel,128,co.data()+row);
        if(!segments.empty()&&clips.back()==factors[row/128]&&std::memcmp(ci.data()+ci.size()-w.k,panel+128,w.k*2)==0)segments.back().row_end=row+128;
        else{segments.push_back({size_t(row),size_t(row+128),clips.size()});clips.push_back(factors[row/128]);ci.insert(ci.end(),panel+128,panel+128+w.k);}
    }
    shq_matrix_view matrix{};matrix.struct_size=sizeof(matrix);matrix.codec=quant_library::codec(w.qtype);matrix.rows=w.n;matrix.columns=w.k;
    check(quant_library::api().packed_size(matrix.codec,w.n,w.k,&matrix.data_bytes),"generic packed size");
    matrix.data=static_cast<const uint8_t*>(w.qdata);matrix.scale_out=co.data();matrix.scale_out_count=co.size();matrix.scale_in=ci.data();matrix.scale_in_count=ci.size();matrix.scale_in_rows=clips.size();matrix.segments=segments.data();matrix.segment_count=segments.size();
    matrix.signs=static_cast<const uint16_t*>(w.rotation_signs);matrix.signs_count=matrix.signs?w.k:0;
    shq_cuda_options options{};options.struct_size=sizeof(options);options.device=device.index();options.activation=a4?SHQ_ACTIVATION_A4:SHQ_ACTIVATION_A8;options.clipping_factor=1;options.protection_cap=header.protection;options.token_tile=256;options.passes=header.products;
    if(a4){options.clipping_factors=clips.data();options.clipping_count=clips.size();}
    check(quant_library::api().create(&matrix,&options,&plan.handle),"generic phased preparation");
    const auto reserve = [&](shq_activation phase, std::size_t width) {
        if (!width) return;
        std::size_t bytes = 0;
        check(quant_library::api().workspace(plan.handle, phase, width, &bytes), "generic workspace");
        scratch_bytes = std::max(scratch_bytes, bytes);
    };
    if (plan.bounded) {
        // Each phase's scratch is monotonic in the batch width. Reserve only
        // the largest width that can actually select that phase.
        const std::size_t width = columns;
        const auto a8_width = plan.a8 ? std::min(width, std::size_t(header.a4_min_tokens - 1)) : 0;
        reserve(SHQ_ACTIVATION_A4, a4 && width >= header.a4_min_tokens ? width : 0);
        const auto last_a8 = a4 ? a8_width : (plan.a8 ? width : 0);
        reserve(SHQ_ACTIVATION_A8, last_a8 >= header.a8_min_tokens ? last_a8 : 0);
        const auto first_integer = plan.a8 ? header.a8_min_tokens :
                                   a4 ? header.a4_min_tokens : width + 1;
        reserve(SHQ_ACTIVATION_A16, std::min(width, first_integer - 1));
    } else {
        reserve(SHQ_ACTIVATION_A16, std::max(5, columns));
        reserve(SHQ_ACTIVATION_A8, std::max(5, columns));
        if (a4) reserve(SHQ_ACTIVATION_A4, std::max(5, columns));
    }
    output_bytes=std::max(output_bytes,size_t(w.n)*columns*4);
    shq_cuda_info info{};info.struct_size=sizeof(info);check(quant_library::api().plan_info(plan.handle,&info),"generic plan info");resident+=info.resident_bytes;
    w.device=device;w.library_plan=owner.get();plans.push_back(std::move(owner));
}
void Owner::finalize(){if(finalized)throw std::logic_error("generic preparation already finalized");scratch=DeviceBuffer(device,scratch_bytes);output=DeviceBuffer(device,output_bytes);if(rotated_input_bytes)rotated_input=DeviceBuffer(device,rotated_input_bytes);finalized=true;}
size_t Owner::resident_bytes()const{return resident;}
size_t Owner::workspace_bytes()const{return scratch_bytes+output_bytes+rotated_input_bytes;}
}
