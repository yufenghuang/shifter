// SPDX-License-Identifier: Apache-2.0
#include "shifter/recipes/types/hip/native/core/quant_library.h"
#include <charconv>
#include <atomic>
#include <deque>
#include "shifter/native/host/shared_library.h"
#include <map>
#include <mutex>
#include <stdexcept>
namespace shifter_native::quant_library {
namespace {
std::mutex lock;
std::atomic<void*> module{nullptr};
std::string library_path;
Api functions{};
struct Entry{std::string name;shq_codec codec;};
std::deque<Entry> entries;
std::map<std::string,QType,std::less<>> ids;
template<class T> T symbol(void* handle,const char* key){
    auto p=host::library_symbol(handle,key);
    if(!p)throw std::runtime_error(std::string("shifter-quant lacks required API: ")+key);
    return reinterpret_cast<T>(p);
}
}
void initialize(const std::string& path){
    std::lock_guard guard(lock);
    if(module){if(path!=library_path)throw std::invalid_argument("one numerical-library ABI must be used per process");return;}
    void* handle=host::open_library(std::filesystem::u8path(path));
    try{
        Api next{};
#define LOAD(field,key) next.field=symbol<decltype(next.field)>(handle,key)
        LOAD(abi,"shq_abi_version");LOAD(info,"shq_get_codec_info");LOAD(packed_size,"shq_packed_size");
        LOAD(create,"shq_cuda_create_phased");LOAD(destroy,"shq_cuda_destroy");
        LOAD(workspace,"shq_cuda_workspace_size_for");LOAD(run,"shq_cuda_run_for");LOAD(plan_info,"shq_cuda_get_info");
#undef LOAD
        if(next.abi()!=SHQ_ABI_VERSION)throw std::runtime_error("incompatible shifter-quant C ABI");
        functions=next;library_path=path;module=handle;
    }catch(...){host::close_library(handle);throw;}
}
const Api& api(){if(!module)throw std::runtime_error("initialize shifter-quant before generic model preparation");return functions;}
QType parse(std::string_view text){
    if(!text.starts_with("shq_")||text.size()!=20)throw std::invalid_argument("invalid generic codec name");
    uint64_t value=0;auto [end,error]=std::from_chars(text.data()+4,text.data()+text.size(),value,16);
    if(error!=std::errc{}||end!=text.data()+text.size())throw std::invalid_argument("invalid generic codec ID");
    shq_codec_info descriptor{};descriptor.struct_size=sizeof(descriptor);
    if(api().info(value,&descriptor)!=SHQ_OK)throw std::invalid_argument("unsupported generic codec descriptor");
    std::lock_guard guard(lock);
    if(auto found=ids.find(text);found!=ids.end())return found->second;
    if(entries.size()>=0x8000)throw std::runtime_error("generic format registry exhausted");
    QType id=static_cast<QType>(0x8000+entries.size());entries.push_back({std::string(text),value});ids.emplace(entries.back().name,id);return id;
}
std::string_view name(QType type){std::lock_guard guard(lock);return entries.at(static_cast<unsigned>(type)-0x8000).name;}
shq_codec codec(QType type){std::lock_guard guard(lock);return entries.at(static_cast<unsigned>(type)-0x8000).codec;}
shq_codec_info info(QType type){shq_codec_info result{};result.struct_size=sizeof(result);if(api().info(codec(type),&result)!=SHQ_OK)throw std::invalid_argument("invalid generic format");return result;}
}
