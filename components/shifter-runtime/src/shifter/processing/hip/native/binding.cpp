#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
// Narrow sampling operations; no model, request engine, or generation loop.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/device_compatibility.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/arena.h"
#include "shifter/native/hip_include/shifter_native/ops/sampling.h"
#include "shifter/native/hip_include/shifter_native/ops/speculative_accept.h"
#include "shifter/native/hip_include/shifter_native/ops/argmax.h"
#include "shifter/kernels/hip/sampling/full_vocabulary/launch.h"
#include "shifter/recipes/types/hip/native/core/decode_graph.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include <map>
#include <tuple>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <limits>
#include <optional>
#include <span>
#include <vector>
namespace py=pybind11;
using namespace shifter_native;
namespace {
class ScoreStorage {
    DeviceBuffer storage;
    static std::size_t bytes(std::size_t words) {
        if (words > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t))
            throw std::invalid_argument("score allocation is too large");
        return words * sizeof(std::uint16_t);
    }
public:
    ScoreStorage(int ordinal, std::size_t words)
        : storage(Device::cuda(ordinal), bytes(words)) {}

    std::uintptr_t address() const {
        return reinterpret_cast<std::uintptr_t>(storage.data());
    }

};

using HistoryWindow = ops::SamplingHistoryWindow;
using ops::full_vocabulary::FilterPlan;
// Rows of one verified window, the pending token's included. `NativeGenerationSampler.verify_rows` declares it to the planner.
constexpr int kVerifyRows = 16, kMostDrafts = kVerifyRows - 1;
constexpr int kSampledRequests = 32;    // of one sample_many call; the binding reports it, and native_sampling.py groups by it
struct Controls {
    ops::SamplingConfig config;
    int position, extent, drafts[kMostDrafts];
    HistoryWindow window;
};
// The streams of a server's samplers, which work one after another. With direct AQL submission a stream is a hardware queue: a pair for every
// request took a quarter of a second to make while the others waited, and more queues than the card runs at once slow all of them down.
struct SamplerStreams {
    std::shared_ptr<DeviceContext> context;
    explicit SamplerStreams(int ordinal) : context(std::make_shared<DeviceContext>(shifter_binding::checked_device(ordinal))) {}
    // A stream gets its queue, about 41 MiB of the card, at its first use. This makes it now, before caches are sized by what is free.
    void open() {
        context->bind_to_current_thread();
        DeviceBuffer word(context->device(), 4);
        CUDA_CHECK(hipMemsetAsync(word.data(), 0, 4, context->stream()));
        context->synchronize();
    }
};
class NativeSampler {
    std::shared_ptr<AllocationBudget> budget;
    std::shared_ptr<DeviceContext> context;
    DeviceContext& device;
    int domain;
    bool first=true;
    bool graphs;
    bool full_vocabulary;
    float repeat_penalty;
    std::optional<FilterPlan> filter_plan;
    std::map<std::tuple<std::uintptr_t,int,int>,DecodeGraphExecutable> verify_graphs;
    DeviceBuffer workspace_storage,control,counts,output,history_device;
    MemoryArena workspace;
    PinnedHostBuffer host_control,host_output,host_history;
    hipEvent_t ready=nullptr;
    // The sampler's own stream while the producer's stream is lent to it (see begin).
    hipStream_t own_stream=nullptr;
    struct BatchControl {
        ops::SamplingConfig config[8];
        int positions[8], extents[8], drafts[8*kMostDrafts];
        HistoryWindow windows[8];
    };
    struct BatchResources {
        DeviceBuffer scratch, controls, output, copied_logits;
        PinnedHostBuffer host_controls, host_output;
        MemoryArena arena;
        std::map<std::tuple<std::uintptr_t,int,int,bool>,DecodeGraphExecutable> verify_graphs;
        BatchResources(Device device, int vocabulary, bool full, const FilterPlan* filters)
          : scratch(device, full ? ops::full_vocabulary::workspace_bytes(vocabulary,16,8,filters)
                                 : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(vocabulary,1,15,1,8)+256),
            controls(device,sizeof(BatchControl)),output(device,(2*16*8+8)*4),
            host_controls(sizeof(BatchControl)),host_output((2*16*8+8)*4),arena(scratch.span()) {}
    };
    std::unique_ptr<BatchResources> batch_resources;
    std::vector<int> adopted;
    Controls* host(){return static_cast<Controls*>(host_control.data());}
    Tensor tensor(DeviceBuffer& b,DType dtype,std::initializer_list<int> shape,size_t offset=0){return Tensor(b.span().subspan(offset),dtype,shape);}
    const FilterPlan* filters() const { return filter_plan ? &*filter_plan : nullptr; }
    bool uses_history() {
        return repeat_penalty != 1 || host()->config.presence_penalty != 0 ||
            host()->config.frequency_penalty != 0;
    }
    static std::optional<FilterPlan> prepare_filters(Device device, int domain, bool enabled) {
        if (!enabled) return std::nullopt;
        CudaDeviceScope scope(device);
        return ops::full_vocabulary::plan_filters(domain);
    }
    bool describe_window(HistoryWindow& result, int limit) const {
        if (limit < 0 && repeat_penalty == 1) return false;
        result.limit = limit;
        result.repeat_penalty = repeat_penalty;
        if (limit >= 0) {
            result.size = static_cast<int>(adopted.size());
            std::copy_n(adopted.begin(), std::min<std::size_t>(adopted.size(), result.max_drafts),
                        result.oldest);
        }
        return true;
    }
    void history(const std::vector<int>& incoming,int window){
        size_t begin=window==0?incoming.size():window>0&&size_t(window)<incoming.size()?incoming.size()-window:0;
        for(int id:incoming)if(id<0||id>=domain)throw std::invalid_argument("history token outside sampler vocabulary");
        const auto current = std::span(incoming).subspan(begin);
        bool append=current.size()>=adopted.size()&&std::equal(adopted.begin(),adopted.end(),current.begin());
        size_t start=append?adopted.size():0;
        if(!append)CUDA_CHECK(hipMemsetAsync(counts.data(),0,counts.size(),device.stream()));
        const size_t n=current.size()-start;
        if(n){
            if(n*sizeof(int)>history_device.size()){
                device.synchronize();size_t bytes=std::max(size_t(32768),n*sizeof(int));
                history_device=DeviceBuffer(device.device(),bytes);host_history=PinnedHostBuffer(bytes);
            }
            std::copy(current.begin()+start,current.end(),static_cast<int*>(host_history.data()));
            CUDA_CHECK(hipMemcpyAsync(history_device.data(),host_history.data(),n*sizeof(int),hipMemcpyHostToDevice,device.stream()));
            auto ids=tensor(history_device,DType::I32,{int(n)});auto c=tensor(counts,DType::I32,{domain});
            ops::increment_token_counts(ids,c,device.execution_view());
        }
        if (append)
            adopted.insert(adopted.end(), current.begin() + start, current.end());
        else
            adopted.assign(current.begin(), current.end());
    }
    // Scoring kernels run on the producer's own stream when it has one: they follow the logits in stream order and
    // no event crosses from one hardware queue to another. A cross-queue wait costs tens of microseconds when it
    // goes well, and on HIP it can cost about ten milliseconds a round when the two queues land on one pipe.
    // The sampler's own stream still prepares the controls while the producer runs; the host waits for that
    // preparation, which ends long before the logits do.
    void begin(std::uintptr_t producer,const std::vector<int>& incoming,int window,int position){
        device.bind_to_current_thread();
        const auto producer_stream=reinterpret_cast<hipStream_t>(producer);
        const bool in_order=producer_stream&&producer_stream!=device.stream();
        if(!in_order)CUDA_CHECK(hipEventRecord(ready,producer_stream));
        host()->config.history_window = nullptr;
        if (uses_history()) {
            history(incoming, window);
            if (describe_window(host()->window, window))
                host()->config.history_window = reinterpret_cast<const HistoryWindow*>(
                    static_cast<const char*>(control.data()) + offsetof(Controls,window));
        }
        host()->position=position;
        CUDA_CHECK(hipMemcpyAsync(control.data(),host_control.data(),sizeof(Controls),hipMemcpyHostToDevice,device.stream()));
        // Counts and request controls have no dependency on the producer's
        // logits. Order only the scoring kernels behind the producer.
        if(in_order){
            device.synchronize();
            own_stream=device.exchange_stream(producer_stream);
        }else CUDA_CHECK(hipStreamWaitEvent(device.stream(),ready,0));
        workspace.reset();
    }
    void return_stream() noexcept {
        if(own_stream){device.exchange_stream(own_stream);own_stream=nullptr;}
    }
    // Returns the sampler's own stream on every path out of a call that began on the producer's.
    struct StreamReturn {
        NativeSampler& sampler;
        ~StreamReturn(){sampler.return_stream();}
    };
    template<class F> void on_own_stream(F&& work) {
        if(!own_stream){work();return;}
        const auto lent=device.exchange_stream(own_stream);
        try{work();}catch(...){device.exchange_stream(lent);throw;}
        device.exchange_stream(lent);
    }
public:
    NativeSampler(int ordinal,int vocabulary,float temperature,int top_k,float top_p,float min_p,float presence,float frequency,unsigned long long seed,bool cuda_graphs=false,float repeat=1.0f, std::shared_ptr<AllocationBudget> resource_budget = {}, std::shared_ptr<DeviceContext> shared = {})
      :budget(std::move(resource_budget)),context(shared?std::move(shared):SamplerStreams(ordinal).context),device(*context),domain(vocabulary),graphs(cuda_graphs && !shifter_native::aql::active()),
       full_vocabulary(repeat != 1 || (temperature > 0 && (top_k == 0 || top_k > 20))),
       repeat_penalty(repeat),
       filter_plan(prepare_filters(device.device(), vocabulary, full_vocabulary &&
                                   (repeat != 1 || top_k > 20 || top_p < 1 || min_p > 0))),
       workspace_storage(device.device(), full_vocabulary ? ops::full_vocabulary::workspace_bytes(vocabulary,16,1,filters())
          : std::max(ops::sampling_workspace_capacity_bytes(vocabulary,1,1),ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(vocabulary,1,15,1,1))+256),
       control(device.device(),(1+kSampledRequests)*sizeof(Controls)),counts(device.device(),size_t(vocabulary)*4),output(device.device(),33*4),
       history_device(device.device(),32768),workspace(workspace_storage.span()),host_control((1+kSampledRequests)*sizeof(Controls)),host_output(33*4),host_history(32768){
        if(vocabulary<=0||(!std::isfinite(temperature))||temperature<0||top_k<0||(!std::isfinite(top_p))||top_p<=0||top_p>1||(!std::isfinite(min_p))||min_p<0||min_p>1||(!std::isfinite(presence))||(!std::isfinite(frequency))||(!std::isfinite(repeat))||repeat<=0)throw std::invalid_argument("unsupported native sampling policy");
        *host()={};host()->config.temperature=temperature;host()->config.top_k=top_k;host()->config.top_p=top_p;host()->config.min_p=min_p;
        host()->config.presence_penalty=presence;host()->config.frequency_penalty=frequency;host()->config.seed=seed;
        host()->config.token_counts=static_cast<const int*>(counts.data());
        CUDA_CHECK(hipMemsetAsync(counts.data(),0,counts.size(),device.stream()));CUDA_CHECK(hipMemsetAsync(output.data(),0,output.size(),device.stream()));
        CUDA_CHECK(hipEventCreateWithFlags(&ready,hipEventDisableTiming));device.synchronize();
    }
    int route() const { return filters() ? 2 : full_vocabulary ? 1 : 0; }
    // The state of a new sampler of the same policy, for another request. Everything allocated stays.
    void restart(unsigned long long seed) {
        device.bind_to_current_thread();
        if (uses_history()) CUDA_CHECK(hipMemsetAsync(counts.data(),0,counts.size(),device.stream()));
        adopted.clear();
        host()->config.seed = seed;
        first = true;
    }
    ~NativeSampler(){device.bind_to_current_thread_noexcept();hipStreamSynchronize(device.stream());if(ready)hipEventDestroy(ready);}
    int sample(std::uintptr_t scores,int physical,const std::vector<int>& incoming,int window,std::uintptr_t producer,int purpose=-1){
        AllocationBudgetScope scope(budget);
        if(!scores||physical<domain )throw std::invalid_argument("invalid native sampling operands");
        int result;
        {py::gil_scoped_release release;
         int position=first?int(incoming.size()):std::max(0,int(incoming.size())-1);
         StreamReturn own{*this};
         begin(producer,incoming,window,position);
         auto logits=Tensor(reinterpret_cast<void*>(scores),device.device(),DType::BF16,{physical,1});
         auto out=tensor(output,DType::I32,{1},16*4);auto positions=tensor(control,DType::I32,{1},offsetof(Controls,position));
         const auto* config = static_cast<const ops::SamplingConfig*>(control.data());
         const int draw = purpose >= 0 ? purpose : first ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode;
         if (full_vocabulary)
             ops::full_vocabulary::launch(logits,domain,config,positions,draw,nullptr,nullptr,out,nullptr,workspace,device.execution_view(),filters());
         else
             ops::sample(logits,out,domain,config,positions,draw,workspace,device.execution_view());
         CUDA_CHECK(hipMemcpyAsync(host_output.data(),out.data,4,hipMemcpyDeviceToHost,device.stream()));device.synchronize();result=*static_cast<int*>(host_output.data());first=false;}
        if (result < 0 || result >= domain) throw std::runtime_error("native sampling row has no valid token");
        return result;
    }
private:
    void validate_verify(std::uintptr_t scores,int physical,const std::vector<int>& proposals) const {
        if(!scores||physical<domain||proposals.empty()||proposals.size()>kMostDrafts)
            throw std::invalid_argument("invalid native verification operands");
        for(int token:proposals)if(token<0||token>=domain)
            throw std::invalid_argument("proposal token outside vocabulary");
    }
    void enqueue_verify(std::uintptr_t scores,int physical,const std::vector<int>& proposals,
                        const std::vector<int>& incoming,int window,std::uintptr_t producer) {
        const int k=int(proposals.size());
        host()->extent=k;std::copy(proposals.begin(),proposals.end(),host()->drafts);
        begin(producer,incoming,window,int(incoming.size()-1));
        const auto execute = [&] {
            Tensor logits(reinterpret_cast<void*>(scores),device.device(),DType::BF16,{physical,k+1,1});
            auto raw=tensor(output,DType::I32,{k+1,1});auto licensed=tensor(output,DType::I32,{k+1,1},16*4);auto licensed_count=tensor(output,DType::I32,{1},32*4);
            if(!full_vocabulary&&host()->config.temperature<=0&&!uses_history()){
                auto flat=logits.view({physical,k+1});auto ids=raw.view({k+1});ops::argmax(flat,ids,domain,device.execution_view());
            }
            auto drafts=tensor(control,DType::I32,{k,1},offsetof(Controls,drafts));auto extent=tensor(control,DType::I32,{1},offsetof(Controls,extent));auto positions=tensor(control,DType::I32,{1},offsetof(Controls,position));
            const auto* config = static_cast<const ops::SamplingConfig*>(control.data());
            if (full_vocabulary)
                ops::full_vocabulary::launch(logits,domain,config,positions,ops::kSamplePurposeDecode,&drafts,&extent,licensed,&licensed_count,workspace,device.execution_view(),filters());
            else
                ops::speculative_accept_greedy_drafts(raw,logits,drafts,extent,positions,licensed,licensed_count,domain,config,workspace,device.execution_view());
            CUDA_CHECK(hipMemcpyAsync(host_output.data(),static_cast<const char*>(output.data())+16*4,17*4,hipMemcpyDeviceToHost,device.stream()));
        };
        if (!graphs || k != 3) { execute(); return; }
        // A captured score address is reused only for an explicit call with
        // that same address and geometry. All mutable controls stay on device.
        const auto key = std::tuple{scores,physical,k};
        auto found = verify_graphs.find(key);
        if (found == verify_graphs.end()) {
            if (verify_graphs.size() >= 4) { execute(); return; }
            DecodeGraphDefinition definition;
            // Capture on the sampler's own stream: the producer's stream carries other work.
            on_own_stream([&] { definition.capture(device.stream(), execute); });
            DecodeGraphExecutable executable;
            (void)executable.try_instantiate(definition);
            found = verify_graphs.emplace(key,std::move(executable)).first;
        }
        if (found->second.ready()) found->second.launch(device.stream());
        else execute();
    }
    std::pair<std::vector<int>,int> collect_verify(int k) {
        device.synchronize();
        auto* values=static_cast<int*>(host_output.data());int n=values[16];
        if(n<1||n>k+1)throw std::runtime_error("native sampler returned invalid prefix length");
        if(values[n-1]<0||values[n-1]>=domain)throw std::runtime_error("native verification row has no valid token");
        first=false;return {std::vector<int>(values,values+n),n-1};
    }
public:
    std::pair<std::vector<int>,int> verify(std::uintptr_t scores,int physical,const std::vector<int>& proposals,const std::vector<int>& incoming,int window,std::uintptr_t producer){
        AllocationBudgetScope scope(budget);
        validate_verify(scores,physical,proposals);
        py::gil_scoped_release release;
        StreamReturn own{*this};
        enqueue_verify(scores,physical,proposals,incoming,window,producer);
        return collect_verify(int(proposals.size()));
    }
    static std::vector<int> copy_history(py::buffer history_buffer) {
        auto info = history_buffer.request();
        if (info.ndim != 1 || !info.item_type_is_equivalent_to<int>() || info.strides[0] != sizeof(int))
            throw std::invalid_argument("expected contiguous native integer history");
        const auto* base = static_cast<const int*>(info.ptr);
        std::vector<int> tokens(info.size);
        if (info.size) std::memcpy(tokens.data(), base, tokens.size() * sizeof(int));
        return tokens;
    }
    int sample_packed(std::uintptr_t scores, int physical, py::buffer history_buffer,
                      int window, std::uintptr_t producer) {
        auto tokens = copy_history(history_buffer);
        return sample(scores, physical, tokens, window, producer);
    }
    std::pair<std::vector<int>,int> verify_packed(std::uintptr_t scores, int physical, const std::vector<int>& proposals,
            py::buffer history_buffer, int window, std::uintptr_t producer) {
        auto tokens = copy_history(history_buffer);
        return verify(scores,physical,proposals,tokens,window,producer);
    }
    static std::vector<std::vector<int>> read_histories(const py::sequence& input) {
        std::vector<std::vector<int>> histories;
        histories.reserve(input.size());
        for (auto history : input) {
            if (py::isinstance<py::buffer>(history) &&
                py::getattr(history, "typecode", py::none()).equal(py::str("i")))
                histories.push_back(copy_history(py::reinterpret_borrow<py::buffer>(history)));
            else
                histories.push_back(py::cast<std::vector<int>>(history));
        }
        return histories;
    }
    // One token for each of several requests, from a row of scores each, with the draws of `sample`. The kernels follow the scores on the
    // producer's stream and the host waits once. The first sampler's buffers hold the controls and the tokens of all rows.
    static std::vector<int> sample_many(const std::vector<NativeSampler*>& samplers,const std::vector<std::uintptr_t>& scores,int physical,
                                        py::sequence input_histories,const std::vector<int>& windows,std::uintptr_t producer) {
        const size_t n=samplers.size();
        if(!n||n>size_t(kSampledRequests)||!producer||scores.size()!=n||size_t(input_histories.size())!=n||windows.size()!=n)
            throw std::invalid_argument("invalid native sampling batch");
        AllocationBudgetScope scope(samplers.front()->budget);
        const auto histories=read_histories(input_histories);
        for(size_t i=0;i<n;++i){
            if(!samplers[i]||samplers[i]->device.device()!=samplers[0]->device.device()||
               std::find(samplers.begin(),samplers.begin()+i,samplers[i])!=samplers.begin()+i)
                throw std::invalid_argument("native sampling batch requires independent samplers on one device");
            if(!scores[i]||physical<samplers[i]->domain)throw std::invalid_argument("invalid native sampling operands");
        }
        py::gil_scoped_release release;
        auto& first=*samplers[0];
        first.device.bind_to_current_thread();
        auto* const host=first.host()+1;
        const auto* const controls=static_cast<const Controls*>(first.control.data())+1;
        for(size_t i=0;i<n;++i){
            auto& s=*samplers[i];
            host[i]=*s.host();
            host[i].config.history_window=nullptr;
            if(s.uses_history()){
                s.history(histories[i],windows[i]);
                if(s.describe_window(host[i].window,windows[i]))host[i].config.history_window=&controls[i].window;
            }
            host[i].position=s.first?int(histories[i].size()):std::max(0,int(histories[i].size())-1);
        }
        for(auto* s:samplers)if(s->uses_history())s->device.synchronize();      // the counts change on their samplers' own streams
        const auto producer_stream=reinterpret_cast<hipStream_t>(producer);
        StreamReturn own{first};
        if(producer_stream!=first.device.stream())first.own_stream=first.device.exchange_stream(producer_stream);
        try {
            CUDA_CHECK(hipMemcpyAsync(first.control.data(),first.host_control.data(),(1+n)*sizeof(Controls),hipMemcpyHostToDevice,first.device.stream()));
            for(size_t i=0;i<n;++i){
                auto& s=*samplers[i];
                auto logits=Tensor(reinterpret_cast<void*>(scores[i]),first.device.device(),DType::BF16,{physical,1});
                auto out=first.tensor(first.output,DType::I32,{1},i*4);
                auto position=first.tensor(first.control,DType::I32,{1},(1+i)*sizeof(Controls)+offsetof(Controls,position));
                const int draw=s.first?ops::kSamplePurposePrefill:ops::kSamplePurposeDecode;
                s.workspace.reset();
                if(s.full_vocabulary)
                    ops::full_vocabulary::launch(logits,s.domain,&controls[i].config,position,draw,nullptr,nullptr,out,nullptr,s.workspace,first.device.execution_view(),s.filters());
                else
                    ops::sample(logits,out,s.domain,&controls[i].config,position,draw,s.workspace,first.device.execution_view());
            }
            CUDA_CHECK(hipMemcpyAsync(first.host_output.data(),first.output.data(),n*4,hipMemcpyDeviceToHost,first.device.stream()));
            first.device.synchronize();
        } catch (...) {
            hipStreamSynchronize(producer_stream);
            throw;
        }
        const auto* tokens=static_cast<const int*>(first.host_output.data());
        const std::vector<int> results(tokens,tokens+n);
        for(size_t i=0;i<n;++i){
            if(results[i]<0||results[i]>=samplers[i]->domain)throw std::runtime_error("native sampling row has no valid token");
            samplers[i]->first=false;
        }
        return results;
    }
    static std::vector<std::pair<std::vector<int>,int>> verify_many(
            const std::vector<NativeSampler*>& samplers,const std::vector<std::uintptr_t>& scores,int physical,
            const std::vector<std::vector<int>>& proposals,py::sequence input_histories,
            const std::vector<int>& windows,std::uintptr_t producer) {
        const size_t n=samplers.size();
        if(!n||scores.size()!=n||proposals.size()!=n||size_t(input_histories.size())!=n||windows.size()!=n)
            throw std::invalid_argument("invalid native sampling batch");
        AllocationBudgetScope scope(samplers.front()->budget);
        // The batched kernels take up to eight rows; larger batches run as groups of eight.
        if(n>8){
            std::vector<std::pair<std::vector<int>,int>> results;results.reserve(n);
            for(size_t at=0;at<n;at+=8){
                const size_t end=std::min(n,at+8);
                py::list group;
                for(size_t i=at;i<end;++i)group.append(input_histories[i]);
                auto part=verify_many({samplers.begin()+at,samplers.begin()+end},{scores.begin()+at,scores.begin()+end},physical,
                                      {proposals.begin()+at,proposals.begin()+end},group,{windows.begin()+at,windows.begin()+end},producer);
                for(auto& r:part)results.push_back(std::move(r));
            }
            return results;
        }
        const auto histories=read_histories(input_histories);
        for(size_t i=0;i<n;++i){
            if(!samplers[i]||samplers[i]->device.device()!=samplers[0]->device.device()||
               std::find(samplers.begin(),samplers.begin()+i,samplers[i])!=samplers.begin()+i)
                throw std::invalid_argument("native sampling batch requires independent samplers on one device");
            samplers[i]->validate_verify(scores[i],physical,proposals[i]);
            for(int token:histories[i])if(token<0||token>=samplers[i]->domain)
                throw std::invalid_argument("history token outside sampler vocabulary");
        }
        const int k=int(proposals[0].size());
        if(n>8)throw std::invalid_argument("native sampling batch exceeds capacity");
        for(size_t i=0;i<n;++i)if(proposals[i].size()!=size_t(k)||samplers[i]->domain!=samplers[0]->domain||
            samplers[i]->route()!=samplers[0]->route())
            throw std::invalid_argument("native sampling batch windows, vocabularies or routes differ");
        py::gil_scoped_release release;
        auto& first=*samplers[0];
        first.device.bind_to_current_thread();
        const auto producer_stream = reinterpret_cast<hipStream_t>(producer);
        const bool wait_on_host = n > 1 && producer_stream != first.device.stream();
        // On HIP, queueing batch sampling behind the target's cross-stream event can
        // slow the target itself. Wait before submitting work to the sampling streams.
        if (wait_on_host) CUDA_CHECK(hipStreamSynchronize(producer_stream));
        if(!first.batch_resources)first.batch_resources=std::make_unique<BatchResources>(first.device.device(),first.domain,first.full_vocabulary,first.filters());
        auto& b=*first.batch_resources;
        auto* host=static_cast<BatchControl*>(b.host_controls.data());*host={};
        std::vector<std::pair<std::vector<int>,int>> results;results.reserve(n);
        try {
            bool raw_greedy=false,contiguous=true;
            for(size_t i=0;i<n;++i){
                auto& s=*samplers[i];
                if (s.uses_history())
                    s.history(histories[i], windows[i]);
                if(i){CUDA_CHECK(hipEventRecord(s.ready,s.device.stream()));CUDA_CHECK(hipStreamWaitEvent(first.device.stream(),s.ready,0));}
                host->config[i]=s.host()->config;host->positions[i]=int(histories[i].size())-1;host->extents[i]=k;
                host->config[i].history_window = nullptr;
                if (s.uses_history() && s.describe_window(host->windows[i], windows[i])) {
                    const auto* device_windows = reinterpret_cast<const HistoryWindow*>(
                        static_cast<const char*>(b.controls.data()) + offsetof(BatchControl,windows));
                    host->config[i].history_window = device_windows + i;
                }
                std::copy(proposals[i].begin(),proposals[i].end(),host->drafts+i*k);
                raw_greedy|=!s.full_vocabulary&&s.host()->config.temperature<=0&&!s.uses_history();
                contiguous&=scores[i]==scores[0]+i*size_t(physical)*(k+1)*2;
            }
            CUDA_CHECK(hipMemcpyAsync(b.controls.data(),host,sizeof(BatchControl),hipMemcpyHostToDevice,first.device.stream()));
            if (!wait_on_host && producer_stream != first.device.stream()) {
                CUDA_CHECK(hipEventRecord(first.ready, producer_stream));
                CUDA_CHECK(hipStreamWaitEvent(first.device.stream(), first.ready, 0));
            }
            void* data=reinterpret_cast<void*>(scores[0]);
            if(!contiguous){
                const size_t row_bytes=size_t(physical)*(k+1)*2,bytes=n*row_bytes;
                if(b.copied_logits.size()<bytes)b.copied_logits=DeviceBuffer(first.device.device(),bytes);
                data=b.copied_logits.data();
                for(size_t i=0;i<n;++i)CUDA_CHECK(hipMemcpyAsync(static_cast<char*>(data)+i*row_bytes,
                    reinterpret_cast<void*>(scores[i]),row_bytes,hipMemcpyDeviceToDevice,first.device.stream()));
            }
            Tensor logits(data,first.device.device(),DType::BF16,{physical,k+1,int(n)});
            auto raw=first.tensor(b.output,DType::I32,{k+1,int(n)});
            auto licensed=first.tensor(b.output,DType::I32,{k+1,int(n)},16*8*4);
            auto counts=first.tensor(b.output,DType::I32,{int(n)},2*16*8*4);
            auto drafts=first.tensor(b.controls,DType::I32,{k,int(n)},offsetof(BatchControl,drafts));
            auto extents=first.tensor(b.controls,DType::I32,{int(n)},offsetof(BatchControl,extents));
            auto positions=first.tensor(b.controls,DType::I32,{int(n)},offsetof(BatchControl,positions));
            b.arena.reset();
            const auto execute = [&] {
                if(raw_greedy){auto flat=logits.view({physical,(k+1)*int(n)});auto ids=raw.view({(k+1)*int(n)});ops::argmax(flat,ids,first.domain,first.device.execution_view());}
                const auto* config = static_cast<const ops::SamplingConfig*>(b.controls.data());
                if (first.full_vocabulary)
                    ops::full_vocabulary::launch(logits,first.domain,config,positions,ops::kSamplePurposeDecode,&drafts,&extents,licensed,&counts,b.arena,first.device.execution_view(),first.filters());
                else
                    ops::speculative_accept_greedy_drafts(raw,logits,drafts,extents,positions,licensed,counts,first.domain,
                        config,b.arena,first.device.execution_view());
                CUDA_CHECK(hipMemcpyAsync(b.host_output.data(),b.output.data(),b.output.size(),hipMemcpyDeviceToHost,first.device.stream()));
            };
            const bool capture = contiguous && k == 3 &&
                std::all_of(samplers.begin(), samplers.end(), [](auto* s) { return s->graphs; });
            const auto key = std::tuple{scores[0],physical,int(n),raw_greedy};
            auto graph = b.verify_graphs.find(key);
            if (capture && graph == b.verify_graphs.end() && b.verify_graphs.size() < 4) {
                DecodeGraphDefinition definition;
                definition.capture(first.device.stream(), execute);
                DecodeGraphExecutable executable;
                (void)executable.try_instantiate(definition);
                graph = b.verify_graphs.emplace(key, std::move(executable)).first;
            }
            if (capture && graph != b.verify_graphs.end() && graph->second.ready())
                graph->second.launch(first.device.stream());
            else execute();
            first.device.synchronize();
            const auto* values=static_cast<const int*>(b.host_output.data());
            for(size_t i=0;i<n;++i){
                const int length=values[2*16*8+i];
                if(length<1||length>k+1)throw std::runtime_error("native sampler returned invalid prefix length");
                const int* tokens=values+16*8+i*(k+1);
                if(tokens[length-1]<0||tokens[length-1]>=first.domain)
                    throw std::runtime_error("native verification row has no valid token");
                results.push_back({std::vector<int>(tokens,tokens+length),length-1});samplers[i]->first=false;
            }
        } catch (...) {
            for(auto* sampler:samplers)hipStreamSynchronize(sampler->device.stream());
            throw;
        }
        return results;
    }
};
}
void register_sampling(py::module_& m){
    py::class_<ScoreStorage>(m, "ScoreStorage", py::module_local())
      .def(py::init<int, std::size_t>(), py::call_guard<py::gil_scoped_release>())
      .def(py::init([](int ordinal, std::size_t words, std::shared_ptr<AllocationBudget> budget) {
          AllocationBudgetScope scope(std::move(budget));
          return std::make_unique<ScoreStorage>(ordinal, words);
      }), py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("address", &ScoreStorage::address);
    py::class_<SamplerStreams>(m,"SamplerStreams",py::module_local()).def(py::init<int>(),py::call_guard<py::gil_scoped_release>())
        .def("open",&SamplerStreams::open,py::call_guard<py::gil_scoped_release>());
    py::class_<NativeSampler>(m,"NativeSampler",py::module_local())
      .def(py::init<int,int,float,int,float,float,float,float,unsigned long long>())
      .def(py::init<int,int,float,int,float,float,float,float,unsigned long long,bool>())
      .def(py::init<int,int,float,int,float,float,float,float,unsigned long long,bool,float>())
      .def(py::init([](int ordinal, int vocabulary, float temperature, int top_k, float top_p, float min_p,
                       float presence, float frequency, unsigned long long seed, bool graphs, float repeat,
                       std::shared_ptr<AllocationBudget> budget, const SamplerStreams* streams) {
          AllocationBudgetScope scope(budget);
          return std::make_unique<NativeSampler>(ordinal, vocabulary, temperature, top_k, top_p, min_p,
              presence, frequency, seed, graphs, repeat, std::move(budget), streams ? streams->context : nullptr);
      }), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(), py::arg(),
           py::arg("streams") = nullptr)
      .def_property_readonly("route", &NativeSampler::route)
      .def("restart", &NativeSampler::restart, py::call_guard<py::gil_scoped_release>())
      .def("sample",&NativeSampler::sample,py::arg("scores"),py::arg("physical"),py::arg("history"),py::arg("window"),py::arg("stream"),py::arg("purpose")=-1)
      .def("sample_packed", &NativeSampler::sample_packed)
      .def_static("sample_many", &NativeSampler::sample_many)
      .def_property_readonly_static("sampled_requests", [](const py::object&) { return kSampledRequests; })
      .def("verify",&NativeSampler::verify)
      .def("verify_packed",&NativeSampler::verify_packed)
      .def_static("verify_many",&NativeSampler::verify_many);
}
