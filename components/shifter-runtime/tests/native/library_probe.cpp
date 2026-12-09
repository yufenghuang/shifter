#include "shifter/kernels/cuda/linear/pquant/balanced_three.h"
// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"
#include "shifter/kernels/cuda/linear/library/region.h"
#include "shifter/native/include/shifter_native/ops/linear_add.h"
#include "shifter/native/include/shifter_native/ops/linear_swiglu.h"
#include "shifter/native/include/shifter_native/ops/linear_split.h"
namespace shifter_native::ops::detail {void set_pquant_int8_outlier_protection(bool);}
namespace py=pybind11;using namespace shifter_native;
class Probe {
 DeviceContext device{0};std::string payload;WeightParent parent;Weight weight;
 ops::library::Owner owner;
 DeviceBuffer x,y,native_storage,scratch,three_aux;int max_tokens;float elapsed_us=0;bool protection;
public:
 Probe(std::string path,std::string format,std::string bytes,int n,int k,bool rotation,int tokens,bool protect=false)
 :payload(std::move(bytes)),owner(device.device(),tokens),x(device.device(),size_t(tokens)*k*2),y(device.device(),size_t(tokens)*n*2),max_tokens(tokens),protection(protect){
  ops::detail::set_pquant_int8_outlier_protection(protection);
  quant_library::initialize(path);bool generic=format.starts_with("shq_");auto type=generic?quant_library::parse(format):format=="pq_int8_channel_bf16"?QType::PQ_INT8_CHANNEL_BF16:format=="pq_int4_g8_a1s1_bf16"?QType::PQ_INT4_G8_A1S1_BF16:format=="pq_int5_g8_a1s1_bf16"?QType::PQ_INT5_G8_A1S1_BF16:QType::PQ_INT4_G8_INT4_BF16;std::array<uint64_t,2> shape{uint64_t(n),uint64_t(k)};
  const bool balanced=format=="shi4_balanced_h512_d1_v1"||format=="shi4_balanced_h512_d2_v1";
  auto g=weight_geometry(type,balanced?(format.ends_with("d2_v1")?QuantLayout::Shi4BalancedTwoDomains:QuantLayout::Shi4BalancedOneDomain):generic?(rotation?QuantLayout::ShifterLibraryH512:QuantLayout::ShifterLibrary):(rotation?QuantLayout::PquantChannelM128H512:QuantLayout::PquantChannelM128),shape);
  if(g.bytes!=payload.size())throw std::invalid_argument("payload length mismatch");
  parent={g,Device::cpu(),reinterpret_cast<const std::byte*>(payload.data())};
  weight=native_weight({{uint64_t(n),uint64_t(k)},{{&parent,0,uint64_t(n)*k}}});
  // The same probe exercises multiple activation policies up to its token limit.
  if(generic)owner.prepare(weight,ops::LinearPolicy::AllowA4,0);
  else{native_storage=DeviceBuffer(device.device(),payload.size());native_storage.copy_from_host(payload.data(),payload.size());parent.device=device.device();parent.data=static_cast<const std::byte*>(native_storage.data());weight=native_weight({{uint64_t(n),uint64_t(k)},{{&parent,0,uint64_t(n)*k}}});
   if(type==QType::PQ_INT4_G8_INT4_BF16){weight.shi_clipping[0]=1;weight.shi_clipping[1]=1;}
   size_t bytes=ops::linear_workspace_capacity_bytes(type,n,k,ops::LinearPolicy::AllowA4,1,tokens);try{bytes=std::max(bytes,ops::linear_swiglu_workspace_capacity_bytes(type,n,k,ops::LinearPolicy::AllowA4,1,tokens));}catch(const std::invalid_argument&){/* Projection-only fixture; unsupported SwiGLU still rejects at execution. */}scratch=DeviceBuffer(device.device(),bytes);
  }
  owner.finalize();
 }
 py::array_t<uint16_t> run(py::array_t<uint16_t,py::array::c_style> input,int phase,int mode,bool graph,py::object initial=py::none(),int repeats=0){
  ops::detail::set_pquant_int8_outlier_protection(protection);
  if(input.ndim()!=2||input.shape(1)!=weight.k||input.shape(0)>max_tokens)throw std::invalid_argument("input shape");
  int t=input.shape(0),n=mode==2?weight.n/2:weight.n;x.copy_from_host(input.data(),input.size()*2);y.fill(0);
  Tensor xt(x.span(),DType::BF16,{weight.k,t}),yt(y.span(),DType::BF16,{n,t});
  if(!initial.is_none()) {auto residual=initial.cast<py::array_t<uint16_t,py::array::c_style>>();if(mode!=1||residual.ndim()!=2||residual.shape(0)!=t||residual.shape(1)!=n)throw std::invalid_argument("residual shape or mode");y.copy_from_host(residual.data(),size_t(t)*n*2);}
  auto policy=phase==16?ops::LinearPolicy::A16Only:phase==8?ops::LinearPolicy::AllowA8:ops::LinearPolicy::AllowA4;
  MemoryArena arena(scratch.span().data?scratch.span():MemorySpan{nullptr,0,device.device()});
  auto execute=[&]{
   if(mode==0)ops::linear(xt,weight,yt,policy,arena,device.execution_view());
   else if(mode==1)ops::linear_add(xt,weight,yt,policy,arena,device.execution_view());
   else if(mode==2)ops::linear_swiglu(xt,weight,yt,policy,arena,device.execution_view());
   else {std::array<Tensor,2> outputs{Tensor(y.span().subspan(0,size_t(t)*n),DType::BF16,{n/2,t}),Tensor(y.span().subspan(size_t(t)*n,size_t(t)*n),DType::BF16,{n/2,t})};ops::linear_split(xt,ops::SingleProjectionWeight{weight,policy},outputs,arena,device.execution_view());}
  };
  execute();device.synchronize();
  if(graph){cudaGraph_t g;cudaGraphExec_t exec;cudaStreamBeginCapture(device.stream(),cudaStreamCaptureModeThreadLocal);execute();cudaStreamEndCapture(device.stream(),&g);cudaGraphInstantiate(&exec,g,0);cudaGraphLaunch(exec,device.stream());device.synchronize();cudaGraphExecDestroy(exec);cudaGraphDestroy(g);}
  if(repeats<0||repeats>1000)throw std::invalid_argument("invalid timing repetitions");
  if(repeats){
   cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
   CUDA_CHECK(cudaEventRecord(start,device.stream()));
   for(int i=0;i<repeats;++i)execute();
   CUDA_CHECK(cudaEventRecord(stop,device.stream()));CUDA_CHECK(cudaEventSynchronize(stop));
   float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));elapsed_us=ms*1000/repeats;
   CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
  }
  py::array_t<uint16_t> out({t,n});y.copy_to_host(out.mutable_data(),size_t(t)*n*2);
  if(mode==3){auto old=std::vector<uint16_t>(out.data(),out.data()+size_t(t)*n);for(int token=0;token<t;++token)for(int row=0;row<n;++row)out.mutable_data()[size_t(token)*n+row]=old[size_t(row/(n/2))*t*(n/2)+size_t(token)*(n/2)+row%(n/2)];}
  return out;
 }
 void select_rows(int begin,int count){const auto k=parent.geometry.shape.back();weight=native_weight({{uint64_t(count),k},{{&parent,uint64_t(begin)*k,uint64_t(begin+count)*k}}});}
 py::bytes three_auxiliary(){device.synchronize();std::string data(three_aux.size(),char(0));three_aux.copy_to_host(data.data(),data.size());return py::bytes(data);}
 void three_product(){three_aux=ops::detail::balanced_three_prepare(weight,device.stream());device.synchronize();weight.shi_three_aux=three_aux.data();}
 void static_clipping(float gate,float up){if(weight.library_plan)throw std::invalid_argument("library clipping is immutable plan metadata");weight.shi_clipping[0]=gate;weight.shi_clipping[1]=up;}
 float gpu_us()const{return elapsed_us;}
 size_t resident()const{return owner.resident_bytes();}
};
PYBIND11_MODULE(_library_probe,m){py::class_<Probe>(m,"Probe").def(py::init<std::string,std::string,std::string,int,int,bool,int,bool>(),py::arg("path"),py::arg("format"),py::arg("bytes"),py::arg("n"),py::arg("k"),py::arg("rotation"),py::arg("tokens"),py::arg("protect")=false).def("run",&Probe::run,py::arg("input"),py::arg("phase"),py::arg("mode"),py::arg("graph"),py::arg("initial")=py::none(),py::arg("repeats")=0).def_property_readonly("gpu_us",&Probe::gpu_us).def("select_rows",&Probe::select_rows).def("static_clipping",&Probe::static_clipping).def("three_product",&Probe::three_product).def("three_auxiliary",&Probe::three_auxiliary).def_property_readonly("resident",&Probe::resident);}
