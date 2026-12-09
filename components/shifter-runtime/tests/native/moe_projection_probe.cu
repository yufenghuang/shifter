#include <pybind11/pybind11.h>
#include "shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel_grouped.cuh"
namespace py=pybind11;using namespace shifter_native;using namespace shifter_native::ops;using namespace shifter_native::ops::detail;using namespace shifter_native::ops::detail::moe_cuda;using namespace shifter_native::ops::detail::moe_cuda::groupwise_int;
__global__ void prepare_test_groups(const int* ids, int4* groups, int tokens) {
    group_expert_assignments(ids, groups, tokens * 9);
}

void run(int schedule,py::dict pointers,int tokens,std::uintptr_t stream){
 const auto ptr=[&](const char* name){return reinterpret_cast<void*>(pointers[name].cast<std::uintptr_t>());};
 constexpr int k=2048,n=1024;
 ExpertMatrixDeviceView bank{};bank.codes=static_cast<std::byte*>(ptr("q"));bank.high=static_cast<std::byte*>(ptr("r"));bank.scales=static_cast<std::byte*>(ptr("co"));bank.code_stride=n*k/2;bank.high_stride=n*k/32;bank.scale_stride=(n/128)*(128+k)*2;bank.format=QType::PQ_INT4_G8_A1S1_BF16;
 ChannelMatrix shared{static_cast<unsigned char*>(ptr("sq")),nullptr,static_cast<__nv_bfloat16*>(ptr("sco"))};
 PquantA8Workspace a{static_cast<signed char*>(ptr("x")),static_cast<float*>(ptr("scales"))};
 a.outliers.counts=static_cast<int*>(ptr("counts"));a.outliers.columns=static_cast<int*>(ptr("columns"));a.outliers.values=static_cast<float*>(ptr("values"));
 const auto launch=[&]<int Rows>(){CUDA_CHECK(pdl::launch_dependent({dim3(128/Rows,tokens*9),dim3(128),0,reinterpret_cast<cudaStream_t>(stream)},channel_gu<true,8,true,false,true,Rows>,nullptr,static_cast<int*>(ptr("ids")),bank,shared,static_cast<float*>(ptr("act")),9,8,nullptr,0,true,a, static_cast<const float*>(nullptr)));};
 if (schedule == 2) {
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const auto* ids = static_cast<const int*>(ptr("ids"));
    auto* groups = static_cast<int4*>(ptr("groups"));
    prepare_test_groups<<<1,128,0,cuda_stream>>>(ids, groups, tokens);
    expert_group_gate_up<<<dim3(128,tokens*9),128,0,cuda_stream>>>(
        ids, groups, bank, shared, a, static_cast<float*>(ptr("act")));
 } else if(schedule == 1)launch.template operator()<2>();else launch.template operator()<1>();
 CUDA_CHECK(cudaGetLastError());
}

void down(bool paired, int bits, py::dict pointers, int tokens, std::uintptr_t stream) {
    const auto ptr = [&](const char* name) {
        return reinterpret_cast<void*>(pointers[name].cast<std::uintptr_t>());
    };
    using Shape = SwiGLUH2048I512E256K8;
    constexpr int k = Shape::intermediate, n = Shape::hidden, paths = Shape::top_k + 1;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    ExpertMatrixDeviceView bank{};
    bank.codes = static_cast<std::byte*>(ptr("q"));
    bank.high = static_cast<std::byte*>(ptr("r"));
    bank.scales = static_cast<std::byte*>(ptr("co"));
    bank.code_stride = n * k * bits / 8;
    bank.high_stride = n * k / 32;
    bank.scale_stride = (n / 128) * (128 + k) * 2;
    bank.format = bits == 5 ? QType::PQ_INT5_G8_A1S1_BF16 : QType::PQ_INT6_G8_A1S1_BF16;
    ChannelMatrix shared{static_cast<unsigned char*>(ptr("sq")), nullptr,
                         static_cast<__nv_bfloat16*>(ptr("sco"))};
    PquantA8Workspace a{static_cast<signed char*>(ptr("x")), static_cast<float*>(ptr("scales"))};
    a.outliers.counts = static_cast<int*>(ptr("counts"));
    a.outliers.columns = static_cast<int*>(ptr("columns"));
    a.outliers.values = static_cast<float*>(ptr("values"));
    const auto* ids = static_cast<const int*>(ptr("ids"));
    const auto* weights = static_cast<const float*>(ptr("weights"));
    const auto* beta = static_cast<const float*>(ptr("beta"));
    auto* groups = static_cast<int4*>(ptr("groups"));
    auto* partial = static_cast<float*>(ptr("partial"));
    const BfloatResult out{static_cast<__nv_bfloat16*>(ptr("out")), true};
    const auto launch = [&]<int Bits>() {
        if (paired) {
            prepare_test_groups<<<1,128,0,cuda_stream>>>(ids, groups, tokens);
            expert_group_down<Bits,8,16><<<dim3(n/32,tokens*paths),256,0,cuda_stream>>>(
                ids, groups, bank, shared, a, weights, beta, partial);
            expert_group_down_sum<<<dim3(n/128,tokens),128,0,cuda_stream>>>(partial, out, {});
        } else {
            channel_dn<BfloatResult,true,4,Bits,true,false,true>
                <<<dim3(n/4,tokens),paths*32,0,cuda_stream>>>(
                    ids, weights, beta, bank, shared, nullptr, out, Bits, paths, Shape::top_k,
                    nullptr, 0, true, nullptr, a);
        }
    };
    if (bits == 5) launch.template operator()<5>();
    else launch.template operator()<6>();
    CUDA_CHECK(cudaGetLastError());
}
void prefill_down(int tile_tokens, bool tiled, py::dict pointers, int tokens, std::uintptr_t stream) {
    const auto ptr = [&]<typename T>(const char* name) {
        return reinterpret_cast<T*>(pointers[name].cast<std::uintptr_t>());
    };
    constexpr int columns = 512, rows = 128, bits = 5;
    ExpertMatrixDeviceView bank{};
    bank.codes = ptr.template operator()<const std::byte>("q");
    bank.high = ptr.template operator()<const std::byte>("r");
    bank.scales = ptr.template operator()<const std::byte>("co");
    bank.code_stride = rows * columns * bits / 8;
    bank.high_stride = rows * columns / 32;
    bank.format = QType::PQ_INT5_G8_A1S1_BF16;

    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (tiled) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        DeviceContext context(device);
        if (!prepare_expert_tiles(bank, 1, rows, columns, context.execution_view(cuda_stream)))
            throw std::runtime_error("could not prepare the expert weight tiles");
    }

    GroupedStorage groups{};
    groups.offsets = ptr.template operator()<int>("offsets");
    groups.job_experts = ptr.template operator()<int>("job");
    groups.job_columns = groups.job_experts;
    groups.info = ptr.template operator()<GroupedInfo>("info");
    PquantA8Workspace activation{ptr.template operator()<signed char>("x"), ptr.template operator()<float>("scales")};
    activation.outliers.counts = ptr.template operator()<int>("counts");
    const auto launch = [&]<int TokenTile>() {
        channel_group_mma<false, bits, TokenTile, true>
            <<<dim3(rows / 64, 1), (TokenTile / 8) * 32, 0, cuda_stream>>>(
                bank, groups, activation, nullptr, ptr.template operator()<__nv_bfloat16>("out"));
    };
    if (tokens > tile_tokens) throw std::invalid_argument("request exceeds the token tile");
    if (tile_tokens == 32) launch.template operator()<32>();
    else if (tile_tokens == 64) launch.template operator()<64>();
    else throw std::invalid_argument("unsupported token tile");
    CUDA_CHECK(cudaGetLastError());
}
template<int K>
__global__ void check_rotation(const float* inputs,const __nv_bfloat16* signs,float* old,float* tiled) {
    __shared__ float exchange[K];
    const int base = blockIdx.x * K;
    const auto value = [&](int col) { return inputs[base+col]; };
    const float* reference = signed_h512_block<K>(value,signs,exchange);
    for (int col=threadIdx.x; col<K; col+=blockDim.x) old[base+col] = reference[col];
    __syncthreads();
    float values[K/256];
    channel_h512<K>(value,signs,exchange,values);
    for (int i=0; i<K/256; ++i) tiled[base+i*256+threadIdx.x] = values[i];
}

void rotation(std::uintptr_t input,std::uintptr_t signs,std::uintptr_t old,std::uintptr_t tiled,
              int k,int vectors,std::uintptr_t stream) {
    const auto launch = [&]<int K>() {
        check_rotation<K><<<vectors,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float*>(input),reinterpret_cast<const __nv_bfloat16*>(signs),
            reinterpret_cast<float*>(old),reinterpret_cast<float*>(tiled));
    };
    if (k==512) launch.template operator()<512>();
    else if (k==2048) launch.template operator()<2048>();
    else throw std::invalid_argument("unsupported expert rotation width");
    CUDA_CHECK(cudaGetLastError());
}
void raw_a16(bool specialized, py::dict pointers, std::uintptr_t stream) {
    const auto ptr = [&](const char* name) {
        return reinterpret_cast<void*>(pointers[name].cast<std::uintptr_t>());
    };
    const auto execution_stream = reinterpret_cast<cudaStream_t>(stream);
    const auto matrix = [&](const char* codes, const char* scales, int rows, int columns) {
        ExpertMatrixDeviceView bank{};
        bank.codes = static_cast<std::byte*>(ptr(codes));
        bank.scales = static_cast<std::byte*>(ptr(scales));
        bank.code_stride = rows * columns;
        bank.scale_stride = (rows / 128) * (128 + columns) * sizeof(__nv_bfloat16);
        bank.format = QType::PQ_INT8_CHANNEL_BF16;
        return bank;
    };
    const auto shared = [](ExpertMatrixDeviceView bank) {
        return ChannelMatrix{reinterpret_cast<const unsigned char*>(bank.codes), nullptr,
                             reinterpret_cast<const __nv_bfloat16*>(bank.scales)};
    };
    const auto gu = matrix("gate_codes", "gate_scales", 1024, 2048);
    const auto dn = matrix("down_codes", "down_scales", 2048, 512);
    const auto* ids = static_cast<const int*>(ptr("ids"));
    const auto* coefficients = static_cast<const float*>(ptr("coefficients"));
    const auto* beta = coefficients + 8;
    auto* gate_output = static_cast<float*>(ptr("gate_output"));
    const auto* gate_input = static_cast<const float*>(ptr("gate_input"));
    const auto* down_input = static_cast<const float*>(ptr("down_input"));
    const FloatContribution output{static_cast<float*>(ptr("down_output"))};
    const auto launch = [&]<bool Raw>() {
        channel_gu<false, 8, false, false, false, 1, Raw>
            <<<dim3(128,9),128,0,execution_stream>>>(
                nullptr, ids, gu, shared(gu), gate_output, 9, 8, nullptr, 0, false, {}, gate_input);
        channel_dn<FloatContribution, false, 4, 8, false, false, false, Raw>
            <<<512,288,0,execution_stream>>>(
                ids, coefficients, beta, dn, shared(dn), nullptr, output,
                8, 9, 8, nullptr, 0, false, nullptr, {}, {}, down_input);
    };
    if (specialized) launch.template operator()<true>();
    else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}
PYBIND11_MODULE(_moe_projection_probe,m){m.def("run",&run);m.def("down",&down);m.def("prefill_down",&prefill_down);m.def("rotation",&rotation);m.def("raw_a16",&raw_a16);}
