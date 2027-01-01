#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter/kernels/hip/linear/pquant/a8_tma.cuh"
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include "shifter/kernels/hip/linear/pquant/blas.h"
#include "shifter/kernels/hip/linear/float_gemm.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter_quant/hip/packed_blas.cuh"
#include <map>
#include <memory>
namespace shifter_native::ops::detail {
namespace {
struct BlasHandle {
    hipblasHandle_t value{};
    BlasHandle(){packed_blas::check(hipblasCreate(&value));}
    ~BlasHandle(){hipblasDestroy(value);}
};
struct LtContext {
    hipblasLtHandle_t handle{};
    packed_blas::LtPlans plans;
    LtContext() { packed_blas::check(hipblasLtCreate(&handle)); }
    ~LtContext() {
        plans.clear();
        hipblasLtDestroy(handle);
    }
};
#if SHIFTER_NATIVE_HAS_TMA
// Borrow NInfer TMA staging, but publish exact INT32 products only.
void int32_tma(PquantOperands p,PquantA8Workspace a,hipStream_t stream) {
    using S=A8TmaMmaSchedule<128,256,128,2,4,2,1>;
    const auto domains=pquant_domains(p.rows,a.shared_input_scales);PquantS8TmaDescriptors descriptors{};
    for(int i=0;i<domains.count;++i)descriptors.activation[i]=tma_map_u8(
        reinterpret_cast<const std::uint8_t*>(a.codes)+std::int64_t(i)*p.tokens*p.k,p.tokens,p.k,S::kBlockTokens,S::kBlockK);
    descriptors.weight=tma_map_u8(p.codes,p.rows,p.k,S::kBlockRows,S::kBlockK);
    constexpr auto fn=pquant_s8_int32_tma_kernel<S,LinearBf16Output,LinearIdentityEpilogue>;
    constexpr int bytes=tma_scratch_bytes<S,LinearIdentityEpilogue>+S::kBarrierBytes;
    (void)common::prepare_shared<bytes,fn,true>();
    fn<<<p.rows/S::kBlockRows*((p.tokens+S::kBlockTokens-1)/S::kBlockTokens),S::kThreads,bytes,stream>>>(
        descriptors,p,a,domains,LinearBf16Output{nullptr,p.rows},LinearIdentityEpilogue{});
}
#endif

}
struct PquantBlasContext::Impl {
    int device;
    std::unique_ptr<BlasHandle> blas;
    std::unique_ptr<LtContext> lt;
    DeviceBuffer vocabulary_transpose;
    const unsigned char* vocabulary_codes = nullptr;
    explicit Impl(int ordinal) : device(ordinal) {
        CudaDeviceScope scope(Device::cuda(device));
        blas = std::make_unique<BlasHandle>();
        lt = std::make_unique<LtContext>();
    }
    ~Impl() {
        try {
            CudaDeviceScope scope(Device::cuda(device));
            lt.reset();
            blas.reset();
        } catch (...) {
            // The handle destructors do not throw, including on a lost device.
            // Member destruction still releases the library-owned resources.
        }
    }
};
namespace {
thread_local PquantBlasContext::Impl *active_blas = nullptr;
int current_device() {
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    return device;
}
BlasHandle &prepared_blas() {
    if (active_blas) return *active_blas->blas;
    // Direct operator calls lazily prepare thread-local handles outside capture, one for each GPU the thread
    // uses: a library handle stays bound to the device that was current when it was created.
    thread_local std::map<int, BlasHandle> fallback;
    return fallback[current_device()];
}
packed_blas::LtResources prepared_lt() {
    if (active_blas) return {active_blas->lt->handle, active_blas->lt->plans};
    thread_local std::map<int, LtContext> fallbacks;
    auto& fallback = fallbacks[current_device()];
    return {fallback.handle, fallback.plans};
}
}
PquantBlasContext::PquantBlasContext(int device) : impl_(std::make_unique<Impl>(device)) {}
PquantBlasContext::~PquantBlasContext() = default;

bool PquantBlasContext::prepare_vocabulary_transpose(const unsigned char* codes, int rows,
                                                   int columns, hipStream_t stream) {
    const auto device = Device::cuda(impl_->device);
    CudaDeviceScope scope(device);
    try {
        impl_->vocabulary_transpose = DeviceBuffer(device, std::size_t(rows) * columns);
    } catch (const DeviceAllocationError&) {
        return false;
    }
    packed_blas::transpose_s8<<<dim3(columns / 128, rows / 128), 256, 0, stream>>>(
        reinterpret_cast<const signed char*>(codes),
        static_cast<signed char*>(impl_->vocabulary_transpose.data()), rows, columns);
    CUDA_CHECK(hipGetLastError());
    impl_->vocabulary_codes = codes;
    return true;
}

void PquantBlasContext::clear_vocabulary_transpose() noexcept {
    impl_->vocabulary_codes = nullptr;
    impl_->vocabulary_transpose = DeviceBuffer();
}

std::size_t PquantBlasContext::vocabulary_transpose_bytes() const noexcept {
    return impl_->vocabulary_transpose.size();
}

signed char* pquant_vocabulary_transpose(const unsigned char* codes, int tokens) {
    if (!active_blas || tokens != 32 || codes != active_blas->vocabulary_codes) return nullptr;
    return static_cast<signed char*>(active_blas->vocabulary_transpose.data());
}
PquantBlasScope::PquantBlasScope(PquantBlasContext &context) : previous_(active_blas) {
    active_blas = context.impl_.get();
}
PquantBlasScope::~PquantBlasScope() { active_blas = previous_; }

void pquant_bf16_blas(const __hip_bfloat16* weight,const __hip_bfloat16* input,float* output,
                     int n,int k,int t,int ld,void* workspace,hipStream_t stream) {
    packed_blas::bf16_product(prepared_blas().value,weight,input,output,n,k,t,ld,workspace,stream);
}
void pquant_bf16_blas(const __hip_bfloat16* weight,const __hip_bfloat16* input,__hip_bfloat16* output,
                     int n,int k,int t,int ld,void* workspace,hipStream_t stream) {
    // As in pquant_s8_blas: on a queue of our own the library makes the host wait twice for each product.
    if (aql::owns(stream) && supports_float_gemm(n, k, t, ld)) {
        CUDA_CHECK(float_gemm(weight, input, output, n, k, t, ld, stream));
        return;
    }
    packed_blas::bf16_product(prepared_blas().value,weight,input,output,n,k,t,ld,workspace,stream);
}

bool pquant_try_s8_lt(PquantOperands p, PquantA8Workspace a, hipStream_t stream) {
    if (!a.shared_input_scales || !a.accum || !a.blas_workspace) return false;
    const auto cache = prepared_lt();
    auto& plan = cache.plans.get(cache.handle, false, p.rows, p.k, p.tokens, p.rows);
    if (!plan.valid) return false;
    constexpr int alpha = 1, beta = 0;
    constexpr std::size_t workspace_bytes = 4 * 1024 * 1024;
    pdl::chain::begin(stream);
    const auto status = hipblasLtMatmul(cache.handle, plan.op, &alpha, p.codes, plan.weight,
        a.codes, plan.activation, &beta, a.accum, plan.output, a.accum, plan.output,
        &plan.algo, a.blas_workspace, workspace_bytes, stream);
    if (status == HIPBLAS_STATUS_NOT_SUPPORTED) return false;
    packed_blas::check(status);
    // Gather only the correction columns after the GEMM has used the shared scratch.
    packed_blas::begin_s8(prepared_blas().value, p, a, stream);
    CUDA_CHECK(hipGetLastError());
    return true;
}

void pquant_s8_blas(PquantOperands p,PquantA8Workspace a,hipStream_t stream,const PquantDomains* explicit_domains) {
    // The library launches through HIP. On a queue of our own that makes the host wait twice for each product, so ours run there.
    if (!explicit_domains && a.shared_input_scales && aql::owns(stream) && supports_int8_gemm(p.rows, p.k, p.tokens, p.rows)) {
        packed_blas::prepare_correction_rows(p, a, stream);
        CUDA_CHECK(int8_gemm(p.codes, a.codes, a.accum, p.rows, p.k, p.tokens, p.rows, stream));
        return;
    }
    // The native executor binds this thread to its device and warms Ops before graph capture.
    auto &handle = prepared_blas();
    packed_blas::begin_s8(handle.value, p, a, stream);
    #if SHIFTER_NATIVE_HAS_TMA
    if(!explicit_domains && p.rows==14336 && p.k==5120) {
        int32_tma(p,a,stream);CUDA_CHECK(hipGetLastError());return;
    }
    #endif
    const auto domains = explicit_domains ? *explicit_domains : pquant_domains(p.rows,a.shared_input_scales);
    packed_blas::s8_product(handle.value, SHIFTER_NATIVE_HAS_E0M3, prepared_lt, p, a, domains, stream);
    CUDA_CHECK(hipGetLastError());
}
}
