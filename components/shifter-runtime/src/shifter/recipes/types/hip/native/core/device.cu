#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace shifter_native {
namespace {

struct SyncSchedule {
    std::string_view name;
    unsigned int flags;
};

constexpr SyncSchedule kSyncSchedules[] = {
    {"spin", hipDeviceScheduleSpin},
    {"blocking", hipDeviceScheduleBlockingSync},
    {"yield", hipDeviceScheduleYield},
    {"auto", hipDeviceScheduleAuto},
};

std::string cuda_error_message(const char* prefix, hipError_t err) {
    return std::string(prefix) + ": " + hipGetErrorName(err) + ": " + hipGetErrorString(err);
}

void log_cuda_error(const char* op, hipError_t err) noexcept {
    if (err != hipSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, hipGetErrorName(err),
                     hipGetErrorString(err));
    }
}

void destroy_stream(hipStream_t& stream) noexcept {
    if (stream != nullptr) {
        log_cuda_error("hipStreamDestroy", hipStreamDestroy(stream));
        stream = nullptr;
    }
}

void destroy_event(hipEvent_t& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("hipEventDestroy", hipEventDestroy(event));
        event = nullptr;
    }
}

} // namespace

DeviceAllocationError::DeviceAllocationError(const std::string& operation, std::size_t requested_bytes)
    : std::runtime_error(operation + ": insufficient Device memory"),
      requested_bytes_(requested_bytes) {}

void cuda_check(hipError_t err, const char* expr, const char* file, int line) {
    if (err == hipSuccess) { return; }
    // Propagate execution failure to the recipe's quarantine boundary. A failed
    // request must not abort the process and every unrelated prepared model.
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr +
                             " failed: " + hipGetErrorName(err) + ": " +
                             hipGetErrorString(err));
}

int current_cuda_capability() {
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    struct CachedCapability { int device = -1, capability = 0; };
    thread_local CachedCapability cached;
    if (cached.device != device) {
        cached = {device, SHIFTER_HIP_CODE_PATH_CAPABILITY};
    }
    return cached.capability;
}

namespace {
std::array<std::atomic<int>, 64> multiprocessor_ceilings{};
}

int usable_multiprocessors(int device_id) {
    int count = 0;
    const auto err = hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount, device_id);
    if (err != hipSuccess) throw std::runtime_error(cuda_error_message("hipDeviceGetAttribute failed", err));
    const int ceiling = device_id < int(multiprocessor_ceilings.size()) ? multiprocessor_ceilings[device_id].load() : 0;
    return ceiling ? std::min(count, ceiling) : count;
}

DeviceContext::DeviceContext(int device_id, int capability_ceiling, int multiprocessor_ceiling, int l2_ceiling_bytes)
    : device_(Device::cuda(device_id)), capability_ceiling_(capability_ceiling) {
    if (capability_ceiling != 0 && capability_ceiling != 86 && capability_ceiling != 89)
        throw std::invalid_argument("CUDA capability ceiling must be 86 or 89");
    if (multiprocessor_ceiling < 0 || l2_ceiling_bytes < 0)
        throw std::invalid_argument("a CUDA device ceiling cannot be negative");
    const unsigned int sync_flags = hipDeviceScheduleSpin;
    int count                     = 0;
    hipError_t err               = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device_id >= count) { throw std::invalid_argument("invalid CUDA device id"); }

    bind_to_current_thread();

    err = hipSetDeviceFlags(sync_flags);
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipSetDeviceFlags failed", err));
    }

    err = hipGetDeviceProperties(&props_, device_id);
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipGetDeviceProperties failed", err));
    }
    if (device_id < int(multiprocessor_ceilings.size())) multiprocessor_ceilings[device_id] = multiprocessor_ceiling;
    if (multiprocessor_ceiling) props_.multiProcessorCount = std::min(props_.multiProcessorCount, multiprocessor_ceiling);
    if (l2_ceiling_bytes) props_.l2CacheSize = std::min(props_.l2CacheSize, l2_ceiling_bytes);
    // Kernel dispatch selects code paths by CUDA capability; HIP runs the SM86 path (D6).
    props_.major = SHIFTER_HIP_CODE_PATH_CAPABILITY / 10;
    props_.minor = SHIFTER_HIP_CODE_PATH_CAPABILITY % 10;

    hipStream_t compute = nullptr;
    hipStream_t load    = nullptr;
    err                  = hipStreamCreateWithFlags(&compute, hipStreamNonBlocking);
    if (err != hipSuccess) {
        throw std::runtime_error(
            cuda_error_message("hipStreamCreateWithFlags(stream) failed", err));
    }

    err = hipStreamCreateWithFlags(&load, hipStreamNonBlocking);
    if (err != hipSuccess) {
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("hipStreamCreateWithFlags(transfer_stream) failed", err));
    }

    stream_          = compute;
    transfer_stream_ = load;
}

DeviceContext::~DeviceContext() {
    if (stream_ != nullptr || transfer_stream_ != nullptr) { bind_to_current_thread_noexcept(); }
    destroy_stream(transfer_stream_);
    destroy_stream(stream_);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device_(other.device_), stream_(other.stream_), transfer_stream_(other.transfer_stream_),
      props_(other.props_), capability_ceiling_(other.capability_ceiling_) {
    other.stream_          = nullptr;
    other.transfer_stream_ = nullptr;
}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }

    if (stream_ != nullptr || transfer_stream_ != nullptr) { bind_to_current_thread_noexcept(); }
    destroy_stream(transfer_stream_);
    destroy_stream(stream_);

    device_          = other.device_;
    props_           = other.props_;
    capability_ceiling_ = other.capability_ceiling_;
    stream_          = other.stream_;
    transfer_stream_ = other.transfer_stream_;

    other.stream_          = nullptr;
    other.transfer_stream_ = nullptr;
    return *this;
}

void DeviceContext::bind_to_current_thread() const {
    const hipError_t err = hipSetDevice(device_.index());
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipSetDevice failed", err));
    }
}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {
    log_cuda_error("hipSetDevice", hipSetDevice(device_.index()));
}

int DeviceContext::compute_capability() const noexcept { return props_.major * 10 + props_.minor; }

DeviceCapabilities DeviceContext::capabilities() const noexcept {
    const int physical = compute_capability();
    return {capability_ceiling_ && capability_ceiling_ < physical ? capability_ceiling_ : physical,
            multiprocessor_count(), props_.l2CacheSize};
}

int DeviceContext::multiprocessor_count() const noexcept { return props_.multiProcessorCount; }

CudaExecutionView DeviceContext::execution_view() const noexcept {
    return {device(), stream_, capabilities()};
}

CudaExecutionView DeviceContext::transfer_view() const noexcept {
    return {device(), transfer_stream_, capabilities()};
}

CudaExecutionView DeviceContext::execution_view(hipStream_t borrowed_stream) const {
    CudaDeviceScope scope(device());
    int ordinal      = -1;
    const auto error = hipStreamGetDevice(borrowed_stream, &ordinal);
    if (error != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipStreamGetDevice failed", error));
    }
    if (ordinal != device_.index()) {
        throw std::invalid_argument("stream belongs to another device");
    }
    return {device(), borrowed_stream, capabilities()};
}

CudaDeviceScope::CudaDeviceScope(Device device) {
    if (device.type() != DeviceType::CUDA) {
        throw std::invalid_argument("CUDA operation requires a CUDA device");
    }
    auto error = hipGetDevice(&previous_);
    if (error == hipSuccess && previous_ != device.index()) {
        error    = hipSetDevice(device.index());
        changed_ = error == hipSuccess;
    }
    if (error != hipSuccess) {
        throw std::runtime_error(cuda_error_message("CUDA device selection failed", error));
    }
}

CudaDeviceScope::~CudaDeviceScope() {
    if (changed_) { log_cuda_error("restore CUDA device", hipSetDevice(previous_)); }
}

CudaStream::CudaStream(const DeviceContext& device, StreamPriority priority) : device_(device.device()) {
    CudaDeviceScope scope(device_);
    int lowest = 0, highest = 0;
    if (priority == StreamPriority::High) {
        const auto range = hipDeviceGetStreamPriorityRange(&lowest, &highest);
        if (range != hipSuccess) throw std::runtime_error(cuda_error_message("hipDeviceGetStreamPriorityRange failed", range));
    }
    const auto error = hipStreamCreateWithPriority(&stream_, hipStreamNonBlocking,
                                                    priority == StreamPriority::High ? highest : 0);
    if (error != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipStreamCreateWithFlags failed", error));
    }
}

CudaStream::CudaStream(const DeviceContext& device, hipStream_t main)
    : device_(device.device()), stream_(static_cast<hipStream_t>(aql::weave(main))) {
    if (stream_) return;
    CudaDeviceScope scope(device_);
    const auto error = hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
    if (error != hipSuccess) throw std::runtime_error(cuda_error_message("hipStreamCreateWithFlags failed", error));
}

CudaStream::~CudaStream() {
    try {
        CudaDeviceScope scope(device_);
        destroy_stream(stream_);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA stream cleanup failed: %s\n", error.what());
    }
}

std::size_t DeviceContext::total_vram() const noexcept { return props_.totalGlobalMem; }

const char* DeviceContext::sync_mode() const {
    bind_to_current_thread();
    unsigned int flags    = 0;
    const hipError_t err = hipGetDeviceFlags(&flags);
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipGetDeviceFlags failed", err));
    }
    for (const auto& schedule : kSyncSchedules) {
        if ((flags & hipDeviceScheduleMask) == schedule.flags) { return schedule.name.data(); }
    }
    throw std::runtime_error("unknown CUDA synchronization schedule");
}

void DeviceContext::synchronize() const { CUDA_CHECK(hipStreamSynchronize(stream_)); }

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx) : CudaEventTimer(ctx, ctx.stream()) {}

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx, hipStream_t stream) : stream_(stream) {
    if (stream == nullptr) { throw std::invalid_argument("CUDA timer stream is null"); }
    ctx.bind_to_current_thread();

    hipEvent_t start = nullptr;
    hipEvent_t stop  = nullptr;
    hipError_t err   = hipEventCreate(&start);
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipEventCreate(start) failed", err));
    }

    err = hipEventCreate(&stop);
    if (err != hipSuccess) {
        destroy_event(start);
        throw std::runtime_error(cuda_error_message("hipEventCreate(stop) failed", err));
    }

    start_ = start;
    stop_  = stop;
}

CudaEventTimer::~CudaEventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

CudaEventTimer::CudaEventTimer(CudaEventTimer&& other) noexcept
    : stream_(other.stream_), start_(other.start_), stop_(other.stop_) {
    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
}

CudaEventTimer& CudaEventTimer::operator=(CudaEventTimer&& other) noexcept {
    if (this == &other) { return *this; }

    destroy_event(stop_);
    destroy_event(start_);

    stream_ = other.stream_;
    start_  = other.start_;
    stop_   = other.stop_;

    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
    return *this;
}

void CudaEventTimer::start() { CUDA_CHECK(hipEventRecord(start_, stream_)); }

void CudaEventTimer::record_stop() { CUDA_CHECK(hipEventRecord(stop_, stream_)); }

void CudaEventTimer::start_external() {
    CUDA_CHECK(hipEventRecordWithFlags(start_, stream_, hipEventRecordExternal));
}

void CudaEventTimer::record_stop_external() {
    CUDA_CHECK(hipEventRecordWithFlags(stop_, stream_, hipEventRecordExternal));
}

float CudaEventTimer::elapsed_ms() const {
    float ms = 0.0f;
    CUDA_CHECK(hipEventElapsedTime(&ms, start_, stop_));
    return ms;
}

float CudaEventTimer::stop_ms() {
    record_stop();
    CUDA_CHECK(hipEventSynchronize(stop_));
    return elapsed_ms();
}

CudaCompletionEvent::CudaCompletionEvent(const DeviceContext& ctx) {
    ctx.bind_to_current_thread();
    const hipError_t err = hipEventCreateWithFlags(&event_, hipEventDisableTiming);
    if (err != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipEventCreateWithFlags failed", err));
    }
}

CudaCompletionEvent::~CudaCompletionEvent() { destroy_event(event_); }

CudaCompletionEvent::CudaCompletionEvent(CudaCompletionEvent&& other) noexcept
    : event_(std::exchange(other.event_, nullptr)) {}

CudaCompletionEvent& CudaCompletionEvent::operator=(CudaCompletionEvent&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_event(event_);
    event_ = std::exchange(other.event_, nullptr);
    return *this;
}

void CudaCompletionEvent::record(hipStream_t stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not recordable");
    }
    const auto status = hipEventRecord(event_, stream);
    if (status != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipEventRecord failed", status));
    }
}

void CudaCompletionEvent::wait(hipStream_t stream) const {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not waitable");
    }
    const auto status = hipStreamWaitEvent(stream, event_, 0);
    if (status != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipStreamWaitEvent failed", status));
    }
}

void CudaCompletionEvent::record_external(hipStream_t stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not recordable");
    }
    const auto status = hipEventRecordWithFlags(event_, stream, hipEventRecordExternal);
    if (status != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipEventRecordWithFlags failed", status));
    }
}

void CudaCompletionEvent::wait_external(hipStream_t stream) const {
    if (event_ == nullptr || stream == nullptr)
        throw std::logic_error("CUDA completion event is not waitable");
    const auto status = hipStreamWaitEvent(stream, event_, cudaEventWaitExternal);
    if (status != hipSuccess)
        throw std::runtime_error(cuda_error_message("hipStreamWaitEvent external failed", status));
}

bool CudaCompletionEvent::ready() const {
    if (event_ == nullptr) { throw std::logic_error("CUDA completion event is empty"); }
    const hipError_t status = hipEventQuery(event_);
    if (status == hipSuccess) { return true; }
    if (status == hipErrorNotReady) { return false; }
    throw std::runtime_error(cuda_error_message("hipEventQuery failed", status));
}

void CudaCompletionEvent::synchronize() const {
    if (event_ == nullptr) { throw std::logic_error("CUDA completion event is empty"); }
    const auto status = hipEventSynchronize(event_);
    if (status != hipSuccess) {
        throw std::runtime_error(cuda_error_message("hipEventSynchronize failed", status));
    }
}

} // namespace shifter_native
