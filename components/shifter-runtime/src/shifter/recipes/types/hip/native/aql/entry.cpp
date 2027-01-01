// The HIP calls on streams that radiance/device/aql.cpp does not define: Radiance's engine reaches streams, events and callbacks through
// its own interface, Shifter through HIP's. Each call on a stream that is not one of the queues goes to HIP.
#include "shifter/native/host/hip_overrides.h"
#include "aql.h"
#include "device.h"
#include "../rad_internal.h"

#include <dlfcn.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace shifter_native::aql {
namespace {

template <class F> F* next(const char* name) {
    void* f = dlsym(RTLD_NEXT, name);
    if (!f) { std::fprintf(stderr, "AQL fatal: the HIP runtime has no %s\n", name); std::abort(); }
    return reinterpret_cast<F*>(f);
}
#define SHIFTER_HIP(NAME) ([]() -> decltype(&::NAME) { static const auto f = next<decltype(::NAME)>(#NAME); return f; }())

// 0: not decided, 1: HIP, 2: these queues, 3: not decided, these queues are asked for.
std::atomic<int> path{0};
std::mutex path_mutex;

bool decide() {
    if (const int p = path.load(std::memory_order_acquire); p == 1 || p == 2) return p == 2;
    std::lock_guard<std::mutex> lock(path_mutex);
    const int p = path.load();
    if (p == 1 || p == 2) return p == 2;
    const char* asked = shifter::host::hip_overrides().submission.get();
    bool on = asked && *asked ? !std::strcmp(asked, "aql") : p == 3;
    if (on && !rad::aql_backend_if_present()) {
        on = false;
    }
    path.store(on ? 2 : 1, std::memory_order_release);
    return on;
}

hipError_t result(int rc, hipError_t error = hipErrorLaunchFailure) { return rc < 0 ? error : hipSuccess; }

// What an event was last recorded on. HIP makes the event itself, before its stream is known. On a woven stream the record is only the number
// of launches in front of it, `place`, and `on` is their queue: that one needs no more to wait for them.
struct Mark { RadEvent event = nullptr; bool ours = false; hipStream_t on = nullptr; bool woven = false; unsigned long long place = 0; };
std::shared_mutex marks_mutex;
std::unordered_map<hipEvent_t, Mark> marks;
// The mark of an event for `waiter`, null if HIP has the event. `behind`: what follows on `waiter` starts behind the record anyway. Else, and for
// the host (no waiter), a record on a woven stream becomes one in its queue.
RadEvent mark_of(hipEvent_t event, hipStream_t waiter = nullptr, bool* behind = nullptr) {
    Mark mark;
    {
        std::shared_lock<std::shared_mutex> lock(marks_mutex);
        const auto it = marks.find(event);
        if (it == marks.end() || !it->second.ours) return nullptr;
        mark = it->second;
    }
    void* const into = woven_into(waiter);
    if (behind) *behind = mark.on == (into ? into : static_cast<void*>(waiter));
    if (!mark.woven || (behind && *behind && into)) return mark.event;
    (void)let_out(mark.on, mark.place);
    if (behind && *behind) return mark.event;
    (void)rad::aql_backend_if_present()->event_record(mark.event, reinterpret_cast<RadStream>(mark.on));
    std::unique_lock<std::shared_mutex> lock(marks_mutex);
    if (const auto it = marks.find(event); it != marks.end()) it->second.woven = false;
    return mark.event;
}

// HIP's stream for the kernels the queues refuse, one a card.
hipStream_t beside(int device) {
    static std::mutex mutex;
    static hipStream_t streams[64] = {};
    std::lock_guard<std::mutex> lock(mutex);
    if (!streams[device] && SHIFTER_HIP(hipStreamCreateWithFlags)(&streams[device], hipStreamNonBlocking) != hipSuccess) return nullptr;
    return streams[device];
}

// The BLAS libraries launch on the stream they were given through calls of HIP's that these queues do not take. They get HIP's own stream
// instead: a product waits for the queue, and the queue goes on when it is done.
std::shared_mutex products_mutex;
std::unordered_map<const void*, hipStream_t> products;      // the queue a BLAS handle was given
class Beside {
public:
    explicit Beside(hipStream_t stream) : other_(owns(stream) ? beside(device_of(stream)) : nullptr) {
        if (other_) (void)rad_stream_sync(reinterpret_cast<RadStream>(stream));
    }
    ~Beside() { if (other_) (void)SHIFTER_HIP(hipStreamSynchronize)(other_); }
    hipStream_t stream(hipStream_t given) const { return other_ ? other_ : given; }
private:
    hipStream_t other_;
};
hipStream_t queue_of(const void* handle) {
    if (!active()) return nullptr;
    std::shared_lock<std::shared_mutex> lock(products_mutex);
    const auto it = products.find(handle);
    return it == products.end() ? nullptr : it->second;
}

hipError_t create(hipStream_t* out, bool high) {
    RadStream stream = nullptr;
    if (!out) return hipErrorInvalidValue;
    if (rad_stream_create(&stream, high) < 0) return hipErrorOutOfMemory;
    *out = reinterpret_cast<hipStream_t>(stream);
    return hipSuccess;
}

} // namespace

void* stream_of_none() {
    static std::mutex mutex;
    static RadStream streams[64] = {};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= 64) return nullptr;
    std::lock_guard<std::mutex> lock(mutex);
    return streams[device] || rad_stream_create(&streams[device], 0) >= 0 ? streams[device] : nullptr;
}
bool active() { return path.load(std::memory_order_acquire) == 2; }
const char* submission() { return active() ? "aql" : "hip"; }
const char* select(bool queues) {
    int open = 0;
    if (queues) path.compare_exchange_strong(open, 3);
    return decide() ? "aql" : "hip";
}

hipError_t launch_through_hip(const void* kernel, dim3 grid, dim3 block, void** args, std::size_t shared, hipStream_t stream, const char* why) {
    static std::mutex mutex;
    static std::unordered_map<const void*, bool> told;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!told[kernel]) { told[kernel] = true; std::fprintf(stderr, "HIP submission: a kernel goes through HIP beside the queue: %s\n", why); }
    }
    const auto other = beside(device_of(stream));
    if (!other || rad_stream_sync(reinterpret_cast<RadStream>(stream)) < 0) return hipErrorLaunchFailure;
    const auto status = SHIFTER_HIP(hipLaunchKernel)(kernel, grid, block, args, shared, other);
    return status == hipSuccess ? SHIFTER_HIP(hipStreamSynchronize)(other) : status;
}

} // namespace shifter_native::aql

using namespace shifter_native::aql;
static RadStream rad_of(hipStream_t s) { return reinterpret_cast<RadStream>(s); }

extern "C" {

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned flags) {
    return decide() ? create(stream, false) : SHIFTER_HIP(hipStreamCreateWithFlags)(stream, flags);
}
hipError_t hipStreamCreate(hipStream_t* stream) { return decide() ? create(stream, false) : SHIFTER_HIP(hipStreamCreate)(stream); }
hipError_t hipStreamCreateWithPriority(hipStream_t* stream, unsigned flags, int priority) {
    return decide() ? create(stream, priority < 0) : SHIFTER_HIP(hipStreamCreateWithPriority)(stream, flags, priority);
}
hipError_t hipStreamDestroy(hipStream_t stream) {
    if (!owns(stream)) return SHIFTER_HIP(hipStreamDestroy)(stream);
    const int rc = rad_stream_sync(rad_of(stream));
    rad_stream_destroy(rad_of(stream));
    return result(rc);
}
int hipGetStreamDeviceId(hipStream_t stream) { return owns(stream) ? device_of(stream) : SHIFTER_HIP(hipGetStreamDeviceId)(stream); }
const char* hipKernelNameRefByPtr(const void* kernel, hipStream_t stream) {
    return SHIFTER_HIP(hipKernelNameRefByPtr)(kernel, owns(stream) ? nullptr : stream);
}
hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t* device) {
    if (!owns(stream)) return SHIFTER_HIP(hipStreamGetDevice)(stream, device);
    *device = device_of(stream);
    return hipSuccess;
}
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus* status) {
    if (!owns(stream)) return SHIFTER_HIP(hipStreamIsCapturing)(stream, status);
    *status = hipStreamCaptureStatusNone;
    return hipSuccess;
}
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
    return owns(stream) ? hipErrorNotSupported : SHIFTER_HIP(hipStreamBeginCapture)(stream, mode);
}
hipError_t hipGraphLaunch(hipGraphExec_t graph, hipStream_t stream) {
    return owns(stream) ? hipErrorNotSupported : SHIFTER_HIP(hipGraphLaunch)(graph, stream);
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
    if (!owns(stream)) {
        if (active()) {
            std::unique_lock<std::shared_mutex> lock(marks_mutex);
            if (const auto it = marks.find(event); it != marks.end()) it->second.ours = false;
        }
        return SHIFTER_HIP(hipEventRecord)(event, stream);
    }
    RadEvent mark = nullptr;
    {
        std::unique_lock<std::shared_mutex> lock(marks_mutex);
        auto& m = marks[event];
        if (!m.event && rad::aql_backend_if_present()->event_create(&m.event, RAD_EVENT_HOST_WAIT) < 0) return hipErrorOutOfMemory;
        m.ours = true;
        void* const into = woven_into(stream);
        m.on = into ? static_cast<hipStream_t>(into) : stream;
        m.woven = into != nullptr;
        m.place = held(stream);
        if (into) return hipSuccess;
        mark = m.event;
    }
    return result(rad::aql_backend_if_present()->event_record(mark, rad_of(stream)));
}
hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream, unsigned flags) {
    return owns(stream) ? hipEventRecord(event, stream) : SHIFTER_HIP(hipEventRecordWithFlags)(event, stream, flags);
}
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags) {
    bool behind = false;
    const auto mark = mark_of(event, stream, &behind);
    // The record is a barrier in the same queue: what follows starts behind it without a wait.
    if (mark && behind && owns(stream)) return hipSuccess;
    if (owns(stream)) return mark ? result(rad::aql_backend_if_present()->event_wait(queue_behind(stream), mark)) : SHIFTER_HIP(hipEventSynchronize)(event);
    return mark ? result(rad::aql_backend_if_present()->event_sync(mark)) : SHIFTER_HIP(hipStreamWaitEvent)(stream, event, flags);
}
hipError_t hipEventSynchronize(hipEvent_t event) {
    const auto mark = mark_of(event);
    return mark ? result(rad::aql_backend_if_present()->event_sync(mark)) : SHIFTER_HIP(hipEventSynchronize)(event);
}
hipError_t hipEventQuery(hipEvent_t event) {
    const auto mark = mark_of(event);
    if (!mark) return SHIFTER_HIP(hipEventQuery)(event);
    const int done = rad::aql_backend_if_present()->event_query(mark);
    return done < 0 ? hipErrorLaunchFailure : done ? hipSuccess : hipErrorNotReady;
}
hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
    const auto a = mark_of(start), b = mark_of(stop);
    if (!a || !b) return a || b ? hipErrorInvalidHandle : SHIFTER_HIP(hipEventElapsedTime)(ms, start, stop);
    return result(rad::aql_backend_if_present()->event_elapsed_ms(a, b, ms), hipErrorNotReady);
}
hipError_t hipEventDestroy(hipEvent_t event) {
    RadEvent mark = nullptr;
    if (active()) {
        std::unique_lock<std::shared_mutex> lock(marks_mutex);
        if (const auto it = marks.find(event); it != marks.end()) { mark = it->second.event; marks.erase(it); }
    }
    if (mark) rad::aql_backend_if_present()->event_destroy(mark);
    return SHIFTER_HIP(hipEventDestroy)(event);
}

hipError_t hipExtLaunchKernel(const void* kernel, dim3 grid, dim3 block, void** args, size_t shared, hipStream_t stream, hipEvent_t start,
                              hipEvent_t stop, int flags) {
    // The queue decides on the barrier itself, from what the kernel is and what is in front of it.
    return owns(stream) ? hipLaunchKernel(kernel, grid, block, args, shared, stream)
                        : SHIFTER_HIP(hipExtLaunchKernel)(kernel, grid, block, args, shared, stream, start, stop, flags);
}
hipError_t hipLaunchCooperativeKernel(const void* kernel, dim3 grid, dim3 block, void** args, unsigned shared, hipStream_t stream) {
    const auto launch = next<hipError_t(const void*, dim3, dim3, void**, unsigned, hipStream_t)>("hipLaunchCooperativeKernel");
    if (!owns(stream)) return launch(kernel, grid, block, args, shared, stream);
    // The blocks of such a grid wait for each other through an object that only HIP's own cooperative launch sets up.
    const auto other = beside(device_of(stream));
    if (!other || rad_stream_sync(rad_of(stream)) < 0) return hipErrorLaunchFailure;
    const auto status = launch(kernel, grid, block, args, shared, other);
    return status == hipSuccess ? SHIFTER_HIP(hipStreamSynchronize)(other) : status;
}
hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t run, void* data) {
    if (!owns(stream)) return SHIFTER_HIP(hipLaunchHostFunc)(stream, run, data);
    if (rad_stream_sync(rad_of(stream)) < 0) return hipErrorLaunchFailure;
    run(data);
    return hipSuccess;
}
hipError_t hipMemcpyBatchAsync(void** to, void** from, size_t* bytes, size_t count, hipMemcpyAttributes* attributes, size_t* indices,
                               size_t attribute_count, size_t* failed, hipStream_t stream) {
    if (!owns(stream)) return SHIFTER_HIP(hipMemcpyBatchAsync)(to, from, bytes, count, attributes, indices, attribute_count, failed, stream);
    for (size_t i = 0; i < count; ++i)
        if (rad_memcpy_async(to[i], from[i], int64_t(bytes[i]), rad_of(stream)) < 0) { if (failed) *failed = i; return hipErrorInvalidValue; }
    return hipSuccess;
}
// HIP's own queue for calls without a stream would share the card with these (see hipMemset in radiance/device/aql.cpp).
hipError_t hipMemcpy(void* to, const void* from, size_t bytes, hipMemcpyKind kind) {
    if (!active()) return SHIFTER_HIP(hipMemcpy)(to, from, bytes, kind);
    if (!bytes) return hipSuccess;
    const auto stream = static_cast<RadStream>(stream_of_none());
    if (!stream) return hipErrorOutOfMemory;
    int rc = rad_memcpy_async(to, from, int64_t(bytes), stream);
    if (rc >= 0) rc = rad_stream_sync(stream);
    return result(rc, hipErrorInvalidValue);
}
// HIP waits for its own streams before it frees; it does not know these queues, and they remember what an address was.
static void settle_queues() {
    int device = 0;
    if (active() && hipGetDevice(&device) == hipSuccess) (void)drain_device(device);
}
#define SHIFTER_RELEASES(NAME, PARAMETERS, ...) hipError_t NAME PARAMETERS { \
        settle_queues(); const auto status = SHIFTER_HIP(NAME)(__VA_ARGS__); if (active()) forget_places(); return status; }
SHIFTER_RELEASES(hipFree, (void* p), p)
SHIFTER_RELEASES(hipHostFree, (void* p), p)
SHIFTER_RELEASES(hipHostUnregister, (void* p), p)
SHIFTER_RELEASES(hipMemUnmap, (void* p, size_t bytes), p, bytes)
SHIFTER_RELEASES(hipMemRelease, (hipMemGenericAllocationHandle_t handle), handle)
hipError_t hipDeviceSynchronize(void) {
    int device = 0;
    if (active() && hipGetDevice(&device) == hipSuccess && drain_device(device) < 0) return hipErrorLaunchFailure;
    return SHIFTER_HIP(hipDeviceSynchronize)();
}

hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream) {
    const bool queue = owns(stream);
    if (active()) {
        std::unique_lock<std::shared_mutex> lock(products_mutex);
        if (queue) products[handle] = stream; else products.erase(handle);
    }
    return SHIFTER_HIP(hipblasSetStream)(handle, queue ? beside(device_of(stream)) : stream);
}
hipblasStatus_t hipblasGemmEx(hipblasHandle_t handle, hipblasOperation_t trans_a, hipblasOperation_t trans_b, int m, int n, int k,
                              const void* alpha, const void* a, hipDataType a_type, int lda, const void* b, hipDataType b_type, int ldb,
                              const void* beta, void* c, hipDataType c_type, int ldc, hipblasComputeType_t compute, hipblasGemmAlgo_t flags) {
    const Beside order(queue_of(handle));
    return SHIFTER_HIP(hipblasGemmEx)(handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, beta, c, c_type, ldc, compute, flags);
}
hipblasStatus_t hipblasGemmStridedBatchedEx(hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB, int m, int n, int k, const void* alpha, const void* A, hipDataType aType, int lda, hipblasStride strideA, const void* B, hipDataType bType, int ldb, hipblasStride strideB, const void* beta, void* C, hipDataType cType, int ldc, hipblasStride strideC, int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    const Beside order(queue_of(handle));
    return SHIFTER_HIP(hipblasGemmStridedBatchedEx)(handle, transA, transB, m, n, k, alpha, A, aType, lda, strideA, B, bType, ldb, strideB, beta, C, cType, ldc, strideC, batchCount, computeType, algo);
}
hipblasStatus_t hipblasLtMatmul(hipblasLtHandle_t handle, hipblasLtMatmulDesc_t desc, const void* alpha, const void* a, hipblasLtMatrixLayout_t a_layout,
                                const void* b, hipblasLtMatrixLayout_t b_layout, const void* beta, const void* c, hipblasLtMatrixLayout_t c_layout,
                                void* d, hipblasLtMatrixLayout_t d_layout, const hipblasLtMatmulAlgo_t* algo, void* workspace, size_t bytes,
                                hipStream_t stream) {
    const Beside order(stream);
    return SHIFTER_HIP(hipblasLtMatmul)(handle, desc, alpha, a, a_layout, b, b_layout, beta, c, c_layout, d, d_layout, algo, workspace, bytes,
                                        order.stream(stream));
}

} // extern "C"
