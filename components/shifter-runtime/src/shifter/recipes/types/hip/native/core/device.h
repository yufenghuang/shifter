#pragma once
#include <utility>

#include "shifter/recipes/types/hip/native/core/device_capabilities.h"
#include "shifter/recipes/types/hip/native/core/memory.h"
#include "shifter/recipes/types/hip/native/core/platform.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace shifter_native {

struct ProcessDeviceAccount;

// Only Device allocations use this error; pinned Host allocation failures are distinct.
class DeviceAllocationError : public std::runtime_error {
public:
    DeviceAllocationError(const std::string& operation, std::size_t requested_bytes = 0);

    [[nodiscard]] std::size_t requested_bytes() const noexcept { return requested_bytes_; }

private:
    std::size_t requested_bytes_;
};

// Raw observations. available_bytes() is the platform's allocation-planning estimate.
struct DeviceMemorySnapshot {
    std::size_t cuda_free_bytes = 0, total_bytes = 0;
    std::size_t system_available_bytes = 0, system_total_bytes = 0;
    bool shared_physical_memory = false;

    [[nodiscard]] std::size_t available_bytes() const noexcept {
        if (!shared_physical_memory) return cuda_free_bytes;
        return system_available_bytes < total_bytes ? system_available_bytes : total_bytes;
    }
};

[[nodiscard]] DeviceMemorySnapshot device_memory_snapshot(Device);
[[nodiscard]] std::int64_t device_memory_growth(DeviceMemorySnapshot before,
                                                DeviceMemorySnapshot after);

// Physical capability for host launch APIs that receive only the active CUDA stream.
[[nodiscard]] int current_cuda_capability();

void cuda_check(hipError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::shifter_native::cuda_check((expr), #expr, __FILE__, __LINE__)

// Wait for all work on the current device, whoever queued it. CUDA forbids this while any stream of the device records a
// graph, on any thread, and spoils that graph. So the wait takes turns with the recordings of all models on the card.
[[nodiscard]] hipError_t synchronize_device() noexcept;

// The one way to unmap pages of virtual memory: it gives their memory back and counts, so that `flush_translations`, called behind every map,
// knows whether the card may still hold translations of addresses that led elsewhere (tiered.cu).
hipError_t unmap_pages(std::uintptr_t address, std::size_t bytes, int device);
void flush_translations(int device);

// Held while a stream records a graph. Recordings do not exclude each other.
class DeviceCaptureScope {
public:
    explicit DeviceCaptureScope(int device);
    ~DeviceCaptureScope();
    DeviceCaptureScope(const DeviceCaptureScope&)            = delete;
    DeviceCaptureScope& operator=(const DeviceCaptureScope&) = delete;

private:
    std::shared_ptr<ProcessDeviceAccount> account_;
};

// Borrowed execution context. Its stream and device facts have one owning source.
class CudaExecutionView {
public:
    [[nodiscard]] Device device() const noexcept { return device_; }

    [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

    [[nodiscard]] int multiprocessor_count() const noexcept { return capabilities_.multiprocessors; }

    [[nodiscard]] const DeviceCapabilities& capabilities() const noexcept { return capabilities_; }

private:
    friend struct DeviceContext;

    CudaExecutionView(Device device, hipStream_t stream, DeviceCapabilities capabilities) noexcept
        : device_(device), stream_(stream), capabilities_(capabilities) {}

    Device device_;
    hipStream_t stream_;
    DeviceCapabilities capabilities_;
};

struct DeviceContext {
    // The ceilings make kernel selection treat this card as a smaller one; zero uses what the card has.
    explicit DeviceContext(int device_id = 0, int capability_ceiling = 0, int multiprocessor_ceiling = 0,
                           int l2_ceiling_bytes = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;
    int compute_capability() const noexcept;
    [[nodiscard]] DeviceCapabilities capabilities() const noexcept;
    int multiprocessor_count() const noexcept;

    [[nodiscard]] Device device() const noexcept { return device_; }

    [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

    [[nodiscard]] hipStream_t transfer_stream() const noexcept { return transfer_stream_; }

    // Route work issued through this context to another stream; returns the previous one.
    // The owned stream must be restored before the context is destroyed.
    hipStream_t exchange_stream(hipStream_t stream) noexcept { std::swap(stream_, stream); return stream; }

    [[nodiscard]] const hipDeviceProp_t& properties() const noexcept { return props_; }

    CudaExecutionView execution_view() const noexcept;
    CudaExecutionView transfer_view() const noexcept;
    // Admit borrowed streams at their owner, before entering the execution chain.
    // nullptr denotes this device's legacy default stream; callers still bind the device.
    CudaExecutionView execution_view(hipStream_t borrowed_stream) const;
    std::size_t total_vram() const noexcept;
    const char* sync_mode() const;
    // Waits for the owned compute stream, not the transfer or borrowed streams.
    void synchronize() const;

private:
    Device device_;
    hipStream_t stream_          = nullptr;
    hipStream_t transfer_stream_ = nullptr;
    hipDeviceProp_t props_{};
    int capability_ceiling_ = 0;
};

// Allocation and transfer boundaries temporarily select their recorded device. Op launches
// run on a thread already bound by DeviceContext, without a per-launch CUDA device query.
class CudaDeviceScope {
public:
    explicit CudaDeviceScope(Device device);
    ~CudaDeviceScope();
    CudaDeviceScope(const CudaDeviceScope&)            = delete;
    CudaDeviceScope& operator=(const CudaDeviceScope&) = delete;

private:
    int previous_ = -1;
    bool changed_ = false;
};

// An additional nonblocking stream. Its owner orders and completes borrowed buffer uses.
// A High stream's pending blocks are dispatched before those of Normal streams as SMs free up;
// running blocks are not preempted.
enum class StreamPriority { Normal, High };
class CudaStream {
public:
    explicit CudaStream(const DeviceContext& device, StreamPriority priority = StreamPriority::Normal);
    // For what runs beside `main`: in `main`'s own queue where that is one of ours (aql::weave), else a stream like any other.
    CudaStream(const DeviceContext& device, hipStream_t main);
    ~CudaStream();
    CudaStream(const CudaStream&)            = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

private:
    Device device_;
    hipStream_t stream_ = nullptr;
};

class CudaEventTimer {
public:
    explicit CudaEventTimer(const DeviceContext& ctx);
    CudaEventTimer(const DeviceContext& ctx, hipStream_t stream);
    ~CudaEventTimer();

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    CudaEventTimer(CudaEventTimer&& other) noexcept;
    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();
    // Records externally observable timing nodes inside a Graph capture.
    void start_external();
    void record_stop_external();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
    hipStream_t stream_ = nullptr;
    hipEvent_t start_   = nullptr;
    hipEvent_t stop_    = nullptr;
};

// Reusable non-timing event for worker-driven asynchronous control transactions. The owning
// component records it after enqueueing one transfer batch and polls it from later boundaries.
class CudaCompletionEvent {
public:
    explicit CudaCompletionEvent(const DeviceContext& ctx);
    ~CudaCompletionEvent();

    CudaCompletionEvent(const CudaCompletionEvent&)            = delete;
    CudaCompletionEvent& operator=(const CudaCompletionEvent&) = delete;
    CudaCompletionEvent(CudaCompletionEvent&& other) noexcept;
    CudaCompletionEvent& operator=(CudaCompletionEvent&& other) noexcept;

    void record(hipStream_t stream);
    // Capture a record node observable by the host while later graph nodes are still running.
    // Only call during stream capture; this event must outlive every graph referencing it.
    void record_external(hipStream_t stream);
    void wait(hipStream_t stream) const;
    // Capture an external dependency. Record the current producer generation before replay.
    void wait_external(hipStream_t stream) const;
    [[nodiscard]] bool ready() const;
    void synchronize() const;

private:
    hipEvent_t event_ = nullptr;
};

} // namespace shifter_native
