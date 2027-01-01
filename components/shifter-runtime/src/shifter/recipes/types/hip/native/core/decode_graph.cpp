#include "shifter/recipes/types/hip/native/core/allocation_budget.h"
#include "shifter/recipes/types/hip/native/core/decode_graph.h"

#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/nvtx.h"

#include <cstdio>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace shifter_native {
namespace {

int current_device() {
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    return device;
}

void check_graph(hipError_t error, const char* operation) {
    if (error == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        throw DeviceAllocationError(operation);
    }
    cuda_check(error, operation, __FILE__, __LINE__);
}

void log_cuda_error(const char* op, hipError_t err) noexcept {
    if (err != hipSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, hipGetErrorName(err),
                     hipGetErrorString(err));
    }
}

void destroy_graph_exec(hipGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("hipGraphExecDestroy", hipGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(hipGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("hipGraphDestroy", hipGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(hipStream_t stream) noexcept {
    hipGraph_t discard = nullptr;
    log_cuda_error("hipStreamEndCapture(discard)", hipStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

void DecodeGraphSection::capture(hipStream_t stream, const std::function<void()>& body) {
    hipStreamCaptureStatus status;
    hipGraph_t graph = nullptr;
    check_graph(
        hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr, nullptr),
        "hipStreamGetCaptureInfo");
    if (status != hipStreamCaptureStatusActive)
        throw std::logic_error("a graph section requires an active parent capture");
    const auto nodes = [&] {
        std::size_t count = 0;
        check_graph(hipGraphGetNodes(graph, nullptr, &count), "hipGraphGetNodes");
        std::vector<hipGraphNode_t> result(count);
        check_graph(hipGraphGetNodes(graph, result.data(), &count), "hipGraphGetNodes");
        return result;
    };
    const auto before = nodes();
    nodes_.clear();
    enabled_ = true;
    body();
    for (auto node : nodes()) {
        if (std::find(before.begin(), before.end(), node) != before.end()) continue;
        hipGraphNodeType type;
        check_graph(hipGraphNodeGetType(node, &type), "hipGraphNodeGetType");
        if (type != hipGraphNodeTypeKernel && type != hipGraphNodeTypeMemcpy &&
            type != hipGraphNodeTypeMemset)
            throw std::logic_error(
                "a switchable graph section must contain only kernels or copies");
        nodes_.push_back(node);
    }
}

void DecodeGraphSection::set_enabled(const DecodeGraphExecutable& executable, bool enabled) {
    if (!executable.ready()) throw std::logic_error("graph section has no executable");
    if (enabled == enabled_) return;
    for (auto node : nodes_)
        check_graph(hipGraphNodeSetEnabled(executable.exec_, node, enabled),
                    "hipGraphNodeSetEnabled");
    enabled_ = enabled;
}

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_ = other.graph_;

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(hipStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    DecodeGraphCapture capture(stream);
    body();
    *this = capture.finish();
}

DecodeGraphChild DecodeGraphDefinition::append_to(hipStream_t stream) const {
    hipStreamCaptureStatus status;
    hipGraph_t parent                  = nullptr;
    const hipGraphNode_t* dependencies = nullptr;
    std::size_t count                   = 0;
    check_graph(
        hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &parent, &dependencies, &count),
        "hipStreamGetCaptureInfo");
    if (!ready() || status != hipStreamCaptureStatusActive)
        throw std::logic_error("appending a child requires a definition and active capture");
    DecodeGraphChild child;
    check_graph(hipGraphAddChildGraphNode(&child.node, parent, dependencies, count, graph_),
                "hipGraphAddChildGraphNode");
    check_graph(hipStreamUpdateCaptureDependencies(stream, &child.node, 1,
                                                    hipStreamSetCaptureDependencies),
                "hipStreamUpdateCaptureDependencies");
    return child;
}

DecodeGraphCapture::DecodeGraphCapture(hipStream_t stream)
    : device_(std::make_unique<DeviceCaptureScope>(current_device())), stream_(stream) {
    check_graph(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
                "hipStreamBeginCapture");
}

DecodeGraphCapture::~DecodeGraphCapture() {
    if (stream_) discard_capture(stream_);
}

DecodeGraphDefinition DecodeGraphCapture::finish() {
    if (!stream_) throw std::logic_error("CUDA Graph capture is already finished");
    DecodeGraphDefinition definition;
    const auto error = hipStreamEndCapture(stream_, &definition.graph_);
    stream_          = nullptr;
    device_.reset();
    check_graph(error, "hipStreamEndCapture");
    return definition;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept { destroy_graph(graph_); }

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_), memory_(std::move(other.memory_)) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    exec_       = other.exec_;
    other.exec_ = nullptr;
    memory_     = std::move(other.memory_);
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    // Instantiation allocates device memory no arena sees: measure it and charge it to the
    // budget in scope for the executable's lifetime.
    hipGraphExec_t exec  = nullptr;
    const auto account = process_device_account(current_device());
    const std::scoped_lock measuring(account->measuring);
    const auto before     = uncharged_device_memory();
    const hipError_t err = hipGraphInstantiateWithFlags(&exec, definition.graph_, 0);
    if (err != hipSuccess) {
        destroy_graph_exec(exec);
        check_graph(err, "hipGraphInstantiate");
    }
    try {
        const auto after = uncharged_device_memory();
        memory_ = DeviceReservation::measured(after > before ? static_cast<std::size_t>(after - before) : 0);
    } catch (const DeviceAllocationError&) {
        destroy_graph_exec(exec);
        throw;
    }
    exec_ = exec;
}

bool DecodeGraphExecutable::try_instantiate(const DecodeGraphDefinition& definition) {
    try {
        instantiate(definition);
        return true;
    } catch (const DeviceAllocationError&) {
        return false;
    }
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    hipGraphExecUpdateResult result{};
    hipGraphNode_t error_node = nullptr;
    const hipError_t err = hipGraphExecUpdate(exec_, definition.graph_, &error_node, &result);
    if (err == hipErrorOutOfMemory) check_graph(err, "hipGraphExecUpdate");
    if (err != hipSuccess || result != hipGraphExecUpdateSuccess) {
        throw std::runtime_error(
            "HIP graph executable update failed: " + std::string(hipGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result)) + ")");
    }
}

void DecodeGraphExecutable::update_child(DecodeGraphChild child,
                                         const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !child.node || !definition.ready())
        throw std::logic_error("CUDA Graph child update requires a node and definition");
    check_graph(hipGraphExecChildGraphNodeSetParams(exec_, child.node, definition.graph_),
                "hipGraphExecChildGraphNodeSetParams");
}

void DecodeGraphExecutable::upload(hipStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    const auto account = process_device_account(current_device());
    const std::scoped_lock measuring(account->measuring);
    const auto before = uncharged_device_memory();
    check_graph(hipGraphUpload(exec_, stream), "hipGraphUpload");
    const auto after = uncharged_device_memory();
    if (after > before) memory_.adopt(static_cast<std::size_t>(after - before));
}

void DecodeGraphExecutable::update_copies(const DecodeGraphDefinition& definition,
                                          const std::function<long long(const void*, const void*)>& bytes) {
    if (!ready() || !definition.graph_) return;
    std::size_t count = 0;
    check_graph(hipGraphGetNodes(definition.graph_, nullptr, &count), "hipGraphGetNodes");
    std::vector<hipGraphNode_t> nodes(count);
    check_graph(hipGraphGetNodes(definition.graph_, nodes.data(), &count), "hipGraphGetNodes");
    for (auto node : nodes) {
        hipGraphNodeType type{};
        check_graph(hipGraphNodeGetType(node, &type), "hipGraphNodeGetType");
        if (type != hipGraphNodeTypeMemcpy) continue;
        hipMemcpy3DParms p{};
        check_graph(hipGraphMemcpyNodeGetParams(node, &p), "hipGraphMemcpyNodeGetParams");
        if (p.extent.height != 1 || p.extent.depth != 1) continue;
        auto* destination = static_cast<char*>(p.dstPtr.ptr) + p.dstPos.x;
        const auto* source = static_cast<const char*>(p.srcPtr.ptr) + p.srcPos.x;
        const long long size = bytes(destination, source);
        if (size < 0) continue;
        if (size > 0)
            check_graph(hipGraphExecMemcpyNodeSetParams1D(exec_, node, destination, source, std::size_t(size), p.kind),
                        "hipGraphExecMemcpyNodeSetParams1D");
        check_graph(hipGraphNodeSetEnabled(exec_, node, size > 0), "hipGraphNodeSetEnabled");
    }
}

void DecodeGraphExecutable::launch(hipStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    check_graph(hipGraphLaunch(exec_, stream), "hipGraphLaunch");
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept {
    if (!exec_) return;
    int device = 0;
    log_cuda_error("hipGetDevice", hipGetDevice(&device));
    const DeviceMemoryChange change(device);
    destroy_graph_exec(exec_);
    memory_ = {};
}

} // namespace shifter_native
