#pragma once
// The recorder of one pass as the compute lane issues it (../captured_pass.h), and the check that running the list again gives the same bytes.
#include "../capture_check.h"
#include "../captured_pass.h"
#include "gpu.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shifter_sycl::gpu {

struct Op;

class PassRecorder {
public:
    // `checked`: a capture of the engine's queue that is run again (Gpu::capture_begin); else the list a chain plans from.
    PassRecorder(int rows, bool checked) : checked_(checked) { pass.rows = rows; }
    CapturedPass pass;

    bool checked() const { return checked_; }
    void start(sycl::queue& queue);                                 // in front of the first op of the pass
    void before(sycl::queue& queue, const Dispatch* dispatches, const Kernel* kernels, std::size_t count);
    // `ops[k]` is the op of dispatches[k]; `touched`: the bindings the launch functions read on the host
    void launch(const Op* const* ops, const Dispatch* dispatches, std::size_t count, std::uint32_t touched, Kernel kernel, FusedPair pair, MultiKernel multi);
    void transfer(CapturedOp::Kind kind, void* to, const void* from, std::uint64_t bytes, std::uint32_t word, const char* label);
    void other(const char* what);
    void order();

    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> temporaries;     // zero before the pass and before every replay
    std::atomic<std::uint64_t> copy_lane_ops{0};                    // not part of the list
    std::string finish(bool replay);

private:
    void zero_temporaries();
    std::string replay_and_compare();
    bool checked_;
    sycl::queue* queue_ = nullptr;
    CaptureCheck check_;
};

}  // namespace shifter_sycl::gpu
