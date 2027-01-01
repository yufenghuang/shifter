#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <utility>
#include <vector>

namespace shifter_native::ops::sycl_backend {

// How one execution context submits its kernels. The context owns this state; SubmissionScope makes it the calling thread's
// for the length of a call, so contexts on other threads, or interleaved on this one, never see it.
struct Submission {
    // An in-order queue already serializes kernels, so explicit event dependencies only add submission
    // cost and cannot be recorded into a SYCL graph (a default event is "outside" the graph).
    bool skip_dependencies = false;
    // An event every kernel submitted through depends() also waits for (set while a branch of independent work is submitted
    // to an out-of-order queue after the in-order queue's earlier work).
    const sycl::event* ambient = nullptr;
    std::array<sycl::event, 4> stage_events;   // the last chunked GDN call's stages, for its caller's timing report
};

namespace detail {
inline Submission*& bound_submission() {
    thread_local Submission* bound = nullptr;
    return bound;
}
}  // namespace detail

// The calling thread's submission state. Outside every scope: explicit dependencies, which are correct on any queue.
inline Submission& submission() {
    if (auto* bound = detail::bound_submission()) return *bound;
    thread_local Submission unbound;
    return unbound;
}

class SubmissionScope {
public:
    explicit SubmissionScope(Submission& state) : previous_(std::exchange(detail::bound_submission(), &state)) {}
    ~SubmissionScope() { detail::bound_submission() = previous_; }
    SubmissionScope(const SubmissionScope&) = delete;
    SubmissionScope& operator=(const SubmissionScope&) = delete;

private:
    Submission* previous_;
};

inline void depends(sycl::handler& handler, const sycl::event& event) {
    const auto& state = submission();
    if (!state.skip_dependencies) handler.depends_on(event);
    if (state.ambient) handler.depends_on(*state.ambient);
}

inline void depends(sycl::handler& handler, const std::vector<sycl::event>& events) {
    const auto& state = submission();
    if (!state.skip_dependencies) handler.depends_on(events);
    if (state.ambient) handler.depends_on(*state.ambient);
}

}  // namespace shifter_native::ops::sycl_backend
