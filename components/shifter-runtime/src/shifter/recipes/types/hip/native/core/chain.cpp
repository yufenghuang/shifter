#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"

#include <hip/hip_runtime.h>

#if __has_include(<cxxabi.h>)
#include <cxxabi.h>
#define SHIFTER_DEMANGLES
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

// Host bookkeeping of chained launches (see pdl.cuh): per stream, the device counter and what the
// counter reads when the last three links are done.
namespace shifter_native::pdl::chain {
namespace {

struct State {
    hipStream_t stream = nullptr;
    int mode = 0;
    ChainControl* control = nullptr;
    unsigned long long counts[3] = {0, 0, 0};   // the counter after the last link, the one before, and the one before that
    bool open = false;                 // the last launch on the stream was a link
    int depth = 0;                     // Scopes entered
    unsigned sequence = 0;             // links launched
    std::vector<const void*> kernels;  // check mode: the kernel of each of the last links, by sequence number
};

constexpr unsigned kHistory = 1u << 14;

std::mutex g_mutex;
std::vector<State> g_states;           // of every stream with chaining on

State* find(hipStream_t stream) {
    for (auto& s : g_states)
        if (s.stream == stream) return &s;
    return nullptr;
}

void check(hipError_t error, const char* what) {
    if (error != hipSuccess) throw std::runtime_error(std::string("chained launch: ") + what + ": " + hipGetErrorString(error));
}

} // namespace

void configure(hipStream_t stream, int mode) {
    if (!records_supported()) mode = 0;
    // The counter is allocated and freed outside the lock: a free waits for the card, and so for threads that launch meanwhile.
    void* control = nullptr;
    if (mode != 0 && !chain::mode(stream)) {
        // A device allocation is not a stream operation, but a graph capture in progress would reject it.
        check(hipMalloc(&control, sizeof(ChainControl)), "hipMalloc");
        check(hipMemset(control, 0, sizeof(ChainControl)), "hipMemset");
    }
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        State* state = find(stream);
        if (mode == 0) {
            if (!state) return;
            control = state->control;
            g_states.erase(g_states.begin() + (state - g_states.data()));
        } else {
            if (!state) {
                state = &g_states.emplace_back();
                state->stream = stream;
                state->control = static_cast<ChainControl*>(std::exchange(control, nullptr));
            }
            state->mode = mode;
            state->open = false;
            if (mode >= 2 && state->kernels.empty()) state->kernels.assign(kHistory, nullptr);
        }
    }
    if (control) (void)hipFree(control);
}

int mode(hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const State* state = find(stream);
    return state ? state->mode : 0;
}

void begin(hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (State* state = find(stream)) state->open = false;
}

bool active(hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const State* state = find(stream);
    return state && state->depth > 0;
}

bool free_running(hipStream_t stream) {
    if (aql::owns(stream)) return false;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        const State* state = find(stream);
        if (!state || (state->mode != 1 && state->mode != 4)) return false;
    }
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &capture) == hipSuccess && capture == hipStreamCaptureStatusNone;
}

Scope::Scope(hipStream_t stream, bool active, bool continued) : stream_(stream), entered_(false) {
    if (!active) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (State* state = find(stream)) {
        ++state->depth;
        if (!continued) state->open = false;
        entered_ = true;
    }
}

Scope::~Scope() {
    if (!entered_) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    // The chain stays open: the next scope either continues it or starts a new one (and a launch outside a
    // scope is an ordinary one, which the next scope's start closes the chain after).
    if (State* state = find(stream_)) --state->depth;
}

ChainToken acquire(hipStream_t stream, unsigned ctas, bool& any_order, const void* kernel) {
    any_order = false;
    std::lock_guard<std::mutex> lock(g_mutex);
    State* state = find(stream);
    if (!state) return {};
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone) {
        state->open = false;
        return {};
    }
    if (state->depth == 0) return {};
    ChainToken token;
    if (aql::owns(stream)) {        // the queue counts its own links and decides on the barrier
        void* counter = nullptr;
        if (!aql::next_link(stream, token.target, &counter)) return {};
        token.control = static_cast<ChainControl*>(counter);
        token.own = token.target[0] + ctas;
        token.sequence = state->sequence++;
        return token;
    }
    token.control = state->control;
    token.target[0] = state->counts[0];
    token.target[1] = state->counts[1];
    token.target[2] = state->counts[2];
    state->counts[2] = state->counts[1];
    state->counts[1] = state->counts[0];
    state->counts[0] += ctas;
    token.own = state->counts[0];
    token.sequence = state->sequence++;
    if (!state->kernels.empty()) state->kernels[token.sequence % kHistory] = kernel;
    any_order = state->open;
    state->open = true;
    if (state->mode == 4) token.flags |= kChainTime;
    else if (state->mode >= 2) token.flags |= kChainMark | (any_order ? kChainVerify : 0u);
    if (state->mode == 3) token.flags |= kChainDelay;
    return token;
}

void no_record(hipStream_t stream) {
    constexpr unsigned long long none[4] = {};
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) == hipSuccess && capture == hipStreamCaptureStatusNone) next_record(none);
}

namespace {

std::string kernel_name(const void* kernel, hipStream_t stream) {
    if (!kernel) return "?";
    const char* raw = hipKernelNameRefByPtr(kernel, stream);
    if (!raw) return "?";
    std::string name = raw;
#ifdef SHIFTER_DEMANGLES
    int status = 0;
    if (char* demangled = abi::__cxa_demangle(raw, nullptr, nullptr, &status)) {
        name = demangled;
        std::free(demangled);
    }
#endif
    if (name.size() > 120) name.resize(120);
    return name;
}

} // namespace

unsigned errors(hipStream_t stream, unsigned (*log)[4], unsigned capacity) {
    ChainControl* control = nullptr;
    std::vector<const void*> kernels;
    unsigned sequence = 0;
    int run_mode = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (auto& s : g_states)
            if (s.stream == stream && s.control) { control = s.control; kernels = s.kernels; sequence = s.sequence; run_mode = s.mode; break; }
    }
    if (!control) return 0;
    check(hipStreamSynchronize(stream), "hipStreamSynchronize");
    ChainControl host{};
    check(hipMemcpy(&host, control, sizeof(host), hipMemcpyDeviceToHost), "hipMemcpy");
    if (run_mode == 4 && !kernels.empty() && sequence > 260) {
        int device = 0, khz = 0;
        (void)hipGetDevice(&device);
        (void)hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device);
        const double us_per_tick = khz > 0 ? 1000.0 / khz : 0.01;
        const unsigned first = sequence - 250;
        const double base = double(host.times[first & 255].enter);
        double previous_last = 0;
        for (unsigned i = first; i < sequence; ++i) {
            const auto& t = host.times[i & 255];
            if (t.sequence != i + 1 || t.sequence_last != i + 1) continue;
            const auto at = [&](unsigned long long v) { return (double(v) - base) * us_per_tick; };
            const double enter = at(t.enter), wake = at(t.wake), enter_last = at(t.enter_last), wake_last = at(t.wake_last), last = at(t.last);
            // enter-/wake-prev_last: from the previous link's last signal to this link's first CTA entering / leaving its wait.
            // grid: from the first CTA's entry to the last CTA's entry (how long the grid took to become resident).
            std::fprintf(stderr,
                         "chain time: link %u  enter %9.2f  wake %9.2f  enter_last %9.2f  wake_last %9.2f  last %9.2f  |  enter-prev %7.2f  wake-prev %7.2f"
                         "  grid %7.2f  wake_spread %7.2f  work %7.2f  %s\n",
                         i, enter, wake, enter_last, wake_last, last, i == first ? 0.0 : enter - previous_last,
                         i == first ? 0.0 : wake - previous_last, enter_last - enter, wake_last - wake, last - wake_last,
                         kernel_name(kernels[i % kHistory], stream).c_str());
            previous_last = last;
        }
    }
    if (run_mode != 4 && !kernels.empty() && sequence > 64) {
        // The AQL headers of the last links: bit 8 is the barrier, bits 9-10 the acquire and 11-12 the release fence scope.
        for (unsigned i = sequence - 64; i < sequence; ++i) {
            const unsigned header = host.header[i & 255];
            std::fprintf(stderr, "chain header: link %u  header 0x%04x barrier %u acquire %u release %u  %s\n", i, header & 0xffffu,
                         (header >> 8) & 1u, (header >> 9) & 3u, (header >> 11) & 3u, kernel_name(kernels[i % kHistory], stream).c_str());
        }
    }
    for (unsigned i = 0; log && i < capacity && i < 32 && i < host.log_count; ++i) {
        log[i][0] = host.log[i][0];
        log[i][1] = host.log[i][1];
        log[i][2] = host.log[i][2];
        log[i][3] = host.log[i][3];
        if (!kernels.empty()) {
            const unsigned sequence = host.log[i][0];
            std::fprintf(stderr, "chain violation: link %u [%u CTAs x %u threads] %s  <-  %s\n", sequence,
                         host.log[i][2], host.log[i][3], kernel_name(kernels[sequence % kHistory], stream).c_str(),
                         kernel_name(sequence ? kernels[(sequence - 1) % kHistory] : nullptr, stream).c_str());
        }
    }
    return host.errors;
}

void reset(hipStream_t stream) {
    ChainControl* control = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (auto& s : g_states)
            if (s.stream == stream && s.control) {
                control = s.control;
                s.counts[0] = s.counts[1] = s.counts[2] = 0;
                s.sequence = 0;
                s.open = false;
                break;
            }
    }
    if (!control) return;
    check(hipStreamSynchronize(stream), "hipStreamSynchronize");
    check(hipMemset(control, 0, sizeof(ChainControl)), "hipMemset");
}

} // namespace shifter_native::pdl::chain
