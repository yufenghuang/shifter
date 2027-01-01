#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// The host-visible part of chained launches (see pdl.cuh for the device side and the launch).
namespace shifter_native::pdl {

// ---------------------------------------------------------------------------------------------
// Chained launch: programmatic dependent launch for HIP.
//
// A kernel that takes a trailing ChainToken parameter is a link of a chain. Within one stream, the
// links of a run are launched without the queue's barrier (hipExtAnyOrderLaunch), so a link is
// dispatched while its predecessors still run. Each link does what a CUDA consumer does under
// programmatic dependent launch: it reads what is immutable (weights, signs, gains), calls
// chain_wait, and only then touches what a predecessor writes; and every CTA of it calls chain_signal
// when it is done. The run's first link is launched with the barrier, so everything before it has
// finished.
//
// The device keeps one completion counter per stream: every CTA of a link adds one when it is done.
// A link's token carries what the counter reads once the 1st, 2nd, and 3rd link before it are
// complete, summed over all CTAs launched since the counter was set, so chain_wait(token, level)
// returns when the link `level + 1` places back and every link before it have finished and their
// writes are visible. Waiting on a link waits on the whole run behind it: each link waits for its own
// predecessor before it signals.
//
// The host side keeps the bookkeeping per stream (chain.cpp). A stream with chaining off, or a
// stream being captured into a graph, gets inactive tokens (control == nullptr): the kernels skip the
// wait and the signal and the launch is an ordinary one. Anything that is not a link and is
// submitted to a stream with chaining on must be announced by chain::begin(stream): the next link is
// then launched with the barrier. A launch through launch_dependent of a kernel without a token
// announces itself.
// ---------------------------------------------------------------------------------------------
struct alignas(64) ChainControl {
    unsigned long long done;         // CTAs of all links that have finished
    unsigned errors;                 // timeouts and violations of the launch order
    unsigned log_count;              // check mode: violations logged (the first 32 keep their details)
    unsigned pad[12];
    alignas(64) unsigned marker[64]; // check mode: the counter value a link reached, by queue slot
    unsigned log[32][4];             // check mode: launch number, queue slot, CTAs and threads a CTA of a link that did not follow its predecessor
    unsigned header[256];            // check mode: the AQL packet header and setup words of each link as its first CTA saw them, by launch number
    struct Times {                   // timeline mode: the wall clock (constant rate) around one link's waits and signals, by launch number
        unsigned long long enter;    //   CTA 0 reached its first wait
        unsigned long long wake;     //   CTA 0 left its last wait
        unsigned long long enter_last; // the CTA with the highest block number reached its first wait (the grid dispatches in order)
        unsigned long long wake_last;  // ... and left its last wait
        unsigned long long last;     //   the latest CTA signalled
        unsigned sequence;           //   launch number + 1 that wrote `enter` (the slot is reused every 256 launches)
        unsigned sequence_last;      //   the same for `enter_last`
    } times[256];
};

inline constexpr unsigned kChainMark = 1u;     // check mode: leave the counter value in the marker of the link's queue slot
inline constexpr unsigned kChainVerify = 2u;   // check mode, launched without the barrier: the marker in front must be the predecessor's
inline constexpr unsigned kChainDelay = 4u;    // fuzzing: pause after every wait
inline constexpr unsigned kChainTime = 8u;     // timeline mode: stamp the wall clock at the waits and the signals

struct ChainToken {
    ChainControl* control = nullptr;   // nullptr: not chained
    unsigned long long target[3] = {0, 0, 0};    // counter value when the links 1, 2 and 3 places back are done
    unsigned long long own = 0;        // counter value when this link is done
    unsigned flags = 0;
    unsigned sequence = 0;             // number of the launch on the stream (check mode)
};

namespace chain {

// mode 0: off. 1: chained launches. 2: chained launches that check the queue order of consecutive
// links and count the violations. 3: as 2, and every link pauses after its wait (exposes reads that
// come too early). 4: chained launches that stamp the wall clock at every wait and signal; errors()
// prints the timeline of the last links. Whoever turns chaining on for a stream turns it off, with the stream idle, before the stream goes.
void configure(hipStream_t stream, int mode);
int mode(hipStream_t stream);
// The next link of the stream is launched with the barrier.
void begin(hipStream_t stream);
// Links are chained only inside a Scope (and when the stream is configured for it): a launch outside
// one is an ordinary launch, so code that has not been checked for launches the chain does not know of
// is never affected. Entering a scope starts a new chain, unless `continued` says that nothing but links
// ran on the stream since the previous scope ended (the first link then waits for the last one of that scope
// instead of being launched behind the barrier). `active` false makes the scope empty.
bool active(hipStream_t stream);
// True when a kernel that reads immutable data and that nothing waits for (a weight read-ahead) may be
// launched without the barrier, beside the chain: chaining is on in mode 1 and the stream is not being captured.
bool free_running(hipStream_t stream);
class Scope {
public:
    Scope(hipStream_t stream, bool active = true, bool continued = false);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    hipStream_t stream_;
    bool entered_;
};
ChainToken acquire(hipStream_t stream, unsigned ctas, bool& any_order, const void* kernel = nullptr);
// Violations seen since configure(): synchronizes the stream. With `log`, the launch numbers and queue
// slots of the first `capacity` violations (the HIP runtime itself queues a packet every 512 and every
// 1,001 launches, which shows up as a violation of the link after it).
// With `log`, the violations are also written to stderr with the names of the link and of the link before it.
unsigned errors(hipStream_t stream, unsigned (*log)[4] = nullptr, unsigned capacity = 0);
// The next launch of this thread, if it goes without the barrier, takes no cache acquire from its packet (launch_fences.cpp): only for a
// kernel whose wait empties the vector and the scalar caches itself, as r4d_chain_wait does.
void acquires_itself(bool on);
// The next launch of this thread carries these 32 bytes at byte 992 of its argument slot (launch_fences.cpp): the chain record of
// r4d_chain.h.
void next_record(const void* record);
// The same place, empty, for a launch without a record of a kernel that reads one all the same. HIP's own argument ring ends at an unmapped
// page: the read behind the last arguments in it is a page fault. Nothing to do while the stream is captured, since a graph keeps 128 KiB
// behind its arguments.
void no_record(hipStream_t stream);
bool fences_installed();
// False where this build cannot write the record of a link (no_launch_fences.cpp): streams then never chain.
bool records_supported();
// Zeroes the counters; the stream must be idle.
void reset(hipStream_t stream);

} // namespace chain

} // namespace shifter_native::pdl
