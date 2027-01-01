#pragma once

#include <hip/hip_runtime.h>

// Command submission of the AMD backend through HSA queues that Shifter owns, instead of through HIP.
//
// radiance/device/aql.cpp is Radiance's packet writer. A stream made while it is active is one of its queues; its handle travels as an
// ordinary hipStream_t, and the library that holds this code defines the HIP calls that take a stream, so launches, copies, fills, events
// and waits on such a stream become packets here. Everything on any other stream goes to HIP unchanged. The definitions are seen by the
// libraries of this backend only (it is loaded with local scope and linked in front of the HIP runtime).
//
// The path is chosen once, before the first stream, by select() or by SHIFTER_HIP_SUBMISSION=aql or hip, which goes first. Without either,
// or where the queues cannot be made, HIP submits.
namespace shifter_native::aql {

// The path in use: "aql" or "hip". Decided by the first stream.
const char* submission();
// Asks for these queues or for HIP, and returns the path in use: what was decided before stays.
const char* select(bool queues);
bool active();
// True for a stream that is one of these queues.
bool owns(const void* stream);
int device_of(const void* stream);
// A stream for what runs beside `main`, in the same queue: its launches wait, and each starts beside the next launch on `main` that waits for
// everything before it. Two queues do not serve: where the firmware puts both on one pipe of the packet processor, that takes turns of about
// 15 us between them, and each kernel that waits for the one in front starts so much later. A wait of `main` for an event of the woven stream
// lets out what is still held; everything but launches and events happens on `main`. Null where `main` is not one of these queues.
void* weave(void* main);
void unweave(void* stream);
// The stream a woven one goes into, else null.
void* woven_into(const void* stream);
// The stream whose queue takes what is not a launch: for a woven one the one it goes into, once what it holds is out.
void* queue_behind(void* stream);
// How many launches a woven stream has taken so far, and the way out for those up to that number, each behind everything before it.
unsigned long long held(const void* stream);
int let_out(void* stream, unsigned long long upto = ~0ull);
// Packets written to the queue so far.
unsigned long long packets(const void* stream);
int drain_device(int device);
// The current card's one queue for copies and clears that name no stream. Null if it cannot be made.
void* stream_of_none();
// Memory was freed or unregistered outside the queues: what they remember of where addresses lie no longer holds.
void forget_places();
// The next launch of this thread touches nothing written, and writes nothing touched, since the last launch issued without this: it may
// start beside them. Its kernel must read the chain record (r4d_chain.h).
void next_overlaps();
// The next launch of this thread on `stream` is a kernel that waits for and signals `counter` by its own token (core/pdl.cuh): what the
// counter reads once the 1st, 2nd and 3rd link before it are done. False where the queue does not chain; the launch is then an ordinary one.
bool next_link(void* stream, unsigned long long target[3], void** counter);
// A kernel these queues do not take (arguments past a slot, a dynamic stack): HIP launches it, behind everything on the queue, and the
// queue waits for it.
hipError_t launch_through_hip(const void* kernel, dim3 grid, dim3 block, void** args, std::size_t shared, hipStream_t stream, const char* why);

} // namespace shifter_native::aql
