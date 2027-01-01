#pragma once
// The INT8 gate/up projections of the routed and the shared experts with the SwiGLU (moefuse_gate_up_int8.cpp).
#include "../kernel.h"

namespace moefuse {

// Runs the gate/up launch of a pass of 1 to 8 rows (the plain formats: to 32) over lane banks with an SQ8 shared expert and returns true, or returns false and records
// nothing. `bits`: the routed format (4, 5, 14 or 17). Eight-bit activations
// (a8): by default the plain formats take it, the SIQ formats do not; SHIFTER_SYCL_MOE_GATE_UP=fp16 / a16 / a8 fix the form. The FP16 kernels take no link.
bool gate_up_int8(sycl::queue& queue, const shifter_sycl::Dispatch& d, int bits);
// What it does with Dispatch::link: a form with half the threads that waits first and signals last.
shifter_sycl::LinkUse gate_up_int8_link(const shifter_sycl::Dispatch& d, int bits);

}  // namespace moefuse
