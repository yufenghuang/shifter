#pragma once
// The XMX down projection and MoE join (moefuse_down_xmx.cpp).
#include "../kernel.h"
#include "moefuse_down_form.h"

namespace moefuse {

// Runs the down projection and join of a pass of 1 to 8 rows (the narrow scratch layout) on the XMX engines and returns true, or
// returns false and records nothing (more than 8 rows). `packed`: the rotated hidden rows are BF16 pairs
// (moe_rotate_gate_output_bf16), otherwise floats (moe_rotate_wide).
bool down_join_xmx(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool packed);
// false with SHIFTER_SYCL_MOE_DOWN=scalar (the FMA kernels of moefuse_down_lanes.cpp)
bool down_xmx_enabled();

constexpr std::uint32_t kDownInt8Groups = 32, kDownInt8Slm = 72 * 512 + 72 * 256 + 72 * 4 + 32;
void down_join_int8_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool rotate);  // 128 registers, half the threads, takes a link
void down_join_int8_t64(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool rotate);     // 128 registers
void down_join_int8_format(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool rotate, int bits);     // the same for SQ4, SQ5, SQ6 and SQ8 experts
void down_join_int8(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool rotate);
void down_join_int8_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d, int bits = 4);   // 9 to 32 rows, rotation inside (moefuse_down_int8_wide.cpp)

}  // namespace moefuse
