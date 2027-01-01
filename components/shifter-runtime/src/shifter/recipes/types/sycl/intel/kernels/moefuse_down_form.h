#pragma once
// The forms of the down projection and join (moefuse_down_xmx.cpp), for the host code that records it. No SYCL.
#include <cstddef>
#include <cstdint>

namespace moefuse {

// How passes of 2 to 8 rows run (moefuse_down_xmx.cpp): blocks 0 = jobs by thread number, 1 or 4 = by ticket in groups of so many blocks.
struct DownForm {
    int blocks = 0;
    bool rotate = false;            // the down launch rotates the gate/up output itself
    std::uint32_t ahead = 0;
    int registers = 256, threads = 32;
    bool links() const { return int8 && registers == 128; }        // a linked launch is moefuse_down_int8_linked.cpp whatever `threads` says
    bool int8 = false;              // the R9700's arithmetic (moefuse_down_int8.cpp)
};
const DownForm& down_form();
std::size_t down_forms();           // how many SHIFTER_B70_DOWN names: more than one only where a replay compares them
bool down_may_rotate();             // one of them does the rotation's work
// Args::flags of the down launch (and of a rotation launch in front of it): the rows are not rotated yet, a form that can does it.
constexpr std::uint32_t ROTATE_HERE = 64u;
// Whether 1 to 32 rows of routed experts in `bits` beside a shared expert in `shared` run on the INT8 form, whatever the gate's format: one read of an expert for
// all of its tokens. The other mixes keep the per-token kernels of moefuse_down_lanes.cpp.
bool down_int8_format(std::uint32_t bits, std::uint32_t shared);

}  // namespace moefuse
