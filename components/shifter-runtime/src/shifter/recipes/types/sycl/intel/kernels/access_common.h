#pragma once
// Range helpers for the access declarations (kernel.h: KernelAccess). Host only: nothing here reads a binding through
// Dispatch::binding, which would count as a use of it.
#include "../kernel.h"

namespace shifter_sycl::access {

using native::Access;
using native::Kind;
using native::Range;

inline const std::byte* at(const Dispatch& d, int binding, std::uint64_t byte = 0) {
    const View& v = d.bindings[binding];
    return v.base + v.offset + byte;
}
// the whole view, never written during a pass
inline Range weight(const Dispatch& d, int binding) { return {at(d, binding), d.bindings[binding].range, Access::read, Kind::weight}; }
// a bank of which an earlier launch names the part that is read; resident as the lane store says
inline Range bank(const Dispatch& d, int binding) { return {at(d, binding), d.bindings[binding].range, Access::read, Kind::named}; }
// state: `bytes` from byte `from` of the view
inline Range reads(const Dispatch& d, int binding, std::uint64_t from, std::uint64_t bytes) { return {at(d, binding, from), bytes, Access::read}; }
inline Range writes(const Dispatch& d, int binding, std::uint64_t from, std::uint64_t bytes) { return {at(d, binding, from), bytes, Access::write}; }
inline Range updates(const Dispatch& d, int binding, std::uint64_t from, std::uint64_t bytes) { return {at(d, binding, from), bytes, Access::update}; }

}  // namespace shifter_sycl::access
