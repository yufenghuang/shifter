#pragma once
// The kernels of the Intel engine: how one is registered under its name, what a launch hands it and what it says about itself.
//
// A launch has up to 12 operands (View: base, offset, range), a block of constants and the number of work-groups in x, y and z. x is the fastest
// dimension, which is SYCL's last: group (x, y, z) is nd_range dimension (2, 1, 0). The work-group and subgroup size, the local memory, the order of
// every reduction and what is fused belong to the kernel: a change to one of them may change results.
#include "native/core/link.h"
#include "native/core/work.h"
#include "view.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// SPIR-V OpBitFieldSExtract (SPV_KHR_bit_instructions): Mesa lowers the original kernels' bitfieldExtract(int, offset, count) to one `bfe`;
// the shl + ashr pair of the C++ expression takes two instructions (IGC does not fuse them when the offset is a runtime value).
// Declared at global scope: the SPIR-V translator recognises the __spirv_ prefix of the mangled name.
#ifdef __SYCL_DEVICE_ONLY__
extern __DPCPP_SYCL_EXTERNAL int __spirv_BitFieldSExtract(int base, int offset, int count);
extern __DPCPP_SYCL_EXTERNAL unsigned __spirv_BitFieldUExtract(unsigned base, int offset, int count);
#endif

namespace shifter_sycl {

// bitfieldExtract(int base, offset, count) of the original kernels: bits [offset, offset + count) of `base`, sign extended.
inline std::int32_t sbfe(std::int32_t base, std::uint32_t offset, std::uint32_t count) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_BitFieldSExtract(base, std::int32_t(offset), std::int32_t(count));
#else
    return std::int32_t(std::uint32_t(base) << (32 - offset - count)) >> (32 - count);
#endif
}

// bitfieldExtract(uint base, offset, count)
inline std::uint32_t ubfe(std::uint32_t base, std::uint32_t offset, std::uint32_t count) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_BitFieldUExtract(base, std::int32_t(offset), std::int32_t(count));
#else
    return (base >> offset) & ((1u << count) - 1u);
#endif
}

// The bindings the kernel functions launched on this host thread have read through Dispatch::binding (captured_pass.h).
inline std::uint32_t& touched_bindings() {
    static thread_local std::uint32_t mask = 0;
    return mask;
}

struct Dispatch {
    const View* bindings;          // 12 entries
    const void* push;
    std::uint32_t push_bytes;
    Groups groups;
    // For a kernel registered with SHIFTER_SYCL_DEVICE_INDIRECT: the three counts in device memory, which earlier work writes (groups is then
    // zero). The kernel launches an upper bound that it derives from its constants, and its work-groups beyond the counts return at once, so the
    // host never waits for them.
    const std::uint32_t* indirect = nullptr;
    // Set for a chained launch (native/pass/linked.h), only for a kernel with a LinkUse whose answer for this dispatch is not empty.
    const chain::Link* link = nullptr;
    template<class T> T constants() const {
        T value{};
        std::memcpy(&value, push, std::min<std::size_t>(sizeof(T), push_bytes));
        return value;
    }
    template<class T> T* binding(int index) const {
#ifndef __SYCL_DEVICE_ONLY__
        touched_bindings() |= 1u << index;
#endif
        return bindings[index].as<T>();
    }
};

using Kernel = void (*)(sycl::queue&, const Dispatch&);

inline std::map<std::string, Kernel>& registry() {
    static std::map<std::string, Kernel> kernels;
    return kernels;
}

inline Kernel find(const std::string& name) {
    const auto found = registry().find(name);
    if (found == registry().end()) throw std::runtime_error("no SYCL kernel " + name);
    return found->second;
}

struct Register {
    Register(const char* name, Kernel kernel) { registry()[name] = kernel; }
};

inline std::set<Kernel>& device_indirect() {
    static std::set<Kernel> kernels;
    return kernels;
}
struct RegisterDeviceIndirect {
    explicit RegisterDeviceIndirect(Kernel kernel) { device_indirect().insert(kernel); }
};

// What a kernel does with Dispatch::link for one dispatch, said by the file that holds the kernel (and by the same conditions the
// kernel itself branches on): the launch's signals, waits, early_bytes and shape (native/core/work.h). signals == 0 && !waits:
// the dispatch takes the ordinary kernel and ignores a link.
struct LinkUse {
    std::uint32_t signals = 0;          // adds to Link::arrived, on every way out
    bool waits = false;
    std::uint32_t early_bytes = 0;      // weights asked for in front of the wait, all threads together
    std::uint32_t threads = 0, slm = 0, registers = 128;     // of a work-group; slm in bytes
    std::uint32_t groups = 0;           // work-groups of the launch that is linked, as really launched; 0: not known
    std::uint32_t slm_unwaited = 0;     // local memory a group of a launch that signals and does not wait, where the kernel takes less then; 0: slm
};
using LinkUseOf = LinkUse (*)(const Dispatch&);
inline std::map<Kernel, LinkUseOf>& link_uses() {
    static std::map<Kernel, LinkUseOf> uses;
    return uses;
}
struct RegisterLinkUse {
    RegisterLinkUse(const char* name, LinkUseOf use) { link_uses()[find(name)] = use; }     // behind the kernel's SHIFTER_SYCL_KERNEL
};
inline LinkUse link_use(Kernel kernel, const Dispatch& d) {
    const auto found = link_uses().find(kernel);
    return found == link_uses().end() ? LinkUse{} : found->second(d);
}

// What a kernel does with one dispatch, said by the file that holds the kernel: the one truth of the capture, the live chain, the planner
// and the passes. `ranges` holds everything the launch reads or writes (native/core/work.h): weights are never written during a pass,
// `named` weights are banks of which an earlier launch names the part, state is exact to the byte written or read. The shape is the
// launch as really submitted (a kernel of two submissions: the larger). False: this kernel says nothing about this dispatch (more rows
// than it declares, a form without a declaration); the launch then runs beside nothing.
struct KernelAccess {
    native::Shape shape;
    std::vector<native::Range> ranges;
};
using AccessOf = bool (*)(const Dispatch&, KernelAccess&);
inline std::map<Kernel, AccessOf>& access_table() {
    static std::map<Kernel, AccessOf> table;
    return table;
}
// Kernels whose declaration was only read off the source: no pass with them went through the capture check yet. In a planned pass of the engine such a
// launch stays behind everything and nothing runs beside it.
inline std::set<Kernel>& unchecked_access() {
    static std::set<Kernel> kernels;
    return kernels;
}
enum class Checked : bool { no, yes };
struct RegisterAccess {
    RegisterAccess(const char* name, AccessOf of, Checked checked = Checked::yes) {        // behind the kernel's SHIFTER_SYCL_KERNEL
        access_table()[find(name)] = of;
        if (checked == Checked::no) unchecked_access().insert(find(name));
    }
};
// appends to `out`; false (and `out` unchanged) where nothing is declared
inline bool access_of(Kernel kernel, const Dispatch& d, KernelAccess& out) {
    const auto found = access_table().find(kernel);
    if (found == access_table().end()) return false;
    KernelAccess one;
    if (!found->second(d, one)) return false;
    out.shape = one.shape;
    out.ranges.insert(out.ranges.end(), one.ranges.begin(), one.ranges.end());
    return true;
}

// Fused launches of barrier-free groups. Some launches are recorded with no order between them (a GDN layer's
// gdn_ingress_slots and gdn_controls, the dense and narrow projections of a layer). A dependent
// launch on a SYCL graph costs about 5 us, and parallel graph branches cost more than they save on Level Zero (D62). A group
// runs as fewer launches instead: a pair of different kernels as one launch (SHIFTER_SYCL_FUSED), several dispatches of the
// same kernel as one launch over the concatenated work-groups (SHIFTER_SYCL_MULTI). The members are mutually unordered, so
// any grouping of them is valid; every body is the kernel's own, so results are bit-identical.
using FusedPair = void (*)(sycl::queue&, const Dispatch& first, const Dispatch& second);
using MultiKernel = void (*)(sycl::queue&, const Dispatch* dispatches, std::size_t count);

inline std::map<std::pair<Kernel, Kernel>, FusedPair>& fused_pairs() {
    static std::map<std::pair<Kernel, Kernel>, FusedPair> pairs;
    return pairs;
}
inline std::map<Kernel, MultiKernel>& multi_kernels() {
    static std::map<Kernel, MultiKernel> kernels;
    return kernels;
}
struct RegisterFused {
    RegisterFused(Kernel first, Kernel second, FusedPair fused) { fused_pairs()[{first, second}] = fused; }
};
struct RegisterMulti {
    RegisterMulti(Kernel kernel, MultiKernel multi) { multi_kernels()[kernel] = multi; }
};

// The nd_range of a launch with work-group size (lx, ly, lz) and counts `g`.
inline sycl::nd_range<3> range(const Groups& g, std::uint32_t lx, std::uint32_t ly = 1, std::uint32_t lz = 1) {
    return {sycl::range<3>(std::size_t(g.z) * lz, std::size_t(g.y) * ly, std::size_t(g.x) * lx), sycl::range<3>(lz, ly, lx)};
}

// The group, the thread in it and its index of a launch.
struct Ids {
    std::uint32_t gx, gy, gz, tx, ty, tz, index;
    explicit Ids(const sycl::nd_item<3>& it)
        : gx(std::uint32_t(it.get_group(2))), gy(std::uint32_t(it.get_group(1))), gz(std::uint32_t(it.get_group(0))),
          tx(std::uint32_t(it.get_local_id(2))), ty(std::uint32_t(it.get_local_id(1))), tz(std::uint32_t(it.get_local_id(0))),
          index(std::uint32_t(it.get_local_linear_id())) {}
};

// Which of a kernel's forms under test the next launches take: a replay of a captured pass sets it to compare them in turns. 0 in the engine.
inline int& replay_variant() {
    static int variant = 0;
    return variant;
}

}  // namespace shifter_sycl

#define SHIFTER_SYCL_KERNEL(name)                                                                       \
    static void shifter_sycl_kernel_##name(sycl::queue&, const ::shifter_sycl::Dispatch&);             \
    static ::shifter_sycl::Register shifter_sycl_register_##name(#name, &shifter_sycl_kernel_##name); \
    static void shifter_sycl_kernel_##name(sycl::queue& queue, const ::shifter_sycl::Dispatch& d)

// After SHIFTER_SYCL_KERNEL(name): the kernel reads indirect dispatch counts on the device (Dispatch::indirect).
#define SHIFTER_SYCL_DEVICE_INDIRECT(name) \
    static ::shifter_sycl::RegisterDeviceIndirect shifter_sycl_device_indirect_##name(&shifter_sycl_kernel_##name);

// After the two SHIFTER_SYCL_KERNELs: one launch for a group of the two (in either order); `first` is a dispatch of `a`.
#define SHIFTER_SYCL_FUSED(a, b)                                                                                              \
    static void shifter_sycl_fused_##a##_##b(sycl::queue&, const ::shifter_sycl::Dispatch&, const ::shifter_sycl::Dispatch&); \
    static ::shifter_sycl::RegisterFused shifter_sycl_fused_reg_##a##_##b(&shifter_sycl_kernel_##a, &shifter_sycl_kernel_##b, \
                                                                           &shifter_sycl_fused_##a##_##b);                    \
    static void shifter_sycl_fused_##a##_##b(sycl::queue& queue, const ::shifter_sycl::Dispatch& da, const ::shifter_sycl::Dispatch& db)

// After SHIFTER_SYCL_KERNEL(name): one launch for `count` unordered dispatches of the kernel (count <= 4).
#define SHIFTER_SYCL_MULTI(name)                                                                                                \
    static void shifter_sycl_multi_##name(sycl::queue&, const ::shifter_sycl::Dispatch*, std::size_t);                         \
    static ::shifter_sycl::RegisterMulti shifter_sycl_multi_reg_##name(&shifter_sycl_kernel_##name, &shifter_sycl_multi_##name); \
    static void shifter_sycl_multi_##name(sycl::queue& queue, const ::shifter_sycl::Dispatch* ds, std::size_t count)
