#pragma once
// A typed launch: a kernel, its arguments (pointers and constants in one struct of the kernel's own), and its description (work.h).
//
//   struct Project { const std::byte* codes; const float* in; float* out; std::uint32_t tokens; };
//   void project(sycl::queue&, const Project&, const Link*);               // the kernel's entry; null link: an ordinary launch
//
//   Launch l = make<project>(Project{codes, in, out, tokens});
//   l.shape = {128, 8, 0, 128};
//   l.ranges = {weights(codes, bytes, 128, 65536), reads(in, n), writes(out, m)};
//   l.signals = 128; l.waits = true; l.early_bytes = 2 << 20;               // only what the entry really does with the link
//   chain.launch(l);
//
// A launch keeps a copy of its arguments: it can be recorded once and run many times. An entry must take everything it needs from
// its arguments during the call; the launch may be gone before the kernel runs.
#include "link.h"
#include "work.h"

#include <sycl/sycl.hpp>

#include <cstring>
#include <type_traits>

namespace shifter_sycl::native {

using Link = chain::Link;

struct Launch : Work {
    using Entry = void (*)(sycl::queue&, const void* arguments, const Link*);
    Entry entry = nullptr;
    std::vector<std::max_align_t> storage;
    template <class A> A& arguments() { return *reinterpret_cast<A*>(storage.data()); }           // to change a recorded launch's position, say
    template <class A> const A& arguments() const { return *reinterpret_cast<const A*>(storage.data()); }
    void operator()(sycl::queue& q, const Link* link = nullptr) const { entry(q, storage.data(), link); }
};

namespace detail {
template <class F> struct Arguments;
template <class A> struct Arguments<void (*)(sycl::queue&, const A&, const Link*)> { using type = A; };
}  // namespace detail

template <auto Kernel> Launch make(const typename detail::Arguments<decltype(Kernel)>::type& arguments) {
    using A = typename detail::Arguments<decltype(Kernel)>::type;
    static_assert(std::is_trivially_copyable_v<A> && alignof(A) <= alignof(std::max_align_t));
    Launch l;
    l.entry = [](sycl::queue& q, const void* a, const Link* link) { Kernel(q, *static_cast<const A*>(a), link); };
    l.storage.resize((sizeof(A) + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
    std::memcpy(l.storage.data(), &arguments, sizeof(A));
    return l;
}

template <class T> Range reads(const T* at, std::uint64_t count) { return {reinterpret_cast<const std::byte*>(at), count * sizeof(T), Access::read}; }
template <class T> Range writes(const T* at, std::uint64_t count) { return {reinterpret_cast<const std::byte*>(at), count * sizeof(T), Access::write}; }
template <class T> Range updates(const T* at, std::uint64_t count) { return {reinterpret_cast<const std::byte*>(at), count * sizeof(T), Access::update}; }
inline Range weights(const std::byte* at, std::uint64_t bytes, std::uint32_t blocks = 0, std::uint32_t block_bytes = 0, bool resident = true) {
    return {at, bytes, Access::read, Kind::weight, resident, blocks, block_bytes};
}
inline Range named_weights(const std::byte* bank, std::uint64_t bytes, bool resident = true) { return {bank, bytes, Access::read, Kind::named, resident}; }

// Copies and fills are launches too: ordinary ones, their size on the card not known.
struct Copy { void* to; const void* from; std::uint64_t bytes; };
struct Fill { std::uint32_t* at; std::uint64_t words; std::uint32_t value; };
inline void run_copy(sycl::queue& q, const Copy& a, const Link*) { q.memcpy(a.to, a.from, a.bytes); }
inline void run_fill(sycl::queue& q, const Fill& a, const Link*) { q.fill(a.at, a.value, a.words); }
inline Launch copy(void* to, const void* from, std::uint64_t bytes) {
    Launch l = make<run_copy>({to, from, bytes});
    l.name = "copy";
    l.ranges = {reads(static_cast<const std::byte*>(from), bytes), writes(static_cast<const std::byte*>(to), bytes)};
    return l;
}
inline Launch fill(std::uint32_t* at, std::uint64_t words, std::uint32_t value) {
    Launch l = make<run_fill>({at, words, value});
    l.name = "fill";
    l.ranges = {writes(at, words)};
    return l;
}

}  // namespace shifter_sycl::native
