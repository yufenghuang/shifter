#pragma once
// A stand-in for SYCL in host tests of the native chain: no card, no driver. Everything a queue is given is done during the call, on the host; memory is host
// memory. Only what the chain's own files (kernel.h, native/core) name.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace sycl {
struct context {};
namespace info {
namespace device { struct max_compute_units { using type = std::uint32_t; }; struct local_mem_size { using type = std::uint64_t; }; }
namespace event { struct command_execution_status {}; }
enum class event_command_status { submitted, running, complete };
}  // namespace info
struct device {
    template <class What> typename What::type get_info() const {
        if constexpr (std::is_same_v<What, info::device::max_compute_units>) return 256;
        else return 128 * 1024;
    }
};
// Every command that was submitted, in turn, with the commands that it waits for: the one in front of it on its queue, and what was set from outside.
struct host_command { long front = -1, outside = -1; };
inline std::vector<host_command>& host_commands() { static std::vector<host_command> all; return all; }
struct event {
    long command = -1;
    void wait_and_throw() const {}
    template <class> info::event_command_status get_info() const { return info::event_command_status::complete; }
};
using exception_list = std::vector<std::exception_ptr>;
struct property_list { template <class... P> property_list(P...) {} };
namespace property::queue { struct in_order {}; }
namespace ext::intel::property::queue { struct immediate_command_list {}; }

template <int N> struct range { std::size_t v[N]; range(std::size_t z, std::size_t y, std::size_t x) : v{z, y, x} {} };
template <int N> struct nd_range { range<N> global, local; nd_range(range<N> g, range<N> l) : global(g), local(l) {} };
template <int N> struct nd_item {
    std::size_t get_group(int) const { return 0; }
    std::size_t get_local_id(int) const { return 0; }
    std::size_t get_local_linear_id() const { return 0; }
};

class queue {
    struct State { std::optional<event> last; long outside = -1; };
    std::shared_ptr<State> state_ = std::make_shared<State>();                   // copies are the same queue
    event submitted(long outside = -1) {
        host_commands().push_back({state_->last ? state_->last->command : -1, outside >= 0 ? outside : std::exchange(state_->outside, -1)});
        return *(state_->last = event{long(host_commands().size()) - 1});
    }
public:
    queue() = default;
    template <class Handler> queue(const context&, const device&, Handler, const property_list&) {}
    context get_context() const { return {}; }
    device get_device() const { return {}; }
    bool is_in_order() const { return true; }
    bool ext_oneapi_empty() const { return true; }
    void wait_and_throw() {}
    std::optional<event> ext_oneapi_get_last_event() const { return state_->last; }
    event ext_oneapi_submit_barrier() { return submitted(); }
    event ext_oneapi_submit_barrier(const std::vector<event>& all) { return submitted(all.empty() ? -1 : all[0].command); }
    event memset(void* at, int v, std::size_t n) { std::memset(at, v, n); return submitted(); }
    event memcpy(void* to, const void* from, std::size_t n) { std::memmove(to, from, n); return submitted(); }
    template <class T> event fill(void* at, T v, std::size_t n) { for (std::size_t i = 0; i < n; ++i) static_cast<T*>(at)[i] = v; return submitted(); }
    void ext_oneapi_set_external_event(const event& e) { state_->outside = e.command; }
    template <class F> event single_task(const F& f) { f(); return submitted(); }
};
template <class T> T* aligned_alloc_device(std::size_t a, std::size_t n, const queue&) { return static_cast<T*>(std::aligned_alloc(a, (n * sizeof(T) + a - 1) / a * a)); }
template <class T> T* aligned_alloc_host(std::size_t a, std::size_t n, const queue& q) { return aligned_alloc_device<T>(a, n, q); }
inline void free(void* p, const context&) { std::free(p); }
}  // namespace sycl
