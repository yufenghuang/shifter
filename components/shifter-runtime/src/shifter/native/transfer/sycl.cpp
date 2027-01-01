// SYCL endpoint of runtime/transfer.py: an in-order queue, USM device buffers and one event per ticket.
#include <pybind11/pybind11.h>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

class SyclTransfer {
public:
    explicit SyclTransfer(const std::string& pci) : queue_(find(pci), sycl::property::queue::in_order{}) {}
    ~SyclTransfer() { close(); }

    std::uint64_t alloc(std::size_t size) {
        auto* pointer = sycl::malloc_device(size, queue_);
        if (!pointer) throw std::runtime_error("unable to allocate " + std::to_string(size) + " bytes of SYCL memory");
        buffers_.emplace(++next_, static_cast<char*>(pointer));
        return next_;
    }

    void free(std::uint64_t handle) {
        sycl::free(buffers_.at(handle), queue_);
        buffers_.erase(handle);
    }

    std::uint64_t register_host(std::uintptr_t address, std::size_t size) {
        try {
            sycl::ext::oneapi::experimental::prepare_for_device_copy(reinterpret_cast<void*>(address), size, queue_);
        } catch (const sycl::exception&) {
            return 0;
        }
        hosts_.emplace(++next_, reinterpret_cast<void*>(address));
        return next_;
    }

    void unregister_host(std::uint64_t handle) {
        sycl::ext::oneapi::experimental::release_from_device_copy(hosts_.at(handle), queue_);
        hosts_.erase(handle);
    }

    void upload(std::uint64_t, std::uintptr_t address, std::size_t, std::uint64_t handle, std::size_t offset,
                std::size_t size) {
        last_ = queue_.memcpy(buffers_.at(handle) + offset, reinterpret_cast<const void*>(address), size);
    }

    void download(std::uint64_t, std::uint64_t handle, std::size_t offset, std::uintptr_t address, std::size_t,
                  std::size_t size) {
        last_ = queue_.memcpy(reinterpret_cast<void*>(address), buffers_.at(handle) + offset, size);
    }

    void signal(std::uint64_t ticket) {
        events_.emplace_back(ticket, last_);
    }

    std::uint64_t completed() {
        using status = sycl::info::event_command_status;
        while (!events_.empty() &&
               events_.front().second.get_info<sycl::info::event::command_execution_status>() == status::complete) {
            events_.front().second.wait_and_throw();
            completed_ = events_.front().first;
            events_.pop_front();
        }
        return completed_;
    }

    // After a failure: whether every submitted copy has stopped accessing memory.
    bool idle() {
        try {
            return queue_.ext_oneapi_empty();
        } catch (const sycl::exception&) {
            return false;
        }
    }

    void close() {
        if (closed_) return;
        closed_ = true;
        queue_.wait();
        events_.clear();
        for (auto& [_, pointer] : hosts_)
            sycl::ext::oneapi::experimental::release_from_device_copy(pointer, queue_);
        for (auto& [_, pointer] : buffers_) sycl::free(pointer, queue_);
        hosts_.clear();
        buffers_.clear();
    }

private:
    static sycl::device find(const std::string& pci) {
        for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (device.has(sycl::aspect::ext_intel_pci_address) &&
                device.get_info<sycl::ext::intel::info::device::pci_address>() == pci)
                return device;
        }
        throw std::runtime_error("no SYCL GPU at " + pci);
    }

    sycl::queue queue_;
    sycl::event last_;
    std::deque<std::pair<std::uint64_t, sycl::event>> events_;
    std::map<std::uint64_t, char*> buffers_;
    std::map<std::uint64_t, void*> hosts_;
    std::uint64_t next_ = 0, completed_ = 0;
    bool closed_ = false;
};

}  // namespace

PYBIND11_MODULE(_transfer_sycl, module) {
    py::class_<SyclTransfer>(module, "Endpoint")
        .def(py::init<const std::string&>(), py::arg("pci"))
        .def("alloc", &SyclTransfer::alloc)
        .def("free", &SyclTransfer::free)
        .def("register_host", &SyclTransfer::register_host)
        .def("unregister_host", &SyclTransfer::unregister_host)
        .def("upload", &SyclTransfer::upload)
        .def("download", &SyclTransfer::download)
        .def("signal", &SyclTransfer::signal)
        .def("completed", &SyclTransfer::completed)
        .def("idle", &SyclTransfer::idle)
        .def("close", &SyclTransfer::close);
}
