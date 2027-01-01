#pragma once
// The queues of the native path: two in-order main lanes that launches take in turn (lane 0 is the engine's own queue), and a lane for weight readers that
// nothing waits for. Alternating matters: an in-order queue that also made the card's last submission waits for its own order with a stall that
// waits for EVERY running kernel, a reader too; with another lane's submission in between it waits for its own counter only.
//
// Teardown: every queue is waited for; only if every wait succeeded is memory released, and then the queue handles go. After a failed wait memory and
// handles stay for the life of the process: the card may still use them.
#include "ledger.h"

#include <sycl/sycl.hpp>

#include <atomic>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace shifter_sycl::native {

inline Card card_of(const sycl::device& d) {
    Card card;
    card.cores = d.get_info<sycl::info::device::max_compute_units>() / 8;        // eight vector engines a core
    card.slm = std::uint32_t(d.get_info<sycl::info::device::local_mem_size>());
    return card;
}

class Lanes {
public:
    explicit Lanes(const sycl::queue& engine) : state_(new State(engine)) {}
    Lanes(const Lanes&) = delete;
    Lanes& operator=(const Lanes&) = delete;
    ~Lanes() {
        if (!drain()) {
            std::fprintf(stderr, "native lanes: a queue failed while draining; its memory is kept\n");
            return;                                                              // state_ is not deleted, on purpose
        }
        for (void* p : state_->memory) sycl::free(p, state_->main[0].get_context());
        delete state_;
    }

    sycl::queue& main(std::uint32_t lane) { return state_->main[lane]; }
    sycl::queue& reader() { return state_->reader; }

    // Waits for every queue, also after one has failed. False if any of them ever did: nothing more on this card then.
    bool drain() noexcept {
        for (sycl::queue* q : {&state_->reader, &state_->main[1], &state_->main[0]}) {
            try { q->wait_and_throw(); } catch (...) { state_->failed = true; }
        }
        return !state_->failed;
    }
    bool failed() const { return state_->failed; }

    // A word that kernels name as the place of a result nobody reads, so that the compiler keeps their loads. Never written.
    std::uint32_t* sink() {
        if (!sink_) sink_ = device<std::uint32_t>(16);
        return sink_;
    }

    // Memory that lives as long as the lanes.
    template <class T> T* device(std::size_t count) { return keep(sycl::aligned_alloc_device<T>(64, count, state_->main[0])); }
    template <class T> T* host(std::size_t count) { return keep(sycl::aligned_alloc_host<T>(64, count, state_->main[0])); }

private:
    struct State {
        std::atomic<bool> failed{false};
        std::vector<void*> memory;
        sycl::queue main[2], reader;
        // Errors of the card arrive here; the default handler would end the process with work outstanding.
        explicit State(const sycl::queue& engine) : main{engine, lane(engine)}, reader(lane(engine)) {
            if (!engine.is_in_order()) throw std::invalid_argument("native lanes: the engine's queue is not in order");
        }
        sycl::queue lane(const sycl::queue& engine) {
            namespace queue = sycl::property::queue;
            using Immediate = sycl::ext::intel::property::queue::immediate_command_list;
            const sycl::property_list properties{queue::in_order{}, Immediate{}};
            return sycl::queue(engine.get_context(), engine.get_device(), [this](sycl::exception_list) { failed = true; }, properties);
        }
    };
    template <class T> T* keep(T* p) {
        if (!p) throw std::runtime_error("native lanes: allocation");
        state_->memory.push_back(p);
        return p;
    }
    State* state_;
    std::uint32_t* sink_ = nullptr;
};

}  // namespace shifter_sycl::native
