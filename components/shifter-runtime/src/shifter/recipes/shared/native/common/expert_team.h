#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <exception>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

namespace shifter_native {
// One foreground caller plus seven workers. Serialized jobs only. After a
// short active window sleep until the next miss rather than occupying idle CPUs.
class ExpertTeam {
    struct alignas(64) Lane {
        std::atomic<unsigned> done{0};
        std::exception_ptr failure;
    };
    std::array<Lane,7> lanes_{};
    std::chrono::microseconds active_{0};
    std::array<std::thread,7> threads_;
    const void* work_{};
    void (*invoke_)(const void*,unsigned){};
    alignas(64) std::atomic<unsigned> generation_{0};
    static inline void pause() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    bool warm_ = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // Monitor the actual work word. Periodic bounded wakes exercise the
    // vector unit even during sparse decode. Never require WAITPKG on other CPUs.
    __attribute__((target("waitpkg,avx,fma")))
    void wait_vector(unsigned last) {
        asm volatile("vxorps %%ymm0,%%ymm0,%%ymm0; vfmadd132ps %%ymm0,%%ymm0,%%ymm0" ::: "ymm0");
        _umonitor(&generation_);
        if (generation_.load(std::memory_order_acquire)==last)
            _umwait(0, __rdtsc()+40000);
    }
#endif
    static void pin(int cpu) {
#if defined(__linux__)
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu,&mask);
            sched_setaffinity(0,sizeof(mask),&mask);
        }
#endif
    }
    void loop(unsigned i,int core) noexcept {
        pin(core);
        unsigned last=0;
        while (true) {
            unsigned next;
            const auto deadline = std::chrono::steady_clock::now()+active_;
            while ((next=generation_.load(std::memory_order_acquire))==last) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    generation_.wait(last,std::memory_order_acquire);
                }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                else if (warm_) wait_vector(last);
#endif
                else {
                    for (int j=0;j<128 && generation_.load(std::memory_order_relaxed)==last;++j) pause();
                }
            }
            if(next==~0u) return;
            try { invoke_(work_,i+1); }
            catch (...) { lanes_[i].failure=std::current_exception(); }
            last=next;
            lanes_[i].done.store(next,std::memory_order_release);
        }
    }
    void stop() noexcept {
        generation_.store(~0u,std::memory_order_release);
        generation_.notify_all();
        for(auto& t:threads_) if(t.joinable()) t.join();
    }
public:
    // `affinity`: seven CPU IDs for the team, or null/empty for unpinned threads. `warm` keeps the AVX units
    // warm while a request is active (latency-sensitive decode on dedicated cores). `active_us`: how long idle
    // threads keep spinning after a request, or negative for the default (25 ms warm, 250 us otherwise).
    // The profile (dev_overrides) supplies all three through the primary; the team reads no environment.
    ExpertTeam(const char* affinity, bool warm, int active_us) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (warm) {
            unsigned a,b,c,d;
            warm_ = __get_cpuid_count(7,0,&a,&b,&c,&d) && (c & (1u << 5)) &&
                __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
        }
#endif
        active_=std::chrono::microseconds(warm_ ? 25000 : 250);
        if (active_us >= 0) {
            if (active_us > 50000) throw std::invalid_argument("invalid expert active window");
            active_=std::chrono::microseconds(active_us);
        }
        try {
            if (affinity && !*affinity) affinity=nullptr;
            for(unsigned i=0;i<7;i++){
                int core=-1;
                if(affinity){
                    char* end=nullptr;
                    const long id=std::strtol(affinity,&end,10);
                    if(id<0 || id>65535) throw std::invalid_argument("invalid CPU worker ID");
                    core=int(id);
                    if(end==affinity || core<0 || (i<6 ? *end!=',' : *end!=0))
                        throw std::invalid_argument("expected seven CPU worker IDs");
                    affinity=end+(*end!=0);
                }
                threads_[i]=std::thread(&ExpertTeam::loop,this,i,core);
            }
        } catch (...) {stop();throw;}
    }
    ~ExpertTeam(){stop();}
    template<class F> void run_rows(unsigned jobs, const F& fn) {
        run([&](unsigned lane) {
            for (unsigned i=lane; i<jobs; i+=8) fn(i);
        });
    }
    template<class F> void run(const F& fn) {
        work_=&fn;
        invoke_=[](const void* p,unsigned i){ (*static_cast<const F*>(p))(i); };
        unsigned next=generation_.load(std::memory_order_relaxed)+1;
        if(next==~0u) next=1;
        generation_.store(next,std::memory_order_release);
        generation_.notify_all();
        std::exception_ptr failure;
        try {fn(0);} catch (...) {failure=std::current_exception();}
        for(auto& lane:lanes_){
            while(lane.done.load(std::memory_order_acquire)!=next) pause();
            if(lane.failure) {failure=lane.failure;lane.failure={};}
        }
        if(failure) std::rethrow_exception(failure);
    }
};
}
