// The cache of kernel settings (kernels/cuda/common/host/launch.h) on a fake driver with two different GPUs.
// The 2x RTX 3060 Ti found settings kept once for the process: kernels on the second card were launched without them.
#include "shifter/kernels/cuda/common/host/launch.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace fake {
thread_local int current = 0;
std::map<std::pair<const void*, int>, int> attributes;      // (kernel, device) -> dynamic shared memory
int multiprocessors[2] = {38, 84};
}
int cudaGetDevice(int* device) { *device = fake::current; return 0; }
int cudaFuncSetAttribute(const void* kernel, int, int value) { fake::attributes[{kernel, fake::current}] = value; return 0; }

namespace ops = shifter_native::ops::common;
void kernel() {}
template <int Tag> void other_kernel() {}

#ifdef PROCESS_WIDE        // the defect: the first GPU's answer for every GPU
template <class Compute> int settings(Compute compute) { static const int value = compute(); return value; }
#else
template <class Compute> int settings(Compute compute) { return ops::per_device(compute); }
#endif

int occupancy() { return settings([] { return fake::multiprocessors[fake::current] * 1000; }); }
int shared() { return settings([] { cudaFuncSetAttribute((const void*)&kernel, 0, 65536); return 65536; }); }

void check(bool good, const std::string& what) {
    if (!good) { std::printf("%s\n", what.c_str()); std::exit(1); }
}

int main(int argc, char** argv) {
    const std::vector<int> order = argc > 1 && std::string(argv[1]) == "reversed" ? std::vector<int>{1, 0} : std::vector<int>{0, 1};
    for (int round = 0; round < 2; ++round)
        for (int device : order) {
            fake::current = device;
            check(occupancy() == fake::multiprocessors[device] * 1000, "device " + std::to_string(device) + " got another GPU's occupancy");
            shared();
            check(fake::attributes.count({(const void*)&kernel, device}), "device " + std::to_string(device) + " would launch an unconfigured kernel");
            check(ops::prepare_shared<65536, &other_kernel<0>>() == 65536, "shared memory size");
            check(fake::attributes.count({(const void*)&other_kernel<0>, device}), "prepare_shared left device " + std::to_string(device) + " out");
        }
    std::vector<std::thread> workers;       // both GPUs at once, first use on each thread
    std::atomic<int> wrong{0};
    for (int i = 0; i < 8; ++i) workers.emplace_back([&, i] {
        fake::current = i % 2;
        for (int n = 0; n < 1000; ++n)
            wrong += settings([] { return fake::multiprocessors[fake::current]; }) != fake::multiprocessors[i % 2];
    });
    for (auto& worker : workers) worker.join();
    check(!wrong, "two GPUs used at once mixed their settings");
    std::printf("ok\n");
}
