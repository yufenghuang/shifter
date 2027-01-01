// The rounds of a RoundWorker run one after another, a wait sees what the round wrote, and one from inside the round returns at once.
#include "shifter/native/host/round_worker.h"
#include <chrono>
#include <iostream>

int main() {
    long done = 0, order = 0;
    {
        shifter_native::host::RoundWorker worker;
        worker.wait();
        for (int i = 0; i < 2000; ++i) {
            worker.start([&, i] {
                worker.wait();
                if (i % 500 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(70));     // past the spinning of the caller
                order += done == i;
                ++done;
            });
            if (i % 3) worker.wait();
            if (i % 3 && done != i + 1) return 1;
            if (i % 700 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));          // past that of the worker
        }
    }                                                                                              // the last round ends first
    std::cout << done << ' ' << order << '\n';
    return done != 2000 || order != 2000;
}
