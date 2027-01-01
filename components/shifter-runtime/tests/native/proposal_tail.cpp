// Replays the calls that test_draft_head.py writes to stdin through the native context rows and prints what each refresh left.
#include "shifter/native/host/proposal_tail.h"
#include <iostream>

int main() {
    int rows, reach, vocabulary, base, calls;
    std::cin >> rows >> reach >> vocabulary >> base >> calls;
    std::vector<bool> known(vocabulary);
    for (int i = 0; i < base; ++i) known[i] = true;
    shifter_native::host::ProposalTail tail(rows, reach);
    while (calls--) {
        int count, pending;
        std::cin >> count >> pending;
        if (count < 0) { tail.reset(); continue; }
        std::vector<int> history(count);
        for (int& token : history) std::cin >> token;
        std::cout << tail.refresh(history, pending, known);
        for (int token : tail.table()) std::cout << ' ' << token;
        std::cout << '\n';
    }
}
