#pragma once
// The development switch DRAFT_TIMES=1: the card's time of the drafts queued behind a window, and of what runs between them (verification).
#include <cstdio>

namespace shifter_native::runtime {
class DraftTimes {
public:
    // Begin and end of one draft in milliseconds on one clock of the card; `head`: the part of the draft that chooses the tokens, where known.
    void add(double begin, double end, double head = 0) {
        const double between = begin - last;
        if (last > 0 && between < 50) { rest += between; draft += end - begin; heads += head; ++rounds; }      // longer: another request
        last = end;
        if (rounds == 50) {
            std::fprintf(stderr, "draft times: %.3f ms draft, %.3f ms verification, %d rounds, head %.3f\n", draft / rounds, rest / rounds, rounds, heads / rounds);
            draft = rest = heads = 0;
            rounds = 0;
        }
    }
private:
    double last = 0, draft = 0, rest = 0, heads = 0;
    int rounds = 0;
};
}
