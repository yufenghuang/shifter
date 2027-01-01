#pragma once
#include "expert_team.h"
#include "parallel_expert_rows.h"
#include "expert_policy.h"

namespace shifter_native {
// Per-visit CPU partition. Single caller, no allocation, with barriers at the
// two points where all rows of an expert's activation must be available.
// Backend callbacks own rounding, packed layout and the result destination.
class ExpertWorker {
    ExpertTeam* team_;
    TaskPool* pool_;
    unsigned count_, shards_;
public:
    ExpertWorker(ExpertTeam* team, TaskPool* pool, unsigned count, unsigned lanes)
        : team_(team), pool_(pool), count_(count), shards_(count ? (lanes+count-1)/count : 0) {
        if (!count || count>64 || !lanes || lanes>8 || (!team && !pool))
            throw std::invalid_argument("invalid CPU expert partition");
    }
    template<class Fn> void project(unsigned rows, const Fn& fn) const {
        const auto run = [&](unsigned task) {
            unsigned i=task/shards_, j=task%shards_;
            unsigned first=j*rows/shards_, end=(j+1)*rows/shards_;
            if(first<end) fn(i,first,end);
        };
        if(team_) team_->run_rows(count_*shards_,run);
        else parallel_expert_rows(*pool_,count_*shards_,run);
    }
};
}
