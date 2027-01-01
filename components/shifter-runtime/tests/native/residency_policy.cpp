// Replays a routing trace through the shared placement policy and prints every transition, one per line, in the
// format that tests/test_residency_reference.py compares with the Python reference.
//   residency_policy_test <trace>
// Trace lines: "G layers experts device_bytes max_slots spares", "B bytes...", "P keep margin budget hysteresis lag
// seed_tokens ram_victims exchange", "seed tokens" then "r layer expert count [staging slot]"..., "fill", "step" then "r ..." lines, "end",
// "grant bytes" (between steps).
#include "shifter/recipes/shared/native/common/residency_policy.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

using namespace shifter_native::residency;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::ifstream in(argv[1]);
    Geometry geometry;
    Grants grants;
    Parameters parameters;
    std::unique_ptr<Residency> policy;
    std::string line;
    std::vector<Route> routes;
    int seed_tokens = 0;
    std::uint64_t ram_bytes = 0, ram_block = 0;
    enum { None, Seed, Step } mode = None;
    auto emit = [](const StepResult& r) {
        std::printf("step %lld %lld %lld\n", (long long)r.step, (long long)r.hits, (long long)r.misses);
        for (const auto& p : r.published)
            std::printf("pub %lld %d %d %d %d %d %d\n", (long long)p.step, p.layer, p.expert, p.slot, p.victim, p.victim_slot, int(p.move));
        for (const auto& a : r.admitted) std::printf("adm %d %d %d %d %d\n", a.layer, a.expert, a.slot, a.victim, a.victim_slot);
        for (const auto& s : r.issued)
            std::printf("iss %lld %lld %d %d %d %d %d\n", (long long)s.step, (long long)s.due, s.layer, s.expert, s.slot, s.victim, s.victim_slot);
    };
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "G") ls >> geometry.layers >> geometry.experts >> grants.device_bytes >> grants.max_slots >> grants.spares;
        else if (tag == "B") { std::uint64_t b; geometry.layer_bytes.clear(); while (ls >> b) geometry.layer_bytes.push_back(b); }
        else if (tag == "P") ls >> parameters.rule.keep >> parameters.rule.margin >> parameters.budget_bytes >> parameters.hysteresis >> parameters.lag >> parameters.seed_tokens >> parameters.ram_victims >> parameters.exchange;
        else if (tag == "R") ls >> ram_bytes >> ram_block;
        else if (tag == "seed") { ls >> seed_tokens; routes.clear(); mode = Seed; if (!policy) policy = std::make_unique<Residency>(geometry, grants, parameters); }
        else if (tag == "fill") {
            if (!policy) policy = std::make_unique<Residency>(geometry, grants, parameters);
            if (mode == Seed) policy->seed(routes, seed_tokens);
            mode = None;
            for (const auto& p : policy->fill()) std::printf("fill %d %d %d\n", p.layer, p.expert, p.slot);
            if (ram_bytes) {
                const auto kept = policy->plan_ram(ram_bytes, ram_block);
                for (std::size_t l = 0; l < kept.size(); ++l) {
                    std::printf("ram %zu", l);
                    for (int e : kept[l]) std::printf(" %d", e);
                    std::printf("\n");
                }
            }
        } else if (tag == "step") { routes.clear(); mode = Step; }
        else if (tag == "r") { Route r; ls >> r.layer >> r.expert >> r.count; if (!(ls >> r.staged)) r.staged = -1; routes.push_back(r); }
        else if (tag == "grant") {
            std::uint64_t bytes = 0;
            ls >> bytes;
            while (policy->busy())
                for (const auto& p : policy->publish_all()) std::printf("pub %lld %d %d %d %d %d %d\n", (long long)p.step, p.layer, p.expert, p.slot, p.victim, p.victim_slot, int(p.move));
            for (const auto& m : policy->resize(bytes)) std::printf("move %d %d %d %d\n", m.layer, m.expert, m.from, m.slot);
        }
        else if (tag == "end") { if (mode == Step) emit(policy->step(routes)); mode = None; }
    }
    return 0;
}
