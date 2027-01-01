// Replays a routing trace through the CUDA planner and prints what it admitted, for comparison with the policy reference.
//   expert_policy_probe <trace>     (the format of residency_policy.cpp, then "at layer expert slot" for the first placement)
// The slots hold no weights here: expert_slots_probe checks the bytes, this checks the decisions.
#include "shifter/regions/shared/cuda/expert_slots.cu"

#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace shifter_native;
using namespace shifter_native::cuda_slots;

static void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

template<class T> struct Device {
    T* data = nullptr; std::size_t count;
    explicit Device(std::size_t n, int fill = 0) : count(n) { check(cudaMalloc(&data, n * sizeof(T))); check(cudaMemset(data, fill, n * sizeof(T))); }
    ~Device() { cudaFree(data); }
    std::vector<T> read() const { std::vector<T> out(count); check(cudaDeviceSynchronize()); check(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost)); return out; }
    void write(const std::vector<T>& v) { check(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};

int main(int argc, char** argv) try {
    if (argc < 2) return 2;
    std::ifstream in(argv[1]);
    std::string line, tag;
    int layers = 0, experts = 0;
    SlotPolicy policy{.shared = true};
    std::vector<int> forward, reverse, quota;
    std::vector<std::vector<std::pair<int, std::vector<int>>>> steps;      // per step: layer, one id per routed row
    std::vector<std::vector<int>> visit;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        ls >> tag;
        if (tag == "G") {
            ls >> layers >> experts;
            forward.assign(std::size_t(layers) * experts, -1); reverse = forward; quota.assign(layers, 0);
        } else if (tag == "P") ls >> policy.rule.keep >> policy.rule.margin;
        else if (tag == "at") {
            int layer, expert, slot; ls >> layer >> expert >> slot;
            forward[layer * experts + expert] = slot; reverse[layer * experts + slot] = expert;
            quota[layer] = std::max(quota[layer], slot + 1);
        } else if (tag == "step") visit.assign(layers, {});
        else if (tag == "r" && !visit.empty()) {
            int layer, expert, count; ls >> layer >> expert >> count;
            visit[layer].insert(visit[layer].end(), count, expert);
        } else if (tag == "end") {
            auto& step = steps.emplace_back();
            for (int l = 0; l < layers; ++l) if (!visit[l].empty()) step.push_back({l, visit[l]});
        }
    }
    const std::size_t keys = std::size_t(layers) * experts;
    unsigned char* host = nullptr;
    check(cudaMallocHost(&host, experts * 16)); std::fill_n(host, experts * 16, 1);
    Device<unsigned char> view(experts * 16), slots(experts * 16), resident(1);
    Device<int> map(keys), back(keys), jobs(2 * experts + 1), quotas(layers), counts(experts);
    Device<unsigned> stamps(keys), clocks(3 * layers), epochs(keys);
    Device<float> heat(keys);
    Device<unsigned long long> stats(9);
    map.write(forward); back.write(reverse); quotas.write(quota);
    StageLayer stage{};
    stage.plane[0] = {host, view.data, resident.data, 16, 1};
    stage.planes = 1; stage.host_chunks = 1;
    std::vector<ExpertSlotLayer> tables(layers);
    for (int l = 0; l < layers; ++l) {
        auto& t = tables[l];
        t.planes[0] = {host, slots.data, 16, 0}; t.plane_count = 1;
        t.slot_of_expert = map.data + l * experts; t.expert_of_slot = back.data + l * experts; t.stamp = stamps.data + l * experts;
        t.clock = clocks.data + 3 * l; t.heat = heat.data + l * experts; t.heat_epoch = epochs.data + l * experts;
        t.quota = quotas.data + l; t.jobs = jobs.data; t.stats = stats.data; t.policy = policy;
    }
    Device<StageLayer> stages(layers); stages.write(std::vector<StageLayer>(layers, stage));
    Device<ExpertSlotLayer> device(layers); device.write(tables);
    for (std::size_t s = 0; s < steps.size(); ++s) {
        std::printf("step %zu\n", s);
        for (const auto& [layer, ids] : steps[s]) {
            Device<int> routes(ids.size()); routes.write(ids);
            check(resolve_expert_slots(device.data, stages.data, layer, routes.data, int(ids.size()), experts, counts.data, true, nullptr));
            const auto list = jobs.read();
            for (int i = 0; i < list[0]; ++i) {
                const int key = list[1 + 2 * i], slot = list[2 + 2 * i];
                if (slot < 0) { std::printf("stage %d %d\n", layer, key); continue; }
                auto& owner = reverse[layer * experts + slot];
                std::printf("adm %d %d %d\n", layer, key, owner);
                owner = key;
            }
            const auto now = back.read();
            if (now != reverse) throw std::runtime_error("the directory differs from the jobs it published");
        }
    }
    cudaFreeHost(host);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
