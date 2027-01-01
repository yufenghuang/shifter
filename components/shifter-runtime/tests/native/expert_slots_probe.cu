// The CUDA slot kernels at any expert count, on real memory: which experts they stage, promote and retain, and whether
// the bytes that arrive are the expert's own.   expert_slots_probe <experts> <routes per token> <bytes of an expert>
#include "shifter/regions/shared/cuda/expert_slots.cu"

#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace shifter_native;
using namespace shifter_native::cuda_slots;

static void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
static void expect(bool value, const char* what) { if (!value) throw std::runtime_error(what); }

template<class T> struct Device {
    T* data = nullptr; std::size_t count;
    explicit Device(std::size_t n, int fill = 0) : count(n) { check(cudaMalloc(&data, n * sizeof(T))); check(cudaMemset(data, fill, n * sizeof(T))); }
    ~Device() { cudaFree(data); }
    std::vector<T> read() const { std::vector<T> out(count); check(cudaDeviceSynchronize()); check(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost)); return out; }
    void write(const std::vector<T>& v) { check(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};

int main(int argc, char** argv) try {
    const int experts = std::atoi(argv[1]), paths = std::atoi(argv[2]);
    const long long stride = std::atoll(argv[3]);
    const int quota = std::max(2, experts / 4);
    unsigned char* host = nullptr;                                     // the authoritative copy, read by the GPU
    check(cudaMallocHost(&host, experts * stride));
    for (int e = 0; e < experts; ++e) for (long long i = 0; i < stride; ++i) host[e * stride + i] = (unsigned char)(e * 31 + (e >> 8) * 7 + i * 13 + 1);
    const auto own = [&](const std::vector<unsigned char>& at, long long index, int e) { return std::equal(host + e * stride, host + (e + 1) * stride, at.begin() + index * stride); };

    Device<unsigned char> view(experts * stride), slots(experts * stride), resident((experts * stride >> 21) + 1);
    Device<int> map(experts, 0xff), reverse(experts, 0xff), jobs(2 * experts + 1), quota_word(1), counts(experts);
    Device<unsigned> stamps(experts), clock(3), epochs(experts);
    Device<float> heat(experts);
    Device<unsigned long long> stats(9);
    quota_word.write({quota});
    StageLayer stage{};
    stage.plane[0] = {host, view.data, resident.data, stride, int(resident.count)};
    stage.planes = 1; stage.host_chunks = int(resident.count);
    ExpertSlotLayer layer{};
    layer.planes[0] = {host, slots.data, stride, 0};
    layer.plane_count = 1;
    layer.slot_of_expert = map.data; layer.expert_of_slot = reverse.data; layer.stamp = stamps.data; layer.clock = clock.data;
    layer.heat = heat.data; layer.heat_epoch = epochs.data; layer.quota = quota_word.data; layer.jobs = jobs.data; layer.stats = stats.data;
    layer.policy = {0.9f, 1000};
    Device<StageLayer> stages(1); stages.write({stage});
    Device<ExpertSlotLayer> layers(1); layers.write({layer});

    std::mt19937 rng(experts);
    const auto visit = [&](int tokens) {                               // distinct experts per token, always with both ends
        std::vector<int> ids;
        for (int t = 0; t < tokens; ++t) {
            std::set<int> chosen{0, experts - 1};
            while (int(chosen.size()) < paths) chosen.insert(int(rng() % experts));
            ids.insert(ids.end(), chosen.begin(), chosen.end());
        }
        return ids;
    };
    const auto directory = [&](const char* what) {                     // both maps agree and every slot holds its expert
        const auto forward = map.read(), back = reverse.read();
        const auto bytes = slots.read();
        int held = 0;
        for (int e = 0; e < experts; ++e) if (forward[e] >= 0) { ++held; expect(forward[e] < quota && back[forward[e]] == e && own(bytes, forward[e], e), what); }
        return held;
    };

    // Adaptive replacement: every routed expert is served, from its slot or from staging, for many visits.
    std::vector<int> total(experts, 0);
    for (int step = 0; step < 12; ++step) {
        const auto ids = visit(1 + step % 3);
        for (int id : ids) ++total[id];
        Device<int> routes(ids.size()); routes.write(ids);
        check(cudaMemset(view.data, 0, view.count));
        check(resolve_expert_slots(layers.data, stages.data, 0, routes.data, int(ids.size()), experts, counts.data, true, nullptr));
        const auto held = directory("a promoted expert's bytes");
        expect(held <= quota, "more residents than slots");
        const auto forward = map.read(); const auto staged = view.read();
        for (int id : ids) expect(forward[id] >= 0 || own(staged, id, id), "a routed expert is neither resident nor staged");
        expect(jobs.read()[0] <= int(ids.size()), "more jobs than routes");
    }
    expect(counts.read() == total, "route counts");

    // Prefill selection: exactly the routed experts that have no slot, less those already staged ahead.
    const auto ids = visit(4);
    const std::set<int> routed(ids.begin(), ids.end());
    Device<int> routes(ids.size()); routes.write(ids);
    const int words = (experts + 31) / 32;
    Device<unsigned> selected(words + 1, 0xff);
    ExpertSelection ahead{};
    ahead[(experts - 1) / 32] |= 1u << ((experts - 1) % 32);
    check(cudaMemset(view.data, 0, view.count));
    check(stage_selected_slots(layers.data, stages.data, 0, experts, routes.data, int(ids.size()), selected.data, nullptr, ahead));
    const auto mask = selected.read();
    auto staged = view.read();
    const auto forward = map.read();
    expect(mask[words] == ~0u, "the selection wrote past its words");
    for (int e = 0; e < experts; ++e) {
        const bool wanted = routed.contains(e) && e != experts - 1;
        expect(bool(mask[e / 32] >> (e % 32) & 1) == wanted, "the selected experts");
        expect(own(staged, e, e) == (wanted && forward[e] < 0), "the staged experts");
    }
    check(cudaMemset(view.data, 0, view.count));
    check(stage_prefill_prediction(layers.data, stages.data, 0, experts, ahead, nullptr));
    staged = view.read();
    for (int e = 0; e < experts; ++e) expect(own(staged, e, e) == (e == experts - 1 && forward[e] < 0), "the predicted experts");

    // A wide step stages the whole layer; the prompt's most frequent experts then stay.
    check(stage_slot_layer(layers.data, stages.data, 0, experts, nullptr));
    staged = view.read();
    for (int e = 0; e < experts; ++e) expect(forward[e] >= 0 || own(staged, e, e), "a whole layer");
    std::vector<int> prompt = visit(16), frequency(experts, 0);
    for (int i = 0; i < 3; ++i) { prompt.push_back(experts - 1); prompt.push_back(experts / 2); }
    for (int id : prompt) ++frequency[id];
    Device<int> prompt_routes(prompt.size()); prompt_routes.write(prompt);
    check(cudaMemcpy(view.data, host, view.count, cudaMemcpyHostToDevice));
    check(retain_prefill_experts(layers.data, stages.data, 0, prompt_routes.data, int(prompt.size()), experts, nullptr));
    directory("a retained expert's bytes");
    std::vector<int> order(experts);
    for (int e = 0; e < experts; ++e) order[e] = e;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return expert_policy::precedes(frequency.data(), a, b); });
    const auto kept = map.read();
    for (int rank = 0; rank < quota; ++rank) expect(!frequency[order[rank]] || kept[order[rank]] >= 0, "a frequent expert was not retained");

    // Shared placement, one token: the misses are reported and the CPU's share is the lowest IDs.
    if (paths == 8) {
        const auto one = visit(1);
        Device<int> token(8); token.write(one);
        const assignment::Calibration cost{117, 300, 8, 0};
        check(resolve_expert_slots(layers.data, stages.data, 0, token.data, 8, experts, counts.data, false, nullptr, false, 5, 16, nullptr, true, cost));
        const auto list = jobs.read();
        std::vector<int> missed;
        for (int id : one) if (kept[id] < 0) missed.push_back(id);
        const auto host_share = assignment::cpu_count(cost, int(missed.size()), -1);
        expect(list[0] == int(missed.size()), "the misses of a token");
        for (int i = 0; i < list[0]; ++i) {
            const auto rank = std::find(missed.begin(), missed.end(), list[1 + 2 * i]) - missed.begin();
            expect(rank < long(missed.size()) && (list[2 + 2 * i] == -2) == (rank < host_share), "the owner of a miss");
        }
    }

    // What the kernels cannot hold is refused before a launch.
    expect(resolve_expert_slots(layers.data, stages.data, 0, routes.data, 8, kMaxSlotExperts + 1, nullptr, true, nullptr) == cudaErrorInvalidValue, "too many experts");
    expect(resolve_expert_slots(layers.data, stages.data, 0, routes.data, 10, experts, nullptr, true, nullptr, true, 4) == cudaErrorInvalidValue, "a width-one policy with another number of paths");
    expect(stage_selected_slots(layers.data, stages.data, 0, kMaxSlotExperts + 1, routes.data, 8, selected.data, nullptr) == cudaErrorInvalidValue, "too many selected experts");
    expect(retain_prefill_experts(layers.data, stages.data, 0, routes.data, 8, 0, nullptr) == cudaErrorInvalidValue, "no experts");
    cudaFreeHost(host);
    std::printf("ok\n");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
