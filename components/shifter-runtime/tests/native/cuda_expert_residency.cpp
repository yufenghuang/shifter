// The CUDA expert cache as a recipe other than Qwen4 would use it: no model, no recipe header, synthetic weights.
// Layers may have no experts, experts of another size, or belong to another GPU. After every change each expert the
// directory names must have its own bytes in its slot, and the others must be readable from RAM.
//   cuda_expert_residency <file> <experts> <routes per token> <KiB of an expert's first operand> <RAM>
// RAM: 0 holds every expert, 1 a bounded pool, 2 a pool so small that some expert has no home, which must be refused.
#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/serving_memory.h"
#include "shifter/recipes/types/cuda/native/experts/bank.h"
#include "shifter/recipes/types/cuda/native/experts/residency.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

using namespace shifter_native;
using namespace shifter_native::cuda_experts;

static void expect(bool value, const std::string& what) { if (!value) throw std::runtime_error(what); }
static std::byte pattern(int layer, int side, int plane, int expert, std::size_t i) {
    return std::byte(layer * 101 + side * 53 + plane * 29 + expert * 7 + (expert >> 8) * 3 + i * 13 + (i >> 8) + 1);
}

static bool holds(const void* bytes, std::size_t size, int layer, int side, int plane, int expert) {
    static const auto base = [] { std::vector<unsigned char> b(8 << 20); for (std::size_t i = 0; i < b.size(); ++i) b[i] = (unsigned char)(i * 13 + (i >> 8)); return b; }();
    const auto offset = (unsigned char)(pattern(layer, side, plane, expert, 0));
    const auto* data = static_cast<const unsigned char*>(bytes);
    unsigned char wrong = 0;
    for (std::size_t i = 0; i < size; ++i) wrong |= (unsigned char)(data[i] ^ (unsigned char)(base[i] + offset));
    return !wrong;
}

int main(int argc, char** argv) try {
    expect(argc == 6, "arguments");
    const std::string path = argv[1];
    const int experts = std::atoi(argv[2]), paths = std::atoi(argv[3]);
    const std::size_t kib = std::atoi(argv[4]);
    const bool bounded = std::atoi(argv[5]), infeasible = std::atoi(argv[5]) == 2;
    constexpr int layers = 5;                                   // 0: dense; 3: another GPU's
    const Device device = Device::cuda(0);
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Two operands per expert: codes in RAM or the pool, scales in VRAM. Layer 4 has wider experts.
    std::vector<std::array<Bank, 2>> banks(layers);
    std::vector<std::array<Bank*, 2>> operands(layers, {nullptr, nullptr});
    const auto codes = [&](int layer, int side) { return (kib << 10) * (layer == 4 ? 2 : 1) / (side ? 2 : 1); };
    const std::size_t scales = 256;
    std::ofstream out(path, std::ios::binary);
    std::size_t at = 0;
    for (const int layer : {1, 2, 4}) for (int side = 0; side < 2; ++side) {
        auto& bank = banks[layer][side];
        bank.packed = true;
        bank.encoding = ops::PackedRowEncoding::SQ8;
        bank.shape = {experts, 16, int(codes(layer, side) / 16)};
        bank.rows = experts * 16;
        bank.width = bank.shape[2];
        std::vector<std::byte> q(codes(layer, side) * experts), co(scales * experts);
        for (int e = 0; e < experts; ++e) {
            for (std::size_t i = 0; i < q.size() / experts; ++i) q[e * (q.size() / experts) + i] = pattern(layer, side, 0, e, i);
            for (std::size_t i = 0; i < scales; ++i) co[e * scales + i] = pattern(layer, side, 1, e, i);
        }
        out.write(reinterpret_cast<const char*>(q.data()), std::streamsize(q.size()));
        BankField field;
        field.tiered = TieredBuffer(device, q.size(), !bounded);
        if (bounded) {
            field.file_source.dtype = DType::U8;
            field.file_source.bytes = q.size();
            field.file_source.row_bytes = q.size() / bank.rows;
            field.file_source.segments = {{at, std::size_t(bank.rows), field.file_source.row_bytes}};
        } else std::copy(q.begin(), q.end(), static_cast<std::byte*>(field.tiered.host_view()));
        at += q.size();
        bank.fields.emplace("q", std::move(field));
        if (layer != 2 || !side) {                  // a bank of layer 2 has no plane of scales, like a block format
            BankField small;
            small.gpu = DeviceBuffer(device, co.size());
            small.gpu.copy_from_host(co.data(), co.size());
            bank.fields.emplace("co", std::move(small));
        }
        operands[layer][side] = &bank;
    }
    out.close();

    // Inside a program's budget, as the engine runs it: what the cache maps has to be on the books of its region, after every change.
    const auto budget = runtime::make_budget(std::size_t(8) << 30, std::size_t(32) << 30, true, true,
                                             runtime::make_device_ledger(0, std::size_t(256) << 30), nullptr);
    const AllocationBudgetScope charged(budget);
    ExpertResidency cache(device, -1, [](LogLevel, std::string_view text) { std::fprintf(stderr, "%.*s\n", int(text.size()), text.data()); });
    std::size_t one = 0, whole = 0, block = 0;
    for (const int layer : {1, 2, 4}) {
        for (auto* bank : operands[layer]) cache.register_layer(layer, *bank, false);
        const auto size = codes(layer, 0) + codes(layer, 1);
        one += size + (layer == 2 ? 1 : 2) * scales; block = std::max(block, size);
    }
    whole = one * experts;
    // RAM for seven tenths of the experts, VRAM for the others and some more.
    if (bounded) cache.enable_pool(path, (128u << 20) + block * std::size_t(3 * (experts * (infeasible ? 2 : 7) / 10)) + 4096);
    for (const int wrong : {0, experts + 1}) {
        bool refused = false;
        try { ExpertResidency other(device, -1, {}); other.prepare_expert_slots(operands, experts, true, wrong); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "accepted an impossible number of routes");
    }
    cache.prepare_expert_slots(operands, experts, true, paths);
    expect(cache.direct_expert_slots(), "no slots");
    const auto floor = cache.staging_floor();
    cache.place_experts(floor + whole * 6 / 10, nullptr, experts);
    expect(cache.expert_slot_quota() > experts / 8, "a quota of " + std::to_string(cache.expert_slot_quota()));

    ExpertResidency::HostPolicy policy;
    policy.hysteresis = 1 << 12; policy.seed_tokens = 32;
    cache.configure_host_policy(policy);

    const auto check = [&](const char* when) {
        const auto region = budget->regions->row(cache.region().id());
        expect(region.held >= cache.device_bytes() && region.held > 0, "the region holds " + std::to_string(region.held) + " bytes, the cache " + std::to_string(cache.device_bytes()));
        expect(budget->regions->held_by(budget->owner()) <= budget->device_used.load() && !budget->regions->unbalanced(), "the region and the budget disagree");
        CUDA_CHECK(synchronize_device());
        std::vector<ExpertSlotLayer> tables(layers);
        CUDA_CHECK(cudaMemcpy(tables.data(), cache.expert_slots(), layers * sizeof(ExpertSlotLayer), cudaMemcpyDeviceToHost));
        int resident = 0;
        for (const int layer : {1, 2, 4}) {
            std::vector<int> forward(experts);
            CUDA_CHECK(cudaMemcpy(forward.data(), cache.expert_slot_map(layer), experts * sizeof(int), cudaMemcpyDeviceToHost));
            std::set<int> used;
            for (int e = 0; e < experts; ++e) {
                const auto name = std::string(when) + ": layer " + std::to_string(layer) + " expert " + std::to_string(e);
                if (forward[e] >= 0) {
                    ++resident;
                    expect(used.insert(forward[e]).second, name + " shares a slot");
                    for (int p = 0; p < tables[layer].plane_count; ++p) {       // codes and scales of each side in turn
                        const auto& plane = tables[layer].planes[p];
                        std::vector<std::byte> bytes(plane.stride);
                        CUDA_CHECK(cudaMemcpy(bytes.data(), plane.slots + forward[e] * plane.stride, bytes.size(), cudaMemcpyDeviceToHost));
                        expect(holds(bytes.data(), bytes.size(), layer, p / 2, p % 2, e), name + " has other bytes in its slot");
                    }
                } else if (bounded) {
                    for (int side = 0; side < 2; ++side) {
                        const auto table = cache.cpu_table(operands[layer][side]->at("q"));
                        expect(table.entries && table.entries[e], name + " is nowhere");
                        expect(holds(table.entries[e], std::size_t(table.stride), layer, side, 0, e), name + " has other bytes in RAM");
                    }
                }
            }
        }
        for (const int layer : {0, 3}) expect(!tables[layer].plane_count, "a layer without experts has slots");
        return resident;
    };

    // A prompt chunk's copies: every expert without a slot arrives in the layer's staging memory, by the copy engines.
    const auto stage = [&](const char* when) {
        std::vector<cuda_slots::StageLayer> stages(layers);
        CUDA_CHECK(synchronize_device());
        CUDA_CHECK(cudaMemcpy(stages.data(), cache.stage_tables(), layers * sizeof(stages[0]), cudaMemcpyDeviceToHost));
        for (const int layer : {1, 2, 4}) {
            std::vector<int> forward(experts);
            CUDA_CHECK(cudaMemcpy(forward.data(), cache.expert_slot_map(layer), experts * sizeof(int), cudaMemcpyDeviceToHost));
            const auto missing = std::count_if(forward.begin(), forward.end(), [](int slot) { return slot < 0; });
            expect(stages[layer].planes == 2, "a layer stages its two code planes");
            for (int p = 0; p < 2; ++p) CUDA_CHECK(cudaMemset(stages[layer].plane[p].view, 0xA5, std::size_t(stages[layer].plane[p].per_expert) * experts));
            cache.prefill_traffic(true);
            cache.stage_layer(layer, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto rows = cache.prefill_traffic(false);
            const auto name = std::string(when) + ": layer " + std::to_string(layer);
            expect(rows.size() == 1 && rows[0][0] == unsigned(layer) && rows[0][7] == (missing ? 1u : 0u), name + " did not use the copy engines");
            for (int p = 0; p < 2; ++p) {
                const auto stride = std::size_t(stages[layer].plane[p].per_expert);
                std::vector<std::byte> bytes(stride);
                for (int e = 0; e < experts; ++e) {
                    if (forward[e] >= 0) continue;
                    CUDA_CHECK(cudaMemcpy(bytes.data(), stages[layer].plane[p].view + e * stride, stride, cudaMemcpyDeviceToHost));
                    expect(holds(bytes.data(), stride, layer, p, 0, e), name + " expert " + std::to_string(e) + " was staged with other bytes");
                }
            }
        }
    };

    std::mt19937 rng(experts);
    std::vector<std::vector<int>> favourites(layers);
    const auto renew = [&] { for (auto& f : favourites) { f.assign(paths * 3, 0); for (auto& e : f) e = int(rng() % experts); f[0] = 0; f[1] = experts - 1; } };
    const auto routes = [&](int tokens) {
        std::vector<std::int32_t> counts(std::size_t(layers) * experts);
        for (const int layer : {1, 2, 4}) for (int t = 0; t < tokens; ++t) {
            std::set<int> chosen;
            while (int(chosen.size()) < paths) chosen.insert(rng() % 4 ? favourites[layer][rng() % favourites[layer].size()] : int(rng() % experts));
            for (int e : chosen) ++counts[std::size_t(layer) * experts + e];
        }
        return counts;
    };
    unsigned long long swaps = 0, exchanges = 0;
    std::array<int, 3> residents{};
    const std::array<std::size_t, 3> budgets{whole * 6 / 10, whole * 8 / 10, whole * 6 / 10};
    for (std::size_t round = 0; round < budgets.size(); ++round) {
        cache.begin_host_policy(stream);        // a resize may follow directly: no slot may keep an expert whose memory is gone
        cache.place_experts(floor + budgets[round], nullptr, experts);
        renew();
        expect(!cache.slot_directory_known(), "a directory nobody read");
        {   // with speculation the policy never publishes a directory: a chunk reads it back
            const ExpertResidency::SlotDirectory directory(cache, true, stream);
            expect(cache.slot_directory_known() != bounded, "the directory of a complete RAM copy can be read, a bounded store's cannot");
            if (!bounded) stage("before the fill");
        }
        expect(!cache.slot_directory_known(), "the directory outlived its chunk");
        cache.fill_host_policy(routes(32), 32, stream);
        const auto homes = cache.partial_statistics();
        std::fprintf(stderr, "%d slots per layer at first; experts in VRAM only %llu, RAM only %llu, both %llu, nowhere %llu\n", cache.expert_slot_quota(),
                     (unsigned long long)homes[2], (unsigned long long)homes[3], (unsigned long long)homes[4], (unsigned long long)homes[5]);
        expect(cache.host_policy_filled(), "the policy was not filled");
        if (infeasible) {
            bool refused = false;
            try { cache.seal_partial_store(); } catch (const std::runtime_error&) { refused = true; }
            expect(homes[5] && refused && !cache.gpu_serves_misses(), "accepted a placement that leaves an expert without a home");
            std::printf("ok: refused\n");
            return 0;
        }
        check("after the fill");
        stage("after the fill");
        if (bounded && !round) { cache.seal_partial_store(); expect(cache.gpu_serves_misses(), "an expert is not covered"); }
        for (int step = 0; step < 60; ++step) {
            if (step == 30) renew();
            cache.step_host_policy(routes(1), stream);
            if (step % 15 == 14) residents[round] = check("after a step");
        }
        swaps += cache.host_policy_statistics()[0];
        exchanges += cache.host_exchanges();
        // Only the file could refill what a smaller cache drops, and a sealed store does not read it.
        if (bounded) break;
    }
    expect(swaps > 10, "only " + std::to_string(swaps) + " swaps");
    expect(bounded ? exchanges > 0 : residents[1] > residents[0], "no exchange, or a larger budget held no more experts");
    if (!bounded) {     // No memory at all: the tier keeps the slot of every layer that the policy swaps through, and says so.
        cache.begin_host_policy(stream);
        const auto held = cache.place_experts(0, nullptr, experts);
        expect(cache.expert_slot_quota() == 1 && cache.staging_floor() > floor && held <= cache.staging_floor(), "the floor of the CPU path");
        cache.fill_host_policy(routes(32), 32, stream);
        for (int step = 0; step < 30; ++step) cache.step_host_policy(routes(1), stream);
        check("at the floor");
        cache.begin_host_policy(stream);
        cache.place_experts(floor + budgets.back(), nullptr, experts);
        cache.fill_host_policy(routes(32), 32, stream);
    }
    if (paths != ExpertResidency::kWidthOnePaths) {
        expect(!cache.set_compact_decode(true, stream, false), "compact decode with another number of routes");
        bool refused = false;
        try { cache.step_host_policy(routes(1), stream, true); } catch (const std::logic_error&) { refused = true; }
        expect(refused, "accepted a width-one report of another number of routes");
    }
    if (bounded) {      // an expert may be on the device alone: nothing may take its slot away, so the staging area is never lent
        std::vector<ExpertSlotLayer> tables(layers);
        CUDA_CHECK(cudaMemcpy(tables.data(), cache.expert_slots(), layers * sizeof(ExpertSlotLayer), cudaMemcpyDeviceToHost));
        for (int step = 0; step < 20; ++step) cache.share_staging(paths, stream);
        check("without a loan");
        cache.begin_host_policy(stream);        // back to the kernels' own directory
        for (int step = 0; step < 20; ++step) cache.share_staging(paths, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const int layer : {1, 2, 4}) {
            int quota = 0, lent = 1;
            CUDA_CHECK(cudaMemcpy(&quota, tables[layer].quota, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&lent, tables[layer].staging_lent, sizeof(int), cudaMemcpyDeviceToHost));
            expect(quota == cache.expert_slot_quota() && !lent, "a store with exclusive experts lends its staging area");
        }
        expect(cache.better_slot_layout(std::vector<double>(std::size_t(layers) * experts, 1), 1, 1e9).empty(), "a bounded store changed its layout");
    } else {            // slots per layer by heat, and the staging area as extra slots between prompt chunks
        cache.begin_host_policy(stream);
        cache.place_experts(floor + whole / 2, nullptr, experts);
        const int uniform = cache.expert_slot_quota();
        std::vector<double> heat(std::size_t(layers) * experts, 0);
        for (int e = 0; e < experts; ++e) {
            heat[1 * experts + e] = 1;                          // spread over every expert
            heat[2 * experts + e] = e < experts / 8;
            heat[4 * experts + e] = e < experts / 2;
        }
        cache.seed_expert_slots(heat, stream);
        const auto quotas_now = [&] {
            CUDA_CHECK(synchronize_device());
            std::vector<ExpertSlotLayer> tables(layers);
            CUDA_CHECK(cudaMemcpy(tables.data(), cache.expert_slots(), layers * sizeof(ExpertSlotLayer), cudaMemcpyDeviceToHost));
            std::vector<int> quotas(layers, 0);
            for (const int layer : {1, 2, 4}) CUDA_CHECK(cudaMemcpy(&quotas[layer], tables[layer].quota, sizeof(int), cudaMemcpyDeviceToHost));
            return quotas;
        };
        const auto total = [](const std::vector<int>& quotas) { return std::accumulate(quotas.begin(), quotas.end(), 0); };
        const auto held = cache.device_bytes();
        expect(cache.better_slot_layout(heat, 1e15, 1).empty(), "a layout that cannot repay its change");
        const auto layout = cache.better_slot_layout(heat, 1, 1e9);
        expect(!layout.empty() && layout[1] > uniform && layout[2] < uniform && layout[2] >= uniform / 2 && !layout[0] && !layout[3], "the layout does not follow the heat");
        expect(cache.apply_slot_layout(layout, heat, stream) <= floor + whole / 2 && cache.device_bytes() <= held, "the layout takes more memory");
        expect(quotas_now() == layout, "the kernels do not see the layout");
        check("after the spread");
        DeviceBuffer ids(device, paths * sizeof(int));
        std::vector<ExpertSlotLayer> tables(layers);
        CUDA_CHECK(cudaMemcpy(tables.data(), cache.expert_slots(), layers * sizeof(ExpertSlotLayer), cudaMemcpyDeviceToHost));
        const int* staging_lent = tables[1].staging_lent;
        const auto steps = [&](int count) {
            for (int step = 0; step < count; ++step) {
                cache.share_staging(paths, stream);
                for (const int layer : {1, 2, 4}) {
                    std::vector<int> chosen(paths);
                    const int first = int(rng() % experts);
                    for (int i = 0; i < paths; ++i) chosen[i] = (first + i * 7) % experts;
                    ids.copy_from_host(chosen.data(), ids.size());
                    CUDA_CHECK(cuda_slots::resolve_expert_slots(cache.expert_slots(), cache.stage_tables(), layer, static_cast<const int*>(ids.data()),
                                                                paths, experts, nullptr, cache.adaptive_expert_slots(), stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<int> forward(experts);
                    CUDA_CHECK(cudaMemcpy(forward.data(), cache.expert_slot_map(layer), experts * sizeof(int), cudaMemcpyDeviceToHost));
                    int lent = 0;
                    CUDA_CHECK(cudaMemcpy(&lent, staging_lent, sizeof(int), cudaMemcpyDeviceToHost));
                    if (lent) for (const int e : chosen) expect(forward[e] >= 0, "a routed expert has no slot after its step");
                }
            }
        };
        steps(400);
        const auto lent = quotas_now();
        expect(total(lent) > total(layout), "the staging area adds no slots");
        expect(cache.device_bytes() <= held, "the shared memory counts twice");
        expect(check("with the staging area as slots") > total(layout), "the extra slots stay empty");
        bool refused = false;
        try { cache.stage_layer(1, stream); } catch (const std::logic_error&) { refused = true; }
        expect(refused, "staged over the slots");
        // The hottest experts of each layer keep a slot when a prompt chunk takes the area back.
        std::vector<ExpertSlotLayer> now(layers);
        CUDA_CHECK(cudaMemcpy(now.data(), cache.expert_slots(), layers * sizeof(ExpertSlotLayer), cudaMemcpyDeviceToHost));
        std::vector<std::set<int>> hottest(layers);
        for (const int layer : {1, 2, 4}) {
            std::vector<float> value(experts);
            std::vector<unsigned> epoch(experts);
            std::vector<int> forward(experts), order;
            unsigned clock = 0;
            CUDA_CHECK(cudaMemcpy(value.data(), now[layer].heat, experts * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(epoch.data(), now[layer].heat_epoch, experts * sizeof(unsigned), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&clock, now[layer].clock, sizeof(clock), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(forward.data(), cache.expert_slot_map(layer), experts * sizeof(int), cudaMemcpyDeviceToHost));
            for (int e = 0; e < experts; ++e) {
                value[e] = float(experts::policy::decayed(experts::policy::Heat(value[e]), clock - epoch[e], now[layer].policy.rule));
                if (forward[e] >= 0) order.push_back(e);
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return value[a] > value[b]; });
            // The experts of the last step: far above the rounding of the decay.
            for (int i = 0; i < std::min(paths, layout[layer]); ++i) hottest[layer].insert(order[i]);
        }
        const auto prompt = [&](const char* when) {
            cache.share_staging(paths * experts, stream);
            const ExpertResidency::SlotDirectory directory(cache, true, stream);
            stage(when);
        };
        prompt("a prompt chunk takes the staging area back");
        expect(quotas_now() == layout, "the prompt chunk left extra slots");
        check("after the prompt chunk");
        for (const int layer : {1, 2, 4}) {
            std::vector<int> forward(experts);
            CUDA_CHECK(cudaMemcpy(forward.data(), cache.expert_slot_map(layer), experts * sizeof(int), cudaMemcpyDeviceToHost));
            for (const int e : hottest[layer]) expect(forward[e] >= 0, "a hot expert lost its slot with the staging area");
        }
        steps(400);
        cache.place_experts(floor + whole * 4 / 10, nullptr, experts);      // a resize while the area is lent
        expect(total(quotas_now()) < total(layout), "the resize kept the slots");
        check("after the resize");
        steps(400);
        check("with the staging area as slots again");
        cache.begin_host_policy(stream);
        for (const int layer : {1, 2, 4}) expect(quotas_now()[layer] == cache.expert_slot_quota(), "the policy does not start from the uniform layout");
        check("back to the uniform layout");
        std::fprintf(stderr, "%d slots in the layout, %d with the staging area\n", total(layout), total(lent));
    }
    std::printf("ok: %llu swaps, %llu exchanges, %d %d %d resident\n", swaps, exchanges, residents[0], residents[1], residents[2]);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
