#include "shifter/recipes/shifter/qwen3_5/native/load.h"

#include "shifter/recipes/shared/native/common/bindings.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"
#include "shifter/weights/native/views.h"

#include <cstdlib>

namespace shifter_native::models::qwen3_5 {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::vector<Device> devices, std::vector<Device> bank_devices,
                                   std::optional<artifact::MaterializationPlan> tail_materialization,
                                   std::optional<Device> tail)
    : reader_(&reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)), devices_(std::move(devices)),
      bank_devices_(std::move(bank_devices)),
      tail_materialization_(std::move(tail_materialization)), tail_(tail) {}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda,
                              std::optional<Device> main_experts, std::optional<Device> tail,
                              std::size_t tail_first_layer) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("model definition belongs to another artifact");
    const auto expert_device = main_experts.value_or(cuda);
    if (cuda.type() != DeviceType::CUDA ||
        (expert_device != cuda && expert_device != Device::cpu()))
        throw artifact::ArtifactError("weight placement requires the selected GPU or CPU");
    std::vector<Device> devices(definition->weight_data().size(), cuda);
    std::vector<Device> banks(definition->expert_banks().size(), cuda);
    for (const auto& layer : definition->weights().text.layers) {
        if (const auto* moe = std::get_if<MoeWeights>(&layer.ffn)) {
            banks[moe->bank.index] = expert_device;
            for (const auto& expert : moe->experts)
                for (const auto id : {expert.gate, expert.up, expert.down})
                    devices[id.index] = expert_device;
        }
    }
    for(size_t i=0;i<devices.size();++i){
        const auto& parts=definition->parameter({i}).binding.parts;
        bool generic=false;for(const auto& part:parts)generic|=quant_library::is_type(reader.geometry(part.object).format);
        if(generic)devices[i]=Device::cpu();
    }
    if (tail && *tail != cuda) {
        const std::string prefix = "text/layers/";
        for (std::size_t i = 0; i < devices.size(); ++i) {
            const auto& name = definition->parameter({i}).name;
            if (devices[i] != cuda) continue;
            if (std::getenv("SHIFTER_TAIL_TABLES") &&
                (name == "text/token_embedding" || name == "text/output_head")) {
                devices[i] = *tail;
                continue;
            }
            if (name.compare(0, prefix.size(), prefix) != 0) continue;
            if (std::stoul(name.substr(prefix.size())) >= tail_first_layer) devices[i] = *tail;
        }
    } else {
        tail.reset();
    }
    std::vector<artifact::PlacementRequest> requests, tail_requests;
    for (std::size_t i = 0; i < devices.size(); ++i)
        for (const auto& part : definition->parameter({i}).binding.parts) {
            const bool transfer = devices[i] == Device::cpu() &&
                                  !quant_library::is_type(reader.geometry(part.object).format);
            (tail && devices[i] == *tail ? tail_requests : requests)
                .push_back({part.object, devices[i], transfer ? artifact::HostAccess::CudaTransfer
                                                              : artifact::HostAccess::CpuOnly});
        }
    auto storage = artifact::plan_materialization(reader, requests);
    std::optional<artifact::MaterializationPlan> tail_storage;
    if (tail) {
        if (tail_requests.empty()) throw artifact::ArtifactError("second device receives no layers");
        tail_storage = artifact::plan_materialization(reader, tail_requests);
    }
    return {reader, std::move(definition), std::move(storage), std::move(devices),
            std::move(banks), std::move(tail_storage), tail};
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer,
                                              const artifact::DirectSqInputs* direct_sq,
                                              DeviceContext* tail_device) {
    if (!plan.definition_) throw artifact::ArtifactError("load plan was already consumed");
    auto definition = std::move(plan.definition_);
    auto backing    = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                            device.transfer_view(), observer, direct_sq);
    std::vector<PendingWeight> pending;
    pending.reserve(definition->weight_data().size());
    for (std::size_t i = 0; i < definition->weight_data().size(); ++i) {
        const auto& description = definition->weight_data()[i];
        pending.push_back(
            {definition->parameter({i}), description.uses, description.source_objects});
    }
    artifact::MaterializedArtifact tail_backing;
    if (plan.tail_materialization_) {
        if (!tail_device || tail_device->device() != *plan.tail_)
            throw artifact::ArtifactError("second device context does not match the load plan");
        tail_backing = artifact::materialize(*plan.reader_, std::move(*plan.tail_materialization_),
                                             tail_device->transfer_view(), observer, nullptr);
        device.bind_to_current_thread();
    }
    std::vector<BoundWeight> bound;
    bound.reserve(pending.size());
    for (std::size_t i = 0; i < pending.size(); ++i) {
        auto& item        = pending[i];
        const bool tailed = plan.tail_ && plan.devices_[i] == *plan.tail_;
        auto view = artifact::bind_view(item.reference, tailed ? tail_backing : backing,
                                        plan.devices_[i]);
        bound.push_back({std::move(item.reference.name), std::move(item.source_objects),
                         std::move(view), std::move(item.uses)});
    }
    auto banks = moe::bind_banks(definition->expert_banks(), backing, plan.bank_devices_);
    return std::unique_ptr<ModelShard>(new ModelShard(std::move(definition), std::move(backing),
                                                      std::move(bound), std::move(banks),
                                                      std::move(tail_backing)));
}

} // namespace shifter_native::models::qwen3_5
