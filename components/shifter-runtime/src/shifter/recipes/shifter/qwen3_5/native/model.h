#pragma once

#include "shifter/recipes/shifter/qwen3_5/native/definition.h"

namespace shifter_native::models::qwen3_5 {

class ResolvedLoadPlan;

// Local immutable weight storage. Borrowers finish before its backing is released.
class ModelShard {
public:
    ~ModelShard();
    ModelShard(const ModelShard&)            = delete;
    ModelShard& operator=(const ModelShard&) = delete;

    [[nodiscard]] const WeightParent& device_object(artifact::ObjectHandle object) const {
        return tail_backing_.has_device(object) ? tail_backing_.device_parent(object)
                                                : backing_.device_parent(object);
    }
    [[nodiscard]] const artifact::MaterializationStats& tail_storage_stats() const {
        return tail_backing_.stats();
    }

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] ops::WeightInput input(WeightId id) const { return weight_input(bound_, id); }

    [[nodiscard]] ops::WeightInput input(WeightUseId id) const { return weight_input(bound_, id); }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const { return bound_; }

    [[nodiscard]] std::span<const ExpertBankSource> expert_banks() const { return banks_; }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*, const artifact::DirectSqInputs*,
                                                         DeviceContext*);
    ModelShard(std::shared_ptr<const ModelDefinition>, artifact::MaterializedArtifact,
               std::vector<BoundWeight>, std::vector<ExpertBankSource>,
               artifact::MaterializedArtifact tail_backing = {});

    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializedArtifact backing_;
    artifact::MaterializedArtifact tail_backing_;
    std::vector<BoundWeight> bound_;
    std::vector<ExpertBankSource> banks_;
};

} // namespace shifter_native::models::qwen3_5
