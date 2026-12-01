#pragma once

#include "shifter/recipes/shifter/qwen3_5/native/model.h"

namespace shifter_native::models::qwen3_5 {

// One local materialization. The Reader remains alive until materialize_model returns;
// the definition and all resulting storage survive independently of it.
class ResolvedLoadPlan {
public:
    ResolvedLoadPlan(ResolvedLoadPlan&&) noexcept            = default;
    ResolvedLoadPlan& operator=(ResolvedLoadPlan&&) noexcept = default;
    ResolvedLoadPlan(const ResolvedLoadPlan&)                = delete;
    ResolvedLoadPlan& operator=(const ResolvedLoadPlan&)     = delete;

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const artifact::MaterializationPlan& materialization() const {
        return materialization_;
    }
    [[nodiscard]] const artifact::MaterializationPlan* tail_materialization() const {
        return tail_materialization_ ? &*tail_materialization_ : nullptr;
    }

private:
    friend ResolvedLoadPlan resolve_load(const artifact::Reader&,
                                         std::shared_ptr<const ModelDefinition>, Device,
                                         std::optional<Device>, std::optional<Device>,
                                         std::size_t);
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*, const artifact::DirectSqInputs*,
                                                         DeviceContext*);
    ResolvedLoadPlan(const artifact::Reader&, std::shared_ptr<const ModelDefinition>,
                     artifact::MaterializationPlan, std::vector<Device>, std::vector<Device>,
                     std::optional<artifact::MaterializationPlan> = {}, std::optional<Device> = {});
    const artifact::Reader* reader_;
    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializationPlan materialization_;
    std::vector<Device> devices_, bank_devices_;
    std::optional<artifact::MaterializationPlan> tail_materialization_;
    std::optional<Device> tail_;
};

[[nodiscard]] ResolvedLoadPlan resolve_load(const artifact::Reader&,
                                            std::shared_ptr<const ModelDefinition>, Device,
                                            std::optional<Device> main_experts = {},
                                            std::optional<Device> tail = {},
                                            std::size_t tail_first_layer = 0);
[[nodiscard]] std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                            const StartupObserver* observer = nullptr,
                                                           const artifact::DirectSqInputs* direct_sq = nullptr,
                                                           DeviceContext* tail_device = nullptr);

} // namespace shifter_native::models::qwen3_5
