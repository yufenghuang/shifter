#include "shifter/recipes/shifter/qwen3_5/native/model.h"

namespace shifter_native::models::qwen3_5 {

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> bound,
                       std::vector<ExpertBankSource> banks,
                       artifact::MaterializedArtifact tail_backing)
    : definition_(std::move(definition)), backing_(std::move(backing)),
      tail_backing_(std::move(tail_backing)), bound_(std::move(bound)), banks_(std::move(banks)) {}

ModelShard::~ModelShard() = default;

} // namespace shifter_native::models::qwen3_5
