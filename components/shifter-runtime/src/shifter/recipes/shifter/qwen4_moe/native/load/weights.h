#pragma once

#include "shifter/recipes/types/cuda/native/experts/bank.h"
#include "shifter/recipes/types/cuda/native/experts/residency.h"

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/host/file.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/shared/native/common/slot_directory.h"
#include "shifter/recipes/types/cuda/native/core/tiered.h"
#include "shifter/regions/shifter/qwen4_moe/native/rows.h"
#include "shifter/regions/shifter/qwen4_moe/native/projection_policy.h"
#include "shifter/weights/adapters/qwen4_bank.h"

#include <array>

#include <filesystem>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace shifter_native::models::qwen4_moe {

using cuda_experts::Bank;
using cuda_experts::BankField;
using cuda_experts::ExpertResidency;

inline ProjectionOperand projection_operand(const Bank& bank) {
    return {bank.rows, bank.width, bank.packed, bank.host_resident, bank.joined_codes != nullptr,
            bank.rotation_signs, bank.encoding, bank.tile_columns, bank.grouped};
}

// The mixers' projections: grouped SQ4/5/6 rows of these are re-encoded as SQ8 at load (widen_to_sq8), so every quant
// takes the fused GDN, attention and hyper-connection kernels.
inline bool widened_mixer(std::string_view name) {
    return name.starts_with("model.language_model.") && (name.find(".linear_attn.") != std::string_view::npos ||
        name.find(".self_attn.") != std::string_view::npos || name.find("hyper_connection") != std::string_view::npos);
}

class WeightBanks {
public:
    static std::size_t expert_staging_floor(const nlohmann::json& artifact);
    static std::size_t file_staging_requirement(const nlohmann::json& artifact, bool direct);
    static std::size_t host_weight_requirement(const nlohmann::json& artifact, bool tiered, bool file_engram);
    [[nodiscard]] std::size_t file_weight_bytes() const;
    static std::size_t resident_weight_bytes(const nlohmann::json& artifact, bool include_mtp, bool include_proposal);
    WeightBanks(const std::filesystem::path& path, const nlohmann::json& inventory, Device device, bool include_mtp, bool include_proposal = true,
                bool offload = false, bool file_engram = false, bool file_experts = false, int draft_tier = -1, bool direct_expert_io = false,
                DiagnosticSink diagnostics = {}, std::size_t expert_ram_bytes = 0,
                std::shared_ptr<host::PreparedExpertView> expert_store = {});
    ~WeightBanks();

    void prepare_experts(cudaStream_t stream);
    void prepare_expert_slots(int layers, int experts, int paths, bool adaptive);
    [[nodiscard]] auto& residency() { return residency_; }
    [[nodiscard]] const auto& residency() const { return residency_; }
    void join_sq8_codes(std::span<const std::string> names, cudaStream_t stream);
    // Re-encode grouped SQ banks as SQ8. Exact: a grouped code is a small integer times the row scale.
    void widen_to_sq8(std::span<const std::string> names);
    [[nodiscard]] const auto& entries() const { return banks_; }
    [[nodiscard]] const Bank& at(std::string_view name) const;
    [[nodiscard]] std::size_t host_bytes() const { return host_bytes_ + residency_.host_bytes(); }
    [[nodiscard]] std::size_t device_bytes() const { return device_bytes_ + residency_.device_bytes(); }

private:
    std::map<std::string, Bank, std::less<>> banks_;
    std::map<std::string, DeviceBuffer, std::less<>> transforms_;
    std::vector<DeviceBuffer> joined_codes_;
    std::size_t host_bytes_ = 0, device_bytes_ = 0;
    Device device_;
    ExpertResidency residency_;

};

nlohmann::json read_json(const std::filesystem::path& path);

} // namespace shifter_native::models::qwen4_moe
