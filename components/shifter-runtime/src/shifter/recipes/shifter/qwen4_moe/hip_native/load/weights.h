#pragma once

#include "shifter/recipes/types/hip/native/experts/bank.h"
#include "shifter/recipes/types/hip/native/experts/residency.h"

#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include "shifter/native/host/file.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/dtype.h"
#include "shifter/recipes/shared/hip/common/slot_directory.h"
#include "shifter/recipes/types/hip/native/core/tiered.h"
#include "shifter/regions/shifter/qwen4_moe/hip/rows.h"
#include "shifter/regions/shifter/qwen4_moe/hip/projection_policy.h"
#include "shifter/weights/hip/adapters/qwen4_bank.h"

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

class WeightBanks {
public:
    static std::size_t file_staging_requirement(const nlohmann::json& artifact, bool direct);
    // What ExpertResidency::staging_floor() will be with the trunk's experts in RAM: known before anything is read.
    static std::size_t expert_staging_floor(const nlohmann::json& artifact);
    static std::size_t host_weight_requirement(const nlohmann::json& artifact, bool tiered, bool file_engram);
    [[nodiscard]] std::size_t file_weight_bytes() const;
    static std::size_t resident_weight_bytes(const nlohmann::json& artifact, bool include_mtp, bool include_proposal);
    // `card_tokens`, `card_engram`: the card itself looks up the rows of these host tables (HostBuffer::Use::CardTable).
    WeightBanks(const std::filesystem::path& path, const nlohmann::json& inventory, Device device, bool include_mtp, bool include_proposal = true,
                bool offload = false, bool file_engram = false, bool file_experts = false, int draft_tier = -1, bool direct_expert_io = false,
                DiagnosticSink diagnostics = {}, std::size_t expert_ram_bytes = 0,
                std::shared_ptr<host::PreparedExpertView> expert_store = {}, bool card_tokens = false, bool card_engram = false);
    ~WeightBanks();

    // `wave_tiles`: store gate/up matrices that kernels/hip/pass can read in its layouts, and their SQ4 down matrices as rows.
    void prepare_experts(hipStream_t stream, bool wave_tiles = false);
    void prepare_expert_slots(int layers, int experts, int paths, bool adaptive);
    [[nodiscard]] auto& residency() { return residency_; }
    [[nodiscard]] const auto& residency() const { return residency_; }
    void join_sq8_codes(std::span<const std::string> names, hipStream_t stream);
    // Re-encode grouped SQ banks as SQ8. Exact: a grouped code is a small integer times the row scale.
    void widen_to_sq8(std::span<const std::string> names);
    [[nodiscard]] const auto& entries() const { return banks_; }
    [[nodiscard]] const Bank& at(std::string_view name) const;
    // Rearranges the packed codes of a device matrix in place into tiles of 16 rows by 128 columns; false if its shape does not allow it.
    bool tile_codes(const std::string& name, hipStream_t stream);
    /// The output head's rows in place into bit planes, which the block drafter shares; false: this head cannot.
    bool split_head(const std::string& name, hipStream_t stream);
    // Frees the device copy of a bank whose only reader has made its own form of it. The bank keeps its shape; its data are gone.
    void release(const std::string& name);
    // Device bytes the banks and their transforms hold now, routed experts under offloading not included.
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
