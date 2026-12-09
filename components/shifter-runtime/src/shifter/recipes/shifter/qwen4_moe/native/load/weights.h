#pragma once

#include "shifter/recipes/shifter/qwen4_moe/native/memory/expert_residency.h"

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/host/file.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/types/cuda/native/core/slot_directory.h"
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

struct BankField {
    std::vector<int> shape;
    DType dtype;
    HostBuffer host;
    DeviceBuffer gpu;
    qwen4_artifact::Field file_source{};
    std::size_t file_bytes = 0;
    ChunkWindow file_device;
    TieredBuffer tiered;  // routed-expert planes under RAM offloading: host or device chunk by chunk

    [[nodiscard]] const void* data() const { return host.size() ? host.data() : tiered ? tiered.data() : file_device.slots() ? file_device.data() : gpu.data(); }
    [[nodiscard]] std::size_t bytes() const { return host.size() + gpu.size() + tiered.size() + file_bytes; }
};

struct Bank {
    std::vector<int> shape;
    std::map<std::string, BankField, std::less<>> fields;
    ops::PackedRowEncoding encoding{};
    bool packed = false, host_resident = false, grouped = false;
    int width = 0, rows = 0, tile_columns = 0;
    const std::int8_t* rotation_signs = nullptr;
    const std::uint8_t* joined_codes = nullptr;
    const ops::PackedExpertSlots* slots = nullptr;
    std::unique_ptr<io::ReadOnlyFile> row_file;

    [[nodiscard]] const BankField& at(std::string_view name) const;
    [[nodiscard]] ops::PackedRows packed_rows(bool use_slots = false) const;
    void host_row(int row, std::uint16_t* output) const;
};

inline ProjectionOperand projection_operand(const Bank& bank) {
    return {bank.rows, bank.width, bank.packed, bank.host_resident, bank.joined_codes != nullptr,
            bank.rotation_signs, bank.encoding, bank.tile_columns, bank.grouped};
}

class WeightBanks {
public:
    static std::size_t file_staging_requirement(const nlohmann::json& artifact, bool direct);
    static std::size_t host_weight_requirement(const nlohmann::json& artifact, bool tiered, bool file_engram);
    [[nodiscard]] std::size_t file_weight_bytes() const;
    static std::size_t resident_weight_bytes(const nlohmann::json& artifact, bool include_mtp, bool include_proposal);
    WeightBanks(const std::filesystem::path& path, const nlohmann::json& inventory, Device device, bool include_mtp, bool include_proposal = true,
                bool offload = false, bool file_engram = false, bool file_experts = false, int draft_tier = -1, bool direct_expert_io = false,
                DiagnosticSink diagnostics = {});
    ~WeightBanks();

    void prepare_experts(cudaStream_t stream);
    void prepare_expert_slots(int layers, int experts, bool adaptive);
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
