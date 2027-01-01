#pragma once

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/host/file.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/types/cuda/native/core/tiered.h"
#include "shifter/weights/adapters/qwen4_bank.h"

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// One weight matrix, or the same matrix of every expert of a layer, as a recipe's loader leaves it: named planes (codes,
// groups, scales) that live in VRAM, in RAM, chunk by chunk in either, or in the model file.
namespace shifter_native::cuda_experts {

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
    // Of a bank in a file: starts reading what host_row(row) will need.
    void expect_row(int row) const;
};

} // namespace shifter_native::cuda_experts
