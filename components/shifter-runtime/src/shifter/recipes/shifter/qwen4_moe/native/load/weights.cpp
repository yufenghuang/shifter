#include "shifter/recipes/types/cuda/native/core/file_expert_slots.h"
#include "shifter/recipes/shifter/qwen4_moe/native/load/weights.h"

#include "shifter/native/host/file.h"
#include "shifter/weights/adapters/qwen4_bank.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

#include <bit>
#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe {
namespace {
using Json = nlohmann::json;

bool file_expert_field(std::string_view name, std::size_t bytes) {
    return (name == "q" || name == "r" || name == "fields") && bytes >= TieredBuffer::kChunk;
}

std::uint16_t bf16(float value) {
    auto word = std::bit_cast<std::uint32_t>(value);
    return std::uint16_t((word + 0x7fffU + ((word >> 16) & 1U)) >> 16);
}

// SQ9 uses signed 9-bit disk operands and enters the existing BF16
// projection path after one load-time expansion in native source order.
Bank load_sq9(const io::ReadOnlyFile& input, const qwen4_artifact::BankDescriptor& view, Device device) {
    Bank bank;
    bank.shape = view.shape;
    bank.width = view.width;
    bank.rows = view.rows;
    const auto& codes = view.fields.at("q");
    const auto& scales = view.fields.at("co");
    const auto row_bytes = codes.row_bytes;
    std::vector<std::int8_t> signs;
    if (const auto field = view.fields.find("signs"); field != view.fields.end()) {
        signs.resize(view.width);
        field->second.read(input, 0, std::as_writable_bytes(std::span(signs)));
    }

    BankField weight;
    weight.shape = view.shape;
    weight.dtype = DType::BF16;
    weight.gpu = DeviceBuffer(device, std::size_t(view.rows) * view.width * sizeof(std::uint16_t));
    constexpr int batch_rows = 128;
    constexpr int rotation_width = 512;
    const float normalize = 1.0f / std::sqrt(float(rotation_width));
    std::vector<std::uint8_t> packed(batch_rows * row_bytes);
    std::array<std::uint16_t, batch_rows> co{};
    std::vector<float> values(view.width);
    HostBuffer staging(std::size_t(batch_rows) * view.width * sizeof(std::uint16_t));
    auto* output = static_cast<std::uint16_t*>(staging.data());
    for (int first = 0; first < view.rows; first += batch_rows) {
        const auto count = std::min(batch_rows, view.rows - first);
        codes.read(input, std::size_t(first) * row_bytes,
                   std::as_writable_bytes(std::span(packed).first(count * row_bytes)));
        scales.read(input, std::size_t(first) * sizeof(std::uint16_t),
                    std::as_writable_bytes(std::span(co).first(count)));
        for (int row = 0; row < count; ++row) {
            const auto* bytes = packed.data() + row * row_bytes;
            const auto scale = std::bit_cast<float>(std::uint32_t(co[row]) << 16);
            for (int column = 0; column < view.width; ++column) {
                const auto bit = std::size_t(column) * 9;
                const auto byte = bit / 8;
                const unsigned word = bytes[byte] | (unsigned(bytes[byte + 1]) << 8);
                const int code = int(((word >> (bit % 8)) & 511u) ^ 256u) - 256;
                values[column] = float(code) * scale;
            }
            if (!signs.empty()) {
                for (int base = 0; base < view.width; base += rotation_width) {
                    for (int stride = 1; stride < rotation_width; stride *= 2) {
                        for (int group = base; group < base + rotation_width; group += 2 * stride) {
                            for (int lane = group; lane < group + stride; ++lane) {
                                const auto a = values[lane], b = values[lane + stride];
                                values[lane] = a + b;
                                values[lane + stride] = a - b;
                            }
                        }
                    }
                }
                for (int column = 0; column < view.width; ++column)
                    values[column] = (values[column] * normalize) * float(signs[column]);
            }
            for (int column = 0; column < view.width; ++column)
                output[std::size_t(row) * view.width + column] = bf16(values[column]);
        }
        const auto row_output = std::size_t(view.width) * sizeof(std::uint16_t);
        weight.gpu.copy_from_host(output, count * row_output, first * row_output);
    }
    bank.fields.emplace("weight", std::move(weight));
    return bank;
}

Bank load_bank(const std::filesystem::path& path, const Json& description, Device device,
               std::map<std::string, DeviceBuffer, std::less<>>& transforms, bool tiered, bool file_rows, bool file_plane, bool direct_expert_io) {
    io::ReadOnlyFile input(path);
    const auto view = qwen4_artifact::describe_bank(description);
    if (view.sq9) {
        if (tiered || file_rows || file_plane)
            throw std::invalid_argument("packed SQ9 requires a resident Qwen4 projection");
        return load_sq9(input, view, device);
    }
    Bank bank;
    bank.shape = view.shape;
    bank.width = view.width;
    bank.rows = view.rows;
    bank.encoding = view.encoding;
    bank.packed = view.packed;
    bank.grouped = view.grouped;
    bank.host_resident = view.host_resident;
    HostBuffer staging;
    for (const auto& [name, descriptor] : view.fields) {
        BankField field;
        field.shape = descriptor.shape;
        field.dtype = descriptor.dtype;
        const auto bytes = descriptor.bytes;
        const bool expert_payload = file_plane && !bank.host_resident &&
            file_expert_field(name, bytes);
        if (expert_payload || (file_rows && bank.host_resident && (name == "q" || name == "r" || name == "co"))) {
            field.file_source = descriptor;
            field.file_bytes = bytes;
            if (expert_payload)
                field.file_device = ChunkWindow(device, (bytes + TieredBuffer::kChunk - 1) / TieredBuffer::kChunk);
        } else if (bank.host_resident) {
            field.host = HostBuffer(bytes, 256, HostBuffer::Use::Table);
            descriptor.read(input, 0, {static_cast<std::byte*>(field.host.data()), bytes});
            field.host.seal();
        } else {
            if (name == "signs") {
                if (staging.size() < bytes) staging = HostBuffer(bytes);
                descriptor.read(input, 0, {static_cast<std::byte*>(staging.data()), bytes});
                const std::string key(static_cast<const char*>(staging.data()), bytes);
                const auto [found, fresh] = transforms.try_emplace(key);
                if (fresh) {
                    found->second = DeviceBuffer(device, bytes);
                    found->second.copy_from_host(staging.data(), bytes);
                }
                bank.rotation_signs = static_cast<const std::int8_t*>(found->second.data());
            } else if (tiered && bytes >= TieredBuffer::kChunk) {
                field.tiered = TieredBuffer(device, bytes);
                descriptor.read(input, 0, {static_cast<std::byte*>(field.tiered.host_view()), bytes});
            } else {
                field.gpu = DeviceBuffer(device, bytes);
            }
            if (field.gpu.size()) {
                const auto chunk = std::min(bytes, TieredBuffer::kChunk);
                if (staging.size() < chunk) staging = HostBuffer(chunk);
                for (std::size_t pos = 0; pos < bytes; pos += chunk) {
                    const auto count = std::min(chunk, bytes - pos);
                    descriptor.read(input, pos, {static_cast<std::byte*>(staging.data()), count});
                    field.gpu.copy_from_host(staging.data(), count, pos);
                }
            }
        }
        bank.fields.emplace(name, std::move(field));
    }

    if (!bank.packed) return bank;
    if (file_rows && bank.host_resident) {
        if (ops::codebook_encoding(bank.encoding) || !bank.at("q").file_bytes || !bank.at("co").file_bytes ||
            (bank.encoding != ops::PackedRowEncoding::SQ8 && !bank.at("r").file_bytes))
            throw std::invalid_argument("invalid Qwen4 file-backed Engram rows");
        bank.row_file = std::make_unique<io::ReadOnlyFile>(std::move(input));
    }
    if (file_plane && !bank.host_resident) {
        if (direct_expert_io) {
            bank.row_file = std::make_unique<io::ReadOnlyFile>(path, io::ReadMode::PreferDirect);
            if (bank.row_file->view().mode != io::ReadMode::PreferDirect)
                throw std::runtime_error("direct I/O is unavailable for expert bank " + path.filename().string());
        } else bank.row_file = std::make_unique<io::ReadOnlyFile>(std::move(input));
    }
    return bank;
}

template<int bits>
void unpack_host_groups(const std::uint8_t* base, const std::uint8_t* group, int width,
                        float scale, std::uint16_t* output) {
    // Read each aligned eight-weight field once. The packed G4 state
    // byte is shared by four groups, so two octets reuse the same load.
    constexpr unsigned mask = (1u << bits) - 1;
    constexpr int sign = 1 << (bits - 1);
    for (int col = 0; col < width; col += 16) {
        const unsigned states = group[col / 16];
        for (int octet = 0; octet < 2; ++octet) {
            const auto* field = base + (col / 8 + octet) * bits;
            std::uint64_t packed = 0;
            for (int i = 0; i < bits; ++i) packed |= std::uint64_t(field[i]) << (8 * i);
            for (int g = 0; g < 2; ++g) {
                const unsigned state = (states >> (4 * octet + 2 * g)) & 3;
                const int shift = 1 << (state >> 1);
                const int append = state & 1;
                for (int i = 0; i < 4; ++i) {
                    const int offset = 4 * g + i;
                    const int value = ((packed >> (bits * offset) & mask) ^ sign) - sign;
                    output[col + 8 * octet + offset] = bf16(float((2 * value + append) * shift) * scale);
                }
            }
        }
    }
}

} // namespace

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    return Json::parse(file);
}

const BankField& Bank::at(std::string_view name) const {
    const auto found = fields.find(name);
    if (found == fields.end()) throw std::invalid_argument("missing bank field " + std::string(name));
    return found->second;
}

ops::PackedRows Bank::packed_rows(bool use_slots) const {
    const auto field = [&](std::string_view name) -> const void* {
        const auto it = fields.find(name);
        return it == fields.end() ? nullptr : it->second.data();
    };
    const auto* codes = joined_codes ? joined_codes
        : static_cast<const std::uint8_t*>(field(ops::codebook_encoding(encoding) ? "fields" : "q"));
    return {codes,
            static_cast<const std::uint8_t*>(field("r")), field("co"),
            rotation_signs, static_cast<const std::int8_t*>(field("book")),
            static_cast<const std::int8_t*>(field("book1")), tile_columns, use_slots ? slots : nullptr};
}

void Bank::host_row(int row, std::uint16_t* output) const {
    if (!host_resident || !packed || fields.contains("signs") || row < 0 || row >= rows ||
        ops::codebook_encoding(encoding))
        throw std::invalid_argument("unsupported host embedding row");
    const auto planes = packed_rows();
    const auto bits = static_cast<int>(encoding);
    const int bytes = width * bits / 8;
    thread_local std::vector<std::uint8_t> row_storage;
    const auto group_bytes = encoding != ops::PackedRowEncoding::SQ8 ? width / 16 : 0;
    const std::uint8_t* base;
    const std::uint8_t* group;
    std::uint16_t scale_bits;
    if (row_file) {
        row_storage.resize(std::size_t(bytes) + group_bytes);
        const auto read = [&](std::string_view plane, std::span<std::byte> output) {
            at(plane).file_source.read(*row_file, std::size_t(row) * output.size(), output);
        };
        auto storage = std::as_writable_bytes(std::span(row_storage));
        read("q", storage.first(bytes));
        if (group_bytes) read("r", storage.subspan(bytes, group_bytes));
        read("co", std::as_writable_bytes(std::span(&scale_bits, 1)));
        base = row_storage.data();
        group = group_bytes ? base + bytes : nullptr;
    } else {
        base = planes.codes + std::size_t(row) * bytes;
        group = planes.groups ? planes.groups + std::size_t(row) * group_bytes : nullptr;
        scale_bits = static_cast<const std::uint16_t*>(planes.scales)[row];
    }
    const auto scale = std::bit_cast<float>(std::uint32_t(scale_bits) << 16);
    if (!group) {
        for (int col = 0; col < width; ++col)
            output[col] = bf16(float(reinterpret_cast<const std::int8_t*>(base)[col]) * scale);
        return;
    }
    switch (encoding) {
    case ops::PackedRowEncoding::SQ4: unpack_host_groups<4>(base, group, width, scale, output); break;
    case ops::PackedRowEncoding::SQ5: unpack_host_groups<5>(base, group, width, scale, output); break;
    case ops::PackedRowEncoding::SQ6: unpack_host_groups<6>(base, group, width, scale, output); break;
    default: throw std::invalid_argument("unsupported grouped host row");
    }
}

static bool include_bank(std::string_view name, bool include_mtp, bool include_proposal) {
    return (include_mtp || !name.starts_with("mtp.")) &&
        (include_proposal || (name != "mtp.proposal_token_ids" && name != "mtp.proposal_head.weight"));
}

namespace {

bool trunk_expert(const std::string& name) {
    return name.starts_with("model.language_model.layers.") && name.find(".mlp.experts.") != std::string::npos;
}

bool engram_row(const std::string& name) {
    return name.find(".ple.ple_embedding.ngram_embedding.shard_") != std::string::npos;
}

std::size_t operand_bytes(const Json& bank) {
    std::size_t bytes = 0;
    for (const auto& field : bank.at("fields")) bytes += field.at("bytes").get<std::size_t>();
    return bytes;
}

}  // namespace

std::size_t WeightBanks::file_staging_requirement(const Json& artifact, bool direct) {
    constexpr std::string_view prefix = "model.language_model.layers.";
    std::map<std::string, std::size_t> layer_bytes;
    for (const auto& [name, bank] : artifact.at("banks").items()) {
        if (!trunk_expert(name) || bank.at("residency") != "device") continue;
        auto& bytes = layer_bytes[name.substr(0, name.find('.', prefix.size()))];
        for (const auto& [field, value] : bank.at("fields").items()) {
            const auto length = value.at("bytes").get<std::size_t>();
            if (file_expert_field(field, length))
                bytes += (length + TieredBuffer::kChunk - 1) / TieredBuffer::kChunk * TieredBuffer::kChunk;
        }
    }
    std::size_t bytes = 0;
    for (const auto& [layer, size] : layer_bytes) bytes = std::max(bytes, size);
    return bytes + (bytes && direct ? TieredBuffer::kChunk + 4096 : 0);
}

std::size_t WeightBanks::host_weight_requirement(const Json& artifact, bool tiered, bool file_engram) {
    std::size_t bytes = 0;
    for (const auto& [name, bank] : artifact.at("banks").items())
        if (!(file_engram && engram_row(name)) && (bank.at("residency") == "host" || (tiered && trunk_expert(name))))
            bytes += operand_bytes(bank);
    return bytes;
}

std::size_t WeightBanks::file_weight_bytes() const {
    std::size_t total = 0;
    for (const auto& [name, bank] : banks_)
        for (const auto& [field, storage] : bank.fields) total += storage.file_bytes;
    return total;
}

std::size_t WeightBanks::resident_weight_bytes(const Json& artifact, bool include_mtp, bool include_proposal) {
    std::size_t bytes = 0;
    for (const auto& [name, bank] : artifact.at("banks").items())
        if (include_bank(name, include_mtp, include_proposal) && bank.at("residency") == "device") {
            if (bank.value("codec", "") == "SQ9") {
                const auto shape = bank.at("shape").get<std::array<std::size_t, 2>>();
                bytes += shape[0] * shape[1] * sizeof(std::uint16_t);
            } else {
                bytes += operand_bytes(bank);
            }
        }
    return bytes;
}

WeightBanks::WeightBanks(const std::filesystem::path& path, const Json& manifest, Device device, bool include_mtp, bool include_proposal,
                         bool offload, bool file_engram, bool file_experts, int draft_tier, bool direct_expert_io,
                         DiagnosticSink diagnostics)
    : device_(device), residency_(device, draft_tier, std::move(diagnostics)) {
    for (const auto& [name, record] : manifest.at("banks").items()) {
        if (!include_bank(name, include_mtp, include_proposal)) continue;
        if (!name.starts_with("mtp.") && name != "lm_head.weight" && !name.starts_with("model.language_model."))
            throw std::invalid_argument("unexpected Qwen4 text bank: " + name);
        // Routed experts of the trunk are tiered under RAM offloading; the MTP block's stay resident.
        const bool trunk = trunk_expert(name);
        const bool draft_expert = draft_tier >= 0 && name.starts_with("mtp.layers.") &&
                                  name.find(".mlp.experts.") != std::string::npos;
        const bool tier = (offload && trunk) || draft_expert;
        const bool file = file_experts && trunk;
        try {
            const bool file_rows = file_engram && engram_row(name);
            auto bank = load_bank(path, record, device, transforms_, tier, file_rows, file, direct_expert_io);
            for (const auto& [field, storage] : bank.fields) {
                host_bytes_ += storage.host.size();
                device_bytes_ += storage.gpu.size();
            }
            auto& placed = banks_.emplace(name, std::move(bank)).first->second;
            if (tier || file) {
                const auto at = name.find("layers.") + 7;
                const int layer = draft_expert ? draft_tier : std::stoi(name.substr(at));
                residency_.register_layer(layer, placed, file);
            }
        } catch (const HostAllocationError& error) {
            throw HostAllocationError(name + ": " + error.what());
        } catch (const DeviceAllocationError&) {
            throw;
        } catch (const std::exception& error) {
            throw std::runtime_error(name + ": " + error.what());
        }
    }
    for (const auto& [key, storage] : transforms_) device_bytes_ += storage.size();
    residency_.prepare_file_storage(direct_expert_io);
}

WeightBanks::~WeightBanks() = default;

void WeightBanks::prepare_expert_slots(int layers, int experts, bool adaptive) {
    if ((!residency_.experts_tiered() && !residency_.experts_file_backed()) ||
        residency_.draft_experts_tiered() || experts < 1 || experts > slots::kMaxFileSlotExperts)
        return;
    std::vector<std::array<Bank*, 2>> planes;
    planes.reserve(layers);
    for (int layer = 0; layer < layers; ++layer) {
        const auto base = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        planes.push_back({&banks_.at(base + "gate_up_proj"), &banks_.at(base + "down_proj")});
    }
    residency_.prepare_expert_slots(planes, experts, adaptive);
}

void WeightBanks::prepare_experts(cudaStream_t stream) {
    for (auto& [name, bank] : banks_) {
        if (bank.host_resident || bank.row_file || !bank.packed || bank.shape.size() != 3) continue;
        auto rows = bank.packed_rows();
        if (ops::prepare_packed_expert_layout(rows, bank.encoding, bank.rows, bank.width, stream))
            bank.tile_columns = rows.tile_columns;
    }
}

void WeightBanks::widen_to_sq8(std::span<const std::string> names) {
    for (const auto& name : names) {
        auto entry = banks_.find(name);
        if (entry == banks_.end()) throw std::invalid_argument("missing bank to widen");
        auto& bank = entry->second;
        const int bits = static_cast<int>(bank.encoding);
        if (bank.packed && !bank.host_resident && bank.encoding == ops::PackedRowEncoding::SQ8) continue;
        if (!bank.packed || bank.host_resident || bank.tile_columns || bank.joined_codes || bank.shape.size() != 2 ||
            ops::codebook_encoding(bank.encoding) || bits < 4 || bits > 6 || !bank.fields.contains("r"))
            continue; // The regular projection uses the original representation.
        const auto& packed = bank.fields.at("q").gpu;
        const auto& states = bank.fields.at("r").gpu;
        std::vector<std::uint8_t> fields(packed.size()), groups(states.size());
        packed.copy_to_host(fields.data(), fields.size());
        states.copy_to_host(groups.data(), groups.size());
        const std::size_t row_bytes = std::size_t(bank.width) * bits / 8;
        const unsigned mask = (1u << bits) - 1;
        const int sign = 1 << (bits - 1);
        std::vector<std::int8_t> codes(std::size_t(bank.rows) * bank.width);
        for (int row = 0; row < bank.rows; ++row) {
            const auto* base = fields.data() + row * row_bytes;
            const auto* group = groups.data() + std::size_t(row) * (bank.width / 16);
            auto* output = codes.data() + std::size_t(row) * bank.width;
            for (int col = 0; col < bank.width; col += 16) {
                const unsigned state_byte = group[col / 16];
                for (int octet = 0; octet < 2; ++octet) {
                    const auto* field = base + (col / 8 + octet) * bits;
                    std::uint64_t word = 0;
                    for (int i = 0; i < bits; ++i) word |= std::uint64_t(field[i]) << (8 * i);
                    for (int g = 0; g < 2; ++g) {
                        const unsigned state = (state_byte >> (4 * octet + 2 * g)) & 3;
                        const int shift = 1 << (state >> 1), append = state & 1;
                        for (int i = 0; i < 4; ++i) {
                            const int offset = 4 * g + i;
                            const int value = int(((word >> (bits * offset)) & mask) ^ unsigned(sign)) - sign;
                            output[col + 8 * octet + offset] = std::int8_t((2 * value + append) * shift);
                        }
                    }
                }
            }
        }
        BankField widened;
        widened.shape = {bank.rows, bank.width};
        widened.dtype = DType::U8;
        widened.gpu = DeviceBuffer(packed.device(), codes.size());
        widened.gpu.copy_from_host(codes.data(), codes.size());
        device_bytes_ += codes.size();
        device_bytes_ -= packed.size() + states.size();
        bank.fields.erase("r");
        bank.fields.insert_or_assign("q", std::move(widened));
        bank.encoding = ops::PackedRowEncoding::SQ8;
        bank.grouped = false;
    }
}

void WeightBanks::join_sq8_codes(std::span<const std::string> names, cudaStream_t stream) {
    if (names.size() < 2) throw std::invalid_argument("SQ8 concatenation needs at least two banks");
    std::vector<Bank*> banks;
    std::size_t bytes = 0;
    for (const auto& name : names) {
        auto entry = banks_.find(name);
        if (entry == banks_.end()) throw std::invalid_argument("missing SQ8 code bank to concatenate");
        auto& bank = entry->second;
        auto& codes = bank.fields.at("q").gpu;
        if (!codes.size() || bank.encoding != ops::PackedRowEncoding::SQ8 ||
            (!banks.empty() && bank.width != banks.front()->width))
            throw std::invalid_argument("SQ8 code concatenation requires compatible device banks");
        bytes += codes.size();
        banks.push_back(&bank);
    }

    DeviceBuffer joined(banks.front()->fields.at("q").gpu.device(), bytes);
    auto* data = static_cast<std::uint8_t*>(joined.data());
    std::size_t offset = 0;
    for (auto* bank : banks) {
        const auto& codes = bank->fields.at("q").gpu;
        CUDA_CHECK(cudaMemcpyAsync(data + offset, codes.data(), codes.size(),
                                   cudaMemcpyDeviceToDevice, stream));
        offset += codes.size();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    joined_codes_.push_back(std::move(joined));
    offset = 0;
    for (auto* bank : banks) {
        auto& codes = bank->fields.at("q").gpu;
        bank->joined_codes = data + offset;
        offset += codes.size();
        codes = {};
    }
}

const Bank& WeightBanks::at(std::string_view name) const {
    const auto found = banks_.find(name);
    if (found == banks_.end()) throw std::invalid_argument("missing Qwen4 bank " + std::string(name));
    return found->second;
}

} // namespace shifter_native::models::qwen4_moe
