#include "shifter/kernels/hip/pass/pass.h"
#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/file_expert_slots.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/load/weights.h"

#include "shifter/native/host/file.h"
#include "shifter/weights/hip/adapters/qwen4_bank.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <bit>
#include <chrono>
#include <algorithm>
#include <array>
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

Bank load_bank(const std::filesystem::path& path, const Json& description, Device device,
               std::map<std::string, DeviceBuffer, std::less<>>& transforms, bool tiered, bool file_rows, bool file_plane, bool direct_expert_io,
               bool pooled, HostBuffer::Use rows, const MemoryRegion& experts) {
    io::ReadOnlyFile input(path);
    const auto view = qwen4_artifact::describe_bank(description);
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
            const CudaDeviceScope card(device);
            field.host = HostBuffer(bytes, 256, rows);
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
            } else if (tiered && bytes >= TieredBuffer::kChunk && pooled) {
                // The RAM-limited store: no pinned copy. The pool of ExpertResidency holds what RAM can, the file the rest.
                field.tiered = in_region(experts, [&] { return TieredBuffer(device, bytes, false); });
                field.file_source = descriptor;
            } else if (tiered && bytes >= TieredBuffer::kChunk) {
                field.tiered = in_region(experts, [&] { return TieredBuffer(device, bytes); });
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

    // Plain BF16 rows run through the same kernels as the packed codecs.
    if (const auto weight = bank.fields.find("weight");
        weight != bank.fields.end() && bank.shape.size() == 2 && weight->second.dtype == DType::BF16)
        bank.encoding = ops::PackedRowEncoding::BF16;
    if (!bank.packed) return bank;
    if (file_rows && bank.host_resident) {
        if (ops::codebook_encoding(bank.encoding) || !bank.at("q").file_bytes || !bank.at("co").file_bytes ||
            (ops::grouped_encoding(bank.encoding) && !bank.at("r").file_bytes))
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

} // namespace

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    return Json::parse(file);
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

std::size_t WeightBanks::expert_staging_floor(const Json& artifact) {
    constexpr std::string_view prefix = "model.language_model.layers.";
    std::map<int, std::size_t> layers;
    for (const auto& [name, bank] : artifact.at("banks").items()) {
        if (!trunk_expert(name) || bank.at("residency") != "device") continue;
        auto& bytes = layers[std::stoi(name.substr(prefix.size()))];
        for (const auto& [field, value] : bank.at("fields").items()) {
            const auto length = value.at("bytes").get<std::size_t>();
            if (field != "signs" && length >= TieredBuffer::kChunk) bytes += (length + TieredBuffer::kChunk - 1) / TieredBuffer::kChunk * TieredBuffer::kChunk;
        }
    }
    std::array<std::size_t, 2> pools{};
    for (const auto& [layer, bytes] : layers) pools[layer % 2] = std::max(pools[layer % 2], bytes);
    return pools[0] + pools[1];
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
        if (include_bank(name, include_mtp, include_proposal) && bank.at("residency") == "device")
            bytes += operand_bytes(bank);
    return bytes;
}

WeightBanks::WeightBanks(const std::filesystem::path& path, const Json& manifest, Device device, bool include_mtp, bool include_proposal,
                         bool offload, bool file_engram, bool file_experts, int draft_tier, bool direct_expert_io,
                         DiagnosticSink diagnostics, std::size_t expert_ram_bytes,
                         std::shared_ptr<host::PreparedExpertView> expert_store, bool card_tokens, bool card_engram)
    : device_(device), residency_(device, draft_tier, std::move(diagnostics)) {
    if (expert_store) residency_.bind_prepared_experts(expert_store);
    if (expert_ram_bytes && offload) residency_.enable_pool(path, expert_ram_bytes);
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
            auto bank = load_bank(path, record, device, transforms_, tier, file_rows, file, direct_expert_io,
                                  expert_ram_bytes && offload && trunk,
                                  (engram_row(name) ? card_engram : card_tokens) ? HostBuffer::Use::CardTable : HostBuffer::Use::Table, residency_.region());
            for (const auto& [field, storage] : bank.fields) {
                host_bytes_ += storage.host.size();
                device_bytes_ += storage.gpu.size();
            }
            if (expert_store && expert_store->inclusive() && trunk)
                for (auto& [field, storage] : bank.fields)
                    if (storage.tiered && storage.tiered.host_backed()) {
                        const int layer = std::stoi(name.substr(name.find("layers.") + 7));
                        expert_store->retain_bank(layer, name + "." + field, storage.tiered.host_view(),
                                                  storage.tiered.size() / bank.shape[0],
                                                  storage.tiered.chunks() * TieredBuffer::kChunk, bank.shape[0],
                                                  storage.tiered.take_host_backing());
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

void WeightBanks::prepare_expert_slots(int layers, int experts, int paths, bool adaptive) {
    if ((!residency_.experts_tiered() && !residency_.experts_file_backed()) ||
        residency_.draft_experts_tiered() || experts < 1 || experts > cuda_slots::kMaxSlotExperts)
        return;
    std::vector<std::array<Bank*, 2>> planes;
    planes.reserve(layers);
    for (int layer = 0; layer < layers; ++layer) {
        const auto base = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        // A layer-split stage holds the banks of its own layers only: the others take no slots.
        const auto gate = banks_.find(base + "gate_up_proj"), down = banks_.find(base + "down_proj");
        planes.push_back({gate == banks_.end() ? nullptr : &gate->second, down == banks_.end() ? nullptr : &down->second});
    }
    residency_.prepare_expert_slots(planes, experts, adaptive, paths);
}

void WeightBanks::prepare_experts(hipStream_t stream, bool wave_tiles) {
    // One for all banks. The driver returns freed memory late: with a copy for each, 4 GiB were in use beside the weights.
    DeviceBuffer copy;
    for (auto& [name, bank] : banks_) {
        if (bank.host_resident || bank.row_file || !bank.packed || bank.shape.size() != 3) continue;
        bool pooled = false, tiered = false;
        for (const auto& [field, storage] : bank.fields) {
            pooled |= storage.tiered && !storage.tiered.host_backed();
            tiered |= bool(storage.tiered);
        }
        if (wave_tiles && !tiered && !bank.tile_columns) {
            const int experts = bank.shape[0];
            const bool down = name.ends_with("down_proj");
            const auto readable = [&](const Bank& b) { return ops::pass::has_wave_tiles(b.encoding, b.rows / b.shape[0], b.width); };
            // Rows as the file has them: a wave of the narrow pass reads 2,048 columns in one piece, 1.1 to 1.5 times as fast as tiles.
            if (ops::reads_file_rows(bank.encoding)) continue;
            if (!down && readable(bank)) {
                auto& codes = bank.fields.at("fields").gpu;
                if (copy.size() < codes.size()) {
                    copy = {};
                    copy = DeviceBuffer(codes.device(), codes.size());
                }
                CUDA_CHECK(hipMemcpyAsync(copy.data(), codes.data(), codes.size(), hipMemcpyDeviceToDevice, stream));
                CUDA_CHECK(ops::pass::repack_wave_tiles(bank.encoding, static_cast<const std::uint8_t*>(copy.data()),
                                                        static_cast<std::uint8_t*>(codes.data()), experts, stream));
                CUDA_CHECK(hipStreamSynchronize(stream));
                bank.tile_columns = ops::kWaveTiles;
                continue;
            }
        }
        if (pooled) {
            // The RAM-limited store has no resident copy to repack: the same condition as prepare_packed_expert_layout
            // sets the tiling, and the store's loader tiles every expert it reads (ExpertResidency::finish_pool).
            if (bank.rows % 16 == 0 && bank.width % 128 == 0 && bank.width <= 2048 && !bank.tile_columns) bank.tile_columns = 128;
            continue;
        }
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

void WeightBanks::join_sq8_codes(std::span<const std::string> names, hipStream_t stream) {
    if (names.size() < 2) throw std::invalid_argument("SQ8 concatenation needs at least two banks");
    std::vector<Bank*> banks;
    const auto plane = [](Bank& bank) -> DeviceBuffer& { return bank.fields.at(bank.packed ? "q" : "weight").gpu; };
    std::size_t bytes = 0;
    for (const auto& name : names) {
        auto entry = banks_.find(name);
        if (entry == banks_.end()) throw std::invalid_argument("missing SQ8 code bank to concatenate");
        auto& bank = entry->second;
        auto& codes = plane(bank);
        if (!codes.size() || !projection_operand(bank).device_channel() ||
            (!banks.empty() && (bank.width != banks.front()->width || bank.encoding != banks.front()->encoding)))
            throw std::invalid_argument("SQ8 code concatenation requires compatible device banks");
        bytes += codes.size();
        banks.push_back(&bank);
    }

    DeviceBuffer joined(plane(*banks.front()).device(), bytes);
    auto* data = static_cast<std::uint8_t*>(joined.data());
    std::size_t offset = 0;
    for (auto* bank : banks) {
        const auto& codes = plane(*bank);
        CUDA_CHECK(hipMemcpyAsync(data + offset, codes.data(), codes.size(),
                                   hipMemcpyDeviceToDevice, stream));
        offset += codes.size();
    }
    CUDA_CHECK(hipStreamSynchronize(stream));
    joined_codes_.push_back(std::move(joined));
    offset = 0;
    for (auto* bank : banks) {
        auto& codes = plane(*bank);
        bank->joined_codes = data + offset;
        offset += codes.size();
        codes = {};
    }
}

bool WeightBanks::tile_codes(const std::string& name, hipStream_t stream) {
    auto& bank = banks_.at(name);
    auto rows = bank.packed_rows();
    if (!projection_operand(bank).device_channel() || !ops::prepare_packed_expert_layout(rows, bank.encoding, bank.rows, bank.width, stream)) return false;
    bank.tile_columns = rows.tile_columns;
    return true;
}

bool WeightBanks::split_head(const std::string& name, hipStream_t stream) {
    auto& bank = banks_.at(name);
    if (bank.tile_columns == ops::kHeadPlanes) return true;
    auto rows = bank.packed_rows();
    if (!bank.packed || bank.host_resident || bank.joined_codes || !ops::split_head_planes(rows, bank.encoding, bank.rows, bank.width, stream)) return false;
    bank.tile_columns = rows.tile_columns;
    return true;
}

void WeightBanks::release(const std::string& name) {
    auto& bank = banks_.at(name);
    for (auto& [field, storage] : bank.fields) {
        device_bytes_ -= storage.gpu.size();
        storage.gpu = {};
    }
}

const Bank& WeightBanks::at(std::string_view name) const {
    const auto found = banks_.find(name);
    if (found == banks_.end()) throw std::invalid_argument("missing Qwen4 bank " + std::string(name));
    return found->second;
}

} // namespace shifter_native::models::qwen4_moe
