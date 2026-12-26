#pragma once

#include "shifter/native/host/file.h"
#include "shifter/weights/adapters/packed_rows.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <nlohmann/json.hpp>
#include <span>
#include <vector>

namespace shifter_native::qwen4_artifact {

using Json = nlohmann::json;

// Offsets come from the validated GGUF tensor directory. Each segment is a
// sequence of fixed-size rows, optionally split into expert-sized slices.
struct Field {
    std::vector<int> shape;
    DType dtype;
    std::size_t bytes;
    std::size_t row_bytes;
    std::vector<std::array<std::size_t, 3>> segments;
    std::vector<std::int64_t> values;
    std::array<std::size_t, 3> block{};
    std::size_t repeats = 1;
    enum class Transform { None, NegativeLog, MinusOne };
    Transform transform = Transform::None;

    void apply_transform(std::size_t offset, std::span<std::byte> target) const {
        if (transform == Transform::None) return;
        if (offset % sizeof(float) || target.size() % sizeof(float))
            throw std::invalid_argument("unaligned Qwen4 transformed operand read");
        for (std::size_t i = 0; i < target.size(); i += sizeof(float)) {
            float value;
            std::memcpy(&value, target.data() + i, sizeof(value));
            if (transform == Transform::NegativeLog) {
                if (!(value < 0) || !std::isfinite(value))
                    throw std::invalid_argument("invalid Qwen4 GDN decay");
                value = std::log(-value);
            } else {
                value -= 1.0f;
            }
            std::memcpy(target.data() + i, &value, sizeof(value));
        }
    }

    template<class Read>
    void read(std::size_t offset, std::span<std::byte> target, Read read_source) const {
        if (offset > bytes || target.size() > bytes-offset)
            throw std::invalid_argument("Qwen4 operand read exceeds its extent");
        if (!values.empty()) {
            if (offset || target.size() != bytes)
                throw std::invalid_argument("inline Qwen4 operands must be read in full");
            if (dtype == DType::I64) std::memcpy(target.data(), values.data(), bytes);
            else for (std::size_t i=0; i<values.size(); ++i) {
                const auto value = static_cast<std::int32_t>(values[i]);
                std::memcpy(target.data()+i*sizeof(value), &value, sizeof(value));
            }
            return;
        }
        if (segments.size() == 1 && !block[0]) {
            read_source(segments.front()[0]+offset, target);
            apply_transform(offset, target);
            return;
        }
        // Read contiguous source runs and separate the base and state bytes
        // without expanding a packed SQ or SIQ weight to INT8.
        constexpr std::size_t read_chunk = 1 << 20;
        std::vector<std::byte> buffer;
        const auto rows_per_expert = bytes / row_bytes / repeats;
        while (!target.empty()) {
            const auto row = offset / row_bytes;
            const auto expert = row / rows_per_expert;
            auto inner = row % rows_per_expert;
            const auto previous_offset = offset;
            for (const auto& [base,total,stride] : segments) {
                const auto rows = total / repeats;
                if (inner >= rows) { inner -= rows; continue; }
                const auto within = offset % row_bytes;
                const auto limit = std::min(rows-inner,std::max(std::size_t(1),read_chunk/stride));
                const auto n = std::min(target.size(),limit*row_bytes-within);
                const auto first = base + (expert*rows+inner)*stride;
                if (!block[0]) read_source(first+within,target.first(n));
                else {
                    const auto read_rows = (within+n+row_bytes-1)/row_bytes;
                    buffer.resize(read_rows*stride);
                    read_source(first,buffer);
                    for (std::size_t pos=within, copied=0; copied<n;) {
                        const auto within_block = pos % block[2];
                        const auto take = std::min(n-copied,block[2]-within_block);
                        const auto source = pos/row_bytes*stride + pos%row_bytes/block[2]*block[0]
                            + block[1]+within_block;
                        std::memcpy(target.data()+copied,buffer.data()+source,take);
                        pos+=take;
                        copied+=take;
                    }
                }
                apply_transform(offset, target.first(n));
                offset+=n;
                target=target.subspan(n);
                break;
            }
            if (offset == previous_offset)
                throw std::invalid_argument("Qwen4 operand segments do not cover the requested rows");
        }
    }

    void read(const io::ReadOnlyFile& file, std::size_t offset, std::span<std::byte> target) const {
        read(offset,target,[&](std::size_t pos, std::span<std::byte> out) { file.read_exact(pos,out); });
    }
};

struct BankDescriptor {
    std::vector<int> shape;
    std::map<std::string, Field, std::less<>> fields;
    ops::PackedRowEncoding encoding{};
    int width = 0, rows = 0;
    bool packed = false, grouped = false, host_resident = false, sq9 = false;
};

inline DType dtype(const std::string& name) {
    if (name == "U8") return DType::U8;
    if (name == "I8") return DType::I8;
    if (name == "I32") return DType::I32;
    if (name == "I64") return DType::I64;
    if (name == "F32") return DType::FP32;
    if (name == "F16") return DType::FP16;
    if (name == "BF16") return DType::BF16;
    throw std::invalid_argument("unsupported Qwen4 GGUF operand dtype");
}

inline BankDescriptor describe_bank(const Json& description) {
    BankDescriptor bank;
    bank.shape = description.at("shape").get<std::vector<int>>();
    bank.host_resident = description.at("residency") == "host";
    bank.width = bank.shape.back();
    std::size_t rows = 1;
    for (std::size_t axis=0; axis+1<bank.shape.size(); ++axis) rows *= bank.shape[axis];
    if (rows > std::numeric_limits<int>::max()) throw std::invalid_argument("too many Qwen4 operand rows");
    bank.rows = int(rows);
    for (const auto& [name, entry] : description.at("fields").items()) {
        const auto segments = entry.at("segments").get<std::vector<std::array<std::size_t,3>>>();
        Field field{entry.at("shape").get<std::vector<int>>(),dtype(entry.at("dtype").get<std::string>()),
                    entry.at("bytes").get<std::size_t>(),entry.at("row_bytes").get<std::size_t>(),
                    segments,entry.value("values",std::vector<std::int64_t>{})};
        if (!entry.at("block").is_null()) field.block=entry.at("block").get<std::array<std::size_t,3>>();
        if (name != "weight" && segments.size() > 1 && bank.shape.size() == 3)
            field.repeats = bank.shape[0];
        if (entry.at("transform") == "negative_log") field.transform = Field::Transform::NegativeLog;
        if (entry.at("transform") == "minus_one") field.transform = Field::Transform::MinusOne;
        bank.fields.emplace(name,std::move(field));
    }
    bank.packed = !bank.fields.contains("weight");
    bank.grouped = bank.fields.contains("r");
    bank.sq9 = bank.packed && description.at("codec") == "SQ9";
    if (bank.sq9) {
        const auto valid = [&](std::string_view name, DType type, const std::vector<int>& shape) {
            const auto field = bank.fields.find(name);
            return field != bank.fields.end() && field->second.dtype == type && field->second.shape == shape;
        };
        const bool rotated = bank.fields.contains("signs");
        if (bank.host_resident || bank.shape.size() != 2 || bank.width % 32 ||
            bank.width / 8 > std::numeric_limits<int>::max() / 9 || bank.fields.size() != (rotated ? 3 : 2) ||
            !valid("q", DType::U8, {bank.rows, bank.width / 8 * 9}) ||
            !valid("co", DType::BF16, {bank.rows}) ||
            (rotated && (bank.width % 512 || !valid("signs", DType::I8, {bank.width}))))
            throw std::invalid_argument("invalid Qwen4 SQ9 projection operands");
    } else if (bank.packed) {
        bank.encoding = packed_weights::packed_row_encoding(description.at("codec").get<std::string>());
        packed_weights::validate_rows(bank.encoding,bank.rows,bank.width,bank.fields.contains("signs"),
            [&](std::string_view name,DType type,std::vector<int> shape) {
                const auto& field = bank.fields.at(std::string(name));
                if (field.dtype != type || field.shape != shape)
                    throw std::invalid_argument("invalid Qwen4 packed operand: " + std::string(name));
            },
            [&] {
                const auto& values = bank.fields.at("layout").values;
                if (values.size()!=4) throw std::invalid_argument("invalid Qwen4 SIQ layout");
                return std::array<int,4>{int(values[0]),int(values[1]),int(values[2]),int(values[3])};
            });
    }
    return bank;
}

}  // namespace shifter_native::qwen4_artifact
