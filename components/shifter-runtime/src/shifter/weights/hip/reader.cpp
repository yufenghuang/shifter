#include "hip/hip_runtime.h"
#include "shifter/weights/hip/packed_channel_layout.h"
#include "shifter/weights/hip/reader.h"

#include "shifter/weights/hip/formats.h"
#include "shifter/weights/hip/layouts.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <system_error>

namespace shifter_native::artifact {

struct Reader::Impl {
    std::filesystem::path entry;
    Directory directory;
    ArtifactId id{};
    std::uint64_t entry_payload_start = 0;
    std::uint64_t file_bytes          = 0;
    std::array<std::byte, kHeaderBytes> entry_header{};
    mutable std::vector<std::unique_ptr<io::ReadOnlyFile>> files;
    mutable std::vector<std::optional<WeightGeometry>> geometries;
    std::unique_ptr<Impl> proposal;

    explicit Impl(const std::filesystem::path& path) : entry(path) {
        auto file    = std::make_unique<io::ReadOnlyFile>(entry);
        auto& header = entry_header;
        file->read_exact(0, header);
        if (!std::equal(kEntryMagic.begin(), kEntryMagic.end(), header.begin()))
            throw ArtifactError(entry.string() + ": expected a Shifter native cache; rebuild from the GGUF");
        const auto json_bytes = read_u64_le(header.data() + 8);
        if (!json_bytes || json_bytes > file->bytes() - kHeaderBytes ||
            json_bytes > std::numeric_limits<std::size_t>::max()) {
            throw ArtifactError(entry.string() + ": invalid directory length");
        }
        std::copy_n(header.begin() + 16, id.size(), id.begin());
        std::string text(static_cast<std::size_t>(json_bytes), '\0');
        file->read_exact(kHeaderBytes, std::as_writable_bytes(std::span(text.data(), text.size())));
        directory =
            parse_directory(parse_json(text, "artifact directory"), entry.filename().string());
        entry_payload_start = align_up(checked_add(kHeaderBytes, json_bytes, "metadata end"),
                                       kPayloadAlignment, "entry payload start");
        const auto expected =
            checked_add(entry_payload_start, directory.files[0].payload_bytes, "entry length");
        if (expected != file->bytes()) {
            throw ArtifactError(entry.string() + ": entry length differs from directory");
        }
        file_bytes = checked_add(entry_payload_start, directory.payload_bytes, "file bytes");
        file_bytes = checked_add(
            file_bytes,
            checked_mul(directory.files.size() - 1, kPayloadAlignment, "continuation headers"),
            "file bytes");
        files.resize(directory.files.size());
        files[0] = std::move(file);
        geometries.resize(directory.objects.size());
    }

    void attach_proposal(const std::filesystem::path& path) {
        proposal = std::make_unique<Impl>(path);
        auto& source = proposal->directory;
        const auto& text = source.component("text");
        const std::string head = "proposal/head", tokens = "proposal/token_ids";
        const auto use = source.uses.find({head, "mtp/final_hidden"});
        auto base_id = Json::array();
        for (const auto byte : id) base_id.push_back(std::to_integer<unsigned>(byte));
        if (source.provenance.value("base_artifact_id", Json{}) != base_id)
            throw ArtifactError("MTP proposal belongs to another prepared artifact");
        if (source.components.size() != 1 || !text.config.empty() || text.target ||
            !text.resources.empty() || !text.proposal ||
            source.bindings.size() != (text.proposal->indexed ? 2 : 1) ||
            source.objects.size() != source.bindings.size() ||
            !source.bindings.contains(head) ||
            source.bindings.contains(tokens) != text.proposal->indexed ||
            source.uses.size() != 1 || use == source.uses.end() ||
            !use->second.auxiliaries.empty() ||
            (use->second.activation_policy != ActivationPolicy::AllowA8 &&
             use->second.activation_policy != ActivationPolicy::A16Only))
            throw ArtifactError("invalid derived MTP proposal artifact");

        const auto payload_begin = directory.payload_bytes;
        const auto object_begin = directory.objects.size();
        for (auto& object : source.objects) {
            auto* tensor = std::get_if<TensorObject>(&object);
            if (!tensor || !directory.object_index.emplace(
                    tensor->id, ObjectHandle{directory.objects.size()}).second)
                throw ArtifactError("invalid or duplicate derived MTP proposal object");
            tensor->offset = checked_add(payload_begin, tensor->offset, "proposal object offset");
            directory.objects.push_back(std::move(object));
        }
        directory.bindings.erase(tokens);
        for (auto& [role, binding] : source.bindings) {
            if (!binding.whole_object || binding.parts.size() != 1)
                throw ArtifactError("derived MTP proposal requires whole-object bindings");
            binding.parts.front().object.index += object_begin;
            directory.bindings.insert_or_assign(role, std::move(binding));
        }
        std::erase_if(directory.uses, [&](const auto& pair) {
            return pair.first.first == head || pair.first.first == tokens;
        });
        directory.uses.insert(*use);
        directory.components.at("text").proposal = text.proposal;
        for (auto record : source.files) {
            record.logical_begin = checked_add(payload_begin, record.logical_begin, "proposal file offset");
            directory.files.push_back(std::move(record));
        }
        directory.payload_bytes = checked_add(payload_begin, source.payload_bytes, "total payload bytes");
        file_bytes = checked_add(file_bytes, proposal->file_bytes, "file bytes");
        geometries.resize(directory.objects.size());
    }

    std::uint64_t payload_start(std::size_t index) const {
        if (proposal && index == files.size()) return proposal->entry_payload_start;
        return index ? kPayloadAlignment : entry_payload_start;
    }

    io::ReadOnlyFile open_file(std::size_t index, io::ReadMode mode) const {
        if (proposal && index >= files.size()) return proposal->open_file(index - files.size(), mode);
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        const auto& record = directory.files[index];
        io::ReadOnlyFile input(index ? entry.parent_path() / *record.path : entry, mode);
        const auto prefix = index ? kPayloadAlignment : entry_payload_start;
        if (input.bytes() != checked_add(prefix, record.payload_bytes, "file length"))
            throw ArtifactError("file length differs from directory");
        std::array<std::byte, kHeaderBytes> header{};
        if (input.view().mode == io::ReadMode::Buffered) {
            input.read_exact(0, header);
        } else {
            const auto window = io::read_window_for(input.view(), 0, header.size());
            HostBuffer buffer(window.bytes,
                              std::max<std::size_t>(256, input.view().memory_alignment));
            if (input.read_window(window.offset, {static_cast<std::byte*>(buffer.data()),
                                                  window.bytes}) < window.required)
                throw ArtifactError("short file header");
            std::copy_n(static_cast<const std::byte*>(buffer.data()), header.size(),
                        header.begin());
        }
        if (index) {
            if (!std::equal(kPartMagic.begin(), kPartMagic.end(), header.begin()) ||
                read_u64_le(header.data() + 8) != index ||
                !std::equal(id.begin(), id.end(), header.begin() + 16)) {
                throw ArtifactError(*record.path +
                                    ": continuation header does not belong to this entry");
            }
        } else if (header != entry_header) {
            throw ArtifactError("entry header differs from loaded directory");
        }
        return input;
    }

    io::ReadOnlyFile& file(std::size_t index) const {
        if (proposal && index >= files.size()) return proposal->file(index - files.size());
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        if (!files[index])
            files[index] =
                std::make_unique<io::ReadOnlyFile>(open_file(index, io::ReadMode::Buffered));
        return *files[index];
    }
};

Reader::Reader(const std::filesystem::path& path, const std::filesystem::path& proposal_path) {
    try {
        impl_ = std::make_unique<Impl>(path);
        if (!proposal_path.empty()) impl_->attach_proposal(proposal_path);
    } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
}

Reader::~Reader()                            = default;
Reader::Reader(Reader&&) noexcept            = default;
Reader& Reader::operator=(Reader&&) noexcept = default;

const Directory& Reader::directory() const noexcept { return impl_->directory; }

const ArtifactId& Reader::artifact_id() const noexcept {
    return impl_->proposal ? impl_->proposal->id : impl_->id;
}

std::uint64_t Reader::file_bytes() const noexcept { return impl_->file_bytes; }

ObjectHandle Reader::find(std::string_view id) const {
    const auto found = directory().object_index.find(id);
    if (found == directory().object_index.end()) {
        throw ArtifactError("missing object " + std::string(id));
    }
    return found->second;
}

const WeightGeometry& Reader::geometry(ObjectHandle handle) const {
    const auto& tensor = directory().tensor(handle);
    auto& result       = impl_->geometries[handle.index];
    if (!result) {
        auto geometry = describe_tensor(tensor);
        if (packed_balanced_layout(geometry.layout)) {
            const auto panels = geometry.shape.front() / 128;
            const auto table = read_range(tensor.offset + geometry.bytes - 4 * panels, 4 * panels);
            const auto raw_panel = geometry.shape.back() * 128;
            std::uint64_t offset = 0;
            const auto word_at = [](const std::byte* bytes) {
                std::uint32_t word = 0;
                for (unsigned byte = 0; byte < 4; ++byte)
                    word |= std::to_integer<std::uint32_t>(bytes[byte]) << (8 * byte);
                return word;
            };
            for (std::uint64_t panel = 0; panel < panels; ++panel) {
                const auto word = word_at(table.data() + panel * 4);
                const auto encoding = word & 3;
                if ((word >> 2) != offset)
                    throw ArtifactError(tensor.id + ": invalid packed balanced panel descriptor");
                if (encoding == 3) {
                    if (offset + 4 > geometry.code_bytes)
                        throw ArtifactError(tensor.id + ": missing packed channel panel header");
                    const auto header = read_range(tensor.offset + offset, 4);
                    const auto mode = word_at(header.data());
                    if ((mode & 0xffff) == 0) {
                        unsigned codec = mode >> 16;
                        // K is a multiple of 512. A 16-byte aligned header
                        // and a 4-byte header have the same M128 panel stride.
                        if (codec == kCoalescedA1S1Panel) codec = 4;
                        if (codec == kCoalescedSignedPanel) codec = 5;
                        const auto bytes = extended_channel_panel_bytes(geometry.shape.back(), codec);
                        if (!bytes) throw ArtifactError(tensor.id + ": invalid packed channel panel mode");
                        offset += bytes;
                    } else {
                        if (!packed_product_layout(geometry.layout) ||
                            (mode != 0x208 && mode != 0x308 && mode != 0x310))
                            throw ArtifactError(tensor.id + ": invalid signed product panel mode");
                        const auto bytes = signed_product_panel_bytes(geometry.shape.back(), mode >> 8);
                        if (bytes < 4 + raw_panel * 9 / 16 || bytes >= raw_panel)
                            throw ArtifactError(tensor.id + ": invalid signed product panel size");
                        offset += bytes;
                    }
                } else {
                    offset += encoding ? raw_panel / 32 * 10 : raw_panel;
                }
                if (offset > geometry.code_bytes)
                    throw ArtifactError(tensor.id + ": packed balanced panel exceeds code plane");
            }
            if (offset != geometry.code_bytes)
                throw ArtifactError(tensor.id + ": packed balanced panels do not cover the code plane");
        }
        result = std::move(geometry);
    }
    return *result;
}

void Reader::validate_object(ObjectHandle handle) const {
    const auto& object = directory().object(handle);
    if (std::holds_alternative<TensorObject>(object)) {
        (void)geometry(handle);
    } else if (std::get<ResourceObject>(object).encoding != kRawBytesEncoding) {
        throw ArtifactError(object_id(object) + ": unsupported resource encoding");
    }
}

std::vector<ReadSegment> Reader::segments(std::uint64_t offset, std::uint64_t bytes) const {
    const auto& data = directory();
    if (offset > data.payload_bytes || bytes > data.payload_bytes - offset) {
        throw ArtifactError("read range exceeds logical payload");
    }
    std::vector<ReadSegment> result;
    if (!bytes) { return result; }
    const auto found     = std::upper_bound(data.files.begin(), data.files.end(), offset,
                                            [](std::uint64_t position, const FileRecord& file) {
                                            return position < file.logical_begin;
                                        });
    std::size_t index    = static_cast<std::size_t>(found - data.files.begin() - 1);
    std::uint64_t copied = 0;
    while (copied < bytes) {
        const auto& file = data.files[index];
        const auto local = offset + copied - file.logical_begin;
        const auto count = std::min(bytes - copied, file.payload_bytes - local);
        const auto start = impl_->payload_start(index);
        result.push_back({index, checked_add(start, local, "file offset"), copied, count});
        copied += count;
        ++index;
    }
    return result;
}

void Reader::read_into(std::uint64_t offset, std::span<std::byte> destination) const {
    try {
        for (const auto& segment : segments(offset, destination.size())) {
            impl_->file(segment.file_index)
                .read_exact(
                    segment.file_offset,
                    destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                        static_cast<std::size_t>(segment.bytes)));
        }
    } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
}

std::vector<std::byte> Reader::read_range(std::uint64_t offset, std::uint64_t bytes) const {
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host read size exceeds size_t");
    }
    (void)segments(offset, bytes);
    std::vector<std::byte> result(static_cast<std::size_t>(bytes));
    read_into(offset, result);
    return result;
}

std::vector<std::byte> Reader::read_object(ObjectHandle handle) const {
    validate_object(handle);
    const auto& object = directory().object(handle);
    return read_range(object_offset(object), object_bytes(object));
}

io::ReadOnlyFile Reader::open_file(std::size_t file_index, io::ReadMode mode) const {
    try {
        return impl_->open_file(file_index, mode);
    } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
}

} // namespace shifter_native::artifact
