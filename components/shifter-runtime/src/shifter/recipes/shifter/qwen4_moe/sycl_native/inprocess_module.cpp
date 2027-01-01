// The native SYCL prefill in the process of the engine. It reads the engine's dense weights and resident expert slots in place, copies the other
// experts from the engine's RAM blocks and writes the state where the engine keeps it. The module owns only per-prompt scratch.
#include "shifter/recipes/shifter/qwen4_moe/sycl_native/token_forward.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>

namespace py = pybind11;
using namespace shifter_native::models::qwen4_moe::sycl_backend;

namespace {

// All memory is USM of the engine, which lives in the same SYCL context.
std::uint8_t* pointer(std::uint64_t address) { return reinterpret_cast<std::uint8_t*>(address); }

class EngineWeights final : public ExternalWeights {
public:
    // slabs: (address, bytes) by slab index (address 0: not device memory); tensors: (file offset, bytes, slab, offset in slab).
    void set_dense(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& slabs,
                   const std::vector<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t>>& tensors) {
        ranges_.clear();
        for (const auto& [offset, bytes, slab, at] : tensors)
            if (slab < slabs.size() && slabs[slab].first) ranges_.push_back({offset, bytes, pointer(slabs[slab].first) + at});
        std::sort(ranges_.begin(), ranges_.end(), [](const auto& a, const auto& b) { return a.file_offset < b.file_offset; });
    }

    // One routed layer for the next prompt: per expert (source, index), source 0 slot / 1 RAM block / 2 file; per plane
    // (file offset of expert 0, per-expert stride, address of the slot buffer or 0, host address per expert).
    using Planes = std::vector<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::vector<std::uint64_t>>>;
    void set_layer(int layer, const std::vector<std::pair<int, int>>& places, const Planes& planes) {
        if (layer >= int(layers_.size())) layers_.resize(layer + 1);
        auto& target = layers_[layer];
        target.places = places;
        target.planes.clear();
        for (const auto& [offset, stride, slots, ram] : planes) target.planes[offset] = {stride, pointer(slots), ram};
    }

    const void* device_range(std::uint64_t file_offset, std::uint64_t bytes) const override {
        auto it = std::upper_bound(ranges_.begin(), ranges_.end(), file_offset, [](std::uint64_t value, const Range& range) {
            return value < range.file_offset;
        });
        if (it == ranges_.begin()) return nullptr;
        --it;
        if (file_offset + bytes > it->file_offset + it->bytes) return nullptr;
        return it->device + (file_offset - it->file_offset);
    }

    Source expert_source(int layer, std::uint64_t part_file_offset, int expert) const override {
        if (layer >= int(layers_.size())) return {};   // not an offloaded layer: its experts are read from the file
        const auto& target = layers_[layer];
        const auto plane = target.planes.find(part_file_offset);
        if (plane == target.planes.end()) throw std::runtime_error("expert part not exported by the store");
        const auto [source, index] = target.places.at(expert);
        if (source == 0 && plane->second.slots) return {std::uint64_t(plane->second.slots + std::uint64_t(index) * plane->second.stride), 0};
        if (source == 1 || (source == 0 && !plane->second.slots)) {
            const auto host = plane->second.ram.at(expert);
            if (host) return {0, host};
        }
        return {};
    }

private:
    struct Range { std::uint64_t file_offset, bytes; std::uint8_t* device; };
    struct Plane { std::uint64_t stride; std::uint8_t* slots; std::vector<std::uint64_t> ram; };
    struct Layer { std::vector<std::pair<int, int>> places; std::map<std::uint64_t, Plane> planes; };

    std::vector<Range> ranges_;
    std::vector<Layer> layers_;
};

sycl::device choose_device(const std::string& uuid_hex) {
    for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (uuid_hex.empty()) return device;
        if (!device.has(sycl::aspect::ext_intel_device_info_uuid)) continue;
        const auto uuid = device.get_info<sycl::ext::intel::info::device::uuid>();
        std::string hex;
        for (const auto byte : uuid) { char text[3]; std::snprintf(text, sizeof(text), "%02x", unsigned(byte)); hex += text; }
        if (hex == uuid_hex) return device;
    }
    throw std::runtime_error("no SYCL GPU has the UUID of the engine's card");
}

sycl::property_list queue_properties() {
    // SHIFTER_B70_PROFILE_OPS settles and times every operation (token_forward.cpp), which needs event profiling.
    if (std::getenv("SHIFTER_B70_PROFILE_OPS") || std::getenv("SHIFTER_B70_GAP_STATS") || std::getenv("SHIFTER_B70_EXTERNAL_TRACE"))
        return {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
    return {sycl::property::queue::in_order{}};
}

class Session {
public:
    Session(const std::string& artifact, const std::string& inventory, const std::string& device_uuid, std::uint64_t budget)
        : queue_(choose_device(device_uuid), queue_properties()),
          weights_(std::make_shared<EngineWeights>()),
          prefill_(queue_, artifact, nlohmann::json::parse(std::ifstream(inventory)), budget, weights_) {}

    void set_dense(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& slabs,
                   const std::vector<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t>>& tensors) {
        weights_->set_dense(slabs, tensors);
    }
    void set_layer(int layer, const std::vector<std::pair<int, int>>& places, const EngineWeights::Planes& planes) {
        weights_->set_layer(layer, places, planes);
    }
    void clear_states() { prefill_.clear_direct_sinks(); }
    void trim() { prefill_.trim(); }
    void map_tables() { prefill_.map_tables(); }
    void set_budget(std::uint64_t grant_bytes, std::uint64_t arena_bytes, bool keep) { prefill_.set_budget(grant_bytes, arena_bytes, keep); }
    void set_slice(int tokens) { prefill_.set_slice(tokens); }
    void set_lane_store(bool enabled) { prefill_.set_lane_store(enabled); }
    void set_lane_slots(const std::vector<bool>& layers) { prefill_.set_lane_slots(layers); }
    py::dict memory(bool reset_peaks, bool with_sites) {
        const auto report = prefill_.memory(reset_peaks, with_sites);
        py::dict out;
        out["device"] = report.device; out["shared"] = report.shared; out["host"] = report.host;
        out["device_peak"] = report.device_peak; out["shared_peak"] = report.shared_peak; out["host_peak"] = report.host_peak;
        out["gpu_peak"] = report.gpu_peak;
        out["arena"] = py::make_tuple(report.arena_capacity, report.arena_used, report.arena_peak, report.arena_served, report.arena_refused); out["in_use_peak"] = report.in_use_peak; out["cached_device"] = report.cached_device; out["cached_shared"] = report.cached_shared;
        py::list sites;
        for (const auto& site : report.sites) sites.append(py::make_tuple(site.kind, site.where, site.bytes, site.count));
        out["sites"] = sites;
        py::list peak_sites;
        for (const auto& site : report.peak_sites) peak_sites.append(py::make_tuple(site.kind, site.where, site.bytes, site.count));
        out["peak_sites"] = peak_sites;
        return out;
    }
    // role: rec, conv (GDN), kv, qsa (attention), ring (the rows of the feature layers, of the layer "features"); the buffer is the receiving
    // state's own device memory. `layer`: a layer's number, or "mtp" for the draft layer. `offset`, `size`: the part of one sequence
    // in a buffer that several share (size 0: the whole buffer).
    void set_state(const std::string& layer, const std::string& role, std::uint64_t address, std::uint64_t bytes, std::uint64_t offset,
                   std::uint64_t size) {
        if (offset + size > bytes) throw std::invalid_argument("a sequence's state lies outside its buffer");
        prefill_.set_direct_sink(layer + "." + role, pointer(address) + offset, size ? size : bytes);
    }

    // The prefill runs on its own thread; the importer adopts a window's state after its last layer.
    void start(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> ids, int window, std::vector<int> layers, std::string reader) {
        std::vector<int> tokens(ids.data(), ids.data() + ids.size());
        py::gil_scoped_release release;
        prefill_.start(tokens, {std::move(layers), std::move(reader)}, window);
    }
    // `positions`: int32 [prompt cells][3]; `spans`: (first cell, BF16 bits [cells][width]). Both empty: the next prompts are text.
    void set_media(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> positions,
                   const std::vector<std::pair<int, py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>>>& spans) {
        PromptMedia media;
        if (positions.size() && (positions.ndim() != 2 || positions.shape(1) != PromptMedia::axes))
            throw std::invalid_argument("image positions are [cells][3]");
        media.positions.assign(positions.data(), positions.data() + positions.size());
        for (const auto& [first, values] : spans) {
            if (values.ndim() != 2 || first < 0) throw std::invalid_argument("image rows are [cells][width]");
            media.rows.push_back({first, int(values.shape(0)), {values.data(), values.data() + values.size()}});
        }
        prefill_.set_media(std::move(media));
    }
    void set_layers(int first, int stop) { prefill_.set_layers(first, stop); }
    int chunk_end() { return prefill_.chunk_end(); }
    void drop_state() { prefill_.drop_state(); }
    void adopt(int position, int limit, const std::map<std::string, py::bytes>& planes) {
        std::map<std::string, std::vector<char>> held;
        for (const auto& [name, data] : planes) {
            const std::string_view view = data;
            held.emplace(name, std::vector<char>(view.begin(), view.end()));
        }
        py::gil_scoped_release release;
        prefill_.adopt(position, limit, held);
    }
    // `rows`: null, or [tokens of the chunk][streams * width] as uint16 (BF16 bits) or float32.
    void start_chunk(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> ids, int first, py::object rows, std::size_t row_values,
                     bool scores, std::vector<int> layers, int limit, std::string reader) {
        std::vector<int> tokens(ids.data(), ids.data() + ids.size());
        InProcessPrefill::Chunk chunk;
        chunk.first = first; chunk.scores = scores; chunk.limit = limit;
        py::array held;
        if (!rows.is_none()) {
            held = py::cast<py::array>(rows);
            chunk.rows_bf16 = held.dtype().is(py::dtype::of<std::uint16_t>());
            if (!chunk.rows_bf16 && !held.dtype().is(py::dtype::of<float>())) throw std::invalid_argument("rows are BF16 bits or FP32");
            if (!(held.flags() & py::array::c_style) || std::size_t(held.size()) != (tokens.size() - first) * row_values)
                throw std::invalid_argument("the rows do not match the chunk");
            chunk.rows = held.data();
        }
        py::gil_scoped_release release;
        prefill_.start_chunk(tokens, chunk, {std::move(layers), std::move(reader)});
    }
    // Planes (name -> uint8 view into pinned memory, valid until the next start) of one layer; -1: those exported after the last layer.
    py::dict layer(int index) {
        std::vector<InProcessPrefill::Plane> planes;
        {
            py::gil_scoped_release release;
            planes = prefill_.layer(index);
        }
        py::dict out;
        for (const auto& plane : planes) out[py::str(plane.name)] = view(plane);
        return out;
    }
    py::dict finish() {
        InProcessPrefill::Result result;
        {
            py::gil_scoped_release release;
            result = prefill_.finish();
        }
        return summary(result);
    }
    // start + finish with every plane: the unstreamed form.
    py::dict prefill(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> ids, std::vector<int> layers) {
        std::vector<int> tokens(ids.data(), ids.data() + ids.size());
        InProcessPrefill::Result result;
        {
            py::gil_scoped_release release;
            result = prefill_.prefill(tokens, {std::move(layers), {}});
        }
        auto out = summary(result);
        py::dict planes;
        for (const auto& plane : result.planes) planes[py::str(plane.name)] = view(plane);
        out["planes"] = planes;
        return out;
    }

private:
    static py::array view(const InProcessPrefill::Plane& plane) {
        // The bytes live in the pinned export arena, which the next prompt overwrites: the array does not own them.
        py::capsule keep(plane.data, [](void*) {});
        return py::array(py::dtype::of<std::uint8_t>(), {py::ssize_t(plane.bytes)}, {py::ssize_t(1)}, plane.data, keep);
    }
    static py::dict summary(const InProcessPrefill::Result& result) {
        py::dict out;
        out["logits"] = py::array_t<float>(result.logits.size(), result.logits.data());
        out["seconds"] = result.seconds;
        if (result.rows) {      // for the next stage, valid until the next chunk starts
            py::capsule keep(result.rows, [](void*) {});
            out["rows"] = py::array(py::dtype::of<std::uint16_t>(), {py::ssize_t(result.rows_bytes / 2)}, {py::ssize_t(2)}, result.rows, keep);
        }
        py::dict stats;
        for (const auto& [name, value] : result.stats) stats[py::str(name)] = value;
        out["stats"] = stats;
        py::list host;
        for (const auto& row : result.host_trace) host.append(py::make_tuple(int(row[0]), int(row[1]), row[2]));
        out["host_trace"] = host;
        py::list repacks;
        for (const auto& row : result.repack_trace) repacks.append(py::make_tuple(int(row[0]), int(row[1]), row[2], row[3]));
        out["repack_trace"] = repacks;
        out["miss_bytes"] = result.miss_bytes;
        out["file_bytes"] = result.file_bytes;
        out["copied_dense_bytes"] = result.copied_dense_bytes;
        return out;
    }
    sycl::queue queue_;
    std::shared_ptr<EngineWeights> weights_;
    InProcessPrefill prefill_;
};

}  // namespace

PYBIND11_MODULE(_sycl_intel_prefill, module) {
    py::class_<Session>(module, "Session")
        .def(py::init<const std::string&, const std::string&, const std::string&, std::uint64_t>(),
             py::arg("artifact"), py::arg("inventory"), py::arg("device_uuid"), py::arg("budget"))
        .def("set_dense", &Session::set_dense)
        .def("set_layer", &Session::set_layer)
        .def("clear_states", &Session::clear_states)
        .def("trim", &Session::trim, py::call_guard<py::gil_scoped_release>())
        .def("map_tables", &Session::map_tables, py::call_guard<py::gil_scoped_release>())
        .def("set_budget", &Session::set_budget, py::arg("grant_bytes"), py::arg("arena_bytes") = 0, py::arg("keep") = false)
        .def("set_slice", &Session::set_slice, py::arg("tokens"))
        .def("set_lane_store", &Session::set_lane_store, py::arg("enabled"))
        .def("set_lane_slots", &Session::set_lane_slots, py::arg("layers"))
        .def("memory", &Session::memory, py::arg("reset_peaks") = false, py::arg("sites") = true)
        .def("set_state", &Session::set_state, py::arg("layer"), py::arg("role"), py::arg("address"), py::arg("bytes"),
             py::arg("offset") = 0, py::arg("size") = 0)
        .def("start", &Session::start, py::arg("ids"), py::arg("window") = 0,
             py::arg("layers") = std::vector<int>{}, py::arg("reader") = "")
        .def("set_media", &Session::set_media, py::arg("positions"), py::arg("spans"))
        .def("set_layers", &Session::set_layers, py::arg("first"), py::arg("stop"))
        .def("start_chunk", &Session::start_chunk, py::arg("ids"), py::arg("first"), py::arg("rows"), py::arg("row_values"),
             py::arg("scores"), py::arg("layers"), py::arg("limit"), py::arg("reader") = "")
        .def("chunk_end", &Session::chunk_end)
        .def("drop_state", &Session::drop_state)
        .def("adopt", &Session::adopt, py::arg("position"), py::arg("limit"), py::arg("planes"))
        .def("layer", &Session::layer)
        .def("finish", &Session::finish)
        .def("prefill", &Session::prefill, py::arg("ids"), py::arg("layers") = std::vector<int>{});
}
