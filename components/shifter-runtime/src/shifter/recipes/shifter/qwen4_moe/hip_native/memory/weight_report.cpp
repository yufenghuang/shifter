// What the weights hold on the device. Every tensor should have one resident form that all execution modes read. `prepared_weights` lists
// what is kept beside the banks: a second form of a matrix, or data derived from it.
#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

void Program::Impl::release_source(const std::string& name) {
    context.synchronize();
    converted.erase(&weights.at(name));
    weights.release(name);
}

std::vector<std::pair<const char*, std::size_t>> Program::Impl::prepared_weights() const {
    std::vector<std::pair<const char*, std::size_t>> made;
    const auto line = [&](const char* what, auto&& bytes_of) {
        std::size_t bytes = 0;
        for (const auto& layer : layers) bytes += bytes_of(layer);
        made.emplace_back(what, bytes);
    };
    const auto prepared = [](const PreparedSq8& p) { return p.scales.size() + p.rotation.size(); };
    std::size_t channel = 0, floats = 0;
    for (const auto& [bank, form] : channel_weights) channel += prepared(form);
    for (const auto& [bank, form] : converted) floats += form.size();
    made.emplace_back("scales by bank", channel);
    line("scales of joined banks", [&](const LayerState& l) {
        return prepared(l.gdn_input) + prepared(l.attention_input) + prepared(l.shared_gate_up) + prepared(l.gdn_unpacked) + l.gdn_rotation.size(); });
    line("linear attention controls in BF16", [](const LayerState& l) { return l.gdn_control_weights.size(); });
    line("narrow pass: scales, tables", [](const LayerState& l) {
        return l.pass_gdn_scales.size() + l.pass_tables.size() + l.pass_scales.size() + l.pass_attention_scales.size(); });
    made.emplace_back("converted to BF16", floats);
    made.emplace_back("embedding on the card", token_device.size());
    made.emplace_back("1-bit copy of the output head", screened_head_memory.size());
    std::erase_if(made, [](const auto& entry) { return !entry.second; });
    return made;
}

std::size_t Program::Impl::moved_weight_bytes() const {
    std::size_t bytes = draft_layer.router.size();
    for (const auto& l : layers) bytes += l.router.size() + l.convolution.size();
    return bytes;
}

std::size_t Program::prepared_weight_bytes() const {
    std::size_t bytes = 0;
    for (const auto& [what, size] : impl_->prepared_weights()) bytes += size;
    return bytes;
}

std::size_t Program::device_weight_bytes() const {
    return impl_->weights.device_bytes() + impl_->moved_weight_bytes() + prepared_weight_bytes();
}

const ScreenedHeadState& Program::screened_head_state() const { return impl_->screened_head_state; }

std::pair<std::size_t, std::size_t> Program::workspace_use() {
    auto& work = impl_->work;
    const std::pair use{work.capacity(), work.peak_used()};
    work.reset_peak();
    return use;
}

void Program::Impl::report_weights() {
    std::size_t second = 0;
    std::string text;
    for (const auto& [what, bytes] : prepared_weights()) {
        second += bytes;
        text += std::string(text.empty() ? "" : "; ") + what + " " + std::to_string((bytes + 512) >> 10) + " KiB";
    }
    report(tuning.diagnostics, LogLevel::Info,
           "Weights on the device: banks %.1f MiB, offloaded experts' share %.1f MiB, routers and convolutions %.1f MiB; made from them and kept "
           "%.1f MiB (%s)\n", weights.device_bytes() / 1048576.0, weights.residency().device_bytes() / 1048576.0, moved_weight_bytes() / 1048576.0,
           second / 1048576.0, text.c_str());
}

} // namespace shifter_native::models::qwen4_moe
