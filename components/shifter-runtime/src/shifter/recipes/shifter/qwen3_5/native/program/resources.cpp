#include "shifter/recipes/shifter/qwen3_5/native/program/resources.h"

#include "shifter/recipes/types/cuda/native/core/startup.h"
#include "shifter/recipes/shared/native/load_options.h"

#include <limits>
#include <stdexcept>

namespace shifter_native::models::qwen3_5 {
namespace {

constexpr std::size_t kAlignment = 256;

std::int32_t dimension(std::uint64_t value) {
    if (value == 0 || value > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("Qwen3.5 resource dimension is outside the Tensor domain");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

ResourceLayout plan_resources(const ResourceSpec& spec) {
    if (spec.decoder.enable_mtp != (spec.frame.backend == SpeculativeBackend::Mtp) ||
        spec.decoder.kv_table_rows < static_cast<std::int32_t>(spec.frame.batch_capacity)) {
        throw std::invalid_argument("Qwen3.5 context and frame capacities do not agree");
    }
    LayoutBuilder builder;
    ResourceLayout out;
    out.decoder      = plan_decoder_state(builder, spec.decoder);
    out.state_images = plan_state_image_layout(spec.state_images);
    if (spec.replay_records) {
        out.replay_records = plan_gdn_replay_records(builder, *spec.replay_records);
    }
    out.frame = plan_frames(builder, spec.frame);
    if (!spec.frame.causal_scoring) {
        out.token_counts = builder.add_tensor(
            DType::I32, {spec.frame.public_tokens, dimension(spec.frame.batch_capacity)},
            kAlignment, "residency sampling token counts");
    }
    out.context_bytes      = spec.context_bytes;
    out.host_context_bytes = spec.host_context_bytes;
    out.bytes              = builder.finish(kAlignment, "Qwen3.5 execution resources");
    return out;
}

std::vector<RecordSpec> ResourceLayout::context_records() const {
    std::vector<RecordSpec> records{
        {state_images.images.image_bytes, state_images.images.alignment},
        {decoder.text_kv.pages.page_bytes, decoder.text_kv.pages.alignment}};
    if (const auto& mtp = decoder.mtp_kv)
        records.push_back({mtp->pages.page_bytes, mtp->pages.alignment});
    return records;
}

std::size_t ResourceLayout::pinned_bytes() const {
    const auto mapping_bytes = [](const PagedKVCacheLayout& cache) {
        const auto& table = cache.execution_tables.spec;
        return std::size_t(table.logical_page_capacity) * table.table_rows * sizeof(std::int64_t);
    };
    auto mapping = mapping_bytes(decoder.text_kv);
    if (decoder.mtp_kv) mapping += mapping_bytes(*decoder.mtp_kv);
    const auto counts = token_counts ? std::size_t(frame.spec.public_tokens) *
                                           frame.spec.batch_capacity * sizeof(std::int32_t)
                                     : 0;
    return frame.host.bytes + 2 * mapping + counts;
}

Resources::Resources(DeviceContext& device, const ResourceLayout& layout,
                     const WorkspaceSpec& workspace, const StartupObserver& observer)
    : context_records(layout.context_records()), context(device.device(), layout.context_bytes),
      persistent(device.device(), layout.bytes),
      workspace_storage(device.device(), workspace.capacity),
      work(workspace_storage.span().subspan(0, workspace.general_capacity)),
      decoder(context.span(), persistent.span(), layout.decoder),
      state_images(context.span(), layout.state_images), frame(persistent.span(), layout.frame) {
    if (workspace.general_capacity == 0 || workspace.capacity < workspace.general_capacity) {
        throw std::invalid_argument("Qwen3.5 execution workspace layout is inconsistent");
    }
    if (layout.host_context_bytes) {
        StartupPhaseScope phase(observer, StartupPhase::HostContextPin, StartupProgressUnit::Bytes,
                                layout.host_context_bytes);
        host_context = PinnedHostBuffer(layout.host_context_bytes);
        phase.complete(layout.host_context_bytes, layout.host_context_bytes);
    }
    if (workspace.vision) vision.emplace(device, *workspace.vision);
    const auto backing = persistent.span();
    if (layout.replay_records) {
        replay_records.emplace(backing, *layout.replay_records);
        replay_fold.emplace(*replay_records, state_images.linear().all_layers_view());
    }
    if (layout.token_counts) {
        token_counts = layout.token_counts->bind(backing);
        CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream()));
    }
}

PagedKVCache* Resources::backend_kv() noexcept {
    return decoder.mtp_cache();
}

const PagedKVCache* Resources::backend_kv() const noexcept {
    return decoder.mtp_cache();
}

} // namespace shifter_native::models::qwen3_5
