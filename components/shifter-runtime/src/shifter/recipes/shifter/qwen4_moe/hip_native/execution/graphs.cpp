#include "hip/hip_runtime.h"
#include "shifter/recipes/shifter/qwen4_moe/hip_native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

void Program::Impl::launch_graph(GraphSegment& segment) {
    join_kv_persist();
    if (segment.copies_version != placement_version) {
        segment.executable.update_copies(segment.definition, [&](const void* destination, const void* source) {
            return weights.residency().staged_copy_bytes(destination, source);
        });
        segment.copies_version = placement_version;
    }
    segment.launch(exec());
}

Tensor Program::Impl::replay_or_run(BatchReplay* replay, const std::function<Tensor()>& body) {
    if (!replay) return body();
    const bool log = tuning.memory_log;
    const auto describe = [&](const char* what, std::chrono::steady_clock::time_point since) {
        std::string text;
        for (const auto& [key, value] : batch_graphs)
            if (&value == replay) for (int k : key) text += std::to_string(k) + " ";
        report(tuning.diagnostics, LogLevel::Debug, "graph %s %.1f ms key %s\n", what,
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - since).count(), text.c_str());
    };
    if (!replay->warmed) {
        const auto since = std::chrono::steady_clock::now();
        replay->output = body();
        replay->warmed = true;
        if (log) describe("eager", since);
        return replay->output;
    }
    if (!replay->graph.executable.ready()) {
        const auto since = std::chrono::steady_clock::now();
        prepare_graph(replay->graph, [&] { replay->output = body(); });
        if (log) describe("capture", since);
    }
    host_timing.lap("before launch");
    launch_graph(replay->graph);
    host_timing.lap("graph launch call");
    return replay->output;
}

} // namespace shifter_native::models::qwen4_moe
