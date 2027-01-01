#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/recipes/shifter/qwen4_moe/sycl_native/token_forward.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <sstream>

namespace {

template<class T>
void write_binary(const std::filesystem::path& path, std::span<const T> values) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size_bytes()));
    output.close();
    if (!output) throw std::runtime_error("Unable to write " + path.string());
}

}  // namespace

int main(int argc, char** argv) try {
    int positional = argc, score_from = 0;
    bool all_logits = false;
    bool a8_projections = false, protected_kv = false, xmx_router = false, gpu_attention_prepare = false, matrix_attention = false;
    int timed_prefill = 0, timed_chunk = 0, scoring_chunk = 64;
    int verifier_window = 0;
    int transaction_prefix = 0, transaction_window = 0, transaction_keep = 0;
    int mtp_prefix = 0, mtp_depth = 0;
    int mtp_rounds = 0;
    bool mtp_adaptive = false;
    bool mtp_sparse_test = false, fast_router = false;
    std::vector<double> mtp_costs;
    unsigned resident_mib = 0;
    int warmups = 0;
    if (argc > 5) {
        const std::string flag = argv[argc - 1];
        if (flag == "--all-logits") {
            all_logits = true;
            --positional;
        } else if (flag.starts_with("--all-logits-resident=")) {
            const auto value = flag.substr(std::string_view("--all-logits-resident=").size());
            std::size_t parsed = 0;
            const auto amount = std::stoul(value, &parsed);
            if (parsed != value.size() || amount == 0 || amount > std::numeric_limits<unsigned>::max())
                throw std::invalid_argument("Invalid resident budget");
            resident_mib = unsigned(amount);
            all_logits = true;
            --positional;
        } else if (flag.starts_with("--score-a8=") || flag.starts_with("--score-protected-a8=") ||
                   flag.starts_with("--score-protected=") || flag.starts_with("--score-xmx-router=") || flag.starts_with("--score-xmx-router-gpu-prep=") || flag.starts_with("--score-fast-router=") || flag.starts_with("--score-a16=") || flag.starts_with("--score-bf16-matrix-attention=")) {
            matrix_attention = flag.starts_with("--score-bf16-matrix-attention=");
            fast_router = flag.starts_with("--score-fast-router=");
            gpu_attention_prepare = matrix_attention || flag.starts_with("--score-xmx-router-gpu-prep=");
            xmx_router = gpu_attention_prepare || flag.starts_with("--score-xmx-router=");
            protected_kv = xmx_router || flag.starts_with("--score-protected-a8=") || flag.starts_with("--score-protected=");
            std::istringstream values(flag.substr(flag.find('=') + 1));
            char first = 0, second = 0, extra = 0;
            std::int64_t budget = 0;
            if (!(values >> score_from >> first >> scoring_chunk >> second >> budget) ||
                first != ',' || second != ',' || score_from < 0 || scoring_chunk <= 0 || budget <= 0 ||
                budget > std::numeric_limits<unsigned>::max() || (values >> extra))
                throw std::invalid_argument("Specify --score-a8=start,chunk,resident-MiB");
            resident_mib = unsigned(budget);
            a8_projections = !flag.starts_with("--score-protected=") && !flag.starts_with("--score-a16=") && !fast_router;
            all_logits = true;
            --positional;
        } else if (flag.starts_with("--score-from=")) {
            const auto value = flag.substr(std::string_view("--score-from=").size());
            std::size_t parsed = 0;
            score_from = std::stoi(value, &parsed);
            if (parsed != value.size()) throw std::invalid_argument("Invalid score start");
            all_logits = true;
            --positional;
        } else if (flag.starts_with("--check-mtp-rounds=") || flag.starts_with("--check-adaptive-mtp-rounds=") ||
                   flag.starts_with("--check-adaptive-mtp-sparse-rounds=") ||
                   flag.starts_with("--check-protected-adaptive-mtp-rounds=") || flag.starts_with("--check-protected-fast-router-adaptive-mtp-rounds=")) {
            fast_router = flag.starts_with("--check-protected-fast-router-adaptive-mtp-rounds=");
            protected_kv = fast_router || flag.starts_with("--check-protected-adaptive-mtp-rounds=");
            mtp_sparse_test = flag.starts_with("--check-adaptive-mtp-sparse-rounds=");
            mtp_adaptive = protected_kv || mtp_sparse_test || flag.starts_with("--check-adaptive-mtp-rounds=");
            const auto value = flag.substr(flag.find('=') + 1);
            std::istringstream fields(value);
            std::vector<std::string> parsed;
            for (std::string field; std::getline(fields, field, ',');) {
                parsed.push_back(field);
            }
            if ((parsed.size() != 4 && !(mtp_adaptive && parsed.size() == 9)) || value.empty() || value.back() == ',')
                throw std::invalid_argument("Specify --check-mtp-rounds=prefix,depth,rounds,resident-MiB");
            int geometry[4];
            for (int i = 0; i < 4; ++i) {
                std::size_t consumed = 0;
                geometry[i] = std::stoi(parsed[i], &consumed);
                if (consumed != parsed[i].size() || geometry[i] <= 0) throw std::invalid_argument("Invalid MTP rounds geometry");
            }
            mtp_prefix = geometry[0]; mtp_depth = geometry[1]; mtp_rounds = geometry[2]; resident_mib = geometry[3];
            for (std::size_t i = 4; i < parsed.size(); ++i) {
                std::size_t consumed = 0;
                const double cost = std::stod(parsed[i], &consumed);
                if (consumed != parsed[i].size() || !std::isfinite(cost) || cost <= 0)
                    throw std::invalid_argument("Invalid MTP depth cost");
                mtp_costs.push_back(cost);
            }
            --positional;
        } else if (flag.starts_with("--probe-mtp=")) {
            const auto value = flag.substr(std::string_view("--probe-mtp=").size());
            std::istringstream fields(value);
            std::vector<int> parsed;
            for (std::string field; std::getline(fields, field, ',');) {
                std::size_t consumed = 0;
                const int number = std::stoi(field, &consumed);
                if (consumed != field.size() || number <= 0) throw std::invalid_argument("Invalid MTP probe geometry");
                parsed.push_back(number);
            }
            if (parsed.size() != 3 || value.empty() || value.back() == ',')
                throw std::invalid_argument("Specify --probe-mtp=prefix,depth,resident-MiB");
            mtp_prefix = parsed[0]; mtp_depth = parsed[1]; resident_mib = parsed[2];
            --positional;
        } else if (flag.starts_with("--check-transaction=") || flag.starts_with("--check-protected-transaction=")) {
            protected_kv = flag.starts_with("--check-protected-transaction=");
            const auto value = flag.substr(flag.find('=') + 1);
            std::istringstream fields(value);
            std::vector<int> parsed;
            for (std::string field; std::getline(fields, field, ',');) {
                std::size_t consumed = 0;
                const int number = std::stoi(field, &consumed);
                if (consumed != field.size() || number < 0 || (number == 0 && parsed.size() != 2))
                    throw std::invalid_argument("Invalid transaction geometry");
                parsed.push_back(number);
            }
            if (parsed.size() != 4 || value.empty() || value.back() == ',')
                throw std::invalid_argument("Specify --check-transaction=prefix,window,keep,resident-MiB");
            transaction_prefix = parsed[0]; transaction_window = parsed[1]; transaction_keep = parsed[2];
            resident_mib = parsed[3];
            --positional;
        } else if (flag.starts_with("--check-verifier=") || flag.starts_with("--check-protected-verifier=")) {
            protected_kv = flag.starts_with("--check-protected-verifier=");
            const auto value = flag.substr(flag.find('=') + 1);
            const auto comma = value.find(',');
            if (comma == std::string::npos) throw std::invalid_argument("Specify --check-verifier=window,resident-MiB");
            std::size_t parsed = 0;
            verifier_window = std::stoi(value.substr(0, comma), &parsed);
            if (parsed != comma || verifier_window <= 1) throw std::invalid_argument("Invalid verifier window");
            const auto budget = value.substr(comma + 1);
            parsed = 0;
            resident_mib = std::stoul(budget, &parsed);
            if (parsed != budget.size() || !resident_mib) throw std::invalid_argument("Invalid resident budget");
            --positional;
        } else if (flag.starts_with("--time-forward=") || flag.starts_with("--time-a8-forward=") ||
                   flag.starts_with("--time-protected-forward=") || flag.starts_with("--time-protected-a8-forward=") || flag.starts_with("--time-xmx-router=") || flag.starts_with("--time-xmx-router-gpu-prep=") || flag.starts_with("--time-bf16-matrix-attention=")) {
            matrix_attention = flag.starts_with("--time-bf16-matrix-attention=");
            gpu_attention_prepare = matrix_attention || flag.starts_with("--time-xmx-router-gpu-prep=");
            xmx_router = gpu_attention_prepare || flag.starts_with("--time-xmx-router=");
            protected_kv = xmx_router || flag.starts_with("--time-protected-forward=") || flag.starts_with("--time-protected-a8-forward=");
            a8_projections = xmx_router || flag.starts_with("--time-a8-forward=") || flag.starts_with("--time-protected-a8-forward=");
            const auto value = std::string_view(flag).substr(flag.find('=') + 1);
            const auto comma = value.find(',');
            if (comma == std::string_view::npos)
                throw std::invalid_argument("Specify --time-forward=prefill-tokens,chunk-size[,resident-MiB]");
            const auto parse_positive = [](std::string_view text) {
                std::size_t parsed = 0;
                const int count = std::stoi(std::string(text), &parsed);
                if (parsed != text.size() || count <= 0)
                    throw std::invalid_argument("Invalid forward timing size");
                return count;
            };
            timed_prefill = parse_positive(value.substr(0, comma));
            const auto budget = value.find(',', comma + 1);
            timed_chunk = parse_positive(value.substr(comma + 1, budget - comma - 1));
            if (budget != std::string_view::npos) {
                const auto warmup = value.find(',', budget + 1);
                resident_mib = parse_positive(value.substr(budget + 1, warmup - budget - 1));
                if (warmup != std::string_view::npos) warmups = parse_positive(value.substr(warmup + 1));
            }
            --positional;
        }
    }
    if (positional != 5 && positional != 6)
        throw std::invalid_argument("Usage: shifter_sycl_qwen4_token model.gguf inventory.json tokens-or-@file output [trace-directory] [--all-logits|--score-from=N|--score-a8=S,C,MiB|--time-forward=P,C[,MiB]|--time-a8-forward=P,C[,MiB]|--check-verifier=C,MiB|--check-transaction=P,C,K,MiB|--probe-mtp=P,D,MiB]");
    std::ifstream inventory(argv[2]);
    if (!inventory) throw std::runtime_error("Unable to open Qwen4 inventory");
    auto description = nlohmann::json::parse(inventory);
    std::string input(argv[3]);
    if (input.starts_with('@')) {
        std::ifstream token_file(input.substr(1));
        if (!token_file) throw std::runtime_error("Unable to open token ID file");
        input.assign(std::istreambuf_iterator<char>(token_file), std::istreambuf_iterator<char>());
        while (!input.empty() && (input.back() == '\n' || input.back() == '\r')) input.pop_back();
    }
    if (input.empty() || input.back() == ',') throw std::invalid_argument("Invalid token list");
    std::istringstream list(input);
    std::vector<int> tokens;
    for (std::string token; std::getline(list, token, ',');) {
        std::size_t parsed = 0;
        const int id = std::stoi(token, &parsed);
        if (parsed != token.size()) throw std::invalid_argument("Invalid token ID");
        tokens.push_back(id);
    }

    sycl::property_list queue_properties;
    {
        const bool in_order = std::getenv("SHIFTER_B70_SYNC") == nullptr;
        const bool profiling = std::getenv("SHIFTER_B70_PROFILE_OPS") != nullptr || std::getenv("SHIFTER_B70_GAP_STATS") != nullptr;
        if (in_order && profiling) queue_properties = {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
        else if (in_order) queue_properties = {sycl::property::queue::in_order{}};
        else if (profiling) queue_properties = {sycl::property::queue::enable_profiling{}};
    }
    sycl::queue queue{[](const sycl::device& device) {
        return device.is_gpu() && device.get_backend() == sycl::backend::ext_oneapi_level_zero ? 100 : -1;
    }, queue_properties};
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
    if (mtp_rounds) {
        if (positional != 5) throw std::invalid_argument("MTP rounds do not accept a trace directory");
        const auto result = shifter_native::models::qwen4_moe::sycl_backend::check_mtp_rounds(
            queue, argv[1], description, tokens, mtp_prefix, mtp_depth, mtp_rounds,
            std::size_t(resident_mib) << 20, mtp_adaptive, mtp_costs, mtp_sparse_test, protected_kv, fast_router);
        const nlohmann::json record{{"prefix", mtp_prefix}, {"depth", mtp_depth}, {"rounds", mtp_rounds},
            {"initial_pending", result.initial_pending}, {"accepted_per_round", result.accepted_per_round},
            {"adaptive", mtp_adaptive}, {"fast_router", fast_router}, {"kv", protected_kv ? "int8-protected" : "bf16"}, {"draft_widths", result.draft_widths}, {"draft_attempts", result.draft_attempts},
            {"sparse_index_test", mtp_sparse_test},
            {"depth_costs_ms", mtp_costs},
            {"emitted", result.emitted}, {"sequence_mismatches", result.sequence_mismatches},
            {"round_seconds", result.round_seconds},
            {"round_draft_seconds", result.round_draft_seconds},
            {"checkpoint_seconds", result.checkpoint_seconds}, {"draft_seconds", result.draft_seconds},
            {"verify_seconds", result.verify_seconds}, {"verify_forward_seconds", result.verify_forward_seconds},
            {"verify_head_seconds", result.verify_head_seconds}, {"commit_seconds", result.commit_seconds},
            {"verify_attention_seconds", result.verifier_detail.decode_attention_seconds},
            {"verify_gdn_seconds", result.verifier_detail.decode_gdn_seconds},
            {"verify_gdn_inputs_seconds", result.verifier_detail.decode_gdn_inputs_seconds},
            {"verify_gdn_window_seconds", result.verifier_detail.decode_gdn_window_seconds},
            {"verify_gdn_output_seconds", result.verifier_detail.decode_gdn_output_seconds},
            {"verify_gdn_chained_seconds", result.verifier_detail.decode_gdn_chained_seconds},
            {"verify_full_attention_seconds", result.verifier_detail.decode_full_attention_seconds},
            {"verify_full_inputs_seconds", result.verifier_detail.decode_full_inputs_seconds},
            {"verify_full_prepare_seconds", result.verifier_detail.decode_full_prepare_seconds},
            {"verify_full_attend_seconds", result.verifier_detail.decode_full_attend_seconds},
            {"verify_full_output_seconds", result.verifier_detail.decode_full_output_seconds},
            {"verify_experts_seconds", result.verifier_detail.decode_experts_seconds},
            {"verify_routed_seconds", result.verifier_detail.decode_routed_seconds},
            {"verify_routed_gate_up_seconds", result.verifier_detail.decode_routed_gate_up_seconds},
            {"verify_routed_down_seconds", result.verifier_detail.decode_routed_down_seconds},
            {"draft_router_seconds", result.draft_detail.decode_router_seconds},
            {"draft_routed_seconds", result.draft_detail.decode_routed_seconds},
            {"draft_routed_gate_up_seconds", result.draft_detail.decode_routed_gate_up_seconds},
            {"draft_routed_down_seconds", result.draft_detail.decode_routed_down_seconds},
            {"draft_shared_seconds", result.draft_detail.decode_shared_seconds},
            {"draft_norm_seconds", result.draft_detail.decode_norm_seconds},
            {"draft_hc_down_seconds", result.draft_detail.decode_hc_down_seconds},
            {"draft_hc_up_seconds", result.draft_detail.decode_hc_up_seconds},
            {"draft_attention_seconds", result.draft_detail.decode_attention_seconds},
            {"draft_head_seconds", result.draft_detail.decode_head_seconds},
            {"draft_first_attention_seconds", result.first_draft_detail.decode_attention_seconds},
            {"draft_first_head_seconds", result.first_draft_detail.decode_head_seconds},
            {"verify_router_seconds", result.verifier_detail.decode_router_seconds},
            {"verify_shared_seconds", result.verifier_detail.decode_shared_seconds},
            {"verify_mix_seconds", result.verifier_detail.decode_mix_seconds},
            {"verify_engram_seconds", result.verifier_detail.decode_engram_seconds},
            {"verify_engram_lookup_seconds", result.verifier_detail.decode_engram_lookup_seconds},
            {"verify_engram_host_seconds", result.verifier_detail.decode_engram_host_seconds},
            {"verify_engram_materialize_seconds", result.verifier_detail.decode_engram_materialize_seconds},
            {"verify_engram_cache_hits", result.verifier_detail.decode_engram_cache_hits},
            {"verify_engram_cache_misses", result.verifier_detail.decode_engram_cache_misses},
            {"verify_engram_projection_seconds", result.verifier_detail.decode_engram_projection_seconds},
            {"verify_engram_apply_seconds", result.verifier_detail.decode_engram_apply_seconds}};
        std::ofstream output(argv[4]);
        output << record.dump(2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("Unable to publish MTP rounds");
        std::cout << record.dump() << '\n';
        return result.sequence_mismatches ? 2 : 0;
    }
    if (mtp_prefix) {
        if (positional != 5) throw std::invalid_argument("MTP probe does not accept a trace directory");
        const auto probe = shifter_native::models::qwen4_moe::sycl_backend::probe_mtp(
            queue, argv[1], description, tokens, mtp_prefix, mtp_depth, std::size_t(resident_mib) << 20);
        const nlohmann::json record{{"prefix", mtp_prefix}, {"depth", mtp_depth}, {"pending", probe.pending},
            {"proposals", probe.proposals}, {"accepted", probe.accepted},
            {"draft_seconds", probe.draft_seconds}, {"verify_seconds", probe.verify_seconds},
            {"verified_rows", probe.verification.rows}, {"verified_values", probe.verification.values},
            {"mismatches", probe.verification.mismatches},
            {"max_absolute_difference", probe.verification.max_absolute_difference}};
        std::ofstream output(argv[4]);
        output << record.dump(2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("Unable to publish MTP probe");
        std::cout << record.dump() << '\n';
        return probe.verification.mismatches ? 2 : 0;
    }
    if (transaction_prefix) {
        if (positional != 5) throw std::invalid_argument("Transaction parity does not accept a trace directory");
        const auto parity = shifter_native::models::qwen4_moe::sycl_backend::check_verifier_transaction(
            queue, argv[1], description, tokens, transaction_prefix, transaction_window, transaction_keep,
            std::size_t(resident_mib) << 20, protected_kv);
        const nlohmann::json record{{"prefix", transaction_prefix}, {"window", transaction_window},
            {"keep", transaction_keep}, {"rows", parity.rows}, {"values", parity.values},
            {"mismatches", parity.mismatches}, {"state_values", parity.state_values},
            {"state_mismatches", parity.state_mismatches}, {"max_absolute_difference", parity.max_absolute_difference}};
        std::ofstream output(argv[4]);
        output << record.dump(2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("Unable to publish transaction parity");
        std::cout << record.dump() << '\n';
        return parity.mismatches || parity.state_mismatches ? 2 : 0;
    }
    if (verifier_window) {
        if (positional != 5) throw std::invalid_argument("Verifier parity does not accept a trace directory");
        const auto parity = shifter_native::models::qwen4_moe::sycl_backend::check_verifier_parity(
            queue, argv[1], description, tokens, verifier_window, std::size_t(resident_mib) << 20, protected_kv);
        const nlohmann::json record{{"window", verifier_window}, {"rows", parity.rows},
            {"values", parity.values}, {"mismatches", parity.mismatches}, {"state_values", parity.state_values},
            {"state_mismatches", parity.state_mismatches},
            {"max_absolute_difference", parity.max_absolute_difference}};
        std::ofstream output(argv[4]);
        output << record.dump(2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("Unable to publish verifier parity");
        std::cout << record.dump() << '\n';
        return parity.mismatches || parity.state_mismatches ? 2 : 0;
    }
    if (timed_prefill) {
        if (positional != 5 || std::size_t(timed_prefill) > tokens.size())
            throw std::invalid_argument("Timing requires a valid prefix and no trace directory");
        using namespace shifter_native::models::qwen4_moe::sycl_backend;
        const auto timing = time_forward_tokens(queue, argv[1], description, tokens,
                                                timed_prefill, timed_chunk, a8_projections,
                                                std::size_t(resident_mib) << 20, warmups, protected_kv, xmx_router, gpu_attention_prepare, matrix_attention);
        const auto record = nlohmann::json{
            {"prefill_projection_mode", a8_projections ? "protected-a8" : "a16"},
            {"decode_precision", "a16"}, {"xmx_router", xmx_router}, {"gpu_attention_prepare", gpu_attention_prepare}, {"matrix_attention", matrix_attention}, {"kv", protected_kv ? "int8-protected" : "bf16"}, {"prefill_tokens", timed_prefill},
            {"prefill_chunk", timed_chunk}, {"decode_tokens", tokens.size() - timed_prefill},
            {"resident_weight_budget_mib", resident_mib},
            {"resident_bytes_remaining", timing.resident_bytes_remaining},
            {"warmups", warmups},
            {"prefill_seconds", timing.prefill_seconds}, {"decode_seconds", timing.decode_seconds},
            {"decode_head_seconds", timing.decode_head_seconds},
            {"decode_mix_seconds", timing.decode_mix_seconds},
            {"decode_attention_seconds", timing.decode_attention_seconds},
            {"decode_gdn_seconds", timing.decode_gdn_seconds},
            {"decode_gdn_inputs_seconds", timing.decode_gdn_inputs_seconds},
            {"decode_gdn_window_seconds", timing.decode_gdn_window_seconds},
            {"decode_gdn_output_seconds", timing.decode_gdn_output_seconds},
            {"decode_gdn_chained_seconds", timing.decode_gdn_chained_seconds},
            {"decode_full_attention_seconds", timing.decode_full_attention_seconds},
            {"decode_full_inputs_seconds", timing.decode_full_inputs_seconds},
            {"decode_full_prepare_seconds", timing.decode_full_prepare_seconds},
            {"decode_full_attend_seconds", timing.decode_full_attend_seconds},
            {"decode_full_output_seconds", timing.decode_full_output_seconds},
            {"decode_experts_seconds", timing.decode_experts_seconds},
            {"decode_routed_seconds", timing.decode_routed_seconds},
            {"decode_shared_seconds", timing.decode_shared_seconds},
            {"decode_router_seconds", timing.decode_router_seconds},
            {"decode_expert_gather_seconds", timing.decode_expert_gather_seconds},
            {"decode_norm_seconds", timing.decode_norm_seconds},
            {"decode_hc_down_seconds", timing.decode_hc_down_seconds},
            {"decode_hc_up_seconds", timing.decode_hc_up_seconds},
            {"decode_engram_seconds", timing.decode_engram_seconds},
            {"decode_inject_seconds", timing.decode_inject_seconds},
            {"prefill_engram_seconds", timing.prefill_engram_seconds},
            {"prefill_embedding_seconds", timing.prefill_embedding_seconds},
            {"prefill_mix_seconds", timing.prefill_mix_seconds},
            {"prefill_norm_seconds", timing.prefill_norm_seconds},
            {"prefill_hc_down_seconds", timing.prefill_hc_down_seconds},
            {"prefill_hc_up_seconds", timing.prefill_hc_up_seconds},
            {"prefill_head_seconds", timing.prefill_head_seconds},
            {"prefill_attention_seconds", timing.prefill_attention_seconds},
            {"prefill_gdn_seconds", timing.prefill_gdn_seconds},
            {"prefill_gdn_inputs_seconds", timing.prefill_gdn_inputs_seconds},
            {"prefill_gdn_window_seconds", timing.prefill_gdn_window_seconds},
            {"prefill_gdn_output_seconds", timing.prefill_gdn_output_seconds},
            {"prefill_gdn_chained_seconds", timing.prefill_gdn_chained_seconds},
            {"prefill_full_attention_seconds", timing.prefill_full_attention_seconds},
            {"prefill_full_inputs_seconds", timing.prefill_full_inputs_seconds},
            {"prefill_full_prepare_seconds", timing.prefill_full_prepare_seconds},
            {"prefill_full_attend_seconds", timing.prefill_full_attend_seconds},
            {"prefill_full_output_seconds", timing.prefill_full_output_seconds},
            {"prefill_experts_seconds", timing.prefill_experts_seconds},
            {"prefill_router_seconds", timing.prefill_router_seconds},
            {"prefill_routed_seconds", timing.prefill_routed_seconds},
            {"prefill_shared_seconds", timing.prefill_shared_seconds},
            {"prefill_expert_staging_seconds", timing.prefill_expert_staging_seconds},
            {"prefill_expert_project_seconds", timing.prefill_expert_project_seconds},
            {"prefill_expert_group_seconds", timing.prefill_expert_group_seconds},
            {"prefill_expert_gather_seconds", timing.prefill_expert_gather_seconds},
            {"prefill_expert_scatter_seconds", timing.prefill_expert_scatter_seconds},
            {"prefill_a8_prepare_seconds", timing.prefill_a8_prepare_seconds},
            {"prefill_a8_repack_seconds", timing.prefill_a8_repack_seconds},
            {"prefill_a8_xmx_seconds", timing.prefill_a8_xmx_seconds},
            {"top_token", timing.top_token}};
        auto logits_path = std::filesystem::path(argv[4]);
        logits_path += ".logits.f32";
        write_binary<float>(logits_path, timing.final_logits);
        std::ofstream output(argv[4]);
        output << record.dump(2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("Unable to publish forward timing");
        std::cout << record.dump() << '\n';
        return 0;
    }
    shifter_native::models::qwen4_moe::sycl_backend::LayerObserver observe;
    if (positional == 6) {
        const std::filesystem::path directory(argv[5]);
        std::filesystem::create_directories(directory);
        observe = [directory](int position, int layer,
                              const shifter_native::models::qwen4_moe::sycl_backend::LayerTrace& trace) {
            const auto name = "token-" + std::to_string(position) + "-layer-" + std::to_string(layer);
            const auto write_values = [&](const std::string& suffix, std::span<const std::uint16_t> bits) {
                std::vector<float> values(bits.size());
                std::transform(bits.begin(), bits.end(), values.begin(), shifter_native::ops::sycl_backend::bf16_value);
                write_binary<float>(directory / (name + suffix), values);
            };
            write_values(".f32", trace.residual);
            write_values(".attn-in.f32", trace.attention_input);
            write_values(".attn-out.f32", trace.attention_output);
            write_values(".mlp-in.f32", trace.mlp_input);
            write_values(".mlp-out.f32", trace.mlp_output);
            write_binary<int>(directory / (name + ".i32"), trace.expert_ids);
            if (!trace.selected_tokens.empty())
                write_binary<int>(directory / (name + ".selected.i32"), trace.selected_tokens);
        };
    }
    std::ofstream all_scores_output;
    shifter_native::models::qwen4_moe::sycl_backend::ScoreObserver observe_scores;
    if (all_logits) {
        all_scores_output.open(argv[4], std::ios::binary);
        if (!all_scores_output) throw std::runtime_error("Unable to open per-token logits");
        observe_scores = [&all_scores_output](std::span<const float> scores) {
            if (!std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Qwen4 forward produced non-finite logits");
            all_scores_output.write(reinterpret_cast<const char*>(scores.data()), std::streamsize(scores.size_bytes()));
            if (!all_scores_output) throw std::runtime_error("Unable to write per-token logits");
        };
    }
    const auto logits = shifter_native::models::qwen4_moe::sycl_backend::forward_tokens(
        queue, argv[1], description, tokens, observe, observe_scores, score_from, std::size_t(resident_mib) << 20,
        a8_projections, scoring_chunk, protected_kv, xmx_router, gpu_attention_prepare, fast_router, matrix_attention);
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Qwen4 forward produced invalid logits");
    if (all_logits) {
        all_scores_output.close();
        if (!all_scores_output) throw std::runtime_error("Unable to finish writing per-token logits");
    } else {
        write_binary<float>(argv[4], logits);
    }
    std::cout << logits.size() << " finite logits, top token "
              << std::max_element(logits.begin(), logits.end()) - logits.begin() << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
