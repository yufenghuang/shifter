// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <optional>
#include "shifter/recipes/shifter/qwen3_5/components.h"
#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <tuple>

namespace shifter_native { struct StartupObserver; struct AllocationBudget; }

namespace shifter_native::artifact { struct DirectSqInputs; }

namespace shifter::recipes::qwen35 {

// Engine-resolved settings. Sampling and scheduler policy are deliberately absent.
struct RecipeOptions {
    int device = 0, context = 8192, chunk = 4096, capacity = 1, output_capacity = 256;
    int mtp_depth = 0;
    int verifier_a4_min_columns = 0; // Zero keeps A8 verification.
    bool signed_product_a4_prefill = false;
    // Validated logical role to signed operand object, product count, radix, and clipping.
    std::map<std::string, std::tuple<std::string, int, int, float>> signed_product_operands;
    bool graphs = true, protected_a8 = true, optimized_proposal = false;
    bool head_int8_activations = false, a4_affine = true;
    int a4_outlier_count = 0;
    bool int8_hadamard_kv = false; // Full-vector K/V scales; normalized Q/K/V basis.
    bool protect_int8_query = false;
    std::string architecture;
    bool serving_resources = false;
    std::map<std::string, std::string> placements;  // the engine's placement per declared resource
    std::shared_ptr<shifter_native::AllocationBudget> budget;  // the engine's budget for this profile when serving
    std::string expert_placement = "auto";
    std::string shi_execution = "artifact";
    std::map<std::string, std::string> regions = region_components();
    std::map<std::string, std::string> kernels = projection_components();
    std::vector<std::vector<float>> clipping, three_product_clipping;
    std::map<std::string, std::string> projection_activation_limits;
};

// Metadata-only validation; performs no device access or weight allocation.
void validate_recipe_options(const RecipeOptions &);

struct Scores {
    std::vector<float> values;
    std::size_t rows = 0, columns = 0;
    double seconds = 0;
};

// Prepared native recipe: weights, model program, region/kernel composition,
// bounded scratch, mathematical sequence state and speculative transactions.
// The caller owns request scheduling, token selection and accepted-prefix choice.
class PreparedRecipe {
  public:
    PreparedRecipe(const std::string &path, const RecipeOptions &,
                   const std::string &proposal_path = {},
                   const shifter_native::artifact::DirectSqInputs* direct_sq = nullptr,
                   const shifter_native::StartupObserver* startup_observer = nullptr);
    PreparedRecipe(const std::string &, int device, int context, int chunk, int capacity,
                   int outputs, bool graphs, bool protected_a8, int depth, bool optimized_proposal);
    ~PreparedRecipe();
    PreparedRecipe(const PreparedRecipe &) = delete;
    PreparedRecipe &operator=(const PreparedRecipe &) = delete;

    std::shared_ptr<shifter_native::AllocationBudget> allocation_budget() const;
    int reserve();
    void release(int slot);
    Scores execute(const std::vector<int> &ids, const std::vector<int> &positions, int slot,
                   const std::vector<int> &outputs, bool padded_scores = false,
                   std::uintptr_t device_output = 0);
    // One decode token per sequence; compact row order is caller supplied.
    Scores execute_decode_batch(const std::vector<int> &ids, const std::vector<int> &positions,
                                const std::vector<int> &slots, std::uintptr_t device_output = 0);
    std::vector<int> draft(int slot, int pending, int count);
    std::vector<std::vector<int>> draft_batch(const std::vector<int> &slots,
                                              const std::vector<int> &pending, int count);
    std::pair<std::vector<std::vector<int>>, Scores> propose_verify_batch(
        const std::vector<int> &slots, const std::vector<int> &pending,
        int count, std::uintptr_t device_output = 0,
        std::optional<std::uintptr_t> consumer_stream = std::nullopt);
    Scores verify_batch(const std::vector<int> &slots, const std::vector<std::vector<int>> &ids,
                        std::uintptr_t device_output = 0);
    Scores verify(int slot, const std::vector<int> &ids, std::uintptr_t device_output = 0);
    void commit(int slot, int count);
    void commit_batch(const std::vector<int> &slots, const std::vector<int> &counts);
    void abort(int slot);
    void close() noexcept;

    std::vector<int> positions() const;
    int public_vocabulary() const;
    std::uintptr_t cuda_stream() const;
    std::map<std::string, double> timings() const;
    std::map<std::string, std::size_t> memory() const;
    std::map<std::string, std::string> component_bindings() const;
    std::map<std::string, std::string> kernel_bindings() const;
    std::vector<std::string> execution_stages() const;

    // Compatibility preparation hooks for narrow numerical diagnostics. The
    // normal RecipeOptions constructor binds these before returning readiness.
    void bind_regions(const std::map<std::string, std::string> &);
    void bind_kernels(const std::map<std::string, std::string> &);
    void configure_shi4(const std::vector<std::vector<float>> &, bool three = false);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace shifter::recipes::qwen35
