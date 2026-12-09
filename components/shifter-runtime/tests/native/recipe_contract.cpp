// SPDX-License-Identifier: Apache-2.0
// Standalone executable: links the native recipe without Python/NumPy/Torch.
#include "shifter/recipes/shifter/qwen3_5/cuda.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/kernels/cuda/linear/pquant/packed_tiling.h"
#include "shifter/kernels/cuda/linear/pquant/products/products.h"
#include "shifter/native/include/shifter_native/ops/linear_split.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include <functional>
#include "shifter/recipes/types/cuda/native/core/paged_kv_storage.h"
#include <iostream>
#include <stdexcept>
using namespace shifter::recipes::qwen35;
int main() {
    RecipeOptions o;
    o.architecture = "qwen3_5";
    o.regions = {{"attention", "shifter/regions/cuda/qwen/attention-v1"},
                 {"gdn", "shifter/regions/cuda/qwen/gdn-v1"},
                 {"dense_mlp", "shifter/regions/cuda/swiglu-v1"},
                 {"routed_mlp", "shifter/regions/cuda/routed-swiglu-v1"}};
    o.kernels = {{"linear", "shifter/kernels/cuda/linear-v1"},
                 {"linear_add", "shifter/kernels/cuda/linear-add-v1"},
                 {"swiglu", "shifter/kernels/cuda/swiglu-v1"},
                 {"norm_swiglu", "shifter/kernels/cuda/norm-swiglu-v1"}};
    validate_recipe_options(o);
    auto rejects = [&](const std::function<void(RecipeOptions &)> &change) {
        auto bad = o;
        change(bad);
        try {
            validate_recipe_options(bad);
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("invalid native options were admitted");
    };
    rejects([](auto &x) { x.architecture = "unknown"; });
    rejects([](auto &x) { x.chunk = 127; });
    rejects([](auto &x) { x.capacity = 0; });
    rejects([](auto &x) { x.mtp_depth = 6; });
    rejects([](auto &x) {
        x.mtp_depth = 3;
        x.capacity = 9;
    });
    rejects([](auto &x) { x.regions.erase("gdn"); });
    rejects([](auto &x) { x.kernels["linear"] = "unknown"; });
    auto preference = o;
    preference.kernels["shi4_3p_gate_up"] = "shifter/kernels/cuda/shi4-3p-rtx5090-v1";
    validate_recipe_options(preference); // Applicability is checked during preparation.
    using namespace shifter_native::ops::detail;
    if (!prefer_balanced_tiles({120}, true, 4, 3, {}) ||
         prefer_balanced_tiles({120}, true, 8, 3, {}) ||
         prefer_balanced_tiles({120}, false, 4, 3, {}) ||
         prefer_balanced_tiles({86}, false, 4, 3, shi4_general) ||
        !prefer_balanced_tiles({86}, false, 4, 3, shi4_three_plane_tiled) ||
         prefer_balanced_tiles({120}, true, 2, 3, shi4_three_plane))
        throw std::runtime_error("packed layout selection ignored device, width or preference");
    static_assert(prefer_append_shift_tiles(1, 2));
    static_assert(prefer_append_shift_tiles(2, 3));
    static_assert(prefer_append_shift_tiles(1, 5));
    static_assert(!prefer_append_shift_tiles(1, 0));
    static_assert(!prefer_append_shift_tiles(1, 1));
    static_assert(!prefer_append_shift_tiles(0, 3));
    static_assert(!prefer_append_shift_tiles(4, 3));
    static_assert(!prefer_append_shift_tiles(2, 5));
    static_assert(direct_packed_verifier_width(3) && direct_packed_verifier_width(8));
    static_assert(!direct_packed_verifier_width(2) && !direct_packed_verifier_width(9));
    using shifter_native::SignedProductSchedule;
    static_assert(signed_product_schedule_for(true, 89, {}) ==
                  SignedProductSchedule::WideTiles);
    static_assert(signed_product_schedule_for(true, 86, {}) ==
                  SignedProductSchedule::CutlassSm8x);
    static_assert(signed_product_schedule_for(true, 86, signed_product_wide_tiles) ==
                  SignedProductSchedule::CutlassSm8x);
    static_assert(signed_product_schedule_for(true, 86, signed_product_general) ==
                  SignedProductSchedule::General);
    static_assert(signed_product_schedule_for(false, 89, {}) ==
                  SignedProductSchedule::General);
    static_assert(signed_product_schedule_for(true, 120, {}) ==
                  SignedProductSchedule::General);
    static_assert(signed_product_schedule_for(false, 120, signed_product_e0m3, true) ==
                  SignedProductSchedule::E0M3);
    static_assert(signed_product_schedule_for(false, 120, signed_product_e0m3) == SignedProductSchedule::General);
    static_assert([] {
        for (int capability : {89, 100, 103, 110, 121}) {
            if (signed_product_schedule_for(true, capability, signed_product_e0m3, true) !=
                SignedProductSchedule::General)
                return false;
        }
        return true;
    }());
    auto static_three = o;
    static_three.three_product_clipping = {{.75f, .75f, .75f, .75f, .75f, .75f}};
    static_three.kernels["shi4_3p_gate_up"] = "shifter/kernels/cuda/shi4-3p-general-v1";
    static_three.kernels["shi4_3p_down"] = "shifter/kernels/cuda/shi4-3p-rtx5090-v1";
    validate_recipe_options(static_three);
    auto triple=o;triple.shi_execution="three-product-dynamic";validate_recipe_options(triple);
    rejects([](auto &x) { x.shi_execution="three-product-dynamic";x.architecture="qwen3_5_moe"; });
    rejects([](auto &x) { x.clipping = {{1, 1}}; });
    auto vector=o;vector.int8_hadamard_kv=true;validate_recipe_options(vector);
    const auto schema=shifter_native::paged_kv_storage_layout(shifter_native::KvCacheStorage::Int8HadamardVector,256);
    if(schema.key.scale_leading_extent!=1||schema.value.scale_leading_extent!=1||schema.physical_bytes_per_token_head()!=516||schema.key.data_dtype!=shifter_native::DType::I8)
        throw std::runtime_error("vector INT8 cache does not have one scale per whole head");
    // Error formatting needs no GPU/context; a recoverable CUDA status must
    // cross the native boundary as an exception rather than killing the host.
    shifter_native::cuda_check(cudaSuccess, "success", "contract", 1);
    bool caught = false;
    try {
        shifter_native::cuda_check(cudaErrorInvalidValue, "injected_operation", "contract", 2);
    } catch (const std::runtime_error &error) {
        const std::string message = error.what();
        caught = message.find("injected_operation") != std::string::npos &&
                 message.find("cudaErrorInvalidValue") != std::string::npos;
    }
    if (!caught) throw std::runtime_error("CUDA failure did not propagate correctly");

    using namespace shifter_native;
    Weight head{};
    head.n = 248320;
    head.k = 2048;
    head.qtype = QType::PQ_INT6_G8_A1S1_BF16;
    head.layout = QuantLayout::PquantChannelM128;
    const auto row_major = ops::linear_workspace_capacity_bytes(head, ops::LinearPolicy::A16Only, 2, 32);
    head.layout = ops::detail::kA1s1TiledLayout;
    const auto tiled = ops::linear_workspace_capacity_bytes(head, ops::LinearPolicy::A16Only, 2, 32);
    if (row_major != std::size_t(32) * head.k * 2 || tiled < row_major + std::size_t(head.n) * head.k * 25 / 32)
        throw std::runtime_error("SQ6 A1S1 scratch did not follow its prepared layout");
    head.layout = QuantLayout::PquantChannelM128;
    head.qtype = QType::PQ_INT6_G8_INT2_BF16;
    const auto legacy = ops::linear_workspace_capacity_bytes(head, ops::LinearPolicy::A16Only, 2, 32);
    if (legacy < std::size_t(head.n) * head.k)
        throw std::runtime_error("legacy SQ6 INT2 requires expanded weight scratch");
    constexpr int attention_rows = 7168, attention_columns = 5120;
    const ops::LinearProfile query{QType::PQ_INT4_G8_A1S1_BF16, attention_rows,
                                   attention_columns, ops::LinearPolicy::AllowA8};
    auto gate = query;
    gate.qtype = QType::PQ_INT5_G8_A1S1_BF16;
    const std::array segments{6144, 1024, 6144, 1024};
    const auto pair_capacity = [&](int tokens) {
        return ops::linear_split_workspace_capacity_bytes({query, gate}, segments, tokens, tokens);
    };
    const auto base_capacity = [&](int tokens) {
        return ops::detail::pquant_pair_capacity(attention_rows, attention_rows, attention_columns,
                                                tokens, tokens);
    };
    const auto repacked_bytes = std::size_t(attention_rows) * attention_columns * (17 + 21) / 32;
    if (pair_capacity(4) != base_capacity(4) ||
        pair_capacity(130) < base_capacity(130) + repacked_bytes)
        throw std::runtime_error("packed attention pair did not reserve both fallback weight banks");
    std::cout << "Native recipe contract passed\n";
}
