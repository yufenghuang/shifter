#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter_quant/hip/balanced_three_prepare.cuh"
#include "shifter_quant/hip/balanced_three_product.cuh"
#include <stdexcept>

namespace shifter_native::ops::detail::balanced_three {

inline void check_cuda(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

struct ProjectionOperands {
    const void* qdata;
    const void* qhigh;
    const void* shi_three_aux;
    const void* scales;
    const void* pre_rotation_scales;
    const void* rotation_signs;
    const float* shi_three_base_clip;
    const float* shi_three_sum_clip;
    int n;
    int k;
    bool tiled;
    bool shi_three_stage_wide;
};

// Each refit holds one activation row per CTA. A register budget can
// admit another row on an SM without changing any reduction or scale fit.
template<int K, int MinBlocks>
__global__ __launch_bounds__(512, MinBlocks)
void prepare_resident_rows(const bf* x, const bf* ci, unsigned char* codes, float* scales,
                      int tokens, int kc, const bf* signs, const bf* pre, float base_clip, float sum_clip, int) {
    prepare_body<K, true, false, true>(x, ci, codes, scales, tokens, kc, signs, pre, base_clip, sum_clip, K);
}

template<int K>
auto resident_preparation() {
    constexpr auto original = prepare<K, true, false, true>;
    constexpr int min_blocks = compact_preparation<K, true, false> ? 2 : 3;
    constexpr auto bounded = prepare_resident_rows<K, min_blocks>;
    constexpr int bytes = preparation_shared_bytes<K>;
    int device;
    check_cuda(hipGetDevice(&device));
    thread_local int cached_device = -1;
    thread_local auto selected = original;
    if (device != cached_device) {
        int original_blocks, bounded_blocks;
        check_cuda(hipOccupancyMaxActiveBlocksPerMultiprocessor(&original_blocks, original, 512, bytes));
        check_cuda(hipOccupancyMaxActiveBlocksPerMultiprocessor(&bounded_blocks, bounded, 512, bytes));
        selected = bounded_blocks > original_blocks ? bounded : original;
        cached_device = device;
    }
    return selected;
}
struct TwoTileGroup : WideTokenSchedule { static constexpr int Group = 2; };
struct FourTileGroup : WideTokenSchedule { static constexpr int Group = 4; };
struct ThreeStageWideSchedule : FourTileGroup { static constexpr int Stages = 3; };
constexpr int wide_min_tokens = 2048;
constexpr bool full_wide_groups(int tokens) {
    return tokens >= wide_min_tokens &&
           tokens % (ThreeStageWideSchedule::Group * ThreeStageWideSchedule::Tokens) == 0;
}


// The caller owns all operand planes and allocates scratch after the launcher
// determines whether the paired epilogue can use a single product launch.
template<class AllocateScratch>
void launch_projection(const bf* input, const ProjectionOperands& w, bf* output,
                       int t, int domain_rows, bool compact, int op, hipStream_t stream,
                       AllocateScratch allocate) {
 const int kc = (w.k/8+255)/256*256, kt = w.k + 2*kc;
 const bool three_stage_wide = w.shi_three_stage_wide && w.tiled &&
     full_wide_groups(t) && ((op == 2 && w.k == 5120) || (op == 1 && w.k == 17408));
 using FusedTile = WideTokenSchedule;
 constexpr int fused_shared_bytes = sizeof(PairedSwiGluShared<FusedTile>);
 const bool medium_gate = op == 2 && w.k == 5120 && t >= 512 && t <= 1024 &&
                          t % (TwoTileGroup::Group * FusedTile::Tokens) == 0;
 bool paired = three_stage_wide && op == 2;
 bool smaller_group = false;
 if (!three_stage_wide && (((op == 2 || op == 1) && t >= 2048) || medium_gate)) {
     int device, shared_limit;
     check_cuda(hipGetDevice(&device));
     check_cuda(hipDeviceGetAttribute(&shared_limit, hipDeviceAttributeSharedMemPerBlockOptin, device));
     paired = op == 2 && shared_limit >= fused_shared_bytes;
     if (paired && medium_gate) {
         // This SM8x preset was measured on SM86. Complete two-tile groups
         // reuse weights and fill the grid for these prompt chunks.
         int major;
         check_cuda(hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, device));
         paired = major == 8;
     }
     if (t >= 2048 && (paired || op == 1) && t % FusedTile::Tokens == 0) {
         int l2_bytes;
         check_cuda(hipDeviceGetAttribute(&l2_bytes, hipDeviceAttributeL2CacheSize, device));
         // Each domain reads its own packed activation row. Shorten the
         // traversal when eight token tiles alone exceed the device L2.
         const auto group_bytes = size_t(FusedTile::Group) * FusedTile::Tokens *
                                  (w.n / domain_rows) * kt / 2;
         smaller_group = l2_bytes > 0 && group_bytes > size_t(l2_bytes);
     }
 }
 auto s = allocate(op == 2 && !paired);
 for(int d=0;d<w.n/domain_rows;++d){
  const auto* pre=(const bf*)w.pre_rotation_scales+(compact?size_t(2)*d*w.k:size_t(d*domain_rows/128)*w.k);
  const auto* ci=compact?pre-w.k:(const bf*)w.scales+size_t(d*domain_rows/128)*(128+w.k)+128;
  const auto launch=[&]<int K>(){
   const auto issue = [&](auto fn, int bytes) {
    check_cuda(hipFuncSetAttribute(reinterpret_cast<const void*>(fn),hipFuncAttributeMaxDynamicSharedMemorySize,bytes));
    fn<<<t,512,bytes,stream>>>(input,ci,s.codes+size_t(d)*t*kt/2,s.scales+size_t(d)*3*t,
                              t,kc,(const bf*)w.rotation_signs,pre,w.shi_three_base_clip[d],w.shi_three_sum_clip[d],w.k);
   };
   if constexpr (K == 0) {
    const int bytes = 3 * w.k + 16 * int(sizeof(float));
    if (w.shi_three_base_clip[d] > 0)
     issue(prepare<0, true, true>, bytes);
    else
     issue(prepare<0, true, false>, bytes);
   } else {
    if (w.shi_three_base_clip[d] > 0) {
     if (t >= 512)
      issue(prepare<K, true, true, true>, preparation_shared_bytes<K, true, true, true>);
     else
      issue(prepare<K, true, true>, preparation_shared_bytes<K, true, true>);
    }
    else
     issue(t >= 512 ? resident_preparation<K>() : prepare<K, true, false>, preparation_shared_bytes<K>);
   }};
  switch(w.k){case 5120:launch.template operator()<5120>();break;case 6144:launch.template operator()<6144>();break;case 17408:launch.template operator()<17408>();break;default:launch.template operator()<0>();break;}
 }
 const auto launch_product = [&]<ProductOutput Output, class Schedule = ProductSchedule,
                                 bool FullTokenTiles = false, int FixedK = 0>(int rows) {
     const int token_tiles = (t + Schedule::Tokens - 1) / Schedule::Tokens;
     const dim3 grid(rows / Schedule::Rows * Schedule::Group,
                     (token_tiles + Schedule::Group - 1) / Schedule::Group);
     constexpr int shared_bytes = Output == ProductOutput::PairedSwiGlu ?
         sizeof(PairedSwiGluShared<Schedule>) : 0;
     const auto issue = [&]<bool Tiled>() {
         constexpr auto kernel = product_pipelined<Schedule, Output, FullTokenTiles, FixedK, Tiled>;
         if constexpr (shared_bytes != 0)
             check_cuda(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize,
                                             shared_bytes));
         kernel<<<grid, (product_threads<Schedule, Output>), shared_bytes, stream>>>(
             s, static_cast<const unsigned char*>(w.qdata), static_cast<const unsigned char*>(w.qhigh),
             static_cast<const unsigned char*>(w.shi_three_aux), static_cast<const bf*>(w.scales),
             w.n, w.k, t, domain_rows, compact, output);
     };
     if constexpr (std::is_same_v<Schedule, ThreeStageWideSchedule>) issue.template operator()<true>();
     else if (w.tiled) issue.template operator()<true>();
     else issue.template operator()<false>();
 };
 switch (op) {
     case 0: launch_product.template operator()<ProductOutput::Linear>(w.n); break;
     case 1:
         // Large residual batches amortize the packed weights across the
         // wider token tile. Shorter batches retain the lower-register tile.
         if (three_stage_wide)
             launch_product.template operator()<ProductOutput::Residual, ThreeStageWideSchedule, true, 17408>(w.n);
         else if (t >= 2048) {
             if (smaller_group && w.k == 17408)
                 launch_product.template operator()<ProductOutput::Residual, FourTileGroup, true, 17408>(w.n);
             else if (t % WideTokenSchedule::Tokens == 0)
                 launch_product.template operator()<ProductOutput::Residual, WideTokenSchedule, true>(w.n);
             else
                 launch_product.template operator()<ProductOutput::Residual, WideTokenSchedule>(w.n);
         } else
             launch_product.template operator()<ProductOutput::Residual>(w.n);
         break;
     case 2:
         if (paired) {
             // A complete tile needs no per-column predicates. A partial
             // final tile still uses the same products with zero-filled inputs.
             if (three_stage_wide)
                 launch_product.template operator()<ProductOutput::PairedSwiGlu, ThreeStageWideSchedule, true, 5120>(w.n / 2);
             else if (medium_gate)
                 launch_product.template operator()<ProductOutput::PairedSwiGlu, TwoTileGroup, true, 5120>(w.n / 2);
             else if (smaller_group && w.k == 5120)
                 launch_product.template operator()<ProductOutput::PairedSwiGlu, FourTileGroup, true, 5120>(w.n / 2);
             else if (smaller_group)
                 launch_product.template operator()<ProductOutput::PairedSwiGlu, FourTileGroup, true>(w.n / 2);
             else if (t % FusedTile::Tokens == 0)
                 launch_product.template operator()<ProductOutput::PairedSwiGlu, FusedTile, true>(w.n / 2);
             else
                 launch_product.template operator()<ProductOutput::PairedSwiGlu, FusedTile>(w.n / 2);
         } else if (t >= 512) {
             launch_product.template operator()<ProductOutput::Gate, WideTokenSchedule>(w.n / 2);
             launch_product.template operator()<ProductOutput::SwiGlu, WideTokenSchedule>(w.n / 2);
         } else {
             launch_product.template operator()<ProductOutput::Gate>(w.n / 2);
             launch_product.template operator()<ProductOutput::SwiGlu>(w.n / 2);
         }
         break;
 }
 check_cuda(hipGetLastError());
}
}
