#pragma once
// The linear-attention (GDN) half layer of a verification window as typed launches: ONE call appends them in order, each depends on the one in front.
//
//   launch                         groups x threads (4 rows)   how the chain should hold it, and why
//   1 rotate the input             16 x 8                      behind the launch in front of the half layer; the border (see below)
//   2 input projections, controls  772 x 16, 24 MB             edge. More threads than the card has: it can signal nothing early (rule 6), and it cannot
//                                                              wait for (1) at a gain: the edge left out altogether saves 0.7 to 0.9 us, a link costs 1.7
//   3 convolution, controls        65 x 4                      edge: (2) does not fit the card
//   4 recurrence                   1,024 x 1                   edge: a link's fence costs 2.2 us here, as much as the edge left out saves (2.0 to 4.4)
//   5 norm, output rotation        32 x 4                      edge: 1.2 to 1.5 us without it, less than a link
//   6 output projection            128 x 16, 8 MB              edge, its weights read ahead behind (3): up to 10 us (8 MB), 3.7 us (2 MB)
// or, GdnForm::window, (3) and (4) as one launch of 32 x 32 (kernels/gdn_window.h): their edge is gone without a link. Measured (halfpass,
// 30 cold layers, 4 and 8 rows): the same bits, 0.6 to 0.8 us SLOWER in order than split. Split is the form of the pass.
//
// The half layer ends with the output projection and no join: what follows takes it as any launch in front of it. In a link (link_use of the
// kernels): (1) and (5) signal; (2) and (6), dense projections, wait for their rotated input with their first weight step asked for, and
// signal; (3) and (4) have no link and are held by edges.
//
// Nothing that a window reads is changed (GdnWindow: state and history have a place behind the window), so a pass that fails can be run again.
#include "../core/launch.h"
#include "gdn_types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shifter_sycl::native::pass {

enum class GdnForm : std::uint8_t { split, window };

std::size_t gdn_scratch_floats(int rows);

// Whether this layer's weights and this window can run here; one "no" sends the whole pass down the present path.
bool gdn_supported(const GdnWeights& weights, const GdnWindow& window);

// Appends the half layer to `out`. Call only after gdn_supported. The scratch belongs to it until its last launch has ended.
void gdn(const GdnWeights& weights, const GdnWindow& window, float* scratch, std::vector<Launch>& out, GdnForm form = GdnForm::split);

}  // namespace shifter_sycl::native::pass
