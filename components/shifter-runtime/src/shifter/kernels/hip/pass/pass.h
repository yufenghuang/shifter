#pragma once

#include "shifter/kernels/hip/linear/pquant/packed_hyperconnection.h"
#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include "shifter/kernels/hip/pass/experts-any.h"
#include <cstddef>
#include <cstdint>

// The narrow window of the Radiance-derived engine, taken over as a whole: its kernels (Apache-2.0, see NOTICE) in its launch order.
// Every kernel is a link of the stream's chain (core/chain.h), launched through r4d/r4d_emit.h.
namespace shifter_native::ops::pass {

inline constexpr int kRows = 8, kExperts = 256, kPaths = 8;
// Rows of several sequences that one launch of the mixers, the linear attention and the experts takes with row_scale's arithmetic: every
// matrix is read once for all of them. A row's bits are those of a launch of kRows.
inline constexpr int kWideRows = 16;
// The experts take more: they are most of what such a pass reads, and more rows choose the same ones. The small shared expert goes in halves.
inline constexpr int kExpertRows = 32;

// Repacks one layer's gate/up matrices (1,024 rows by 2,048 columns each) into PackedRows::kWaveTiles in place. `copy` holds the
// matrices' codes as rows. The device stream must have finished the copy's upload.
bool has_wave_tiles(PackedRowEncoding encoding, int rows_per_expert, int width);
hipError_t repack_wave_tiles(PackedRowEncoding encoding, const std::uint8_t* copy, std::uint8_t* codes, int experts, hipStream_t stream);

// Weights of coming launches, read into the on-die cache at a limited rate beside kernels that leave the memory idle.
struct ReadAhead {
    static constexpr int kLists = 6;
    const void* from[kLists] = {};
    unsigned chunks[kLists] = {};      // of 512 bytes
    int lists = 0;
    unsigned delay_us = 0;             // from the end of the launch in front
    void add(const void* weight, std::size_t bytes);
};
hipError_t read_ahead(const ReadAhead& list, hipStream_t stream);
// Diagnostic: with SHIFTER_SAMPLE=<layer>, SHIFTER_SAMPLE_OUT=<file>, logs the chain's counter against time from that layer on.
hipError_t sample_chain(int layer, hipStream_t stream);

// The read of read_mixer (kernels/hip/narrow), with the gates before the sigmoid. SQ8, or with `exact` also SQ9 and BF16 matrices.
std::size_t mixer_scratch_bytes(int rows);
std::size_t mixer_counters();      // unsigned words that are zero before the first launch and kept between launches
// exact: one row takes the kernel of two to eight, whose sums run in another order than those of the kernel for one row.
hipError_t mixer(const PackedHcRead& read, void* scratch, unsigned* counters, int rows, hipStream_t stream, bool exact = false);

// ring[first_row + position % ring_rows] = input[row], 2,048 BF16 values a row, for one sequence.
hipError_t tap(const void* input, const void* positions, void* ring, std::int64_t first_row, int ring_rows, int rows, hipStream_t stream);
// output[row][outputs] = input[row][2048] x weights[outputs][2048], all BF16.
hipError_t engram_project(const void* input, const void* weights, void* output, int outputs, int rows, hipStream_t stream);

struct ExpertWeights {
    // Device tables of 256 pointers each: gate codes, gate 17th bits, gate scales, down codes, down states, down scales.
    const void* const* tables = nullptr;
    PackedRowEncoding gate = PackedRowEncoding::SIQ350;
    const void* router = nullptr;                        // BF16 [257][2048], the shared expert's gate last
    const std::int8_t *gate_signs = nullptr, *first_book = nullptr, *second_book = nullptr, *down_signs = nullptr;
    // The shared expert: SQ8 gate rows then up rows, their BF16 scales in the same order.
    const std::int8_t *shared_gate_up = nullptr, *shared_gate_signs = nullptr, *shared_down = nullptr, *shared_down_signs = nullptr;
    const void *shared_gate_up_scales = nullptr, *shared_down_scales = nullptr;
    // What the kernels above do not read goes to those of experts-any.h (row_scale only): gate/up matrices that are not in wave tiles, down
    // matrices other than SQ4 rows, a shared expert other than SQ8 (SQ9 and BF16 included). The table of 17th bits then holds the gate's group states.
    bool gate_waves = true, gate_tiled = false, down_tiled = false;
    PackedRowEncoding down = PackedRowEncoding::SQ4, shared = PackedRowEncoding::SQ8;
    const std::int8_t *down_first_book = nullptr, *down_second_book = nullptr;
    any::Rows shared_rows[3];                            // gate, up, down
};
inline constexpr int kTables = 6;

std::size_t expert_scratch_bytes(int rows);
// input: BF16 [rows][2048]. logits: BF16 [rows][257], written: the shared expert's gate last. `arrived`: one word, zero between launches.
// `ahead` runs beside the gather. Adds the weighted experts to the four streams:
// residual[row][stream] += 2 sigmoid(gates[row][stream] / 4) * output[row].
hipError_t experts(const ExpertWeights& weights, const void* input, void* logits, const void* gates, void* residual,
                   void* scratch, unsigned* arrived, int rows, hipStream_t stream, const ReadAhead& ahead = {},
                   const std::int32_t* live = nullptr);

struct GdnWeights {
    // SQ8 codes with BF16 row scales: qkv then z (12,288 x 2,048) and output (2,048 x 4,096) as rows, or `tiled` (gdn-place.cuh), a then b
    // (64 x 2,048) as rows.
    const std::uint8_t *input = nullptr, *output = nullptr;
    bool tiled = false;
    const std::int8_t *controls = nullptr, *input_signs = nullptr, *control_signs = nullptr, *output_signs = nullptr;
    const void *input_scales = nullptr, *control_scales = nullptr, *output_scales = nullptr;
    const void *taps = nullptr;                          // BF16 [8,192][4]
    const void *log_a = nullptr, *bias = nullptr;        // FP32 [32]
    const void *gain = nullptr;                          // BF16 [128]
    // Matrices in other formats (experts-any.h; row_scale only). qkv and z: `input` is then the address of the first codes. SQ9 or BF16: a and b
    // too, behind the same signs, and `ones` stands for the output's signs in the recurrence.
    PackedRowEncoding input_code = PackedRowEncoding::SQ8, output_code = PackedRowEncoding::SQ8;
    any::Rows input_rows[4], output_rows;
    const std::int8_t* ones = nullptr;                   // [4,096]
};
struct GdnWindow {
    // The state fields of sequence n start at the byte offset offsets[n]. A window leaves them as they are and fills the runtime's
    // replay records (sequence by sequence, the same number of rows each); a step of one row a sequence has no records (key, value
    // and gate null, `projected` is scratch) and moves the state on.
    const void *input, *state, *history, *offsets;
    void *projected, *key, *value, *gate;
    void *counters;                                      // 8 words a sequence, zero
    void *output;
    float eps;
    bool sigmoid;
    int sequences = 1;
    void* replay = nullptr;                              // gdn_replay_bytes(): what a pass issued ahead of the commit folds
    // Such a pass: the previous window's replay and projected rows, how many of them count, and the offset of the state in front of them.
    // The state behind them goes to offsets[0].
    const void *before = nullptr, *before_projected = nullptr, *accepted = nullptr, *source = nullptr;
    // The recurrence row by row, so that a window's rows equal steps bit for bit. The replay of such a window is for such a pass.
    bool exact = false;
    // Such a pass whose window may be a draft tree, behind one that may have been: RoundRecord::tree and the four words behind it. Without
    // `source` several sequences, each with five such words. Row scales, `replay` and the exact recurrence only.
    const std::uint32_t* shape = nullptr;
};
// The accepted rows of recorded windows (at most kRows wide) go into the states of all layers, as exact steps would have left them.
// Records: [layer][capacity][width]; the strides between two layers' states are in values.
struct GdnCommit {
    const void *projected, *key, *value, *gate;
    void *state, *history;                               // of the first layer
    std::int64_t state_stride, history_stride;
    const std::int64_t* offsets;                         // on the card, by sequence: bytes to its state, and its accepted rows
    const std::int32_t* accepted;
    int capacity, width;
    const std::uint32_t* paths = nullptr;                // by sequence: the accepted rows of a draft tree by depth (window_tree::path); 0: the first ones
};
hipError_t commit_gdn(const GdnCommit& commit, int sequences, int layers, hipStream_t stream);
std::size_t gdn_replay_bytes();
std::size_t gdn_scratch_bytes(int rows);
hipError_t gdn(const GdnWeights& weights, const GdnWindow& window, void* scratch, int rows, hipStream_t stream, const ReadAhead& ahead = {});

// The same launches with the production arithmetic: one activation scale a row and the whole sum in INT32 (row-scale/row-int8.cuh). The
// scratch is the same.
namespace row_scale {
hipError_t experts(const ExpertWeights& weights, const void* input, void* logits, const void* gates, void* residual,
                   void* scratch, unsigned* arrived, int rows, hipStream_t stream, const ReadAhead& ahead = {},
                   const std::int32_t* live = nullptr);
hipError_t gdn(const GdnWeights& weights, const GdnWindow& window, void* scratch, int rows, hipStream_t stream, const ReadAhead& ahead = {});
} // namespace row_scale

} // namespace shifter_native::ops::pass
