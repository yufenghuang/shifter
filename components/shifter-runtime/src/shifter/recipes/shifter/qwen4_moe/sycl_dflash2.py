"""DFlash2 block drafter for the Qwen4 SYCL program (ported from the HIP runtime, kernels in `types/sycl/intel/kernels/dflash_*`).

The drafter is five Qwen3-style layers (hidden 2048, 16 query and 2 key/value heads of 128, MLP 6144, sliding window 2048) that
read the target's own hidden states instead of its tokens. The verifier records the HyperConnection read of target layers 20, 24,
28, 32 and 36 for every position it processes (`SyclProgram.enable_taps`, a bf16 ring [5][4096][2048]). One draft cycle

  1. refreshes the drafter's key/value rings from the taps of the positions committed since the last cycle (a fused context
     chain; the first draft of a sequence catches up in steps of eight positions, inside one submission),
  2. runs the block: row 0 is the pending ("anchor") token's embedding, rows 1..7 the mask token's, five layers with dynamic
     depthwise convolutions around attention and MLP, a final norm,
  3. scores rows 1..7 with the target's output head, keeps the 16 best candidates of each row and walks them with the candidate
     selector (predecessor/successor codebooks) to the seven proposals and their confidence.

The host then picks how many proposals to verify (`WindowPolicy`), the target verifies [pending, proposals...] in one step with
the recurrent state snapshotted, and the accepted prefix is committed (the rest rolled back), as for MTP.
"""
from __future__ import annotations

import json
import math
import sys
import time
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path

import numpy as np

from shifter.recipes.draft_head import ProposalTail, describe
from shifter.recipes.contracts import DrafterState
from shifter.recipes.native_tree import GROWN_WORDS, GrownTree
from shifter.recipes.proposals import Draft, Offer, ProposalStrategy, Window
from shifter.configuration import sycl as sycl_config
from shifter.recipes.contracts import ExternalVerification
from shifter.weights.companion_banks import SQ4
from shifter.weights.ggml_codecs import bf16_values

from .dflash2_policy import Tuning
from .dflash2_weights import open_drafter
from .staged.model import TargetNeeds
from .draft_head import DraftHead
from .sycl_draft_head import PASS_ROWS, SyclDraftHead
from .sycl_sampling import DeviceSampler
from .sycl_speculation import Mark

H, FF, NL, ROWS, TOPK = 2048, 6144, 5, 8, 16
BLOCKS = (ROWS, 10, 16)                       # block sizes with kernels: the pending token and 7, 9 or 15 guesses
KV_RING = 4096 * 256 * 2                      # bytes of one K or V ring (4096 positions x 2 heads x 128, fp16)
WINDOW = 2048
CATCH_UP_STEPS = 272
TREE_STATISTICS = bool(os.environ.get("SHIFTER_TREE_STATISTICS"))      # a line on stderr every 50 rounds with a tree
CTL_RESULT = 7936                             # the selector walk's path int32 [8], share f32 [8], lead f32 [8], second choices int32 [8] (host-visible)
CTL_PACKED = 4224                             # the pending token as PackedEmbedding.row makes it
PACKED_WORDS = 1 + 64 * 36 // 4                # up to SQ9: 36 bytes for each of the 64 blocks of 32 columns
CTL_STEPS = 8192                              # Control block (8 KiB), then one (hist, first) pair per catch-up step
CTL_TREE = CTL_STEPS + 16 * CATCH_UP_STEPS     # the draft tree that the card grew (d2_selector_tree; native/host/draft_tree.h: kGrownWords)
CTL_BYTES = CTL_TREE + 4 * GROWN_WORDS
HEAD_STATES = 4                               # sequences of one pass of the output head: 28 guesses, of 32 rows
HEAD_ROWS = DraftHead.tokens                  # base rows of the draft head; 0 = the whole vocabulary
MASK_TOKEN = 248077                           # config.json dflash_config.mask_token_id of the Qwen4 drafter


@contextmanager
def _submission(weights):
    """One submission of everything recorded inside (and before it: a rollback `commit` left recorded). It is submitted, never
    discarded, when the body fails: dropping it would drop a rollback the host state already counts as done."""
    batched = weights.begin_batch()
    try:
        yield
    finally:
        if batched:
            weights.end_batch()


def _align(n, a=256):
    return (n + a - 1) // a * a


def _quantized(name):
    """Whether the runtime Q8 control quantizes this matrix."""
    return name == "fc.weight" or (name.startswith("layers.") and name.endswith("_proj.weight") and "kernel_projection" not in name)


def _matrix_formats(source, direct_sq4=False):
    """How every tensor of a drafter runs: "codes" (the INT8 or expanded SQ4 codes of the file, on rotated inputs), "sq4" (the 4-bit
    codes and states of the file, where the backend's kernels read them), "bf16", or
    "q8" (quantized at load: the control `SHIFTER_D2_RUNTIME_Q8` that measurements compare with)."""
    if sycl_config.overrides.dflash2_runtime_q8:
        return {name: "q8" if _quantized(name) else "bf16" for name in source.shapes}
    def form(name):
        if name not in source.banks:
            return "bf16"
        bank = source.banks[name]
        return "sq4" if direct_sq4 and bank.block > 1 and bank.codec == SQ4 else "codes"
    return {name: form(name) for name in source.shapes}


def _pack_codes(codes):
    """INT8 codes as the matrix kernels read them: offset binary, every four columns in the order 0, 2, 1, 3."""
    return (codes.reshape(-1, 4)[:, (0, 2, 1, 3)].view(np.uint8) ^ 0x80)


class PackedEmbedding:
    """The target's embedding rows as the device decodes them (d2_anchor_decode): SQ4, SQ5, SQ6, SQ8 or SQ9."""

    def __init__(self, bank, backing):
        self.bits = bank.codec.bits             # of a base; below 8 every block of 32 columns ends in 16 state bits
        if bank.width != H or bank.stride > 4 * (PACKED_WORDS - 1):
            raise ValueError(f"the block drafter decodes embedding rows of {H} columns, in SQ4 to SQ9")
        self._rows = np.ndarray((bank.rows, bank.stride), np.uint8, backing, offset=bank.base)
        self._gains = np.ndarray((bank.rows,), "<u2", backing, offset=bank.scale_base)

    def row(self, token):
        """PACKED_WORDS uint32 words: the bf16 gain and, above it, the bits of a base; then the packed row."""
        words = np.zeros(PACKED_WORDS, np.uint32)
        words[0] = int(self._gains[token]) | self.bits << 16
        words[1:].view(np.uint8)[:self._rows.shape[1]] = self._rows[token]
        return words


class _Ws:
    """Workspace byte offsets (256-aligned) of the drafter's activations; `hidden_f32` is 8 KiB aligned (row-copy granularity)."""

    def __init__(self, rows=ROWS):
        self.off = {}
        o = 0

        def take(name, nbytes, align=256):
            nonlocal o
            o = _align(o, align)
            self.off[name] = o
            o += nbytes

        take("tap_rows", rows * 10240 * 2)
        take("fc_out", rows * H * 4)
        take("ctx_hidden", rows * H * 2)
        take("kv_raw", NL * 2 * rows * 256 * 4)
        take("stream", rows * H * 4)
        take("normed", rows * H * 2)
        take("dyn", rows * 512 * 4)
        take("conv", rows * H * 2)
        take("qkv", rows * 2560 * 4)
        take("q_rows", rows * 16 * 128 * 2)
        take("attn_scratch", 2 * 65 * rows * 8 * 130 * 4)
        take("attn_out", rows * H * 2)
        take("proj_out", rows * H * 4)
        take("mid", rows * FF * 2)
        take("hidden", rows * H * 2)
        take("topk", 2 * rows * 64 * 16 * 4)
        take("cand", 2 * rows * 16 * 4)
        take("gate", rows * 256 * 4)
        take("path", 48 * 4)
        take("mask_row", H * 2)
        take("anchor_row", H * 2)
        take("rotated_context", rows * 10240 * 2)
        take("rotated", rows * FF * 2)
        take("hidden_f32", (rows - 1) * H * 4, 8192)
        self.total = _align(o, 8192)

    def __getitem__(self, name):
        return self.off[name]


_WIDE = ("fc", "gu", "down")
_ROTATED = ("codes", "sq4")                   # formats of a file whose matrices read inputs in their Hadamard basis
ROTATION = 512                                # columns of a Hadamard block of the published files


def reads_sq4(dev):
    """Whether this engine's drafter kernels read the 4-bit codes of a file."""
    native = getattr(dev, "d2_native_forms", None)
    return bool(native and native())


def _tiles16(plane, rows):
    """A row-major plane of an SQ4 matrix (codes or states, whole dwords a row) as the native SYCL GEMVs read it: tiles of 16 rows,
    each dword column of a tile contiguous (lane = row), so one block load gives 16 rows their dwords."""
    words = np.ascontiguousarray(plane).view(np.uint32)
    return words.reshape(rows // 16, 16, -1).transpose(0, 2, 1).reshape(-1)


_ANY_BLOCK = ("d2_anchor_decode", "d2_add_counts", "d2_quantize_rows", "d2_rotate")     # kernels that do not depend on it
_PIPELINES = ("d2_anchor_decode", "d2_gather_taps", "d2_rmsnorm", "d2_init_norm", "d2_conv_pre", "d2_post_norm", "d2_qk_prep", "d2_ctx_kv_store",
              "d2_hidden_f32", "d2_attn_chunks", "d2_attn_combine", "d2_add_counts", "d2_topk_partial", "d2_topk_merge")


def block_rows(depth):
    """The smallest block that drafts `depth` guesses."""
    if not 1 <= depth < BLOCKS[-1]:
        raise ValueError(f"DFlash2 depth must be between 1 and {BLOCKS[-1] - 1}")
    return next(rows for rows in BLOCKS if depth < rows)


def block_drafter_bytes(path, head_rows, vocabulary=248320, block=ROWS, direct_sq4=False):
    """Device bytes of a `BlockDrafter`: (weights, state of one sequence, staging while the weights load). `direct_sq4`: `reads_sq4`
    of the engine that will run it; without it the larger, expanded size."""
    source = open_drafter(path)
    weights = staging = 0
    widths = set()
    for name, form in _matrix_formats(source, direct_sq4).items():
        shape = source.shapes[name]
        size = int(np.prod(shape))
        if form == "bf16":
            weights += _align(size * 2)
            continue
        weights += (_align(size // 2) + _align(size // 16) if form == "sq4" else _align(size)) + _align(shape[0] * 4)
        if form in _ROTATED:
            if source.banks[name].block > 1:
                widths.add(shape[1])
        else:
            staging = max(staging, size * 2)
    weights += sum(map(_align, widths))             # the signs of the rotation
    plan, guesses = DraftHead.resolve(head_rows, vocabulary), block - 1
    scores = SyclDraftHead.device_bytes(plan, 1) - SyclDraftHead.device_bytes(plan, 0) if plan.tokens else _align(guesses * vocabulary * 4)
    weights += SyclDraftHead.device_bytes(plan, 0) if plan.tokens else 0
    return weights, _Ws(block).total + NL * 2 * KV_RING + scores + vocabulary * 4 + guesses * H * 4 + CTL_BYTES, staging


class BlockDrafter:
    """The drafter's device state and its recorded dispatch sequences. Its matrices run as the file stores them (`_matrix_formats`)."""

    def __init__(self, program, path, mask_row_bits, head_rows=HEAD_ROWS, rows=ROWS, causal=-1, seats=1, temperature=0.0):
        """`temperature`: every cycle also grows a draft tree with it (`tree`); 0: none. `seats`: sequences with context rows of their own (`new_state`). `rows`: the block, the pending token and rows - 1 guesses (`BLOCKS`). `causal`: -1 takes the checkpoint's
        attention mask (`dflash.attention.causal`); the SYCL attention kernels read it, the other kernels attend to the
        whole block whatever it says."""
        self.rows, self.guesses, self.result_row = rows, rows - 1, 16 if rows > 8 else 8
        self.program = program
        self.temperature = temperature if rows <= 8 else 0.0
        self.weights = program.weights
        self.dev = self.weights.device
        self.vocab = program.config["vocab_size"]
        if self.vocab != 248320:
            raise ValueError("the block drafter's codebooks follow the Qwen4 vocabulary of 248,320 tokens")
        self.ws = _Ws(rows)
        self.plan = DraftHead.resolve(head_rows, self.vocab)
        self.seats, self.seated = seats, 0
        self.pipe = {}
        self._load(path, np.asarray(mask_row_bits, np.uint16), causal)
        self._sequences()

    def _pipeline(self, name):
        if name not in self.pipe:
            entry = "d2_gemv" if name.startswith("d2_gemv") else name.removesuffix("_q8")
            kernel = name if self.rows == ROWS or name in _ANY_BLOCK else f"b{self.rows}_{name}"
            self.pipe[name] = self.dev.d2_kernel(kernel, entry)
        return self.pipe[name]

    # ---- buffers and weights ----

    def _rows(self, nbytes):
        return self.dev.create_rows(_align(nbytes, 4) // 4)

    def _zero(self, rows, nbytes):
        chunk = np.zeros((16 << 20) // 4, np.float32)
        for at in range(0, nbytes, 16 << 20):
            self.dev.write_bytes(rows, at, chunk[:min(16 << 20, nbytes - at) // 4])

    def _upload(self, rows, offset, view):
        """Copy a uint8/uint16 array to `rows` at a byte offset, in 32 MiB pieces."""
        raw = np.ascontiguousarray(view).reshape(-1).view(np.uint8)
        for at in range(0, raw.size, 32 << 20):
            piece = raw[at:at + (32 << 20)]
            padded = piece if piece.size % 4 == 0 else np.concatenate([piece, np.zeros(4 - piece.size % 4, np.uint8)])
            self.dev.write_bytes(rows, offset + at, padded.view(np.float32))

    def _load(self, path, mask_row_bits, causal):
        dev = self.dev
        source = open_drafter(path)
        self.causal = bool(source.metadata.get("dflash.attention.causal", True)) if causal < 0 else bool(causal)
        shapes = source.shapes
        self.codec = source.codec
        self.format = _matrix_formats(source, reads_sq4(dev))
        self.tiled = reads_sq4(dev)        # the native kernels read SQ4 in tiles of 16 rows (dflash_xmx.cpp)
        if self.tiled and any(self.format[name] == "sq4" and shapes[name][0] % 16 for name in shapes):
            raise ValueError("the native drafter kernels read SQ4 matrices in tiles of 16 rows")
        names = {"codes": "INT8 codes of the file", "sq4": "SQ4 codes of the file", "q8": "INT8 converted at load", "bf16": "BF16"}
        kinds = [names[kind] for kind in names if kind in self.format.values()]
        self.record = {"checkpoint": source.codec, "weights": " and ".join(kinds if len(kinds) == 1 else kinds[:-1]), "activations": "FP16"}
        for name in _PIPELINES:
            self._pipeline(name)
        names = sorted(n for n in shapes if not n.startswith("candidate_selector.") or n.endswith("hidden_projection.weight"))
        self.T = {}
        offset = 0
        for name in names:
            rows, k = shapes[name] if len(shapes[name]) == 2 else (None, None)
            if self.format[name] != "bf16":
                sq4 = self.format[name] == "sq4"
                codes = _align(rows * k // 2) + _align(rows * k // 16) if sq4 else _align(rows * k)
                self.T[name] = {"off": offset, "states": offset + _align(rows * k // 2) if sq4 else 0, "scale": offset + codes, "rows": rows, "k": k}
                offset += codes + _align(rows * 4)
            else:
                size = int(np.prod(shapes[name])) * 2
                self.T[name] = {"off": offset}
                offset += _align(size)
        widths = {shapes[name][1] for name in names if self.format[name] in _ROTATED}
        self.signs = {}                     # columns -> offset of the signs of its rotation
        for width in sorted(widths):
            self.signs[width] = offset
            offset += _align(width)
        self.w_bytes = offset
        self.W = self._rows(offset)
        self.WS = self._rows(self.ws.total)
        self._zero(self.WS, self.ws.total)
        self.CTL = dev.create_host_rows(CTL_BYTES)
        words = np.zeros(CTL_PACKED // 4 + PACKED_WORDS, np.uint32)
        self._inputs = words, words.view(np.float32)
        self.KV = self._rows(NL * 2 * KV_RING)
        self._zero(self.KV, NL * 2 * KV_RING)
        self.head_in = dev.create_rows(self.guesses * H)
        # SEL: the penalty counts int32 [V]; in front of them, where every token is scored, the fp32 scores [7][V].
        self.head = SyclDraftHead(self.program.weights, self.plan, self.vocab, self.seats) if self.plan.tokens else None
        self.static = self.head.static if self.head else None
        self.record.update(self.head.record if self.head else describe(self.plan, 0))
        self.counts_off = 0 if self.head else _align(self.guesses * self.vocab * 4)
        self.sel_bytes = self.counts_off + self.vocab * 4
        self._shared_inputs, self.seat = None, 0
        self.SEL = self._rows(self.sel_bytes)
        self._zero(self.SEL, self.sel_bytes)
        signs = {}
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            def read(name):
                if self.format[name] not in _ROTATED:
                    return source.bf16(name), None, None
                bank = source.banks[name]
                if bank.block != ROTATION:
                    raise ValueError(f"drafter matrix {name} is not stored in blocks of {ROTATION}")
                if self.format[name] == "sq4":
                    planes = bank.planes(source.data)
                    return (planes["q"], planes["r"]), bf16_values(planes["co"].view("<u2")), planes["signs"].view(np.int8)
                codes, scales, basis = bank.codes(source.data)
                return _pack_codes(codes), scales, basis

            staging = None
            order = sorted(names, key=lambda name: self.format[name] == "q8")
            for at in range(0, len(order), 4):          # a few matrices ahead of the upload
                part = order[at:at + 4]
                for name, (values, scales, basis) in zip(part, pool.map(read, part)):
                    t = self.T[name]
                    if self.format[name] == "q8":
                        if staging is None:
                            staging = self._rows(max(self.T[n]["rows"] * self.T[n]["k"] * 2 for n in names if self.format[n] == "q8"))
                        self._upload(staging, 0, values)
                        dev.d2_run([staging, self.W] + [self.W] * 6,
                                   np.array([[self._pipeline("d2_quantize_rows"), t["rows"], 1, 1, 1, 0, t["k"], t["off"], t["scale"]]
                                             + [0] * 12], np.uint32).view(np.float32).ravel(), 1)
                        continue
                    if self.format[name] == "sq4":
                        values, states = values
                        if self.tiled:
                            values, states = _tiles16(values, t["rows"]), _tiles16(states, t["rows"])
                        self._upload(self.W, t["states"], states)
                    self._upload(self.W, t["off"], values)
                    if scales is not None:
                        self._upload(self.W, t["scale"], scales.astype(np.float32))
                        # One rotation of an input serves every matrix that reads it.
                        if not np.array_equal(signs.setdefault(t["k"], basis), basis):
                            raise ValueError(f"drafter matrix {name} is stored in another basis than those of its width")
        for width, basis in signs.items():
            self._upload(self.W, self.signs[width], basis)
        del staging
        # the codebooks (predecessor then successor, [V][256]): bf16, or codes and then a scale a row
        books = [f"candidate_selector.{name}_codebook" for name in ("predecessor", "successor")]
        forms = {self.format[name] for name in books}
        if len(forms) > 1:
            raise ValueError("the drafter's codebooks are stored in different formats")
        self.selector = "d2_selector_walk_q8" if forms == {"codes"} else "d2_selector_walk"
        self.scale_offset = _align(self.vocab * 256)
        self.successor_offset = self.scale_offset + _align(self.vocab * 4) if forms == {"codes"} else self.vocab * 256 * 2
        self.CB = self._rows(2 * self.successor_offset)
        for index, name in enumerate(books):
            if forms == {"codes"}:
                codes, scales, basis = source.banks[name].codes(source.data)
                if basis is not None:
                    raise ValueError("the drafter's codebooks are looked up by row and cannot be rotated")
                self._upload(self.CB, index * self.successor_offset, codes)
                self._upload(self.CB, index * self.successor_offset + self.scale_offset, scales.astype(np.float32))
            else:
                self._upload(self.CB, index * self.successor_offset, source.bf16(name))
        self._mask_bits = mask_row_bits
        self._upload(self.WS, self.ws["mask_row"], mask_row_bits)
        # job tables (see d2cycle.py): one row per GEMV job, 8 words
        ws, T = self.ws, self.T
        tables, at, self.job_format = [], {}, {}

        def add(key, jobs):
            at[key] = (len(tables) * 32, len(jobs))
            forms = {self.format[wname] for _, wname, *_ in jobs}
            if len(forms) > 1:
                raise ValueError(f"the drafter's {key} matrices are stored in different formats")
            self.job_format[key] = forms.pop()
            end = 0
            for rows, wname, yoff, ldy in jobs:
                end += rows
                tables.append([end, T[wname]["off"], T[wname].get("scale", 0), yoff, ldy, T[wname].get("states", 0), 0, 0])

        add("fc", [(2048, "fc.weight", ws["fc_out"], H)])
        add("kv", [(256, f"layers.{layer}.self_attn.{proj}.weight", ws["kv_raw"] + (layer * 2 + index) * self.rows * 256 * 4, 256)
                   for layer in range(NL) for index, proj in enumerate(("k_proj", "v_proj"))])
        for layer in range(NL):
            p = f"layers.{layer}."
            add(("dyn_attn", layer), [(512, p + "attention_conv.kernel_projection.weight", ws["dyn"], 512)])
            add(("dyn_mlp", layer), [(512, p + "mlp_conv.kernel_projection.weight", ws["dyn"], 512)])
            q = ws["qkv"]
            add(("qkv", layer), [(2048, p + "self_attn.q_proj.weight", q, 2560), (256, p + "self_attn.k_proj.weight", q + 2048 * 4, 2560),
                                 (256, p + "self_attn.v_proj.weight", q + 2304 * 4, 2560)])
            add(("gu", layer), [(FF, p + "mlp.gate_proj.weight", ws["mid"], FF), (FF, p + "mlp.up_proj.weight", ws["mid"], FF)])
            add(("o", layer), [(2048, p + "self_attn.o_proj.weight", ws["proj_out"], H)])
            add(("down", layer), [(2048, p + "mlp.down_proj.weight", ws["proj_out"], H)])
        add("sel", [(256, "candidate_selector.hidden_projection.weight", ws["gate"], 256)])
        jobs = np.array(tables, np.uint32)
        self.JOBS = self._rows(max(jobs.nbytes, 256))
        self._upload(self.JOBS, 0, jobs)
        self.jobs_at = at
        self.buffers = [self.W, self.WS, self.CTL, self.KV, self.program._tap_ring, self.JOBS, self.CB, self.SEL]

    def read_context_early(self):
        """The card reads the context matrix, the first large one of a draft, behind every verification pass, while the host looks at the
        winners. Its kernel gives every work-group 16 rows."""
        matrix = self.T["fc.weight"]
        size = {"bf16": 2 * H * 10240, "sq4": H * 10240 // 2}.get(self.format["fc.weight"], H * 10240)
        self.dev.read_behind_passes(self.W, matrix["off"], H // 16, size // (H // 16))

    # ---- dispatch sequences ----

    def _step(self, pipe, grid, push, barrier=True):
        words = np.zeros(16, np.uint64)
        words[:len(push)] = push
        return [self._pipeline(pipe), grid[0], grid[1], grid[2], int(barrier), *words.astype(np.uint32).tolist()]

    def _gemv(self, kind, key, k, xoff, ldx, rows_total):
        """A matrix product, after the rotation of its input if its matrices are stored codes."""
        at, jobs = self.jobs_at[key]
        form = self.job_format[key]
        steps = []
        if form in _ROTATED:
            rotated = self.ws["rotated_context" if kind in ("fc", "kv") else "rotated"]
            steps.append(self._step("d2_rotate", (k // ROTATION, self.rows, 1), [xoff, rotated, k, self.signs[k]]))
            xoff, ldx = rotated, k
        return [*steps, self._step(self._kernel(kind, form), (rows_total // 16, 1, 1), [at, jobs, xoff, ldx])]

    @staticmethod
    def _kernel(kind, form):
        """2,048 columns have one kernel per arithmetic; the others are built for their shape."""
        if kind not in _WIDE:
            return {"bf16": "d2_gemv_dyn", "sq4": "d2_gemv_sq4"}.get(form, "d2_gemv_q8")
        return "d2_gemv_" + kind + {"bf16": "_bf16", "sq4": "_sq4"}.get(form, "")

    def _context(self, control=0):
        ws, T = self.ws, lambda n: self.T[n]["off"]
        return [
            self._step("d2_gather_taps", (5, self.rows, 1), [ws["tap_rows"]] + [0] * 14 + [control]),
            *self._gemv("fc", "fc", 10240, ws["tap_rows"], 10240, 2048),
            self._step("d2_rmsnorm", (self.rows, 1, 1), [ws["fc_out"], T("hidden_norm.weight"), ws["ctx_hidden"]]),
            *self._gemv("kv", "kv", 2048, ws["ctx_hidden"], H, 2560),
            self._step("d2_ctx_kv_store", (self.rows, 2, 5), [ws["kv_raw"]] + [T(f"layers.{layer}.self_attn.k_norm.weight") for layer in range(NL)]
                       + [2 * KV_RING] + [0] * 8 + [control]),
        ]

    def _block(self):
        ws, T = self.ws, lambda n: self.T[n]["off"]
        steps = [self._step("d2_init_norm", (self.rows, 1, 1), [ws["stream"], ws["mask_row"], T("layers.0.input_layernorm.weight"), ws["normed"],
                                                       ws["anchor_row"]])]
        for layer in range(NL):
            p = f"layers.{layer}."
            ab, mb = T(p + "attention_conv.base_kernel"), T(p + "mlp_conv.base_kernel")
            kb = layer * 2 * KV_RING
            nxt = T("norm.weight") if layer == NL - 1 else T(f"layers.{layer + 1}.input_layernorm.weight")
            out = ws["hidden"] if layer == NL - 1 else ws["normed"]
            steps += [
                *self._gemv("dyn", ("dyn_attn", layer), 2048, ws["normed"], H, 512),
                self._step("d2_conv_pre", (self.rows, 1, 1), [ws["normed"], ws["dyn"], ab, ws["conv"]]),
                *self._gemv("qkv", ("qkv", layer), 2048, ws["conv"], H, 2560),
                self._step("d2_qk_prep", (self.rows, 20, 1), [ws["qkv"], ws["q_rows"], T(p + "self_attn.q_norm.weight"),
                                                      T(p + "self_attn.k_norm.weight"), kb, kb + KV_RING]),
                self._step("d2_attn_chunks", (65, 2, 1), [ws["q_rows"], ws["attn_scratch"], kb, kb + KV_RING, int(self.causal)]),
                self._step("d2_attn_combine", (self.rows * 8, 2, 1), [ws["attn_scratch"], ws["attn_out"]]),
                *self._gemv("o", ("o", layer), 2048, ws["attn_out"], H, 2048),
                self._step("d2_post_norm", (self.rows, 1, 1), [ws["proj_out"], ws["dyn"], ab + 2 * H * 2, ws["stream"],
                                                       T(p + "post_attention_layernorm.weight"), ws["normed"]]),
                *self._gemv("dyn", ("dyn_mlp", layer), 2048, ws["normed"], H, 512),
                self._step("d2_conv_pre", (self.rows, 1, 1), [ws["normed"], ws["dyn"], mb, ws["conv"]]),
                *self._gemv("gu", ("gu", layer), 2048, ws["conv"], H, FF),
                *self._gemv("down", ("down", layer), FF, ws["mid"], FF, 2048),
                self._step("d2_post_norm", (self.rows, 1, 1), [ws["proj_out"], ws["dyn"], mb + 2 * H * 2, ws["stream"], nxt, out]),
            ]
        return steps

    def _sequences(self):
        ws = self.ws
        context, block = self._context(), self._block()
        # the context refresh and the block up to its first attention are independent: each pair shares one barrier
        first = [self._step("d2_anchor_decode", (1, 1, 1), [ws["anchor_row"]])]
        attention = next(index for index, step in enumerate(block) if step[0] == self.pipe["d2_attn_chunks"])
        for a, b in zip_longest(context, block[:attention]):
            if a is not None and b is not None:
                a[4] = 0
            first += [step for step in (a, b) if step is not None]
        first += block[attention:]
        first.append(self._step("d2_hidden_f32", (self.guesses, 1, 1), [ws["hidden"], ws["hidden_f32"]], barrier=False))
        first += self._gemv("sel", "sel", 2048, ws["hidden"], H, 256)
        add = self._step("d2_add_counts", (1, 1, 1), [self.counts_off])

        def rest(counts):
            """The best scores of every token, where the draft head has not left its candidates already, and the walk over them."""
            best = [] if self.head else [self._step("d2_topk_partial", (self.guesses, 64, 1), [self.vocab, 0, 0xffffffff, counts, ws["topk"]]),
                                         self._step("d2_topk_merge", (self.guesses, 1, 1), [ws["topk"], ws["cand"]])]
            walk = [ws["cand"], ws["gate"], ws["path"], self.guesses, counts, self.successor_offset, self.scale_offset, CTL_TREE]
            tree = []
            if self.temperature:            # beside the walk, which it does not touch
                sharpness = int(np.float32(1 / self.temperature).view(np.uint32))
                tree = [self._step(self.selector.replace("walk", "tree"), (1, 1, 1), [*walk, sharpness], barrier=False)]
            return [*best, *tree, self._step(self.selector, (1, 1, 1), walk[:7])]

        self.seq_a, self.seq_a_counted, self.seq_b, self.seq_b_counted = (
            np.array(steps, np.uint32).view(np.float32).ravel() for steps in (first, [*first, add], rest(0xffffffff), rest(self.counts_off)))
        self.hidden_row = ws["hidden_f32"] // (H * 4)

    # ---- running ----

    def catch_up(self, hist_values, first):
        """Context steps (one submission): each refreshes the eight positions before `hist`."""
        n = len(hist_values)
        if not n:
            return
        if n > CATCH_UP_STEPS:
            raise ValueError("too many catch-up steps")
        table = np.zeros((n, 4), np.uint32)
        table[:, 0] = hist_values
        table[:, 1] = first
        self.dev.write_host_rows(self.CTL, CTL_STEPS, table.view(np.float32).ravel())
        steps = []
        for k in range(n):
            steps += self._context(CTL_STEPS + 16 * k)
        with _submission(self.weights):
            self.dev.d2_run(self.buffers, np.array(steps, np.uint32).view(np.float32).ravel(), 2)

    def cycle(self, hist, first, anchor, packed_row, presence=0.0, frequency=0.0, new_ids=(), tail=None, behind=None):
        """One draft cycle at anchor position `hist`: returns (proposals[7], share[7], lead[7])."""
        self._place(hist, first, anchor, packed_row, presence, frequency, new_ids, tail)
        with _submission(self.weights):
            self._record(bool(presence or frequency))
            if behind is not None:
                self.weights.kick()
                behind()
        return self._chain_result(self.CTL)

    def launch(self, hist, first, anchor, packed_row, tail=None):
        """Submit a greedy cycle and return without waiting when it is a replayed graph; `take` collects it."""
        self._place(hist, first, anchor, packed_row, tail=tail)
        self.weights.begin_batch()
        replayed = False
        try:
            replayed = self._record(False) == 2
        finally:
            if not (replayed and self.weights.device.leave_batch()):        # a recorded cycle holds scratch of this batch
                self.weights.end_batch()

    def take(self, behind=None):
        """The result of `launch`; `behind()` may record work that goes to the card behind the draft."""
        with _submission(self.weights):
            if behind is not None:
                behind()
        return self._chain_result(self.CTL)

    def _place(self, hist, first, anchor, packed_row, presence=0.0, frequency=0.0, new_ids=(), tail=None):
        """What a cycle reads from the host. No cycle may be running."""
        penalty = 4112 // 4
        buffer, floats = self._inputs           # written whole in every cycle; the card is idle meanwhile, so no new arrays
        buffer[0], buffer[1], buffer[2] = hist, first, anchor
        buffer[CTL_PACKED // 4:] = packed_row
        floats[penalty], floats[penalty + 1] = presence, frequency
        buffer[penalty + 2] = len(new_ids)
        for i, token in enumerate(new_ids):
            buffer[penalty + 3 + i] = token
        self.dev.write_host_rows(self.CTL, 0, floats)
        self._tail = tail
        if self.head:
            self.head.place(0, [self.seat], [(presence, frequency)], [anchor])

    def _record(self, counted):
        """Record the cycle into the open batch; 2 when it is a replayed graph."""
        if self._tail is not None:
            self.head.context(self.seat, self._tail)
            self._tail = None
        # co_record: a primary that captures its verifier (Intel) also replays the draft cycle as one graph
        graph = self.dev._draft_graph(self.buffers, self.head_in, counted) if getattr(self.program, "verify_graph", False) else 0
        if graph != 2:
            try:
                self.dev.d2_run(self.buffers, self.seq_a_counted if counted else self.seq_a, 0)
                if not graph:
                    self.weights.kick()  # overlap the block with recording the head and selector
                self._score([self], 0, counted)
                self.dev.d2_run(self.buffers, self.seq_b_counted if counted else self.seq_b, 0)
            except BaseException:
                if graph == 1:
                    self.dev._finish_graph(True)
                raise
            if graph == 1:
                self.dev._finish_graph(False)
        return graph

    def _score(self, states, number, counted):
        """The candidates of the guesses of up to HEAD_STATES sequences: pass `number` of the submission."""
        n = len(states)
        if self.head:
            inputs = states[0].head_in
            if n > 1:
                if self._shared_inputs is None:
                    self._shared_inputs = self.dev.create_rows(HEAD_STATES * self.guesses * H)
                inputs = self._shared_inputs
            for k, state in enumerate(states):
                self.dev.copy_rows(inputs, k * self.guesses, state.WS, self.hidden_row, self.guesses, H)
            self.head.run(number, inputs, n, self.guesses, TOPK, [state.WS for state in states], self.ws["cand"], self.result_row,
                          [state.SEL for state in states] if counted else (), self.counts_off)
            return
        self.dev.wide_decode(self.guesses > 8)      # the sixteen-row head kernel
        try:
            for state in states:
                self.dev.copy_rows(state.head_in, 0, state.WS, self.hidden_row, self.guesses, H)
                self.weights.project_packed("lm_head.weight", (), resident_input=state.head_in, resident_output=state.SEL)
        finally:
            self.dev.wide_decode(False)

    def _chain_result(self, control):
        """(proposals, shares, leads) of the chain that a cycle left in Control; the second choices stay in `second`."""
        n, row = self.guesses, self.result_row
        raw = np.asarray(self.dev.read_host_rows(control, CTL_RESULT, 16 * row), np.float32)
        self.second = raw.view(np.uint32)[3 * row:3 * row + n].astype(np.int64).tolist()
        return raw.view(np.uint32)[:n].astype(np.int64).tolist(), raw[row:row + n].tolist(), raw[2 * row:2 * row + n].tolist()

    def tree(self, pending, most, side_depth, worth):
        """The window of the draft tree that pays for itself in the tree that the last cycle grew: `WindowPolicy.kept`, natively."""
        tokens, parents = self.dev.grown_tree(self.CTL, CTL_TREE, pending, most, -1 if side_depth is None else side_depth, worth)
        return Window(tuple(tokens), tuple(parents))

    def grown(self, state):
        """The record of the tree that the last cycle grew for a sequence (native_tree.GrownTree)."""
        return np.asarray(self.dev.read_host_rows(state.CTL, CTL_TREE, 4 * GROWN_WORDS), np.float32).view(np.uint32)

    # ---- several sequences: one state each, the weights shared, one replay for all of them ----

    def new_state(self, tap_ring):
        """A sequence's own activations, control block, key/value rings, head input and scores over this drafter's weights;
        `tap_ring` is that sequence's tap ring."""
        state = DeviceContext()
        state.WS = self._rows(self.ws.total)
        self._zero(state.WS, self.ws.total)
        self._upload(state.WS, self.ws["mask_row"], self._mask_bits)
        state.CTL = self.dev.create_host_rows(CTL_BYTES)
        state.KV = self._rows(NL * 2 * KV_RING)
        self._zero(state.KV, NL * 2 * KV_RING)
        state.head_in = self.dev.create_rows(self.guesses * H)
        state.SEL = self._rows(self.sel_bytes)
        self._zero(state.SEL, self.sel_bytes)
        if self.seated == self.seats:
            raise ValueError("the block drafter has no seat for another sequence")
        state.seat, self.seated = self.seated, self.seated + 1
        state.tap_ring = tap_ring
        state.buffers = [self.W, state.WS, state.CTL, state.KV, tap_ring, self.JOBS, self.CB, state.SEL]
        return state

    @staticmethod
    def _merge(sequences):
        """One replay of several sequences' dispatch lists (sequence k uses operand set k): the k-th rows of every list
        run together, with the barrier of that row after the last of them."""
        lists = [np.asarray(seq, np.float32).view(np.uint32).reshape(-1, 21) for seq in sequences]
        merged = []
        for index in range(max(len(rows) for rows in lists)):
            group = [(k, rows[index]) for k, rows in enumerate(lists) if index < len(rows)]
            after = max(int(row[4]) & 0xff for _, row in group)
            for position, (k, row) in enumerate(group):
                row = row.copy()
                barrier = after if position == len(group) - 1 else 0
                row[4] = (k << 8) | barrier
                merged.append(row)
        return np.asarray(merged, np.uint32).view(np.float32).ravel()

    def _buffers(self, states):
        return [buffer for state in states for buffer in state.buffers]

    def _pair_pipes(self):
        """{GEMV pipeline index: its PAIR variant} (two sequences per dispatch), or {} when the device has none."""
        if getattr(self, "_pairs", None) is None:
            self._pairs = {}
            if self.rows != ROWS or not self.program.pair_gemvs:
                return self._pairs
            try:
                for name in list(self.pipe):
                    if name.startswith("d2_gemv_"):
                        self._pairs[self.pipe[name]] = self.dev.d2_kernel(name + "_pair", "d2_gemv")
            except Exception:
                self._pairs = {}
        return self._pairs

    def _merge_replay(self, n, sequences, pairs):
        """The merged dispatch list of `n` sequences (GEMV steps with a PAIR variant run once for each two sequences, the second
        one's workspace bound as binding 9; everything else once per sequence) and the sequence couples it pairs."""
        if not pairs:
            return self._merge(sequences), []
        couples = [(a, a + 1) for a in range(0, n - 1, 2)]
        lists = [np.asarray(seq, np.float32).view(np.uint32).reshape(-1, 21) for seq in sequences]
        merged = []
        for index in range(max(len(rows) for rows in lists)):
            present = [k for k, rows in enumerate(lists) if index < len(rows)]
            after = max(int(lists[k][index][4]) & 0xff for k in present)
            group = []
            done = set()
            for c, (a, b) in enumerate(couples):
                if a in present and b in present and int(lists[a][index][0]) in pairs \
                        and np.array_equal(lists[a][index], lists[b][index]):
                    row = lists[a][index].copy()
                    row[0] = pairs[int(row[0])]
                    group.append((n + c, row))
                    done.update((a, b))
            group += [(k, lists[k][index].copy()) for k in present if k not in done]
            for position, (set_index, row) in enumerate(group):
                row[4] = (set_index << 8) | (after if position == len(group) - 1 else 0)
                merged.append(row)
        return np.asarray(merged, np.uint32).view(np.float32).ravel(), couples

    def _replay(self, states, sequences, key=None):
        """One replay of several sequences' dispatch lists. `key` names the lists (equal keys mean equal lists for this many
        sequences): the merged table is then built once."""
        n = len(states)
        pairs = self._pair_pipes() if n > 1 else {}
        cache = self.__dict__.setdefault("_replays", {})
        where = None if key is None else (key, n, bool(pairs))
        found = cache.get(where) if where is not None else None
        if found is None:
            found = self._merge_replay(n, sequences, pairs)
            if where is not None:
                if len(cache) >= 256:
                    cache.clear()
                cache[where] = found
        steps, couples = found
        if not pairs:
            self.dev.d2_run(self._buffers(states), steps, 4)
            return
        buffers = [b for state in states for b in (*state.buffers, state.WS)]
        for a, b in couples:
            buffers += [*states[a].buffers, states[b].WS]
        self.dev.d2_run(buffers, steps, 4, 9)

    def catch_up_many(self, states, hist_lists, firsts):
        """`catch_up` of several sequences in one submission."""
        lists = []
        for state, hist_values, first in zip(states, hist_lists, firsts):
            n = len(hist_values)
            if n > CATCH_UP_STEPS:
                raise ValueError("too many catch-up steps")
            if not n:
                lists.append(np.zeros(0, np.float32))
                continue
            table = np.zeros((n, 4), np.uint32)
            table[:, 0] = hist_values
            table[:, 1] = first
            self.dev.write_host_rows(state.CTL, CTL_STEPS, table.view(np.float32).ravel())
            steps = []
            for k in range(n):
                steps += self._context(CTL_STEPS + 16 * k)
            lists.append(np.array(steps, np.uint32).view(np.float32).ravel())
        if not any(len(steps) for steps in lists):
            return
        with _submission(self.weights):
            self._replay(states, lists, key=("ctx", tuple(len(h) for h in hist_lists)))

    def cycle_many(self, states, args, tails):
        """`cycle` of several sequences in one submission: args[k] = (hist, first, anchor, packed_row, presence, frequency).
        Returns [(proposals[7], share[7], lead[7])] in the order of `states`."""
        counted = any(bool(a[4] or a[5]) for a in args)
        penalty = 4112 // 4
        for state, (hist, first, anchor, packed_row, presence, frequency) in zip(states, args):
            buffer = np.zeros(CTL_PACKED // 4 + PACKED_WORDS, np.uint32)
            buffer[0], buffer[1], buffer[2] = hist, first, anchor
            buffer[CTL_PACKED // 4:CTL_PACKED // 4 + PACKED_WORDS] = packed_row
            buffer[penalty:penalty + 2] = np.array([presence, frequency], np.float32).view(np.uint32)
            buffer[penalty + 2] = 0
            self.dev.write_host_rows(state.CTL, 0, buffer.view(np.float32))
        n, together = len(states), max(1, min(HEAD_STATES, PASS_ROWS // self.guesses))
        passes = [slice(first, first + together) for first in range(0, n, together)]
        if self.head:
            for number, part in enumerate(passes):
                self.head.place(number, [state.seat for state in states[part]], [a[4:6] for a in args[part]], [a[2] for a in args[part]])
        with _submission(self.weights):
            for state, tail in zip(states, tails):
                if tail is not None:
                    self.head.context(state.seat, tail)
            self._replay(states, [self.seq_a_counted if counted else self.seq_a] * n, key="ac" if counted else "a")
            self.weights.kick()
            for number, part in enumerate(passes):
                self._score(states[part], number, counted)
            self._replay(states, [self.seq_b_counted if counted else self.seq_b] * n, key="bc" if counted else "b")
        results = []
        for state in states:
            results.append(self._chain_result(state.CTL))
        return results

    def close(self):
        self._shared_inputs = None
        if self.head is not None:
            self.head.close()
            self.head = None
        for name in ("W", "WS", "CTL", "KV", "head_in", "SEL", "CB", "JOBS"):
            setattr(self, name, None)
        self.buffers = []
        self.dev = None             # the device keeps the output head and the mapped model file alive


class DeviceContext:
    """One sequence's device state in a shared `BlockDrafter` (see `BlockDrafter.new_state`)."""
    WS = CTL = KV = head_in = SEL = tap_ring = None
    seat = 0
    buffers = ()

    def close(self):
        self.WS = self.CTL = self.KV = self.head_in = self.SEL = self.tap_ring = None
        self.buffers = ()


class _Round:
    """One speculative round between verify and commit/abort."""

    def __init__(self, start, ids, history, path=(), rows=0):
        self.start = start
        self.ids = ids
        self.path = path            # the window's rows of the ids where they are not its first ones: an accepted path of a draft tree
        self.rows = rows or len(ids)        # of the window
        self.history = history       # the Engram token history before the round


class DflashEngine:
    """Draft, verify and commit for one SyclProgram with the block drafter (a single sequence in slot 0)."""
    needs_tap = False                # the drafter reads the tap ring the program fills; no per-chunk residual rows are kept

    METHOD = "dflash2"

    @staticmethod
    def requirements(depth, draft_model, direct_sq4=False):
        shared, slot, staging = block_drafter_bytes(draft_model, HEAD_ROWS, block=block_rows(depth), direct_sq4=direct_sq4)
        return TargetNeeds(tap_layers=(20, 24, 28, 32, 36), tap_positions=4096, verification_rows=depth + 1,
                           embedding=True, head=True, consistent_verification=True, device_bytes=shared + slot + staging)

    def __init__(self, program, depth, path, tuning=None, head_rows=HEAD_ROWS):
        self.block_rows = block_rows(depth)
        self.program = program
        self.depth = depth
        self.path = str(path)
        self.head_rows = int(head_rows) if sycl_config.overrides.head_rows is None else sycl_config.overrides.head_rows
        self.tuning = tuning or Tuning()
        self.strategy = ProposalStrategy(self.tuning, program)
        # Measured with every expert on the card, so a target that offloads them declares no costs and the relative rule decides.
        external = program.external_verification("dflash2")
        self.costs = external.drafted_costs(self.block_rows) if external else ()
        self.policy = self._policy()
        self.drafter = None
        self.history = []            # every committed token of the sequence (prompt included)
        self.ctx_end = 0             # positions below this have their keys and values in the drafter's rings
        self.first = 0
        self.round = None
        self.drafted = 0
        self.statistics = {"drafted": 0, "rounds": 0, "accepted": 0}
        self.presence = self.frequency = 0.0
        self.last = {}
        self._pending_restore = None
        # co_record: a primary that captures its verifier may overlap the deferred restore with the next verification
        self.overlap_restore = getattr(program, "verify_graph", False) and getattr(program, "overlap_verification_restore", False)
        # SHIFTER_DFLASH_AHEAD: verify of a greedy window submits the next draft as soon as its winners are known, for the tokens a greedy
        # host will accept; a host that keeps other tokens gets a fresh draft. SHIFTER_DFLASH_RESTORE_BEHIND: what a commit left to do on
        # the card (the restore, settled histories) goes behind the draft instead of in front of the next window. Both are on where the
        # primary can leave a batch without waiting (Intel, SYCL); 0 turns one off.
        native = self.overlap_restore and hasattr(program.weights.device, "leave_batch") and hasattr(program, "settle_histories")
        self.launch_ahead = native and os.environ.get("SHIFTER_DFLASH_AHEAD", "1") != "0"
        self.restore_behind = native and os.environ.get("SHIFTER_DFLASH_RESTORE_BEHIND", "1") != "0"
        # SHIFTER_DFLASH_IDLE_READS=0: the drafter's first matrix is not read while the card waits for the host behind a pass
        able = self.restore_behind and self.launch_ahead and hasattr(program.weights.device, "read_behind_passes")
        self.idle_reads = int(os.environ.get("SHIFTER_DFLASH_IDLE_READS", "1")) if able else 0
        self.prepares = hasattr(program, "prepare_window")
        self._ahead = None           # (history length, first, pending token) of a submitted draft that nobody took yet
        self._tail_filled = False    # the proposal tail was refreshed for that draft
        self.statistics.update(ahead=0, ahead_dropped=0)
        program.enable_taps()
        self._embedding = None
        self.tail = None
        self.sampler = None          # DeviceSampler, built at the first sampled window

    # ---- lazily built device state (the drafter needs the loaded target) ----

    def _embedding_row(self, token):
        inputs = self.program.weights.host_inputs
        return inputs.embedding.read_rows(inputs.backing, np.asarray([int(token)], np.int64))[0]

    def _packed_row(self, token):
        if self._embedding is None:
            inputs = self.program.weights.host_inputs
            self._embedding = PackedEmbedding(inputs.embedding, inputs.backing)
        return self._embedding.row(token)

    def prepare(self):
        """Build the drafter's device state now (weights upload), not at the first draft."""
        self._device()

    def _device(self):
        if self.drafter is None:
            self.drafter = BlockDrafter(self.program, self.path, self._embedding_row(MASK_TOKEN), self.head_rows,
                                        self.block_rows, causal=self.tuning.causal,
                                        temperature=self.tuning.grown_at)
            if self.idle_reads:
                self.drafter.read_context_early()
        return self.drafter

    def _policy(self):
        return self.strategy.policy(self.costs)

    def described(self):
        """For reports: what drafts, and how its windows are made."""
        return {**(self.drafter.record if self.drafter is not None else {}), **self.strategy.describe()}

    # ---- prefill hook: the shared execution calls this after every processed chunk ----

    def prompt_features(self):
        from .prompt_features import PromptFeatures
        return PromptFeatures(layers=tuple(self.program.TAP_LAYERS), finish=lambda ids, start, read: self.extend(ids, start))

    def extend(self, tokens, start):
        if start == 0:
            self.settle()
            self.history = []
            self.ctx_end = 0
            self.first = 0
            self.policy = self._policy()      # window widths select kernels: no statistics of an earlier request (D020)
            if self.tail is not None:
                self.tail.reset()
            if self.sampler is not None:
                self.sampler.invalidate()
        if start != len(self.history):
            raise ValueError("the block drafter's history must follow the processed tokens")
        self.history.extend(int(t) for t in tokens)

    # ---- speculation ----

    def tree_round(self, pending, count):
        """Draft and verify one greedy round whose window may be a draft tree (proposals.Window). Returns the guesses and the target's winners along the
        path that it confirmed, or along the likeliest path where that is as good: a chain, which the caller accepts from its front and commits as any
        other. None: no room for a guess."""
        with self.program._lock:
            line = self.draft(pending, count, tree=True)
            if not line:
                return None
            window = self.window
            if window is None or window.linear:
                return tuple(line), self.verify([int(pending), *line], argmax=True)
            return self._verify_tree(window)

    def _note_round(self, kind, rows):
        """Diagnostic: the time from one window's choice to the next, by the first one's kind and rows."""
        now, (before, key) = time.perf_counter(), getattr(self, "_noted", (0.0, None))
        self._noted = (now, (kind, rows))
        times = self.statistics.setdefault("round_us", {})
        if key and now - before < 0.03:
            times.setdefault(key, []).append(1e6 * (now - before))
        self.statistics["windows"] = self.statistics.get("windows", 0) + 1
        if self.statistics["windows"] % 100 == 0:
            counts = {name: value for name, value in self.statistics.items() if name != "round_us"}
            medians = {f"{k} {n}": (round(sorted(v)[len(v) // 2]), len(v)) for (k, n), v in sorted(times.items())}
            print("tree statistics", counts, "rounds us:", medians, file=sys.stderr, flush=True)

    def _verify_tree(self, window):
        program = self.program
        mark, rows, line = program.mark(), len(window.tokens), window.line
        if TREE_STATISTICS:
            self._note_round("tree", rows)
        found = []

        def then(winners):
            path = window.accepted(winners)
            aside = path[-1] >= line
            kept = path if aside else range(line)
            ids, best = [window.tokens[row] for row in kept], [int(winners[row]) for row in kept]
            if aside:                   # its rows go to the positions of the text before anything reads those
                program.keep_path(mark.start, path)
            self.round = _Round(mark.start, ids, mark.history, path if aside else (), rows)
            if self.launch_ahead:
                self._launch_next(mark.start, ids, best)
            found.append((tuple(ids[1:]), best))
            count = self.statistics
            for name, value in (("tree_rounds", 1), ("tree_rows", rows), ("side_rows", rows - line), ("side_rounds", aside),
                                ("side_tokens", sum(row >= line for row in path)), ("behind_side", aside and sum(row >= line for row in path) > 1)):
                count[name] = count.get(name, 0) + int(value)

        program.verify_tree(window, then)
        return found[0]

    def draft(self, pending, count, tree=False):
        program = self.program
        with program._lock:
            if self.round is not None or not 0 <= count <= self.depth or program.position + count + 1 > program.capacity:
                raise ValueError("invalid Qwen4 DFlash2 proposal")
            if count == 0:
                return []
            drafter = self._device()
            behind = self._commit_behind if self.restore_behind else None
            hist = program.position
            if hist != len(self.history):
                raise ValueError("the block drafter's history is out of step with the target")
            if self._ahead == (hist, self.first, int(pending)) and not (self.presence or self.frequency):
                self._ahead = None
                self.policy.settle(self.history, int(pending))      # while the card drafts
                proposals, share, lead = drafter.take(behind)
                self.statistics["ahead"] += 1
            else:
                self.settle()
                self.policy.settle(self.history, int(pending))
                if hist < self.ctx_end:
                    self.ctx_end, self.first = 0, 0
                drafter.catch_up(self._missed(hist), self.first)
                proposals, share, lead = drafter.cycle(hist, self.first, int(pending), self._packed_row(int(pending)),
                                                       self.presence, self.frequency, tail=self._tail_rows(int(pending)),
                                                       behind=behind)
            self.ctx_end = hist
            if self.launch_ahead:
                program.read_ahead([int(pending), *proposals[:count]])      # the window is these or the first of them
            self.window = None
            if tree and not self.strategy.tree_refusal:
                worth = self.policy.row_worth(count)
                if worth:
                    self.window = drafter.tree(int(pending), len(worth) - 1, self.strategy.side_depth(hist, self.depth + 1, hist), worth)
                else:
                    nodes = self.strategy.nodes(self.policy, Offer(proposals, share, GrownTree(drafter.grown(drafter))), hist, hist, count, self.depth)
                    self.window = Window.grown(int(pending), self.policy.kept(nodes, count, share))
                window = self.window.line - 1
                # what the statistics settle is the likeliest path, which the walk took too
            else:
                window = self.policy.window(count, share)
            self.policy.open_block(hist, proposals[:count], share[:count])
            self.last = {"share": share, "lead": lead, "window": window}
            self.drafted = window
            self.statistics["drafted"] += window
            return proposals[:window]

    def _missed(self, hist):
        """The ends of the context steps in front of a draft at `hist` that has more new positions than one step takes."""
        step = self.block_rows
        return list(range(max(self.ctx_end, self.first, hist - (WINDOW + step), 0) + step, hist, step))

    def _tail_rows(self, pending):
        """The proposal tail with every token of the history and `pending`, or None when the card has it already."""
        if self.drafter.static is None:
            return None
        if self.tail is None:
            self.tail = ProposalTail(self.drafter.static)
        return self.tail.table if self.tail.refresh(self.history, pending) else None

    def settle(self):
        """Wait for a draft that nobody took and forget it. Its context pass counts as not run."""
        if self._ahead is not None:
            self._ahead = None
            self.statistics["ahead_dropped"] += 1
            if self._tail_filled:
                self.tail.undo()        # it was filled for tokens that the history may not get
            with _submission(self.program.weights):
                pass

    def _launch_next(self, start, ids, winners):
        """The draft behind this window as a greedy host will want it: after the leading matches, from the card's own next token."""
        kept = 1
        while kept < len(ids) and ids[kept] == int(winners[kept - 1]):
            kept += 1
        hist, pending = start + kept, int(winners[kept - 1])
        if (self.drafter is None or self.presence or self.frequency or start != len(self.history) or hist < self.ctx_end or
                hist + self.depth + 1 > self.program.capacity or self._missed(hist)):
            return
        self._tail_filled = self.tail is not None
        self.history.extend(ids[:kept])
        try:
            tail = self._tail_rows(pending)
        finally:
            del self.history[start:]
        self.drafter.launch(hist, self.first, pending, self._packed_row(pending), tail)
        self._ahead = (hist, self.first, pending)

    def _commit_behind(self):
        """Recorded behind the submitted draft: what the last commit left to do on the card, so that the next window finds it done."""
        self.launch_pending_restore(True)
        self.program.settle_histories()
        if self.prepares:
            self.program.weights.kick()
            self.program.prepare_window()           # the host's part of the next window, while the card drafts

    def verify(self, ids, argmax=False):
        """Run [pending, drafts...] through the target; returns the scores of every position ([len(ids)][vocab]),
        or with `argmax` the id of the best score of every position (computed on the device)."""
        program = self.program
        with program._lock:
            ids = [int(token) for token in ids]
            mark = self._opens(len(ids))
            if TREE_STATISTICS:
                self._note_round("line", len(ids))

            def then(scores):
                self.round = _Round(mark.start, ids, mark.history)
                self._launch_next(mark.start, ids, scores)

            scores = program.verify_window(ids, greedy=argmax, **({"then": then} if self.launch_ahead and argmax else {}))
            self.round = _Round(mark.start, ids, mark.history)
            return scores

    def _opens(self, rows):
        if self.round is not None or not 1 <= rows <= max(self.depth + 1, self.program.verification_rows):
            raise ValueError("invalid Qwen4 DFlash2 verification")
        return self.program.mark()

    def scored_round(self, pending, count, penalties):
        """Draft and verify one round that the host samples: the window (proposals.Draft), which may be a draft tree, and the scores of its rows. They are the
        `CandidateScores` that the card chose after `penalties` (presence, frequency), or whole rows where that is None. `commit` takes the path."""
        program = self.program
        with program._lock:
            line = self.draft(pending, count, tree=True)
            tree = self.window.tree if line and self.window is not None else ()
            draft = Draft(self.window.tokens[1:], tree) if tree else Draft(line)
            ids = [int(pending), *draft]
            mark, plan = self._opens(len(ids)), None
            if penalties is not None:
                if self.sampler is None:
                    self.sampler = DeviceSampler(program)
                plan = self.sampler.plan(self.history, ids, *penalties, tree)
            try:
                scores = program.verify_windows_scored([0], [ids], device_sample=plan, trees=[tree] if tree else ())
            except BaseException:
                if self.sampler is not None:
                    self.sampler.invalidate()
                raise
            self.round = _Round(mark.start, ids, mark.history)
            return draft, scores

    def _restore_target(self, count, position, path=()):
        self.program.restore_verified(count, position, path=path)

    def _rollback(self, current, count, defer=False):
        """Rewind the target to a verified prefix, optionally deferring the device restore until the next step."""
        program = self.program
        weights = program.weights
        position = current.start + count
        restore = (count, position, tuple(current.path[:count]))
        if defer and self.overlap_restore:
            self._pending_restore = restore
        elif defer:
            weights.begin_batch()
            self._restore_target(*restore)
        else:
            with _submission(weights):
                self._restore_target(*restore)
        program.rewind(Mark(current.start, current.history), current.ids, count)

    def launch_pending_restore(self, batched):
        # The drafter reads committed taps. Submit the target restore before
        # gathering the next verifier's Engram rows.
        if self._pending_restore is None:
            return
        restore, self._pending_restore = self._pending_restore, None
        weights = self.program.weights
        if batched:
            self._restore_target(*restore)
            weights.kick()
        else:
            with _submission(weights):
                self._restore_target(*restore)

    def commit(self, count, path=None):
        """Keep the first `count` verified positions (the accepted drafts plus the target's own token), or the rows `path` of a draft tree."""
        program = self.program
        with program._lock:
            current = self.round
            if current is None or not 1 <= count <= len(current.ids):
                raise ValueError("invalid Qwen4 DFlash2 commit")
            if path and tuple(path) != tuple(range(count)):     # its rows go to the positions of the text before anything reads those
                program.keep_path(current.start, tuple(path))
                current = _Round(current.start, [current.ids[row] for row in path], current.history, tuple(path), current.rows)
            if count < current.rows:
                self._rollback(current, count, defer=True)
            self.history.extend(current.ids[:count])
            self.statistics["rounds"] += 1
            self.statistics["accepted"] += count - 1
            self.round = None
            self.drafted = 0

    def abort(self):
        program = self.program
        with program._lock:
            current, self.round = self.round, None
            self.drafted = 0
            if current is not None:
                self._rollback(current, 0)

    def save(self, slot=0):
        self.launch_pending_restore(False)
        return DrafterState(tuple(self.history))

    def resume(self, slot, state):
        self.reset()
        self.history = list(state.text)
        self.first = self.ctx_end = len(self.history)       # its context starts here

    def reset(self):
        self.settle()
        self._pending_restore = None
        self.history = []
        self.ctx_end = 0
        self.first = 0
        self.round = None
        self.drafted = 0
        self.policy = self._policy()          # window widths select kernels: no statistics of an earlier request (D020)
        if self.tail is not None:
            self.tail.reset()
        if self.sampler is not None:
            self.sampler.invalidate()

    def close(self):
        if self.drafter is not None:
            self.settle()
        self._pending_restore = None
        if self.drafter is not None:
            self.drafter.close()
            self.drafter = None
        self.sampler = None
        self.round = None


if os.environ.get("SHIFTER_DFLASH_TIMES"):
    # Diagnostic: host wall time of the speculative round's phases (draft, verify, commit/rollback), printed at exit.
    import atexit
    import time as _time
    _times = {}
    _spans = []   # (call, start, end) on CLOCK_MONOTONIC seconds: SHIFTER_DFLASH_TRACE=<file> writes them for alignment with SHIFTER_SYCL_SUBMIT_TIMELINE

    def _timed(cls, name):
        inner = getattr(cls, name)

        def wrapper(self, *args, **kwargs):
            start = _time.perf_counter()
            try:
                return inner(self, *args, **kwargs)
            finally:
                spent = _time.perf_counter() - start
                entry = _times.setdefault(f"{cls.__name__}.{name}", [0.0, 0, []])
                entry[0] += spent
                entry[1] += 1
                entry[2].append(spent)
                _spans.append((name, start, start + spent))
                if name == "verify":   # by window size (rows verified), for the policy's cost model
                    rows = _times.setdefault(f"verify.rows{len(args[0])}", [0.0, 0, []])
                    rows[0] += spent
                    rows[1] += 1
                    rows[2].append(spent)
        setattr(cls, name, wrapper)

    for _name in ("draft", "verify", "commit", "extend", "launch_pending_restore"):
        _timed(DflashEngine, _name)

    def _timed_instance(owner, name, label):
        inner = getattr(owner, name)

        def wrapper(*args, **kwargs):
            start = _time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                end = _time.perf_counter()
                _spans.append((label, start, end))
                entry = _times.setdefault(label, [0.0, 0, []])
                entry[0] += end - start
                entry[1] += 1
                entry[2].append(end - start)
        try:
            setattr(owner, name, wrapper)
        except (AttributeError, TypeError):
            pass

    _inner_verify_hook = DflashEngine.verify

    def _verify_with_inner_spans(self, *args, **kwargs):
        program = self.program
        if not getattr(program, "_dflash_spans_patched", False):
            program._dflash_spans_patched = True
            for _name in ("arm_snapshots", "_arm_prefetch", "_step_rows", "_forward", "_run"):
                _timed_instance(program, _name, "program." + _name)
            for _name in ("begin_batch", "end_batch", "kick"):
                _timed_instance(program.weights, _name, "weights." + _name)
            _timed_instance(program.weights.device, "token_inputs", "device.token_inputs")
        return _inner_verify_hook(self, *args, **kwargs)
    DflashEngine.verify = _verify_with_inner_spans
    if os.environ.get("SHIFTER_DFLASH_TRACE"):
        atexit.register(lambda: Path(os.environ["SHIFTER_DFLASH_TRACE"]).write_text(json.dumps(_spans)))
    atexit.register(lambda: print("dflash-times", {k: (round(v[0] * 1e3, 1), v[1], round(v[0] * 1e6 / max(v[1], 1)),
                                                     [round(x * 1e3, 1) for x in sorted(v[2])[-30:]], round(sorted(v[2])[len(v[2]) // 2] * 1e3, 2)) for k, v in _times.items()},
                                  flush=True))

if os.environ.get("SHIFTER_DFLASH_PROFILE"):
    # Diagnostic: cProfile of everything after the first verify (the host cost of a speculative round), top calls by own time at exit.
    import atexit
    import cProfile
    import io
    import pstats
    _profile = cProfile.Profile()
    _started = []
    _inner_verify = DflashEngine.verify

    def _profiled_verify(self, *args, **kwargs):
        if not _started:
            _started.append(True)
            _profile.enable()
        return _inner_verify(self, *args, **kwargs)
    DflashEngine.verify = _profiled_verify

    def _report():
        _profile.disable()
        text = io.StringIO()
        pstats.Stats(_profile, stream=text).sort_stats("tottime").print_stats(35)
        print(text.getvalue(), flush=True)
    atexit.register(_report)
