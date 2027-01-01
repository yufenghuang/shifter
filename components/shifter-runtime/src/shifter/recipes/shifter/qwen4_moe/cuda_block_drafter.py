"""The DFlash2 block drafter on a CUDA device (kernels/cuda/block_drafter), beside a Qwen4 CUDA program.

It has the interface of `sycl_dflash2.BlockDrafter` for several sequences, so the drafts, window policy and proposal tail of
`StagedDflash2Drafter` are shared. The program's output head is read in place, and so are its recorded features when it computes
all of them. Each matrix runs in the representation its file stores: BF16 weights as BF16, SQ8 codes as they are, SQ4 codes
packed. Activations are BF16.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import replace
from functools import lru_cache
from math import prod
import mmap
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from shifter.recipes.draft_head import describe
from shifter import dev_switches
from shifter.weights.ggml_codecs import bf16_values

from .dflash2_policy import Tuning
from .dflash2_weights import open_drafter
from .host_inputs import HostInputs
from shifter.recipes.native_tree import parents
from shifter.recipes.proposals import Draft, Offer, Window
from .staged.dflash2 import StagedDflash2Drafter, _Sequence
from .draft_head import DraftHead, base_vocabulary, output_head_bits
from .sycl_dflash2 import HEAD_ROWS, MASK_TOKEN, NL, _quantized


def _fragments(matrix):
    """[rows][K] -> [rows / 16][K / 16][32 lanes][8]: the operand of one m16n8k16 matrix product, lane by lane."""
    rows, k = matrix.shape
    lane = np.arange(32)[:, None]
    row = (lane >> 2) + np.array([0, 0, 8, 8, 0, 0, 8, 8])
    column = (lane & 3) * 2 + np.array([0, 1, 0, 1, 8, 9, 8, 9])
    tiles = matrix.reshape(rows // 16, 16, k // 16, 16).transpose(0, 2, 1, 3).reshape(rows // 16, k // 16, 256)
    return np.take(tiles, (row * 16 + column).ravel(), axis=2).reshape(rows // 16, k // 16, 32, 8)


def _int8_fragments(codes):
    """The same for INT8 codes: a lane loads two neighbouring 16-column tiles at once."""
    tiles = _fragments(codes)
    blocks, count = tiles.shape[:2]
    return tiles.reshape(blocks, count // 2, 2, 32, 8).transpose(0, 1, 3, 2, 4)


def _sq4_groups(groups):
    """(group states, four-bit bases) of SQ8 codes in groups of four columns, or None if SQ4 does not have some of them."""
    low = groups & 3
    plain = ((groups >= -16) & (groups <= 15)).all(2) & ((low & 1) == (low[..., :1] & 1)).all(2)
    states = np.where(plain, low[..., 0] & 1, 2 + (low[..., 0] >> 1)).astype(np.uint8)
    append, shift = (states & 1)[..., None].astype(np.int8), (states >> 1)[..., None].astype(np.int8)
    bases = ((groups >> shift) - append) >> 1
    if (bases < -8).any() or (bases > 7).any() or not np.array_equal((bases * 2 + append) << shift, groups):
        return None
    return states, bases


def _sq4_fragments(codes):
    """SQ4 codes in the same order: (four-bit bases, group states), or None if some code is not one that SQ4 has.

    A group of four columns has one state: its codes are (2 base + append) << shift with state = append + 2 shift."""
    rows, k = codes.shape
    if k % 128:
        return None
    groups = codes.reshape(rows, k // 4, 4)
    # Codes that SQ4 does not have show in the first rows: an SQ8 matrix is not examined to its end.
    if rows > 16 and _sq4_groups(groups[:16]) is None:
        return None
    if (checked := _sq4_groups(groups)) is None:
        return None
    states, bases = checked
    tiles = _fragments(bases.reshape(rows, k)).view(np.uint8) & 15
    pairs = tiles[..., 0::2] | tiles[..., 1::2] << 4                    # [rows / 16][K / 16][32 lanes][4]
    pairs = pairs.reshape(rows // 16, k // 64, 4, 32, 4).transpose(0, 1, 3, 2, 4)
    lanes = np.arange(16)[:, None]                                      # two lanes read the same groups
    pick = ((lanes >> 1) + np.array([0, 8, 0, 8])) * 4 + (lanes & 1) + np.array([0, 0, 2, 2])
    tiled = states.reshape(rows // 16, 16, k // 16, 4).transpose(0, 2, 1, 3).reshape(rows // 16, k // 16, 64)
    picked = np.take(tiled, pick.ravel(), axis=2).reshape(rows // 16, k // 16, 16, 4)
    words = np.bitwise_or.reduce(picked << np.arange(0, 8, 2, dtype=np.uint8), axis=3)
    return pairs, words.reshape(rows // 16, k // 128, 8, 16).transpose(0, 1, 3, 2)


def _runtime_q8(bits):
    """Symmetric INT8 with one FP32 scale a row, made from BF16 rows at load: a benchmark control, not the file's weights."""
    values = bf16_values(bits)
    peak = np.abs(values).max(1)
    scale = np.where(peak > 0, peak / np.float32(127), np.float32(1)).astype(np.float32)
    return np.clip(np.rint(values * (np.float32(1) / scale)[:, None]), -127, 127).astype(np.int8), scale


SELECTOR = "candidate_selector."
CODEBOOKS = (SELECTOR + "predecessor_codebook", SELECTOR + "successor_codebook")


def _coded_books(source):
    """Whether the file has both codebooks as INT8 rows in their original basis, which the chained drafter reads as they are."""
    return all(name in source.banks and source.banks[name].block == 1 for name in CODEBOOKS)


def pack_weights(source, mask_row, runtime_q8=False, tiles=None):
    """(weight bytes, offsets by name) as the kernels read them. `name_scale` exists for codes, `name_states` for
    packed SQ4 codes, `name_signs` for codes in the rotated basis. `tiles`: a module with another arrangement of the matrices."""
    def matrix(name, *tensors):
        """One matrix of the kernels: the rows of the tensors, which share an input and so its basis."""
        if runtime_q8 and all(map(_quantized, tensors)):
            parts = [(*_runtime_q8(source.bf16(t)), None) for t in tensors]
        elif not any(t in source.banks for t in tensors):
            return [(name, (tiles.bf16 if tiles else _fragments)(np.concatenate([source.bf16(t) for t in tensors])))]
        else:
            parts = [source.codes(t) for t in tensors]
        codes, scales, signs = zip(*parts)
        if any((s is None) != (signs[0] is None) or s is not None and not np.array_equal(s, signs[0]) for s in signs):
            raise ValueError(f"the matrices {', '.join(tensors)} share an input but not a basis")
        codes = np.concatenate(codes)
        narrow = (tiles.sq4 if tiles else _sq4_fragments)(codes)
        packed = [(name, (tiles.int8 if tiles else _int8_fragments)(codes))] if narrow is None else [(name, narrow[0]), (name + "_states", narrow[1])]
        packed.append((name + "_scale", np.concatenate(scales).astype(np.float32)))
        return packed if signs[0] is None else [*packed, (name + "_signs", np.asarray(signs[0], np.int8))]

    layers = [f"layers.{i}." for i in range(NL)]
    matrices = [("fc", "fc.weight"), ("gate", SELECTOR + "hidden_projection.weight"),
                ("context_kv", *(p + f"self_attn.{kind}_proj.weight" for p in layers for kind in "kv"))]
    exact, books = {"hidden_norm": "hidden_norm.weight", "final_norm": "norm.weight"}, dict(zip(("predecessor", "successor"), CODEBOOKS))
    coded = tiles is not None and _coded_books(source)
    if not coded:
        exact.update(books)
    for i, p in enumerate(layers):
        matrices += [(f"{i}.attention_dyn", p + "attention_conv.kernel_projection.weight"),
                     (f"{i}.mlp_dyn", p + "mlp_conv.kernel_projection.weight"),
                     (f"{i}.qkv", *(p + f"self_attn.{kind}_proj.weight" for kind in "qkv")),
                     (f"{i}.out", p + "self_attn.o_proj.weight"),
                     (f"{i}.gate_up", p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"), (f"{i}.down", p + "mlp.down_proj.weight")]
        exact.update({f"{i}.input_norm": p + "input_layernorm.weight", f"{i}.post_norm": p + "post_attention_layernorm.weight",
                      f"{i}.q_norm": p + "self_attn.q_norm.weight", f"{i}.k_norm": p + "self_attn.k_norm.weight",
                      f"{i}.attention_base": p + "attention_conv.base_kernel", f"{i}.mlp_base": p + "mlp_conv.base_kernel"})
    with ThreadPoolExecutor(4) as pool:
        parts = [part for packed in pool.map(lambda names: matrix(*names), matrices) for part in packed]
    parts += [("mask_row", np.asarray(mask_row, np.uint16)), *((name, source.bf16(tensor)) for name, tensor in exact.items())]
    for name, tensor in books.items() if coded else ():
        codes, scales, _ = source.codes(tensor)
        parts += [(name, codes), (name + "_scale", scales.astype(np.float32))]
    offsets, size = {}, 0
    for name, array in parts:
        offsets[name] = size
        size = (size + array.nbytes + 255) // 256 * 256
    weights = np.zeros(size, np.uint8)
    for name, array in parts:
        weights[offsets[name]:offsets[name] + array.nbytes] = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    return weights, offsets


# Device bytes of one sequence (block_drafter.cu, Impl::layout), most of them its KV ring of 4,096 positions, with its share of the
# scratch in which up to eight sequences draft together.
SEQUENCE_BYTES = 40 << 20
# The feature rows of one sequence that a target on the same card keeps for the drafter (Program::kTapRingBytes).
RING_BYTES = 5 * 4096 * 2048 * 2

SPARE_ROWS = 1.0        # a pass that is queued before its window is known: so many rows beyond what the last windows took


@lru_cache(maxsize=8)
def block_drafter_bytes(path, sequences, container=None, chained=False):
    """Device memory of a drafter file for this many sequences, from its header: every matrix keeps the size it has in the
    file, and what `pack_weights` loads exactly is BF16 whatever the file stores. The chained drafter keeps coded codebooks too."""
    if container:
        from .hip_container_drafter import device_bytes
        return device_bytes(container) + sequences * SEQUENCE_BYTES
    source = open_drafter(path)
    codebooks = [source.banks[name] for name in CODEBOOKS if name in source.banks]
    exact = sum(2 * prod(bank.shape) - sum(plane.nbytes for plane in bank.fields.values()) for bank in codebooks)
    if chained and _coded_books(source):
        exact = sum(2 * bank.shape[0] for bank in codebooks)            # the row scales, FP32 on the device
    exact += DraftHead.tokens * (512 + 4 + 4) + 1024                    # the base vocabulary's proxy: two bits a column, a gain, a token
    return Path(path).stat().st_size + exact + sequences * SEQUENCE_BYTES


class HostRows:
    """The target's token embedding rows and proposal order, read from its file: what a drafter takes from the host."""

    def __init__(self, path):
        from shifter.weights.adapters.ggml_qwen4 import reader_for

        self._reader = reader_for(path)
        self.config = self._reader.config
        with open(path, "rb") as file:
            self._backing = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        self.host_inputs = HostInputs(self._reader, self._backing)
        self.device = None            # nothing is loaded on a GPU
        self.weights = self

    def host_vector(self, name, dtype):
        (offset, count, stride), = self._reader.banks[name]["fields"]["weight"]["segments"]
        return np.frombuffer(self._backing, dtype, count * stride // np.dtype(dtype).itemsize, offset).copy()

    def close(self):
        """The file stays mapped while someone holds one of its rows."""


class _Slot:
    """One sequence of a `CudaBlockDrafter`. `ring` is its own feature ring, or None when the target's is read in place."""

    def __init__(self, index, ring):
        self.index, self.ring = index, ring
        self.usual = None               # rows its cuts have asked for lately, whatever the pass had room for
        self.cut = 0                    # proposals the card kept in the window of the last block it queued itself; 0: the host decides
        self.wanted = 0                 # the rows of that window that would have paid
        self.tree = None                # that window where it is a draft tree: its parents (proposals.Window) and the tokens behind the pending one

    def close(self):
        self.ring = None


class CudaBlockDrafter:
    """The native drafter of all sequences of one CUDA program."""

    def __init__(self, program, slots, path, rows, mask_row, head_rows=HEAD_ROWS, recorded=True, runtime_q8=False,
                 budget=None, options=None):
        vocabulary = rows.config["vocab_size"]
        source = open_drafter(path)
        plan = DraftHead.resolve(head_rows, vocabulary)
        if not plan.tokens and not (options or {}).get("chained"):
            raise ValueError("this drafter's head needs a base vocabulary")
        ids = base_vocabulary(rows, vocabulary, plan.tokens) if plan.tokens else np.arange(vocabulary, dtype=np.int32)
        self.static = np.zeros(vocabulary, bool)
        self.static[ids] = True
        # What a native drafter may choose beside its weights.
        # `causal`: the block's mask as the checkpoint was trained. The CUDA drafter takes it by default; HIP's recorded drafter
        # keeps attending to the whole block.
        options = dict(options or {})
        container = options.pop("container", None)
        if container:
            options.update(chained=1, grouped=1)
        options.setdefault("causal", bool(options.get("chained") or getattr(program, "drafter_causal_default", False))
                           and source.metadata.get("dflash.attention.causal", True))
        tiles = None
        if options.get("chained"):
            from . import hip_drafter_tiles as tiles
        if container:
            from . import hip_container_drafter
            weights, offsets = hip_container_drafter.pack_weights(container, mask_row)
        else:
            weights, offsets = pack_weights(source, mask_row, runtime_q8, tiles)
        offsets.update({f"option.{name}": int(value) for name, value in options.items()})
        self.native = program.create_block_drafter(weights, offsets, ids.tolist(), recorded, budget)
        try:
            self.slots = [_Slot(slot, None if recorded else self._ring(slot)) for slot in range(slots)]
        except BaseException:
            self.native = None              # its memory must not live as long as the error's traceback
            raise
        coded = {name.removesuffix("_scale") + "_states" in offsets for name in offsets if name.endswith("_scale")}
        weights = "INT8 converted at load" if runtime_q8 else " and ".join(
            kind for packed, kind in ((True, "SQ4"), (False, "INT8")) if packed in coded) + " codes of the file" if coded else "BF16"
        if container:
            weights = "INT8 with a scale for every 128 columns, of the container"
        # The chained drafter's products of coded matrices: one activation scale a row, sums in INT32.
        self.record = {"api": "cuda", "checkpoint": source.codec, "weights": weights,
                       "activations": "INT8" if options.get("chained") and coded else "BF16",
                       "features": "the target's, in place" if recorded else "copied", "device_bytes": self.native.device_bytes,
                       **describe(plan, output_head_bits(rows.config))}

    def _ring(self, slot):
        rows = 4096 * 5
        address = self.native.own_features(slot)
        return np.ctypeslib.as_array((ctypes.c_uint16 * (rows * 2048)).from_address(address)).reshape(5, 4096, 2048)

    def catch_up(self, hist_values, first):
        self.catch_up_many(self.slots[:1], [hist_values], [first])

    def cycle(self, hist, first, anchor, packed_row, presence=0.0, frequency=0.0, new_ids=(), tail=None):
        """`cycle_many` for the only sequence."""
        return self.cycle_many(self.slots[:1], [(hist, first, anchor, packed_row)], [tail])[0]

    def catch_up_many(self, states, hist_lists, firsts):
        for state, hist, first in zip(states, hist_lists, firsts, strict=True):
            if hist:
                self.native.catch_up(state.index, list(hist), int(first))

    def cycle_many(self, states, args, tails):
        """args[k] = (hist, first, anchor, packed_row, ...): [(proposals[7], share[7], lead[7])]. Repetition penalties are the
        verifier's, which applies them to every row it accepts from: a proposal that ignores them costs acceptance only."""
        words = self.native.cycle(self._drafts(states, args), [a[3] for a in args], tails)
        for state, own in zip(states, words, strict=True):
            self._own_window(state, own)
        return self.results(words)

    def _own_window(self, state, words):
        """The window that the card made of its block, where the block's words tell one."""
        state.cut = int(words[7]) if hasattr(self.native, "set_cut") else 0
        state.wanted, state.tree = 1 + state.cut, None
        if state.cut and len(words) > 24 and words[23]:
            state.wanted = int(words[23])
            if words[24]:
                state.tree = parents(int(words[24]), 1 + state.cut), [int(token) for token in words[25:25 + state.cut]]

    def grown(self, state, temperature):
        """The record of the tree that a sequence's last draft allows (native_tree.GrownTree)."""
        return self.native.grown(state.index, temperature)

    def launch_many(self, states, args, tails):
        """`cycle_many` without waiting: `take` collects each state's result."""
        self.native.launch(self._drafts(states, args), [a[3] for a in args], tails)

    def take(self, state):
        """[(proposals[7], share[7], lead[7])] of the draft `launch_many` queued for this state."""
        words = self.native.take(state.index).reshape(1, -1)
        self._own_window(state, words[0])
        return self.results(words)

    @property
    def launches(self):
        """Whether the module can queue a draft on its own (`launch_many`); the HIP one queues them behind a window only."""
        return hasattr(self.native, "launch")

    def set_tail(self, state, tail):
        """The proposal tail of the state's next queued draft. Without it that draft keeps the tail before: acceptance only."""
        if hasattr(self.native, "set_tail"):
            self.native.set_tail(state.index, tail)

    @staticmethod
    def _drafts(states, args):
        return [(state.index, int(a[0]), int(a[1]), int(a[2])) for state, a in zip(states, args, strict=True)]

    @staticmethod
    def results(words):
        values = words.view(np.float32)
        return [(ids[:7].tolist(), row[8:15].tolist(), row[16:23].tolist()) for ids, row in zip(words, values)]

    def close(self):
        self.native = None
        self.slots = []


class CudaDflash2Drafter(StagedDflash2Drafter):
    """The drafter of a CUDA program's sequences. `features`: a collector to copy committed rows from, or None when the
    program computes and records every feature itself."""

    concurrent = False               # shares the program's device

    def __init__(self, program, slots, features, model, depth, draft_model, tuning=None, head_rows=None, lock=None, runtime_q8=False,
                 reservation=None, options=None, round_ms=None):
        """``reservation`` (runtime/budgets.py) holds its device memory, and is closed with it; None charges the program's budget.
        ``round_ms``: as in StagedDflash2Drafter."""
        options = dict(options or {})
        if (tuning or Tuning()).tree:
            options.setdefault("table", round(1000 * (tuning or Tuning()).grown_at))    # the card also leaves the table of a draft tree, or the tree grown at this temperature (thousandths)
        self.program, self.runtime_q8, self.reservation, self.options = program, runtime_q8, reservation, options
        self.next_rows = 0              # of the pass queued by plan_next; 0: none
        self.planned = None             # the sequence whose windows the card cuts, once it does
        self.begun = {}                 # slot: (history, token, count) of the round given to the program ahead (begin_round)
        super().__init__(features, model, None, slots, depth, draft_model, tuning, head_rows, lock, round_ms=round_ms)
        if features is None:
            self.verifier = program         # else the stages (StagedVerification)

    def _load(self, model, device_uuid, slots, draft_model, head_rows, ledger, vendor):
        rows = HostRows(model)
        self.target = SimpleNamespace(weights=rows)
        self.drafter = CudaBlockDrafter(self.program, slots, draft_model, rows, self._embedding_row(self.target, MASK_TOKEN),
                                        HEAD_ROWS if head_rows is None else head_rows, self.features is None, self.runtime_q8,
                                        self.reservation and self.reservation.budget, self.options)
        self.record = self.drafter.record
        self.sequences = self._seats(self.drafter.slots)

    def draft_window(self, slots, pending, count):
        """`draft_batch` for a greedy round, which may also verify a draft tree (`tree`)."""
        self._rows = 1 + min(count, 7) if len(slots) == 1 else 0
        try:
            return self.draft_batch(slots, pending, count)
        finally:
            self._rows = 0

    def draft_batch(self, slots, pending, count, overlapped=False):
        self._grown, self._most = None, count
        drafts = super().draft_batch(slots, pending, count, overlapped)
        if self._rows and self._grown and len(drafts[0]) == len(self._grown[1]):       # the card's own window, whose pass is on its way
            self.statistics["tree_rounds"] += 1
            return [Draft(self._grown[1], self._grown[0])]
        return drafts

    def _offered(self, sequence, proposals, share):
        """The card has cut the window of a block it queued itself (RoundRecord::live), and the pass behind it verifies those rows: a line of that width
        here, for which `draft_batch` puts the card's own window. Unless the round has room for fewer: then the strategy makes a smaller one."""
        state = sequence.state
        if not state.cut or state.cut > self._most:
            state.cut = 0
            return super()._offered(sequence, proposals, share)
        state.usual = state.wanted if state.usual is None else 0.7 * state.usual + 0.3 * state.wanted
        width = min(state.cut, max(1, self.next_rows - 1) if self.next_rows else 7)
        return Offer(proposals, share, None if self._rows else super()._offered(sequence, proposals, share).branches, width)

    def _grown_record(self, sequence):
        return self.drafter.grown(sequence.state, self.tuning.tree_temperature)

    def plan_next(self):
        """Rows of the window behind the one about to be verified (Scheduler::promote_next); 0: the fixed window's. The card cuts that window
        when it knows it, but a pass issued narrower is cheaper than one with rows left out."""
        if self.planned is None:
            return 0
        if self.tuning.fixed_rows:
            self.next_rows = self.tuning.fixed_rows
            return self.next_rows
        usual = self.planned.usual
        self.next_rows = 8 if usual is None else max(3, min(8, int(usual + SPARE_ROWS + 0.5)))
        return self.next_rows

    # ---- the draft queued while the target commits ----

    def launch_ahead(self, slot, token):
        """Queue the draft after the pending `token` now, while the target commits the window it followed; the next
        `draft_batch` for that token takes it. The history must already hold the committed window."""
        sequence = self.sequences[slot]
        if self._is_queued(sequence, len(sequence.history), int(token)):
            sequence.ctx_end = len(sequence.history)        # the card queued it behind the window
            return
        if not self.drafter.launches:
            return
        sequence, hist, ends, args, tail = self._prepare(slot, int(token))
        self.drafter.catch_up_many([sequence.state], [ends], [sequence.first])
        self.drafter.launch_many([sequence.state], [args], [tail])
        sequence.ctx_end = hist
        sequence.launched = (hist, sequence.first, int(token))

    # ---- the block queued behind a window (hip_native/execution/round.cpp) ----

    @property
    def follows(self):
        """Whether the card can draft from its own acceptance, before the host has read the window's tokens."""
        return self.features is None and getattr(self.drafter.native, "follows", False)

    def _is_queued(self, sequence, hist, token):
        """The queued block follows the text as the runtime committed it."""
        return getattr(sequence, "ahead", None) == (hist, token)

    def _tell_rule(self, slot, sequence):
        """Where the card can choose a window's rows: the rule and the costs by which it does, those that the host would use."""
        worth = sequence.policy.row_worth(self.depth) if hasattr(self.drafter.native, "set_cut") else None
        if worth is None:
            return False
        self.drafter.native.set_cut(slot, worth, sequence.policy.trust())
        if sequence.policy.branches:
            self.drafter.native.set_tree(slot, self.depth, self.tuning.tree_temperature, worth)
        return True

    def before_window(self, slot, token):
        """The arguments with which a window may queue the next block: the native drafter and the first position with features.
        None where the drafter's context does not reach the window, as after rounds that did not draft."""
        sequence = self.sequences[slot]
        hist = len(sequence.history)
        if self._is_queued(sequence, hist, token):
            sequence.ctx_end = hist             # its context pass ran, even if the block was not used
        sequence.ahead = None
        if dev_switches.value("DFLASH2_FOLLOW") == "0":
            return None
        if self._tell_rule(slot, sequence):
            self.planned = sequence.state
        return (self.drafter.native, sequence.first) if sequence.ctx_end == hist else None

    def drafted_round(self, program, slot, token, count):
        """The round of one sequence whose block is queued behind its last window, as one call of the program: (drafts, winners), or
        None where the host has to decide something. The window goes to the card as soon as the block is there; the host's records
        of the block follow while the card verifies."""
        sequence = self.sequences[slot]
        hist = len(sequence.history)
        if (begun := self.begun.pop(slot, None)) is not None:
            if begun != (hist, token, count):
                raise RuntimeError("another DFlash2 round was begun for this sequence")
            words, best, drafts, rows, line, aside = program.finish_drafted()
        elif (round_ := self._drafted_arguments(program, slot, token, count)) is not None:
            words, best, drafts, rows, line, aside = program.verify_drafted(*round_)
        else:
            return None
        (proposals, share, _), = self.drafter.results(words)
        sequence.policy.open_block(hist, proposals[:count], share[:count])
        self.statistics["draft_calls"] += 1
        self.statistics["drafted"] += rows - 1
        self.statistics["tree_rounds"] += rows > line
        self._count_tree(rows, line, aside)
        # The likeliest path, or the accepted one where that leaves it: either way a chain, accepted from its front.
        self.queued(slot, [token, *drafts], best)
        return drafts, best

    def _count_tree(self, rows, line, aside):
        self.last_window = rows, line, aside
        if rows > line:
            for name, value in (("tree_rows", rows), ("side_rows", rows - line), ("side_rounds", aside > 0),
                                ("side_tokens", aside), ("behind_side", aside > 1)):
                self.statistics[name] = self.statistics.get(name, 0) + int(value)

    def chain_of(self, tree, tokens, winners):
        """A verified draft tree as the chain that the round goes on with: the likeliest path, or the accepted one where that leaves it. Returns its
        tokens and the target's choice behind each."""
        rows = len(winners)
        window = Window(tuple(tokens[:rows]), tuple(tree))
        path, line = window.accepted(winners), window.line
        chain = path if path[-1] >= line else range(line)
        self._count_tree(rows, line, sum(row >= line for row in path))
        return [window.tokens[row] for row in chain], tuple(winners[row] for row in chain)

    _rows = 0               # most rows of the window being drafted, where it may be a draft tree
    _grown = None           # that window as the card made it: its rows' parents and the tokens behind the pending one
    _most = 0               # most guesses of the round being drafted

    def begin_round(self, program, slot, token, count):
        """Give `drafted_round` with these arguments to the program's own thread now. False where it has to wait for that call."""
        if self.begun or not hasattr(program, "begin_drafted") or dev_switches.value("ROUND_BEGIN") == "0":
            return False
        round_ = self._drafted_arguments(program, slot, token, count)
        if round_ is None:
            return False
        program.begin_drafted(*round_)
        self.begun[slot] = (len(self.sequences[slot].history), token, count)
        return True

    def _drafted_arguments(self, program, slot, token, count):
        """What the program needs for a round behind a queued block, which this takes; None where the host has to decide something."""
        sequence = self.sequences[slot]
        hist = len(sequence.history)
        if (self.lock is not None or not hasattr(program, "verify_drafted") or
                not self._is_queued(sequence, hist, token) or dev_switches.value("DFLASH2_FOLLOW") == "0"):
            return None
        worth = sequence.policy.row_worth(min(count, 7))
        if worth is None:
            return None
        _, _, ends, _, tail = self._prepare(slot, token)
        if ends or not self._is_queued(sequence, hist, token):
            raise RuntimeError("the queued DFlash2 block does not follow the committed text")
        sequence.ahead = None
        sequence.ctx_end = hist
        return slot, token, self.drafter.native, sequence.state.index, worth, sequence.policy.trust(), tail, self.depth if sequence.policy.branches else 0, self.tuning.tree_temperature, sequence.first

    def abandon(self, slot):
        """The sequence's begun round is given up; the program has closed its window. What failed in that round is raised here."""
        if self.begun.pop(slot, None) is not None:
            self.program.abandon_drafted()

    def queued(self, slot, window, winners):
        """The card's acceptance of the window, as the host works it out: what the queued block follows."""
        accepted = 0
        while accepted + 1 < len(window) and window[accepted + 1] == winners[accepted]:
            accepted += 1
        sequence = self.sequences[slot]
        sequence.ahead = (len(sequence.history) + accepted + 1, int(winners[accepted]))

    def extend(self, slot, tokens, start):
        self.sequences[slot].ahead = self.sequences[slot].launched = None
        super().extend(slot, tokens, start)

    def reset(self, slot):
        self.sequences[slot].ahead = self.sequences[slot].launched = None
        self.sequences[slot].state.usual = None         # the next request has its own widths
        super().reset(slot)

    def _run(self, states, ends, firsts, args, tails):
        for state in states:
            state.cut, state.tree = 0, None
        if len(states) == 1:
            sequence = next(s for s in self.sequences if s.state is states[0])
            hist, first, token = args[0][:3]
            if sequence.launched == (hist, first, token):
                sequence.launched = None
                return self.drafter.take(states[0])
            if self._is_queued(sequence, hist, token) and not first and not ends[0]:
                sequence.ahead = None
                results = self.drafter.take(states[0])
                self._grown = states[0].tree
                if tails[0] is not None:        # the queued draft ran with the tail before: the next one takes this
                    self.drafter.set_tail(states[0], tails[0])
                return results
            if self._rows and hasattr(self.program, "limit_tree") and self._tell_rule(sequence.state.index, sequence):
                # No block is queued: this one makes its window like those that are, and the host starts the pass.
                self.program.limit_tree(self.drafter.native, sequence.state.index, self._rows)
                self.next_rows = 0
                results = super()._run(states, ends, firsts, args, tails)
                self._grown = states[0].tree
                return results
        results = super()._run(states, ends, firsts, args, tails)
        for state in states:
            state.cut = 0               # the host decides
        return results

    def _sync(self, slot, sequence, hist):
        if self.features is None:
            sequence.synced = hist
        else:
            super()._sync(slot, sequence, hist)

    def _store(self, state, tap, first, rows):
        state.ring[tap, first:first + len(rows)] = rows

    def close(self):
        super().close()
        if self.reservation is not None:
            self.reservation.close()
        self.program = None
