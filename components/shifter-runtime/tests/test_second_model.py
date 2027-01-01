"""A second, synthetic model ("Tide") on the shared engine, unlike Qwen4 and unlike the synthetic models of the other tests
(written by the independent reviewer of Review 012).

Hidden 20, two streams (40 elements cross a boundary), vocabulary 80, nine layers, recurrent layers and KV layers with a window, experts in two
banks (3 of 24 and 2 of 7), and drafters of its own: a line drafter five deep and a tree drafter four deep. Everything it writes is
model code: arithmetic, state, sizes, the program of each engine and the drafter. Profile, placement, budgets, transfers, scheduling, windows,
acceptance, commit, rollback, cancellation and release are the shared ones, with all three engine adapters (NativeKernel for CUDA and HIP,
SyclKernel for SYCL) and the real BudgetEngine. No GPU, no compiled module.
"""
import ctypes
import gc
import threading
import time
import zlib
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.configuration import Profile
from shifter.processing import resolve_generation
from shifter.recipes import native_tree
from shifter.recipes.contracts import Artifact, RecipeContext, RecipePlan
from shifter.recipes.drafting import DrafterDeclaration, DrafterNeeds, DraftRequest, RoundCost
from shifter.recipes.features import FeatureSpec
from shifter.recipes.proposals import CandidateDrafter, Candidates, Draft, Offer, ProposalStrategy, ProposalTuning, SharedWidth, WindowRequest
from shifter.recipes.resolution import resolve_recipe
from shifter.recipes.split import kernels, prepare, stages
from shifter.recipes.split.model import Drafting, EngineRounds, SplitGeometry, SplitModel
from shifter.recipes.split.recipe import LayerSplitRecipe
from shifter.recipes.types.memory.planner import (Backing, Bytes, CapacityError, MovableResource, PlacementOption,
                                                  ResourceDeclaration)
from shifter.runtime import ContinuousBatchScheduler, ModelDeployment
from shifter.runtime.requests import RequestStatus, Terminal, Token

HIDDEN, STREAMS, VOCAB, LAYERS, REACH = 20, 2, 80, 9, 6
ELEMENTS = HIDDEN * STREAMS
KV, DENSE = {2, 5, 7}, {0, 8}
BANKS = ((24, 3), (7, 2))                       # experts and active ones of each bank
TAPS = FeatureSpec(layers=(1, 4, 7), representation="block-input", elements=HIDDEN, history=60)
MIB, GIB = 1 << 20, 1 << 30
FIXED, EXPERTS, SLOT = 200 * MIB, 500 * MIB, 8 * MIB       # what a layer, its experts and a layer's state for one sequence count
WAIT = 20


# ---- the model's arithmetic ----------------------------------------------------------------------------------------------

def bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) & 0xffff0000).view(np.float32)


def bits(x):
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def floats(x):
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32)


@lru_cache(None)
def matrix(*key):
    return np.random.default_rng(zlib.crc32(repr(key).encode())).normal(size=key[-2:]).astype(np.float32)


def embedded(token):
    return bf16(matrix("embedding", int(token), STREAMS, HIDDEN))


def fresh(layer):
    return () if layer in KV else np.zeros(HIDDEN, np.float32)


def layer_row(layer, at, streams, state):
    """One row through one layer: (streams, the layer's state behind it). States are never changed in place."""
    x = streams.mean(0)
    if layer in KV:
        assert len(state) == at, f"layer {layer} holds {len(state)} rows at position {at}"
        state = (*state, x)
        near = np.stack(state[-REACH:])
        weights = np.exp(near @ x / HIDDEN)
        mixed = weights @ near / weights.sum() + 0.01 * (at % 13)
    else:
        state = bf16(0.6 * state + np.tanh(x @ matrix("recurrent", layer, HIDDEN, HIDDEN) / 4))
        mixed = state
    streams = streams + np.outer([1, .5], np.tanh(mixed))
    x = streams.mean(0)
    if layer in DENSE:
        out = np.tanh(x @ matrix("dense", layer, HIDDEN, HIDDEN) / 4)
    else:
        out = np.zeros(HIDDEN, np.float32)
        for bank, (count, active) in enumerate(BANKS):
            for expert in np.argsort(-(x @ matrix("route", layer, bank, HIDDEN, count)), kind="stable")[:active]:
                out = out + np.tanh(x @ matrix("expert", layer, bank, int(expert), HIDDEN, HIDDEN) / 4) / active
    return bf16(0.7 * streams + np.outer([.5, 1], out)), state


def scores_of(streams):
    return bf16(streams.mean(0) @ matrix("head", HIDDEN, VOCAB))


def plain(tokens):
    """Scores and block inputs of a text, by a loop that shares nothing with the engine."""
    states, scores, inputs = [fresh(layer) for layer in range(LAYERS)], [], []
    for at, token in enumerate(tokens):
        streams, row = embedded(token), []
        for layer in range(LAYERS):
            row.append(bits(streams.mean(0)))
            streams, states[layer] = layer_row(layer, at, streams, states[layer])
        scores.append(scores_of(streams))
        inputs.append(np.stack(row))
    return np.stack(scores), np.stack(inputs)


@lru_cache(None)
def answer(prompt, count=40):
    states, text = [fresh(layer) for layer in range(LAYERS)], list(prompt)
    for at in range(len(prompt) + count - 1):
        streams = embedded(text[at])
        for layer in range(LAYERS):
            streams, states[layer] = layer_row(layer, at, streams, states[layer])
        if at + 1 >= len(text):
            text.append(int(scores_of(streams).argmax()))
    return tuple(text[len(prompt):])


PROMPTS = [tuple((11 * i + 7 * j + j * j) % VOCAB for j in range(6 + 9 * i)) for i in range(6)]


# ---- state and windows of a range of layers: what both programs share ----------------------------------------------------

class Body:
    def __init__(self, layers, slots):
        self.layers, self.slots = range(layers[0], layers[-1] + 1), slots
        self.first, self.stop, self.last = self.layers[0], self.layers[-1] + 1, self.layers[-1] + 1 == LAYERS
        self.state, self.open, self.taps, self.rings = [None] * slots, {}, (), None
        self.dirty, self.refused = [False] * slots, None
        for slot in range(slots):
            self.wipe(slot)

    def wipe(self, slot):
        self.state[slot] = {layer: fresh(layer) for layer in self.layers}
        self.open.pop(slot, None)

    def tap(self, layers):
        self.taps, self.rings = list(layers), np.zeros((self.slots, len(layers), 4096, HIDDEN), np.uint16)

    def _row(self, slot, state, at, place, streams):
        state = dict(state)
        for layer in self.layers:
            if layer in self.taps:
                self.rings[slot, self.taps.index(layer), place % 4096] = bits(streams.mean(0))
            streams, state[layer] = layer_row(layer, at, streams, state[layer])
        return state, streams

    def steps(self, work, rows):
        """``work``: (slot, token, position). ``rows``: streams of every row, None on the first stage."""
        out = []
        for i, (slot, token, at) in enumerate(work):
            assert slot not in self.open, "an ordinary step while a window is open"
            self.state[slot], streams = self._row(slot, self.state[slot], at, at, embedded(token) if rows is None else rows[i])
            out.append(streams)
        return np.stack(out)

    def windows(self, slots, windows, starts, parents, rows):
        out, width = [], len(windows[0])
        for i, (slot, window, start) in enumerate(zip(slots, windows, starts, strict=True)):
            assert slot not in self.open, "two open windows of one sequence"
            tree = (parents[i] if parents else ()) or tuple(range(-1, width - 1))
            behind, depth = [], []
            for row, token in enumerate(window):
                before = self.state[slot] if not row else behind[tree[row]]
                depth.append(0 if not row else depth[tree[row]] + 1)
                state, streams = self._row(slot, before, start + depth[row], start + row, embedded(token) if rows is None else rows[i * width + row])
                behind.append(state)
                out.append(streams)
            self.open[slot] = start, behind
        return np.stack(out)

    def keep(self, slot, count, path=()):
        start, behind = self.open.pop(slot)
        path = list(path or range(count))
        assert len(path) == count
        if count:
            self.state[slot] = behind[path[-1]]
        if self.rings is not None:
            held = self.rings[slot][:, [(start + row) % 4096 for row in path]].copy()
            self.rings[slot][:, [(start + n) % 4096 for n in range(count)]] = held
        return start + count


# ---- the simulated machine: ledgers that refuse, and the program of each engine -------------------------------------------

class HostLedger:
    """The surface of the native ledger that the shared Python code uses."""

    made = []

    def __init__(self, limit, parent=None):
        self.limit, self.parent, self.used, self.peak = limit, parent, 0, 0
        HostLedger.made.append(self)

    def subgrant(self, limit):
        return HostLedger(min(limit, self.limit), self)

    def allocate(self, size):
        if self.used + size > self.limit:
            raise CapacityError(f"{size} bytes exceed the grant of {self.limit}")
        parent = self.parent.allocate(size) if self.parent is not None else None
        self.used += size
        self.peak = max(self.peak, self.used)
        done = []

        def free():
            if not done:
                done.append(1)
                self.used -= size
                if parent is not None:
                    parent.free()
        return SimpleNamespace(free=free)


class Budget:
    overhead = host_used = 0

    def __init__(self, device_limit, host_limit, host_offload, file_offload, device_ledger, host_ledger):
        self.device_limit = self.device_target = device_limit
        self.host_limit, self.host_offload, self.file_offload = host_limit, host_offload, file_offload
        self.device_ledger, self.host_ledger, self.device_used, self.device_peak = device_ledger, host_ledger, 0, 0
        device_ledger.budgets.append(self)

    def take(self, size):
        if self.device_used + size > self.device_limit:
            raise CapacityError(f"{size >> 20} MiB exceed the {self.device_limit - self.device_used >> 20} MiB left")
        self.device_used += size
        self.device_peak = max(self.device_peak, self.device_used)

    def extend(self, size):
        self.device_limit += size
        self.device_ledger.ceiling += size

    reserve = extend

    usage = lambda self: {"device": self.device_used, "host": 0, "overhead": 0}         # noqa: E731
    device_available = lambda self: self.device_limit - self.device_used                # noqa: E731
    host_available = lambda self: self.host_limit                                       # noqa: E731
    begin_preparation = end_preparation = lambda self: None                             # noqa: E731


class DeviceLedger:
    def __init__(self, ordinal, ceiling):
        self.ceiling, self.budgets = ceiling, []


CARDS = {name: (engine, f"{n:032x}") for n, (name, engine) in enumerate((("c", "cuda"), ("d", "cuda"), ("h", "hip"), ("s", "sycl"), ("t", "sycl")), 1)}
ROOM = 24 * GIB


def uuids(engine):
    return tuple(uuid for kind, uuid in CARDS.values() if kind == engine)


NATIVE = SimpleNamespace(HostLedger=HostLedger, DeviceLedger=DeviceLedger, MemoryBudget=Budget, device_memory=lambda _: {"free": ROOM, "total": ROOM},
                         device_memory_room=lambda _: ROOM, rows_to_bf16=lambda rows, out: np.copyto(out, bits(rows)))


def resident_bytes(layers, slots):
    return sum(FIXED + (0 if layer in DENSE else EXPERTS) + slots * SLOT for layer in layers)


class ScoreRows:
    """BF16 score rows "on the device": an address for the engine, rows for the sampler."""

    def __init__(self, raw, shape=None):
        self.raw, self.shape = raw, shape

    def data_ptr(self):
        return self.raw.ctypes.data

    def view(self, *shape):
        return ScoreRows(self.raw, shape)

    prefix = view

    def __getitem__(self, i):
        return floats(self.raw[i]) if self.shape is None else floats(self.raw[i * self.shape[1]:(i + 1) * self.shape[1]])


class NativeProgram(Body):
    """A program by the contract in split/programs.py (NativeStageProgram)."""

    experts_tiered = kv_streamed = False
    vocabulary, takes_trees, deepest = VOCAB, True, -1

    def __init__(self, layers, slots, budget):
        super().__init__(layers, slots)
        self.sequences, self._allocation_budget, self.view, self.entering = slots, budget, None, None
        budget.take(resident_bytes(self.layers, slots))
        self.at, self.adopted, self.passes = [0] * slots, None, []

    def reset(self, slot):
        self.wipe(slot)
        self.at[slot] = 0

    # rows between stages
    def _allocate_stage_rows(self, size):
        return np.zeros(size // 2, np.uint16)

    def _set_stage_rows(self, rows):
        self.view = rows

    def _stage_row_view(self, rows):
        return rows

    def _set_layer_split(self, first):
        assert first == self.first and self.last

    def _set_layer_split_input(self, rows):
        self.entering = np.array(rows)

    def _entered(self, count):
        if self.first == 0:
            return None
        rows, self.entering = self.view if self.entering is None else self.entering, None
        return floats(rows[:count * ELEMENTS]).reshape(count, STREAMS, HIDDEN)

    def _left(self, streams):
        if not self.last:
            self.view[:len(streams) * ELEMENTS] = bits(streams).ravel()
        return streams

    def _ordinary(self, slots, ids):
        work = []
        for slot, token in zip(slots, ids):
            work.append((slot, token, self.at[slot]))
            self.at[slot] += 1
        return self._left(self.steps(work, self._entered(len(work))))

    def execute_staged(self, ids, start, outputs, first, stop, _, __, slot):
        assert (first, stop, start) == (self.first, self.stop, self.at[slot])
        out = self._ordinary([slot] * len(ids), ids)
        return np.stack([scores_of(out[i]) for i in outputs]) if outputs else None

    def execute_stage_batch(self, slots, ids, first, stop):
        self._ordinary(slots, ids)

    def execute(self, ids, start, outputs, slot=0):
        assert start == self.at[slot]
        out = self._ordinary([slot], ids)
        return np.stack([scores_of(out[i]) for i in outputs]) if outputs else np.empty((0, VOCAB), np.float32)

    def execute_argmax(self, ids, start, _, __):
        return int(self.execute(ids, start, [0])[0].argmax())

    def execute_decode_batch_argmax(self, slots, ids):
        return [int(scores_of(row).argmax()) for row in self._ordinary(slots, ids)]

    def execute_decode_batch(self, slots, ids, address):
        self._write(self._ordinary(slots, ids), address)

    def _write(self, out, address):
        rows = np.ascontiguousarray(np.stack([bits(scores_of(row)) for row in out]))
        ctypes.memmove(address, rows.ctypes.data, rows.nbytes)

    # windows
    def tree_side_depth(self, start, rows, longest):
        return self.deepest

    def tree_refusal(self):
        return ""

    def adopt_proposals(self, slots, tokens, width):
        self.adopted = tuple(slots), tuple(tokens), width

    def _window(self, slots, tokens, width, trees):
        assert self.adopted == (tuple(slots), tuple(tokens), width)
        self.passes.append((len(slots), width, bool(trees and any(trees))))
        shapes = [native_tree.parents(word, width) for word in trees] if trees else None
        return self._left(self.windows(slots, [tokens[i * width:(i + 1) * width] for i in range(len(slots))], [self.at[slot] for slot in slots],
                                       shapes, self._entered(len(tokens))))

    def verify_stage_batch(self, slots, tokens, width, first, stop, trees=None):
        self._window(slots, tokens, width, trees)

    def verify_batch(self, slots, windows, address, trees=None):
        self._write(self._window(slots, [token for window in windows for token in window], len(windows[0]), trees), address)

    def verify_greedy(self, slots, tokens, width, trees=None):
        return [int(scores_of(row).argmax()) for row in self._window(slots, tokens, width, trees)]

    def verify(self, slot, window, address=None):
        out = self._window([slot], window, len(window), None)
        if address is None:
            return np.stack([scores_of(row) for row in out]), None
        self._write(out, address)

    def commit_batch(self, slots, counts, paths=None):
        for slot, count, path in zip(slots, counts, paths or [()] * len(slots), strict=True):
            self.at[slot] = self.keep(slot, count, path or ())

    def commit(self, slot, count):
        self.commit_batch([slot], [count])

    def record_features(self, layers):
        self.tap(layers)
        return self.rings.ctypes.data


class SyclDevice:
    def write_rows(self, buffer, row):
        buffer[:len(row)] = row

    def read_bytes(self, ring, offset, size):
        return np.frombuffer(ring.tobytes()[offset:offset + size], np.float32)


class SyclProgram(Body):
    """A program by the contract in split/programs.py (SyclStageProgram)."""

    takes_trees, vocabulary, DECODE_WORKSPACE_BYTES = True, VOCAB, 64 * MIB

    def __init__(self, layers, slots, context, ledger):
        super().__init__(layers, slots)
        self.positions, self.capacity, self._lock, self._failed = [0] * slots, context, threading.RLock(), False
        self._slot, self._slot_list, self._verify_slots, self.armed, self.shapes, self._tap_rings = 0, (), (), False, (), {}
        self.weights = SimpleNamespace(expert_bytes=0, cpu_expert_layers=(), device=SyclDevice(), allocate_decode_cache=lambda size: None)
        self.charge, self.passes = ledger.allocate(resident_bytes(self.layers, slots)), []

    def slot_bytes(self, context):
        return SLOT

    def reset(self, slot):
        self.wipe(slot)
        self.positions[slot] = 0

    def enable_slot_taps(self, slot):
        if self.rings is None:
            self.tap(sorted(self.TAP_LAYERS))
        self._tap_rings[slot] = self.rings[slot]

    def _result(self, out, outputs, greedy):
        if not self.last:
            return out.ravel()
        rows = [scores_of(out[i]) for i in outputs]
        return np.asarray([int(row.argmax()) for row in rows], np.int32) if greedy else np.stack(rows) if rows else np.empty((0, VOCAB), np.float32)

    def _run(self, count, enter, outputs, greedy, tap=False):
        buffer = np.zeros(count * ELEMENTS, np.float32)
        enter(self.weights.device, [buffer])
        rows = buffer.reshape(count, STREAMS, HIDDEN)
        if self.armed:
            slots = self._verify_slots or (self._slot,)
            return None, self._result(self._windows(slots, [[0] * (count // len(slots))] * len(slots), rows), outputs, greedy)
        slots = self._slot_list or (self._slot,) * count
        seen, work = dict.fromkeys(slots, 0), []
        for slot in slots:
            work.append((slot, 0, self.positions[slot] + seen[slot]))
            seen[slot] += 1
        return None, self._result(self.steps(work, rows), outputs, greedy)

    def _windows(self, slots, windows, rows):
        self.passes.append((len(slots), len(windows[0]), any(self.shapes or ())))
        return self.windows(slots, windows, [self.positions[slot] for slot in slots], self.shapes, rows)

    def advance(self, ids, scored_positions=(), greedy=False, slot=0):
        out = self.steps([(slot, token, self.positions[slot] + i) for i, token in enumerate(ids)], None)
        self.positions[slot] += len(ids)
        return self._result(out, scored_positions, greedy)

    def advance_slots(self, slots, ids, greedy=True):
        out = self.steps([(slot, token, self.positions[slot]) for slot, token in zip(slots, ids)], None)
        for slot in slots:
            self.positions[slot] += 1
        return self._result(out, range(len(ids)), greedy)

    def verify_windows_scored(self, slots, windows, greedy=True, trees=()):
        with self.trees(trees):
            out = self._windows(slots, windows, None)
        for slot in slots:
            self.positions[slot] += len(windows[0])
        return self._result(out, range(len(out)), greedy)

    def arm_snapshots(self, on):
        self.armed = on

    @contextmanager
    def trees(self, trees):
        self.shapes = trees
        try:
            yield
        finally:
            self.shapes = ()

    def wide_step(self, rows):
        return nullcontext()

    def tree_side_depth(self, start, rows, longest):
        return -1

    def tree_refusal(self):
        return ""

    def mark(self, slot):
        return SimpleNamespace(start=self.positions[slot])

    def keep_paths(self, moved):
        for start, path, slot in moved:
            self.rings is not None and self.rings[slot].__setitem__(
                (slice(None), [(start + n) % 4096 for n in range(len(path))]), self.rings[slot][:, [(start + row) % 4096 for row in path]].copy())

    def defer_restore(self, count, position, slot, path=()):
        start, behind = self.open.pop(slot)
        if count:
            self.state[slot] = behind[path[-1] if path else count - 1]

    def rewind(self, mark, window, count, slot):
        self.positions[slot] = mark.start + count


def _whole_windows(kernel):
    """SyclKernel tells its program nothing when a window stays whole: the program finds that out at its next use of the slot."""
    commit = kernel.commit

    def committed(slots, counts, paths=None):
        commit(slots, counts, paths)
        for slot, count in zip(slots, counts):
            if slot in kernel.program.open:
                assert len(kernel.program.open[slot][1]) == count
                kernel.program.state[slot] = kernel.program.open.pop(slot)[1][-1]
    kernel.commit = committed


# ---- the recipe -----------------------------------------------------------------------------------------------------------

class Owner:
    """One prepared stage: owner, execution and processor in one."""

    arbitration, chained_steps, device_account = None, True, None

    def __init__(self, plan, budget):
        c = plan.configuration
        self.program = (NativeProgram(c["owned_layers"], c["capacity"], budget) if budget is not None else
                        SyclProgram(c["owned_layers"], c["capacity"], c["context_size"], c["device_ledger"]))
        self.execution, self.processor, self.budget, self.closed = self, self, budget, 0
        self._score_pool = SimpleNamespace(reserve=lambda rows, rounds: setattr(self, "score_rows", (rows, rounds)))

    def capabilities(self, mode):
        return {"kv_cache_dtype": "float32"}

    def _score_buffer(self, count):
        return ScoreRows(np.zeros((count, VOCAB), np.uint16))

    def is_eos(self, token):
        return False

    def memory_statistics(self):
        return {}

    def close(self):
        self.closed += 1
        if self.budget is not None:
            self.budget.device_used = 0
        else:
            self.program.charge.free()


class StageRecipe:
    supports_resource_limits, priority = True, 1

    def __init__(self, engine):
        self.id, self.runtime_type = f"tide/{engine}", engine
        if engine == "sycl":
            self.sycl_memory_backend = lambda: NATIVE

    def supports(self, context):
        return True

    def resolve(self, context):
        p = context.profile
        return RecipePlan(self.id, self.runtime_type, "tide", context.artifact.modes, {
            "owned_layers": p["dev_overrides"]["owned_layers"], "capacity": p["scheduling"]["max_sequences"], "precision": {}, "device_uuid": p["device_uuid"],
            "context_size": p["context_size"], "batch_size": 24, "artifact_path": "tide"}, {}, self)

    def declare_resources(self, plan):
        layers, slots = plan.configuration["owned_layers"], plan.configuration["capacity"]
        experts = sum(EXPERTS for layer in layers if layer not in DENSE)
        return ResourceDeclaration(Bytes(resident_bytes(layers, slots) - experts), (MovableResource("experts", experts, EXPERTS // 31, False, (
            PlacementOption("device", Backing.DEVICE, Bytes(experts)),)),))

    def prepare(self, plan, budget=None):
        return Owner(plan, budget)


class Checked:
    """A drafter that reads every feature row it is owed and compares it with the text's own: a rejected, stale or foreign row is an error."""

    def follow(self, slot, known):
        inputs = plain(tuple(known[:-1]))[1] if len(known) > 1 else None
        for at, rows in self.features.rows(slot, self.read[slot], len(known) - 1):
            wanted = inputs[at:at + rows.shape[1], list(TAPS.layers)].transpose(1, 0, 2)
            assert np.array_equal(rows, wanted), f"slot {slot} was given rows that are not its text's, from {at}"
            self.read[slot] = at + rows.shape[1]
            self.checked += rows.shape[1]

    def rest(self, known, count):
        full = next((text for text in self.texts if text[:len(known)] == tuple(known)), None)
        assert full is not None, "the drafter's history belongs to no request"
        rest = full[len(known):len(known) + count]
        return [*rest, *[0] * (count - len(rest))]


class LineDrafter(Checked):
    """One guess a position, no branches and no confidence. Written against the protocol alone."""

    method, concurrent = "swell", False

    def __init__(self, features, texts, depth, reservation):
        self.features, self.texts, self.depth, self.reservation = features, texts, depth, reservation
        self.history, self.read, self.checked, self.rounds, self.closed, self.asked = {}, {}, 0, 0, 0, []

    def reset(self, slot):
        self.history[slot], self.read[slot] = [], 0

    def extend(self, slot, tokens, start):
        assert start == len(self.history[slot])
        self.history[slot] += map(int, tokens)

    def commit(self, slot, tokens):
        self.history[slot] += map(int, tokens)

    def draft_batch(self, slots, pending, count, overlapped=None):
        self.asked.append((len(slots), count, overlapped))
        drafts = []
        for slot, token in zip(slots, pending):
            known = [*self.history[slot], int(token)]
            self.follow(slot, known)
            good, self.rounds = (5, 0, 2, 4, 1, 3)[self.rounds % 6], self.rounds + 1
            drafts.append([t if i < good else (t + 1 + i) % VOCAB for i, t in enumerate(self.rest(known, count))])
        return drafts

    def close(self):
        self.closed += 1
        if self.reservation is not None:
            self.reservation.close()


class TreeDrafter(Checked, CandidateDrafter):
    method = "eddy"

    def __init__(self, features, texts, slots, depth, tuning, costs, reservation, shared=None):
        self.features, self.texts, self.reservation = features, texts, reservation
        self.read, self.checked, self.closed, self.asked, self.random = {}, 0, 0, [], np.random.default_rng(3)
        super().__init__(slots, depth, ProposalStrategy(tuning, shared=shared), costs)

    def reset(self, slot):
        super().reset(slot)
        self.read[slot] = 0

    def draft_batch(self, slots, pending, count, overlapped=None):
        self.asked.append((len(slots), count, overlapped))
        return super().draft_batch(slots, pending, count, bool(overlapped))

    def offer(self, slots, pending, count):
        offers = []
        for slot, token in zip(slots, pending):
            known = [*self.sequences[slot].history, token]
            self.follow(slot, known)
            tokens, scores = [], []
            for depth, right in enumerate(self.rest(known, count)):
                row = [right, (right + 3) % VOCAB, (right + 8) % VOCAB]
                if self.random.random() < .4:
                    row[0], row[1] = row[1], row[0]
                tokens.append(row)
                scores.append([[float(self.random.uniform(.5, 1.5)), .4, 0.] for _ in range(3 if depth else 1)])
            chances = [float(np.exp(s[0][0]) / np.exp(s[0]).sum()) for s in scores]
            offers.append(Offer([row[0] for row in tokens], chances, Candidates(tokens, scores)))
        return offers

    def close(self):
        self.closed += 1
        super().close()
        if self.reservation is not None:
            self.reservation.close()


class TideDrafting(Drafting):
    most = {"swell": 5, "eddy": 4}
    texts, drafter_gib, own_rule = (), 1, None

    def resolve(self, profile, config):
        settings = profile.get("speculative", {})
        method = settings.get("method", "none")
        if method == "none":
            return DraftRequest(requested=True)
        most = self.most[method]
        window = WindowRequest.of({k: v for k, v in settings.items() if k != "method"}, branches=method == "eddy", usual=most, most=most, drafter=method)
        return DraftRequest(method, window.depth, requested=True, tree=window.tree, rows=window.rows)

    def declare(self, request, overrides, layers):
        return DrafterDeclaration(request.method, DrafterNeeds(TAPS, request.depth + 1), dict.fromkeys(("cuda", "hip")),
                                  settings={"tree": request.tree, "rows": request.rows, "adaptive": not request.rows})

    def rounds(self, backend):
        cost = RoundCost(4.0, .3, .5, 24)
        return EngineRounds(16, 24, "a state behind every row", {1: 5., 4: 7., 8: 9.}, {"swell": cost, "eddy": cost}, {"swell": .4, "eddy": .6})

    def drafter_bytes(self, declaration, artifact, slots):
        return self.drafter_gib * GIB

    def drafter(self, execution, declaration, card, features, depth, speculation, window):
        ledger = speculation["engine"].reserve("drafter", card.device, speculation["bytes"])
        if declaration.method == "swell":
            self.built = LineDrafter(features, self.texts, depth, ledger)
        else:
            tuning = ProposalTuning(tree=declaration.settings["tree"], fixed_rows=declaration.settings["rows"])
            self.built = TreeDrafter(features, self.texts, execution.capacity, depth, tuning, speculation["round_ms"], ledger, self.own_rule)
        return self.built, ledger


def model(drafting=None):
    return SplitModel({engine: StageRecipe(engine) for engine in ("cuda", "hip", "sycl")},
                      lambda config: SplitGeometry(LAYERS, VOCAB, HIDDEN, ELEMENTS), lambda *_: None, drafting or TideDrafting())


class Tide:
    """The model served on some cards: ``layout`` names a card and its last layer for each stage."""

    def __init__(self, monkeypatch, layout, capacity=4, drafting=None, vram=20, ram=8, context=160, **speculative):
        self.drafting = drafting or TideDrafting()
        self.drafting.texts = [(*prompt, *answer(prompt)) for prompt in PROMPTS]
        profile = {"model": "tide", "context_size": context, "scheduling": {"max_sequences": capacity}, "speculative": speculative or {"method": "none"},
                   "memory": {"ram_limit_gib": ram, "backing": {"experts": "device"}},
                   "layer_split": {"stages": [{"backend": CARDS[card][0], "device_uuid": CARDS[card][1], "stop_layer": stop, "vram_limit_gib": vram}
                                              for card, stop in layout]}}
        recipe = LayerSplitRecipe("tide/split", "tide", "tide-file", lambda: model(self.drafting))
        recipe.layer_stages = True
        self.patch(monkeypatch)
        self.ledgers = len(HostLedger.made)
        artifact = Artifact(Path("tide"), "tide", False, {"default": None}, {"artifact_format": "tide-file", "config": {}})
        self.plan = resolve_recipe(RecipeContext(artifact, Profile.model_validate(profile).model_dump(exclude_unset=True), Path(".")), [recipe])
        self.recipe = recipe.prepare(self.plan)
        self.execution = self.recipe.execution
        self.owners = [stage.prepared for stage in self.execution.stages]
        self.programs = [owner.program for owner in self.owners]
        self.kernels = [stage.kernel for stage in self.execution.bridge.stages]
        self.pools = self.recipe.grants
        for kernel in self.kernels:
            if isinstance(kernel, kernels.SyclKernel):
                _whole_windows(kernel)
        self.serve(capacity, context)

    @staticmethod
    def patch(monkeypatch):
        """The places where the shared code asks for a compiled module or a driver."""
        monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", lambda _: None)
        monkeypatch.setattr("shifter.recipes.types.native_runtime.device_uuids", uuids)
        monkeypatch.setattr("shifter.runtime.memory_ledger.available_memory", lambda: 64 * GIB)
        for module in (prepare, kernels):
            monkeypatch.setattr(module, "device_uuids", uuids)
        for module in (prepare, stages):
            monkeypatch.setattr(module, "native_module", lambda _: NATIVE)
        monkeypatch.setattr(kernels, "clock_keeper", lambda *_: None)

    def serve(self, capacity, context):
        self.execution.create_sampler = None                # the device sampler is compiled
        self.model = ModelDeployment("tide", "tide", "default", self.recipe.bind("default"), context, processor=self.execution,
                                     scheduling={"max_sequences": capacity, "max_batch_tokens": 24, "prefill_chunk_size": 9})
        self.scheduler, self.requests = ContinuousBatchScheduler([self.model]), []

    def submit(self, *prompts, tokens=24, **settings):
        with self.scheduler._condition:
            found = [self.scheduler.submit(self.model, prompt, resolve_generation(
                {"max_tokens": tokens, "temperature": 0, "seed": 5, **settings}, {}, set(), 200)) for prompt in prompts]
        self.requests += found
        return found

    def close(self):
        self.scheduler.close()
        self.recipe.close()

    def left_behind(self):
        """What is still charged, leased or open after `close`."""
        found = [f"{ledger.used} bytes of RAM" for ledger in HostLedger.made[self.ledgers:] if ledger.used]
        found += [f"{pool.key}: {account.name}" for pool in self.pools.pools.values() for account in pool.accounts if account.region not in ("native ledger",)]
        found += [f"stage closed {owner.closed} times" for owner in self.owners if owner.closed != 1]
        found += [f"open windows {program.open}" for program in self.programs if program.open]
        return found


def ended(request, wait=WAIT):
    tokens = []
    while True:
        event = request.events.get(timeout=wait)
        if isinstance(event, Token):
            tokens.append(event.value)
        elif isinstance(event, Terminal):
            return tokens, event


# ---- what it shows ----------------------------------------------------------------------------------------------------------

LAYOUTS = [(("c", 4), ("h", 9)), (("s", 3), ("c", 9)), (("h", 5), ("s", 9)), (("s", 2), ("h", 6), ("c", 9)), (("c", 3), ("s", 6), ("c", 9)),
           (("c", 2), ("d", 9)), (("s", 4), ("t", 9))]
NAMES = ["-".join(card for card, _ in layout) for layout in LAYOUTS]
NATIVE_CARD = [layout for layout in LAYOUTS if any(CARDS[card][0] != "sycl" for card, _ in layout)]


@pytest.mark.parametrize("layout", LAYOUTS, ids=NAMES)
def test_ordinary_text_is_the_models_own_on_every_split(layout, monkeypatch):
    tide = Tide(monkeypatch, layout)
    got = [ended(request) for request in tide.submit(*PROMPTS)]
    tide.close()
    assert [end.error for _, end in got] == [None] * len(got)
    assert [tuple(tokens) for tokens, _ in got] == [answer(prompt)[:24] for prompt in PROMPTS]
    assert tide.left_behind() == []


@pytest.mark.parametrize("layout", NATIVE_CARD, ids=["-".join(card for card, _ in layout) for layout in NATIVE_CARD])
@pytest.mark.parametrize("count", [1, 2, 5])
@pytest.mark.parametrize("asked", [dict(method="swell"), dict(method="swell", verify_width=4), dict(method="eddy"), dict(method="eddy", verify_width=4),
                                   dict(method="eddy", draft_tree=False), dict(method="eddy", draft_tree=False, verify_width=3)],
                         ids=lambda asked: "-".join(map(str, asked.values())))
def test_drafted_text_is_the_same_and_every_feature_row_is_right(layout, count, asked, monkeypatch):
    tide = Tide(monkeypatch, layout, **asked)
    got = [ended(request) for request in tide.submit(*PROMPTS[:count])]
    drafter, passes, statistics = tide.drafting.built, [p for program in tide.programs for p in program.passes], dict(tide.execution.speculation.statistics)
    tide.close()
    assert [end.error for _, end in got] == [None] * count
    assert [tuple(tokens) for tokens, _ in got] == [answer(prompt)[:24] for prompt in PROMPTS[:count]]
    assert statistics["accepted"] and drafter.checked and drafter.closed == 1
    widths = {width for _, width, _ in passes if width > 1}
    assert any(tree for *_, tree in passes) == (asked["method"] == "eddy" and "draft_tree" not in asked)
    if "verify_width" in asked:
        assert max(widths) == asked["verify_width"]
    assert tide.left_behind() == []


@pytest.mark.parametrize("asked", [{"method": "none"}, dict(method="swell"), dict(method="eddy")], ids=lambda asked: asked["method"])
@pytest.mark.parametrize("layout", [LAYOUTS[0], LAYOUTS[1], LAYOUTS[3]], ids=["c-h", "s-c", "s-h-c"])
def test_cancelled_slots_are_reused_clean(layout, asked, monkeypatch):
    tide, waves = Tide(monkeypatch, layout, capacity=2, **asked), []
    for wave in range(3):
        for i, prompt in enumerate(PROMPTS):
            [request] = tide.submit(prompt)
            waves.append((request, prompt))
            if (i + wave) % 2:
                time.sleep(.002 * (i + 1))
                tide.scheduler.cancel(request)
    ends = [(*ended(request), prompt) for request, prompt in waves]
    tide.close()
    assert [end.error for _, end, _ in ends] == [None] * len(ends)
    for tokens, end, prompt in ends:
        assert tuple(tokens) == answer(prompt)[:len(tokens)] and (len(tokens) == 24 or end.status is RequestStatus.CANCELLED)
    assert sum(end.status is RequestStatus.CANCELLED for _, end, _ in ends) >= 3
    assert tide.left_behind() == []


def test_sampled_requests_draw_the_same_with_and_without_drafts(monkeypatch):
    settings, texts = dict(temperature=.7, top_k=12, top_p=.95), []
    for layout, asked in ((LAYOUTS[0], {}), (LAYOUTS[0], dict(method="none")), (LAYOUTS[2], {})):
        tide = Tide(monkeypatch, layout, **asked)
        texts.append([ended(request)[0] for request in tide.submit(*PROMPTS[:3], **settings)])
        tide.close()
    assert texts[0] == texts[1] == texts[2] and all(len(text) == 24 for text in texts[0])


def test_a_card_never_holds_more_than_its_limit(monkeypatch):
    """The drafter's gigabyte comes out of its card's limit, and what does not fit is refused before a stage is loaded."""
    tide = Tide(monkeypatch, (("c", 4), ("h", 9)), vram=5, method="eddy")
    pools = tide.pools.statistics()
    assert tide.pools.reconcile() == []
    for card in ("c", "h"):
        pool = pools[CARDS[card][1]]
        assert pool["allocated"] <= pool["reserved"] <= pool["limit"] <= 5 * GIB
    assert pools[CARDS["h"][1]]["accounts"]["drafter/reserve"]["reserved"] == GIB
    tide.close()
    assert tide.left_behind() == []
    loaded = []
    monkeypatch.setattr(StageRecipe, "prepare", lambda self, plan, budget=None: loaded.append(plan))
    with pytest.raises(CapacityError, match="GiB is usable on GPU hip:0"):
        Tide(monkeypatch, (("c", 2), ("h", 9)), vram=4)
    assert loaded == []


@pytest.mark.parametrize("layout", [LAYOUTS[0], LAYOUTS[1]], ids=["c-h", "s-c"])
@pytest.mark.parametrize("where", ["steps", "windows", "keep"])
def test_a_failed_card_ends_every_request_and_leaves_nothing(layout, where, monkeypatch):
    tide = Tide(monkeypatch, layout, method="swell")
    program = tide.programs[1]                         # the second card fails in the middle of its work
    original, calls = getattr(program, where), []

    def broken(*args):
        calls.append(1)
        if len(calls) == 3:
            raise OSError("device lost")
        return original(*args)
    setattr(program, where, broken)
    ends = [ended(request) for request in tide.submit(*PROMPTS)]
    [late] = tide.submit(PROMPTS[0])
    assert all(end.status is RequestStatus.FAILED for _, end in ends) and ended(late)[1].status is RequestStatus.FAILED
    for (tokens, _), prompt in zip(ends, PROMPTS):
        assert tuple(tokens) == answer(prompt)[:len(tokens)]
    assert tide.recipe.health()["status"] == "quarantined"
    tide.close()
    assert [line for line in tide.left_behind() if "open windows" not in line] == []


# ---- one card: the same stage, kernel and execution, without the split recipe, which refuses a single stage --------------------

class Alone(Tide):
    """A recipe for one card has to put these shared parts together itself; there is no shared `prepare` for it."""

    def __init__(self, monkeypatch, engine, capacity=4, vram=20, drafting=None, **asked):
        from shifter.recipes.features import FeatureCollector
        from shifter.recipes.prepared import SharedPreparedRecipe
        from shifter.recipes.stages import StagePlacement
        from shifter.recipes.staged_speculation import SpeculativeStagedExecution
        from shifter.runtime.budgets import BudgetEngine
        from shifter.runtime.cleanup import Resources

        self.patch(monkeypatch)
        self.ledgers = len(HostLedger.made)
        card = next(uuid for kind, uuid in CARDS.values() if kind == engine)
        drafting = self.drafting = drafting or TideDrafting()
        drafting.texts = [(*prompt, *answer(prompt)) for prompt in PROMPTS]
        recipe = StageRecipe(engine)
        profile = {"dev_overrides": {"owned_layers": list(range(LAYERS))}, "scheduling": {"max_sequences": capacity}, "device_uuid": card, "context_size": 160,
                   "memory": {"vram_limit_gib": vram, "ram_limit_gib": 8}}
        plan = resolve_recipe(RecipeContext(Artifact(Path("tide"), "tide", False, {"default": None}, {}), profile, Path(".")), [recipe])
        plan.configuration["device"] = 0
        engine_ = BudgetEngine({} if engine == "sycl" else {engine: NATIVE}, reserves={card: GIB} if engine != "sycl" and asked else None)
        stack = Resources()
        [instance] = engine_.prepare([plan], lambda p, _, budget: p.recipe.prepare(p, budget))
        stack.callback(instance.close)
        placement = StagePlacement(engine, card, 0, LAYERS, 0, 0)
        native = engine != "sycl"
        stage = stages.NativeStage(placement, instance.owner) if native else stages.SyclStage(placement, instance.owner, 24)
        stage.final = True
        if native:
            stage.view, stage.external_drafts, stage.speculative = np.zeros((24, ELEMENTS), np.uint16), True, bool(asked)
        host = engine_.ledger.host() if native else engine_.ledger.opened_host
        config = {"stages": [placement], "resident_experts": True, "model": model(drafting), "head_counts": [VOCAB], "vocabulary": VOCAB}
        self.bridge = kernels.generic_bridge(config, [stage], ELEMENTS, 24, host, stack)
        self.execution = SpeculativeStagedExecution([stage], self.bridge, instance.owner, capacity=capacity, context_size=160, batch_size=24,
                                                    vocabulary=VOCAB, min_prefill=2, close=stack.close)
        self.execution.device_scores = native
        self.execution._score_buffer = instance.owner._score_buffer
        if asked:
            request = drafting.resolve({"speculative": asked}, {})
            declared = drafting.declare(request, {}, LAYERS)
            features = FeatureCollector(TAPS, [placement], list(self.bridge.stages), capacity, request.depth + 1, host)
            engine_reserve = engine_ if native else SimpleNamespace(reserve=lambda *_: None)
            drafter, _ = drafting.drafter(self.execution, declared, SimpleNamespace(device=card), features, request.depth,
                                          {"engine": engine_reserve, "bytes": GIB, "round_ms": ()}, request.depth + 1)
            self.execution.speculate(drafter, request.depth, method=request.method, features=features)
        self.recipe = SharedPreparedRecipe(self.execution, {"default": None})
        self.owners, self.programs, self.kernels = [instance.owner], [instance.owner.program], [stage.kernel for stage in self.bridge.stages]
        self.pools = self.recipe.grants = engine_.memory
        if not native:
            _whole_windows(self.kernels[0])
        self.serve(capacity, 160)


@pytest.mark.parametrize("engine", ["cuda", "hip", "sycl"])
@pytest.mark.parametrize("asked", [{}, dict(method="swell"), dict(method="eddy"), dict(method="eddy", verify_width=3)], ids=lambda asked: "-".join(map(str, asked.values())) or "none")
def test_one_card(engine, asked, monkeypatch):
    tide = Alone(monkeypatch, engine, capacity=3, **asked)
    requests = tide.submit(*PROMPTS)
    time.sleep(.01)
    tide.scheduler.cancel(requests[1])
    got = [ended(request) for request in requests]
    tide.close()
    assert [end.error for _, end in got] == [None] * len(got)
    for tokens, prompt in zip((tokens for tokens, _ in got), PROMPTS):
        assert tuple(tokens) == answer(prompt)[:len(tokens)]
    assert sum(len(tokens) == 24 for tokens, _ in got) >= 5
    assert tide.left_behind() == []


# ---- what Review 012 found, one test each ------------------------------------------------------------------------------------

def test_one_sycl_stage_gives_the_scores_that_are_asked_for(monkeypatch):
    tide = Alone(monkeypatch, "sycl", capacity=2)
    slots = tide.execution.resources.reserve(2)
    stage = tide.kernels[0].stage
    assert np.shape(stage.run_packed(slots, [3, 4], [0, 0], None, False)) == (2, VOCAB)
    assert np.shape(stage.run_packed(slots, [3, 4], [1, 1], None, True)) == (2,)
    tide.close()


def test_a_deeper_drafter_keeps_to_the_widest_tree_and_a_wider_wish_is_refused(monkeypatch):
    drafting = TideDrafting()
    drafting.most = {"eddy": 9}
    for asked, widest in ((dict(method="eddy", draft_tree=False, verify_width=10), 10), (dict(method="eddy"), 8)):
        tide = Tide(monkeypatch, LAYOUTS[0], drafting=drafting, **asked)
        tokens, end = ended(tide.submit(PROMPTS[0])[0])
        passes = tide.programs[0].passes
        tide.close()
        assert end.error is None and tuple(tokens) == answer(PROMPTS[0])[:24] and max(width for _, width, _ in passes) <= widest
    with pytest.raises(ValueError, match="verify_width: 10 is more than the 8 rows"):
        Tide(monkeypatch, LAYOUTS[0], drafting=drafting, method="eddy", verify_width=10)


@pytest.mark.parametrize("count", [1, 3])
def test_a_fixed_width_holds_for_a_drafter_that_knows_nothing_of_it(count, monkeypatch):
    tide = Tide(monkeypatch, LAYOUTS[0], method="swell", verify_width=4)
    [ended(request) for request in tide.submit(*PROMPTS[:count])]
    widths = {width for _, width, _ in tide.programs[0].passes if width > 1}
    tide.close()
    assert max(widths) == 4


def test_overlapped_rounds_take_the_shared_width_and_always_draft(monkeypatch):
    drafting = TideDrafting()
    rule = SharedWidth(RoundCost(1., .1, 5., 24))           # by these costs a draft never pays, and this rule may leave it out
    tide, used = Tide(monkeypatch, LAYOUTS[1], drafting=drafting, method="eddy"), []
    assert tide.execution.speculation.supports_overlapped_rounds
    drafting.built.strategy.shared, width = rule, rule.width
    rule.width = lambda curves, most: used.append(len(curves)) or width(curves, most)
    got = [ended(request) for request in tide.submit(*PROMPTS[:4])]
    asked = {overlapped for *_, overlapped in drafting.built.asked}
    tide.close()
    assert [end.error for _, end in got] == [None] * 4 and True in asked and used
    assert [tuple(tokens) for tokens, _ in got] == [answer(prompt)[:24] for prompt in PROMPTS[:4]]


def test_a_drafter_on_a_sycl_card_has_a_reservation_too(monkeypatch):
    class Everywhere(TideDrafting):
        def declare(self, *args):
            return replace(super().declare(*args), executors=dict.fromkeys(("cuda", "hip", "sycl")))

    tide = Tide(monkeypatch, LAYOUTS[6], drafting=Everywhere(), method="eddy")
    reservation = tide.drafting.built.reservation
    assert reservation.limit == GIB and not reservation.used
    got = [ended(request) for request in tide.submit(*PROMPTS[:2])]
    tide.close()
    assert [end.error for _, end in got] == [None] * 2


@pytest.mark.parametrize("changes", [dict(representation="block-output", layers=(8,)), dict(elements=ELEMENTS), dict(dtype="fp32")], ids=["rows", "size", "type"])
def test_features_that_no_stage_supplies_are_refused_by_name(changes, monkeypatch):
    monkeypatch.setitem(globals(), "TAPS", replace(TAPS, **changes))
    with pytest.raises(ValueError):
        Tide(monkeypatch, LAYOUTS[0], method="swell")


@pytest.mark.parametrize("release_fails", [False, True])
def test_a_request_that_fails_on_admission_ends_even_if_its_clean_up_fails(release_fails, monkeypatch):
    def broken(*args):
        raise OSError("device lost")

    tide = Tide(monkeypatch, LAYOUTS[0])
    tide.execution.attach_media = broken
    if release_fails:
        tide.execution.release = broken
    policy = resolve_generation({"max_tokens": 4, "temperature": 0, "seed": 1}, {}, set(), 200)
    request = tide.scheduler.submit(tide.model, PROMPTS[0], policy, media=SimpleNamespace(input_identity="image", cache_tokens=lambda tokens: tokens))
    assert ended(request, wait=5)[1].status is RequestStatus.FAILED
    assert tide.scheduler.snapshot()["running"] == 0 and not tide.scheduler._requests


def test_a_drafter_that_fails_ends_every_request(monkeypatch):
    tide = Tide(monkeypatch, LAYOUTS[0], capacity=2, method="eddy")
    offer, calls = tide.drafting.built.offer, []

    def broken(*args):
        calls.append(1)
        if len(calls) == 3:
            raise ValueError("the drafter has no such row")
        return offer(*args)

    tide.drafting.built.offer = broken
    ends = [ended(request)[1] for request in tide.submit(*PROMPTS[:4])]
    assert any(end.status is RequestStatus.FAILED for end in ends)
    tide.close()
