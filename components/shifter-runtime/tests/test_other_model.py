"""A model that shares no dimension with Qwen4 on the shared engine (Review 006, R08): three residual streams, 512 experts of which ten run,
two banks an expert and no gate, dense layers at both ends, and two kinds of state that take rejected rows back differently. The planner
places it from its layer sizes; the scheduler, the chain and the speculation driver are the ones Qwen4 uses. The kernels are synthetic and
exact, so every split must give the tokens of one device."""
from ctypes import memmove
import zlib
from functools import lru_cache

import numpy as np
import pytest

from shifter.recipes.chain import ChainBridge, ChainStage, RowFormat, StageSpec
from shifter.recipes.features import FeatureCollector, FeatureSpec
from shifter.recipes.placement import MIB, CardOffer, LayerDemand, split_layers
from shifter.recipes.staged_speculation import SpeculativeStagedExecution
from shifter.runtime.transfer import Handoff
from test_synthetic_engine import Drafter, Engine, finished
from test_transfer import FakeEndpoint

WIDTH, STREAMS, LATENT, VOCAB, EXPERTS, ACTIVE = 12, 3, 6, 48, 512, 10
ELEMENTS = WIDTH * STREAMS
KINDS = ["recurrent", "recurrent", "attention", "recurrent", "attention", "recurrent", "recurrent", "attention", "recurrent", "recurrent"]
DENSE = {0, 1, 8, 9}                                    # as in NemoChonk: no experts in the first and last layers
SPEC = FeatureSpec(layers=(3, 8), representation="block-input", elements=ELEMENTS, history=40, dtype="fp32")
DEPTH, RING = 3, 48


def bf16(values):
    """What survives a boundary: the kernels keep their rows in it, so a cut changes nothing."""
    return (np.asarray(values, np.float32).view(np.uint32) & 0xffff0000).view(np.float32)


@lru_cache(None)
def matrix(*key):
    return np.random.default_rng(zlib.crc32(repr(key).encode())).integers(-2, 3, key[-2:]).astype(np.float32)


class Kernel:
    packed_rows = verify_rows = 8
    open_rounds = 8

    def __init__(self, first, stop, visits):
        self.layers, self.visits, self.experts = range(first, stop), visits, set()
        self.taps, self.rings, self.open = (), {}, {}

    def reset(self, slot):
        self.state = getattr(self, "state", {})
        self.state[slot] = {layer: np.zeros(WIDTH, np.float32) if KINDS[layer] == "recurrent" else [] for layer in self.layers}

    def _ffn(self, layer, x):
        if layer in DENSE:
            return np.tanh(x @ matrix(1, layer, WIDTH, WIDTH) / 8)
        latent = x @ matrix(2, layer, WIDTH, LATENT) / 4
        chosen = np.argsort(-(latent @ matrix(3, layer, LATENT, EXPERTS)), kind="stable")[:ACTIVE]
        self.experts.update(map(int, chosen))
        return sum(np.tanh(latent @ matrix(4, layer, int(e), LATENT, 5)) @ matrix(5, layer, int(e), 5, WIDTH) for e in chosen) / 16

    def _row(self, slot, position, streams):
        for layer in self.layers:
            if layer in self.taps:
                self.rings.setdefault((slot, layer), np.zeros((RING, ELEMENTS), np.float32))[position % RING] = streams.ravel()
            x, state = streams.mean(0), self.state[slot]
            if KINDS[layer] == "recurrent":
                state[layer] = bf16(state[layer] * .5 + x)
                mixed = state[layer]
            else:
                assert len(state[layer]) == position, "rows of a rejected window are still there"
                state[layer].append(x)
                mixed = sum(state[layer][-5:]) / 4
            streams = bf16(streams * .5 + np.outer([1, .5, .25], np.tanh(mixed)))
            streams = bf16(streams + np.outer([.25, 1, .5], self._ffn(layer, streams.mean(0))))
            self.visits[layer] = self.visits.get(layer, 0) + 1
        return streams

    def _rows(self, work, incoming, outgoing, before=lambda slot: None):
        """``work``: (slot, token, position) of every row."""
        rows = (np.stack([matrix(6, token, STREAMS, WIDTH) for _, token, _ in work]) if incoming is None else
                (np.frombuffer(incoming.handle, np.uint16, len(work) * ELEMENTS).astype(np.uint32) << 16).view(np.float32)
                .reshape(len(work), STREAMS, WIDTH))
        done = []
        for (slot, _, position), streams in zip(work, rows):
            before(slot)
            done.append(self._row(slot, position, streams))
        if outgoing is None:
            return np.stack(done).mean(1) @ matrix(7, WIDTH, VOCAB)
        np.frombuffer(outgoing.handle, np.uint16, len(work) * ELEMENTS)[:] = np.stack(done).ravel().view(np.uint32) >> 16

    def run(self, slot, ids, start, incoming, outgoing, rows):
        scores = self._rows([(slot, token, start + i) for i, token in enumerate(ids)], incoming, outgoing)
        return None if scores is None else scores[list(rows)]

    def run_packed(self, slots, ids, positions, incoming, outgoing, greedy):
        scores = self._rows(list(zip(slots, ids, positions)), incoming, outgoing)
        return None if scores is None else [int(row.argmax()) for row in scores] if greedy else list(scores)

    def verify(self, slots, windows, positions, incoming, outgoing, scores):
        work = [(slot, token, at + i) for slot, window, at in zip(slots, windows, positions) for i, token in enumerate(window)]
        self.open.update({slot: [] for slot in slots})
        # A recurrent layer needs its state before every row; an attention layer only its length.
        keep = lambda slot: self.open[slot].append({layer: len(s) if isinstance(s, list) else s for layer, s in self.state[slot].items()})
        rows = self._rows(work, incoming, outgoing, keep)
        if rows is not None:
            rows = np.ascontiguousarray(rows, np.float32)
            memmove(scores, rows.ctypes.data, rows.nbytes)

    def commit(self, slots, counts):
        for slot, count in zip(slots, counts):
            before = self.open.pop(slot)
            if count < len(before):
                for layer, old in before[count].items():
                    self.state[slot][layer] = self.state[slot][layer][:old] if isinstance(old, int) else old

    def capture_features(self, spec, layers, max_window):
        self.taps = layers
        return RING

    def read_features(self, slot, layer, first, last, out):
        for i, position in enumerate(range(first, last)):
            out[i] = self.rings[slot, layer][position % RING]


# Sizes of the shape of the real thing: small dense layers, large expert layers, state that differs by kind.
DEMAND = LayerDemand(fixed=tuple((90 if layer in DENSE else 30) * MIB + (8 if kind == "attention" else 1) * MIB for layer, kind in enumerate(KINDS)),
                     experts=tuple(0 if layer in DENSE else 300 * MIB for layer in range(len(KINDS))), every=20 * MIB, last=40 * MIB)
CARDS = {"one": [CardOffer("a", "cuda", 4000 * MIB)],
         "two": [CardOffer("a", "cuda", 1300 * MIB), CardOffer("b", "hip", 1300 * MIB, 1.4)],
         "three": [CardOffer("a", "cuda", 1000 * MIB), CardOffer("b", "hip", 1000 * MIB, 1.4), CardOffer("c", "sycl", 1000 * MIB, 1.6)]}


class Model(Engine):
    def __init__(self, cards, answers, capacity=4):
        import test_synthetic_engine as shared

        self.visits = {}
        if len(CARDS[cards]) == 1:
            ranges = [("a", 0, len(KINDS))]
        else:
            ranges = [(stage.card.name, stage.first_layer, stage.stop_layer) for stage in split_layers(DEMAND, CARDS[cards], 0).stages]
        rows = RowFormat("bf16 x 3 streams", ELEMENTS * 2)
        ends = {name: FakeEndpoint(name) for name, *_ in ranges}
        self.kernels = [Kernel(first, stop, self.visits) for _, first, stop in ranges]
        stages = [ChainStage(StageSpec(name, first, stop), kernel, rows, rows, ends[name])
                  for (name, first, stop), kernel in zip(ranges, self.kernels)]
        bridge = ChainBridge(stages, len(KINDS), max_rows=16, handoff=lambda a, b, size: Handoff(a, b, size, pinned=True))
        self.ranges, self.backend = ranges, Execution(stages, bridge, None, capacity=capacity, context_size=128, batch_size=16,
                                                      vocabulary=VOCAB, min_prefill=4, close=bridge.close)
        features = FeatureCollector(SPEC, [s.spec for s in stages], self.kernels, capacity, DEPTH + 1)
        if answers is not None:
            self.backend.speculate(Drafter(features, answers), DEPTH, features=features, method="synthetic")
        self.recipe = shared.SharedPreparedRecipe(self.backend, {"default": None})
        self.model = shared.ModelDeployment("other", "other", "default", self.recipe.bind("default"), 128, processor=self.backend,
                                            scheduling={"max_sequences": capacity, "max_batch_tokens": 16, "prefill_chunk_size": 8})
        self.scheduler, self.requests = shared.ContinuousBatchScheduler([self.model]), []


class Execution(SpeculativeStagedExecution):
    def is_eos(self, token):
        return False


PROMPTS = [[(5 * i + 7 * j) % VOCAB for j in range(4 + 5 * i)] for i in range(5)]


@pytest.fixture(scope="module")
def answers():
    texts = []
    for prompt in PROMPTS:
        model = Model("one", None, capacity=1)
        [request] = model.submit(prompt, tokens=30)
        texts.append(finished(request)[0])
        model.close()
    assert len({tuple(text) for text in texts}) == len(texts) and all(len(set(text)) > 3 for text in texts)
    return texts


@pytest.mark.parametrize("cards", CARDS)
@pytest.mark.parametrize("speculative", [False, True])
def test_every_split_gives_the_tokens_of_one_device(cards, speculative, answers):
    model = Model(cards, [[*p, *a] for p, a in zip(PROMPTS, answers)] if speculative else None)
    got = [finished(request)[0][:24] for request in model.submit(*PROMPTS)]
    model.close()
    assert got == [answer[:24] for answer in answers]
    assert max(set().union(*(kernel.experts for kernel in model.kernels))) > 255       # an expert's id takes more than a byte
    if speculative:
        assert model.backend.speculation.statistics["accepted"] > 0


def test_the_planner_cuts_by_the_sizes_of_the_layers():
    """The dense ends are small: a card takes more of them than of the layers with experts."""
    for cards in ("two", "three"):
        stages = split_layers(DEMAND, CARDS[cards], 0).stages
        assert [stage.first_layer for stage in stages[1:]] == [stage.stop_layer for stage in stages[:-1]]
        assert len(stages) == len(CARDS[cards]) and not any(stage.missing for stage in stages)
        for stage in stages:
            held = range(stage.first_layer, stage.stop_layer)
            assert sum(DEMAND.fixed[i] + DEMAND.experts[i] for i in held) + DEMAND.every <= stage.card.bytes
    assert [(stage.first_layer, stage.stop_layer) for stage in stages] == [(0, 4), (4, 6), (6, 10)]


def test_stages_of_the_two_models_do_not_meet():
    """Rows of another shape are refused when the chain is built, before anything runs."""
    ends = FakeEndpoint("a"), FakeEndpoint("b")
    ours, theirs = RowFormat("bf16 x 3 streams", ELEMENTS * 2), RowFormat("fp32 or bf16", 4 * 2048 * 4)
    stages = [ChainStage(StageSpec("a", 0, 5), None, ours, ours, ends[0]), ChainStage(StageSpec("b", 5, 10), None, theirs, theirs, ends[1])]
    with pytest.raises(ValueError, match="the next reads"):
        ChainBridge(stages, 10, max_rows=4, handoff=Handoff)
