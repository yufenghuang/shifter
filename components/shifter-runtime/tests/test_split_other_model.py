"""A second model on the shared layer split, from its profile to its tokens (Review 006, R08).

It is the synthetic model of test_other_model.py: three residual streams, ten of 512 experts, dense layers at both ends, no table on the first
stage, a vocabulary of 48. It supplies a `SplitModel` and a program with the native engine's stage interface. Resolution, preparation, the
stages, their kernels, the chain, the split head and the speculation are the ones that Qwen4 uses, so its text must not depend on the split."""
import ctypes
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.configuration import Profile
from shifter.recipes.contracts import Artifact, RecipeContext, RecipePlan
from shifter.recipes.drafting import DrafterDeclaration, DrafterNeeds, DraftRequest
from shifter.recipes.features import FeatureSpec
from shifter.recipes.resolution import resolve_recipe
from shifter.recipes.split import kernels, prepare
from shifter.recipes.split.model import Drafting, EngineRounds, SplitGeometry, SplitModel
from shifter.recipes.split.recipe import LayerSplitRecipe
from test_other_model import KINDS, PROMPTS, STREAMS, VOCAB, WIDTH, Kernel, bf16, matrix
from test_synthetic_engine import Engine, finished

ELEMENTS, CARDS = STREAMS * WIDTH, {"a": "0" * 31 + "a", "b": "0" * 31 + "b", "c": "0" * 31 + "c"}
SPEC = FeatureSpec(layers=(3, 8), representation="block-input", elements=WIDTH, history=40)


def bits(values):
    return (np.ascontiguousarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def floats(values):
    return (np.asarray(values, np.uint16).astype(np.uint32) << 16).view(np.float32)


class Program:
    """What `NativeStage` and `NativeKernel` ask of a program, for one range of layers."""

    experts_tiered = kv_streamed = False
    vocabulary = VOCAB

    def __init__(self, layers, sequences):
        self.first, self.stop, self.sequences = layers[0], layers[-1] + 1, sequences
        self.kernel = Kernel(self.first, self.stop, {})
        self.kernel.taps, self.positions, self.windows, self.rows, self.entering = (), [0] * sequences, {}, None, None
        self.export, self.features, self.drafts = None, None, {}
        self._allocation_budget = SimpleNamespace(device_used=0, device_peak=0, overhead=0, host_used=0, device_limit=1, host_limit=1)
        for slot in range(sequences):
            self.reset(slot)

    def reset(self, slot):
        self.kernel.reset(slot)
        self.positions[slot] = 0
        self.windows.pop(slot, None)

    # ---- rows between stages: BF16 in host memory
    def _allocate_stage_rows(self, size):
        return np.zeros(size // 2, np.uint16)

    def _set_stage_rows(self, rows):
        self.rows = rows

    def _stage_row_view(self, rows):
        return rows

    def _set_layer_split(self, first):
        assert first == self.first and self.stop == len(KINDS)

    def _set_layer_split_input(self, rows):
        self.entering = np.array(rows)

    def _run(self, work, final, keep=None):
        """``work``: (slot, token) of every row. The streams that leave, or the head input of each row."""
        source = self.rows if not final else self.entering if self.entering is not None else self.rows
        done = []
        for row, (slot, token) in enumerate(work):
            streams = (matrix(6, token, STREAMS, WIDTH) if self.first == 0 else
                       floats(source[row * ELEMENTS:(row + 1) * ELEMENTS]).reshape(STREAMS, WIDTH))
            if keep is not None:
                keep(slot)
            done.append(self._record(slot, streams))
            self.positions[slot] += 1
        self.entering = None
        if not final:
            self.rows[:len(work) * ELEMENTS] = bits(np.stack(done)).ravel()
        return bf16(np.stack(done).mean(1))

    def _record(self, slot, streams):
        """One row through the layers, with the block inputs that a drafter reads."""
        at, layers = self.positions[slot], self.kernel.layers
        for layer in layers:
            if self.features is not None and layer in self.recorded:
                self.features[slot, self.recorded.index(layer), at % 4096] = bits(streams.mean(0))
            self.kernel.layers = (layer,)
            streams = self.kernel._row(slot, at, streams)
        self.kernel.layers = layers
        return streams

    def _scores(self, hidden):
        return (hidden @ matrix(7, WIDTH, VOCAB)).astype(np.float32)

    # ---- steps
    def execute_staged(self, ids, start, outputs, first, stop, _, __, slot):
        assert (first, stop, start) == (self.first, self.stop, self.positions[slot])
        hidden = self._run([(slot, token) for token in ids], stop == len(KINDS))
        return self._scores(hidden[list(outputs)]) if outputs else None

    def execute_stage_batch(self, slots, ids, first, stop):
        self._run(list(zip(slots, ids)), False)

    def execute(self, ids, start, outputs, slot=0):
        return self._scores(self._run([(slot, ids[0])], True))[list(outputs)]

    def execute_argmax(self, ids, start, _, __):
        self.hidden = self._run([(0, ids[0])], True)
        return int(self._scores(self.hidden)[0].argmax())

    def execute_decode_batch_argmax(self, slots, ids):
        return [int(row.argmax()) for row in self._scores(self._run(list(zip(slots, ids)), True))]

    def execute_decode_batch(self, slots, ids, address):
        rows = self._scores(self._run(list(zip(slots, ids)), True))
        ctypes.memmove(address, rows.ctypes.data, rows.nbytes)

    # ---- a part of the head
    def _set_head_export(self, on, first=0, stop=0):
        self.export = (first, stop) if on else None

    def _head_input(self):
        return bits(self.hidden[0])

    def _project_head(self, hidden, first, stop):
        return self._scores(floats(hidden))[first:stop]

    def _head_winner(self, hidden, first, stop):
        scores = self._project_head(hidden, first, stop)
        return float(scores.max()), first + int(scores.argmax())

    def _take_head_best(self):
        return self._head_winner(self._head_input(), *self.export)

    # ---- windows
    def _verify(self, slots, tokens, width, final):
        self.windows.update({slot: [] for slot in slots})
        state = self.kernel.state

        def keep(slot):
            self.windows[slot].append((self.positions[slot], {k: len(v) if isinstance(v, list) else v for k, v in state[slot].items()}))
        return self._run([(slot, tokens[i * width + j]) for i, slot in enumerate(slots) for j in range(width)], final, keep)

    def adopt_proposals(self, slots, tokens, width):
        assert len(tokens) == len(slots) * width

    def verify_stage_batch(self, slots, tokens, width, first, stop):
        self._verify(slots, tokens, width, False)

    def verify_greedy(self, slots, tokens, width):
        return [int(row.argmax()) for row in self._scores(self._verify(slots, tokens, width, True))]

    def verify(self, slot, window, scores=None):
        rows = self._scores(self._verify([slot], window, len(window), True))
        if scores is None:
            return rows

    def commit_batch(self, slots, counts):
        for slot, count in zip(slots, counts):
            before = self.windows.pop(slot)
            if count < len(before):
                self.positions[slot], old = before[count]
                self.kernel.state[slot] = {k: self.kernel.state[slot][k][:v] if isinstance(v, int) else v for k, v in old.items()}

    def commit(self, slot, count):
        self.commit_batch([slot], [count])

    def record_features(self, layers):
        self.recorded = list(layers)
        self.features = np.zeros((self.sequences, len(layers), 4096, WIDTH), np.uint16)
        return self.features.ctypes.data


class ScoreRows(np.ndarray):
    def data_ptr(self):
        return self.ctypes.data


class Owner:
    """One prepared stage, as a recipe for one card returns it."""

    arbitration, chained_steps = None, True

    def __init__(self, plan):
        c = plan.configuration
        self.program, self.execution, self.processor = Program(c["owned_layers"], c["capacity"]), self, self
        self._score_pool, self.closed = SimpleNamespace(reserve=lambda *_: None), False

    def capabilities(self, mode):
        return {"kv_cache_dtype": "none"}

    def _score_buffer(self, count):
        return np.zeros((count, VOCAB), np.float32).view(ScoreRows)

    def is_eos(self, token):
        return False

    def memory_statistics(self):
        return {}

    def close(self):
        self.closed = True


class StageRecipe:
    supports_resource_limits, priority = True, 1

    def __init__(self, engine):
        self.id, self.runtime_type = f"synthetic/{engine}", engine

    def supports(self, context):
        return True

    def resolve(self, context):
        p = context.profile
        return RecipePlan(self.id, self.runtime_type, "synthetic", context.artifact.modes, {
            "owned_layers": p["dev_overrides"]["owned_layers"], "capacity": p["scheduling"]["max_sequences"], "precision": {},
            "context_size": p["context_size"], "batch_size": 16, "artifact_path": "model"}, {}, self)

    def prepare(self, plan, budget=None):
        return Owner(plan)


class Drafter:
    """Reads the rows of every committed token, and proposes some right and some wrong tokens."""

    def __init__(self, features, answers):
        self.features, self.answers, self.right, self.history, self.read = features, answers, cycle((3, 0, 1, 3, 2)), {}, {}
        self.rows = 0

    def reset(self, slot):
        self.history[slot], self.read[slot] = [], 0

    def extend(self, slot, tokens, start):
        self.history[slot] += map(int, tokens)

    commit = lambda self, slot, tokens: self.history[slot].extend(tokens)       # noqa: E731

    def draft_batch(self, slots, pending, count, overlapped=False):
        drafts = []
        for slot, token in zip(slots, pending):
            known = [*self.history[slot], token]
            for _, rows in self.features.rows(slot, self.read[slot], len(known) - 1):
                self.read[slot] += rows.shape[1]
                self.rows += int(np.count_nonzero(rows.any(-1)))
            rest = next(a[len(known):] for a in self.answers if a[:len(known)] == known)
            good = next(self.right)
            drafts.append([rest[i] if i < min(good, len(rest)) else (known[-1] + i + 1) % VOCAB for i in range(count)])
        return drafts

    def close(self):
        pass


class SyntheticDrafting(Drafting):
    answers = ()

    def resolve(self, profile, config):
        depth = profile["speculative"].get("max_tokens", 0) if profile.get("speculative", {}).get("method") == "mtp" else 0
        return DraftRequest("mtp" if depth else "none", depth, requested=True)

    def declare(self, request, overrides, layers):
        return DrafterDeclaration("companion", DrafterNeeds(features=SPEC, max_window=request.depth + 1), dict.fromkeys(("cuda", "hip")))

    def rounds(self, backend):
        return EngineRounds(window=8, pass_rows=8, recovery="the state before every row")

    def drafter(self, execution, declaration, card, features, depth, speculation, window):
        self.built = Drafter(features, self.answers)
        return self.built, None


MODEL = SplitModel({engine: StageRecipe(engine) for engine in ("cuda", "hip")},
                   lambda config: SplitGeometry(len(KINDS), VOCAB, WIDTH, ELEMENTS), lambda *_: None, SyntheticDrafting())
RECIPE = LayerSplitRecipe("synthetic/layer-split", "synthetic", "synthetic-file", lambda: MODEL)
RECIPE.layer_stages = True


class SplitEngine(Engine):
    def __init__(self, monkeypatch, cards, stops, capacity=1, head=None, depth=0):
        profile = {"model": "model", "context_size": 128, "scheduling": {"max_sequences": capacity},
                   "speculative": {"method": "mtp", "max_tokens": depth} if depth else {"method": "none"},
                   "memory": {"ram_limit_gib": 8, "backing": {"experts": "device"}},
                   "layer_split": {"stages": [{"backend": "hip" if card == "b" else "cuda", "device_uuid": CARDS[card], "stop_layer": stop,
                                               "vram_limit_gib": 4} for card, stop in zip(cards, stops)]}}
        if head:
            profile["layer_split"]["head_rows"] = {"rows": head}
        artifact = Artifact(Path("model"), "synthetic", False, {"default": None}, {"artifact_format": "synthetic-file", "config": {}})
        profile = Profile.model_validate(profile).model_dump(exclude_unset=True)
        self.plan = resolve_recipe(RecipeContext(artifact, profile, Path(".")), [RECIPE])
        native = SimpleNamespace(rows_to_bf16=lambda rows, out: np.copyto(out, bits(rows)))
        budget = SimpleNamespace(memory=None, prepare=lambda plans, build: [SimpleNamespace(plan=p, owner=(o := build(p, i, None)), close=o.close)
                                                                            for i, p in enumerate(plans)],
                                 ledger=SimpleNamespace(host=lambda: SimpleNamespace(limit=1 << 40, subgrant=lambda size: None)))
        monkeypatch.setattr("shifter.runtime.budgets.BudgetEngine", lambda *_, **__: budget)
        monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", lambda _: None)
        monkeypatch.setattr("shifter.recipes.split.stages.native_module", lambda _: native)
        monkeypatch.setattr(prepare, "native_module", lambda _: native)
        for module in (prepare, kernels):
            monkeypatch.setattr(module, "device_uuids", lambda _: tuple(CARDS.values()))
        monkeypatch.setattr(kernels, "clock_keeper", lambda *_: None)
        import test_synthetic_engine as shared

        self.recipe = RECIPE.prepare(self.plan)
        self.backend = self.recipe.execution
        self.backend.create_sampler = None          # the native sampler is compiled; the host's gives the same greedy text
        self.model = shared.ModelDeployment("other", "other", "default", self.recipe.bind("default"), 128, processor=self.backend,
                                            scheduling={"max_sequences": capacity, "max_batch_tokens": 16, "prefill_chunk_size": 8})
        self.scheduler, self.requests = shared.ContinuousBatchScheduler([self.model]), []


@pytest.fixture(scope="module")
def answers():
    """The text of a plain loop over all layers, without any of the shared code."""
    texts = []
    for prompt in PROMPTS:
        program, text = Program(range(len(KINDS)), 1), list(prompt)
        program.rows = np.zeros(ELEMENTS, np.uint16)
        for at in range(len(prompt) + 29):
            token = program.execute_argmax([text[at]], at, 0, 0)
            if at + 1 >= len(text):
                text.append(token)
        texts.append(text)
    assert len({tuple(text[-20:]) for text in texts}) == len(texts)
    return texts


SPLITS = [("ab", (4, 10)), ("ba", (6, 10)), ("abc", (3, 6, 10)), ("aba", (2, 7, 10))]


@pytest.mark.parametrize("cards,stops", SPLITS, ids=lambda value: "".join(map(str, value)))
@pytest.mark.parametrize("capacity,head,depth", [(1, False, 0), (1, True, 0), (4, False, 0), (4, True, 0), (1, False, 3), (4, False, 3)])
def test_another_model_gives_its_own_text_on_every_split(cards, stops, capacity, head, depth, answers, monkeypatch):
    MODEL.drafting.answers = answers
    parts = [16] + [0] * (len(cards) - 2) + [VOCAB - 16] if head else None
    engine = SplitEngine(monkeypatch, cards, stops, capacity, parts, depth)
    owners = [stage.prepared for stage in engine.backend.stages]
    got = [finished(request) for request in engine.submit(*PROMPTS, tokens=24)]
    engine.close()
    engine.recipe.close()
    assert [tokens for tokens, _ in got] == [text[len(prompt):][:24] for prompt, text in zip(PROMPTS, answers)]
    assert all(owner.closed for owner in owners)
    if depth:
        assert engine.backend.speculation.statistics["accepted"] and MODEL.drafting.built.rows


def test_what_the_model_or_its_program_cannot_do_is_refused_before_anything_loads(monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(StageRecipe, "prepare", lambda *_: pytest.fail("a stage was loaded"))
    with pytest.raises(ValueError, match="invalid layer coverage"):
        SplitEngine(monkeypatch, "ab", (4, 9))
    with pytest.raises(ValueError, match="one multiple of 16 per participant"):
        SplitEngine(monkeypatch, "ab", (4, 10), head=[8, 40])
    with pytest.raises(ValueError, match="block inputs"):
        monkeypatch.setattr("test_split_other_model.SPEC", replace(SPEC, elements=ELEMENTS))
        SplitEngine(monkeypatch, "ab", (4, 10), depth=3)
    monkeypatch.setattr(RECIPE, "_model", replace(MODEL, geometry=lambda config: SplitGeometry(len(KINDS), VOCAB, WIDTH, ELEMENTS, 3, "a table")))
    with pytest.raises(ValueError, match="at least the first 3 layers: a table"):
        SplitEngine(monkeypatch, "ab", (2, 10))
    monkeypatch.setattr(RECIPE, "_model", replace(MODEL, drafting=None))
    with pytest.raises(ValueError, match="no speculative decoding"):
        SplitEngine(monkeypatch, "ab", (4, 10), depth=3)
