"""The B70: placement, native prefill and probe of the SYCL engine."""

from pathlib import Path
from contextlib import nullcontext
import re

import numpy as np
import pytest

from shifter.recipes.shifter.qwen4_moe.prompt_features import PromptFeatures

import shifter
from shifter.recipes.contracts import Artifact, RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.recipes.types.memory.offload import offload_parameters
from shifter.recipes.shifter.qwen4_moe import sycl
from shifter.recipes.shifter.qwen4_moe import sycl_prefill
from shifter.recipes.types.sycl.turn import Turn


def resolve_intel(sequences=1, memory=None, speculative=None):
    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq",
        "config": {"max_position_embeddings": 262144, "num_hidden_layers": 40, "mtp_draft_layers": 1},
    })
    profile = {
        "recipe": "shifter/qwen4_moe/sycl",
        "device_uuid": "868023e2-0000-0000-0600-000000000000", "context_size": 16384,
        "speculative": speculative or {"method": "none"}, "scheduling": {"max_sequences": sequences},
        "dev_overrides": {"expert_seed_tokens": 256}, "memory": memory or {},
    }
    return resolve_recipe(RecipeContext(artifact, profile, Path("."))), profile


def test_intel_primary_runs_on_sycl_only(monkeypatch):
    monkeypatch.setenv("SHIFTER_SYCL_WINDOWS", "1")
    binding, calls = object(), []
    monkeypatch.setattr(shifter, "_sycl_intel", binding, raising=False)
    monkeypatch.setattr(sycl_prefill, "configure_runtime", lambda: calls.append("configure"))
    plan, profile = resolve_intel()
    assert plan.recipe is sycl.RECIPE
    assert plan.configuration["offload"] == offload_parameters("intel", profile)
    assert plan.configuration["batch_size"] == 16384
    assert "stage_stop" not in plan.configuration
    assert calls == []
    assert plan.recipe.sycl_memory_backend() is binding
    assert calls == ["configure"]
    wide, _ = resolve_intel(8)
    assert wide.configuration["capacity"] == 8
    assert wide.configuration["batch_size"] == 8192


def test_experts_in_ram_use_the_store_that_the_native_prefill_reads():
    def store(limit, sequences=1, speculative=None, **memory):
        plan, _ = resolve_intel(sequences, {"vram_limit_gib": limit, "ram_limit_gib": 64, **memory}, speculative)
        return plan.configuration["memory"].get("expert_store")
    assert store(30) == "blocks"
    assert store(30, sequences=8) == "blocks"              # every sequence takes the native prefill
    assert store(30, speculative={"method": "mtp", "max_tokens": 3}) == "blocks"        # a drafter changes nothing about the prompt's path
    assert store(12) is None                               # the general prefill
    assert store(30, expert_store="partial") == "partial"
    assert "expert_store" not in resolve_intel()[0].configuration["memory"]


def test_shared_weight_plan_keeps_non_block_tensors_on_each_stage():
    from shifter.recipes.shifter.qwen4_moe.weight_layout import WeightPlan

    names = ("token_embd.weight", "blk.0.attn.weight", "blk.12.ffn.weight", "blk.24.ffn.weight", "output.weight")
    plan = WeightPlan(tuple((name, None) for name in names), 0)
    assert plan.unowned_indices(None) == set()
    assert plan.unowned_indices(range(12)) == {2, 3}
    assert plan.unowned_indices(range(12, 24)) == {1, 3}


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("tokens, window", [(35, 0), (10, 4)])
def test_only_one_thread_submits_during_a_native_prompt(monkeypatch, tokens, window, drafts):
    """The importer adopts state (its own kernels) only after the last layer of a window has been returned, and asks for the next
    window only after that; the session holds its thread in between. A method that requested features hears of each window then, too; the
    prompt runs the same way with and without one."""
    layers, log = 3, []

    class Session:
        def start(self, ids, size, layers, reader): log.append(("start", len(ids), size, layers, reader))
        def layer(self, unit): log.append(("layer", unit)); return {}
        def finish(self): log.append(("finish",)); return {"logits": [0.0], "seconds": 0.0, "miss_bytes": 0, "file_bytes": 0, "copied_dense_bytes": 0}
        def memory(self, *_): return {"arena": [0, 0, 0], "in_use_peak": 0, "device": 0, "shared": 0}
        def trim(self): pass

    class Device:
        def trim_scratch(self): return 0

    class Weights:
        device = Device()

    class Drafter:
        def prompt_features(self):
            return PromptFeatures((20, 24), "reader", window=lambda stage, first, rows: log.append(("window", stage, first, rows)))

    class Program:
        media_of, media_positions = (staticmethod(TEXT[name]) for name in ("media_of", "media_positions"))
        config = {"layer_types": ["linear_attention"] * layers}
        _tap_rings = {}
        weights = Weights()
        mtp = Drafter() if drafts else None
        _lock = Turn()
        def release_prefill_rows(self): pass
        def cancel_ahead(self): pass
        def settle_drafter(self): pass

    native = object.__new__(sycl_prefill.InProcessPrefill)
    native.__dict__.update(program=Program(), session=Session(), min_tokens=1, max_tokens=8192, direct=True, keep_memory=True,
                           enforce=True, fixed_share=True, learned={}, _bound={}, cap=0)
    monkeypatch.setattr(native, "window", lambda n: window)
    monkeypatch.setattr(native, "_residency", lambda: (0, 0))
    monkeypatch.setattr(native, "worth", lambda n, missed: True)
    monkeypatch.setattr(native, "_describe_experts", lambda fingerprint: None)
    monkeypatch.setattr(native, "_grant", lambda n: 0)
    monkeypatch.setattr(native, "_bind_states", lambda n, slot=0: None)
    monkeypatch.setattr(sycl_prefill, "begin_restore", lambda program, n, slot=0: None)
    monkeypatch.setattr(sycl_prefill, "finish_restore", lambda program, ids, read, parts, *rest, **named: log.append(("restore",)))
    monkeypatch.setattr(sycl_prefill, "adopt_layer", lambda program, layer, n, read, parts, windowed, slot=0: log.append(("adopt", layer, windowed)))
    native.prefill(list(range(tokens)))

    windows = -(-tokens // window) if window else 1
    expected = [("start", tokens, window, [20, 24] if drafts else [], "reader" if drafts else "")]
    for at in range(windows):
        rows = min(window, tokens - at * window) if window else tokens
        expected += [("layer", at * layers + layer) for layer in range(layers)]
        expected += [("adopt", layer, (at % 2 * window, rows, at == windows - 1) if window else None) for layer in range(layers)]
        expected += [("window", at % 2 * window, at * window, rows)] * drafts
    assert log == expected + [("layer", -1), ("restore",), ("finish",)]


CARDS = "868023e2-0000-0000-0600-000000000000", "868023e2-0000-0000-0700-000000000000"


def simulated_card(monkeypatch, uuid, log):
    """What one GPU runs, without the GPU: a model's lock, its native prefill and an encoder's native store."""
    from types import SimpleNamespace
    from shifter.recipes.shifter.qwen4_moe import sycl_prefill
    from shifter.recipes.types.sycl import turn, vision

    class Store:
        def __init__(self, *_, **__): log.append("open")
        def d2_run(self, value): log.append(value)

    monkeypatch.setattr(shifter, "_sycl_intel", SimpleNamespace(WeightStore=Store, HostLedger=lambda limit: limit), raising=False)
    monkeypatch.setattr("shifter.installation.gpu_probes.prepare_level_zero", lambda: None)
    monkeypatch.setattr(vision, "TowerEncoder", lambda native, *_: native.WeightStore("path"))
    model = turn.turn_of(uuid)
    prefill = object.__new__(sycl_prefill.InProcessPrefill)
    prefill.program = SimpleNamespace(_lock=model, cancel_ahead=lambda: None, settle_drafter=lambda: None)
    prefill._prefill = lambda ids, slot: log.append(ids)
    return SimpleNamespace(model=model, prefill=prefill,
                           encoder=vision.open_encoder(None, None, SimpleNamespace(uuid=uuid), 1, 1, "int8"))


def test_a_long_prompt_on_one_intel_gpu_does_not_hold_up_another(monkeypatch):
    from threading import Event, Thread

    log, started, finish = [], Event(), Event()
    first, second = (simulated_card(monkeypatch, uuid, log) for uuid in CARDS)
    log.clear()

    def long_prompt(ids, slot):
        started.set()
        finish.wait(20)

    def work():
        with second.model:
            log.append("step")
        second.prefill.prefill("prompt")
        second.encoder.d2_run("image")

    first.prefill._prefill = long_prompt
    busy, other = Thread(target=first.prefill.prefill, args=("long",)), Thread(target=work)
    busy.start()
    assert started.wait(20)
    other.start()
    other.join(5)
    progressed = list(log)
    finish.set()
    busy.join(20), other.join(20)
    assert progressed == ["step", "prompt", "image"]
    assert second.model.statistics()["waits"] == 0


def test_a_model_and_an_encoder_on_one_intel_gpu_alternate(monkeypatch):
    from threading import Thread

    log = []
    card = simulated_card(monkeypatch, CARDS[0], log)
    log.clear()
    encoder = Thread(target=card.encoder.d2_run, args=("image",))
    with card.model:
        with card.model:                                # re-entrant
            encoder.start()
            while not card.model._next.locked():        # the encoder is first in line now
                pass
        log.append("step")
    with card.model:                                    # the model's next step comes after the encoder
        log.append("next step")
    encoder.join()
    assert log == ["step", "image", "next step"]
    counted = card.model.statistics()
    assert counted["waits"] >= 1 and counted["waited_seconds"] >= counted["longest_wait_seconds"] > 0 and counted["reason"]


def test_a_failure_gives_the_intel_gpus_turn_back(monkeypatch):
    import gc
    from shifter.recipes.types.sycl.turn import _turns, turn_of

    card = simulated_card(monkeypatch, CARDS[0], [])

    def fails(ids, slot):
        raise RuntimeError("failed prompt")

    card.prefill._prefill = fails
    with pytest.raises(RuntimeError, match="failed prompt"):
        card.prefill.prefill("prompt")
    assert card.model._depth == 0 and not card.model._device.locked()
    assert turn_of(CARDS[0].replace("-", "")) is card.model and turn_of(CARDS[1]) is not card.model
    del card, fails
    gc.collect()
    assert not _turns                                   # closed models leave nothing behind


def test_a_model_whose_first_prompt_does_not_fit_is_refused_and_closed(monkeypatch):
    """SQ6_K_XL filled the card: the server reported itself ready, and every request failed."""
    from types import SimpleNamespace


    closed = []
    program = SimpleNamespace(weights=SimpleNamespace(expert_bytes=0, statistics=lambda: {"device_bytes": 29 << 30}), mtp=None, reset=lambda: None,
                              close=lambda: closed.append(True))

    def prefill(ids, slot=0):
        raise RuntimeError("SYCL allocation would exceed the shared GPU memory budget")

    class Execution(sycl.SyclExecution):
        def __init__(self, plan, program):
            self.program, self.context_size = program, 8192
            self._native_prefill = SimpleNamespace(min_tokens=64, max_tokens=8192, prefill=prefill, narrow=lambda: False, ledger=None)
            self.warm()
    config = dict.fromkeys(("artifact_path", "device_uuid", "optimized_prefill", "dflash2_path", "dflash2_tuning"), "")
    config |= dict(context_size=8192, capacity=1, mtp_depth=0, speculative="mtp", memory={}, cpu_offload=False)
    monkeypatch.setattr(sycl, "SyclProgram", lambda *args, **options: program)
    monkeypatch.setattr(sycl, "SyclExecution", Execution)
    monkeypatch.setattr(sycl, "prepare_execution", lambda execution, modes: execution)
    from shifter.recipes.types.memory.planner import CapacityError
    with pytest.raises(CapacityError, match="8191 tokens.*shared GPU memory budget.*29696 MiB.*vram_limit_gib"):
        sycl.RECIPE.prepare(SimpleNamespace(configuration=config, recipe_id="shifter/qwen4_moe/sycl", modes=("default",)))
    assert closed


@pytest.mark.parametrize("fits", (4096, 2048, 1024))
def test_a_nearly_full_card_takes_prompts_in_smaller_windows(caplog, fits):
    """SQ6_K_XL on 32 GB missed 6 MiB for a window of 8,192 tokens and did not start."""
    from types import SimpleNamespace

    ran, trimmed = [], []
    native = object.__new__(sycl_prefill.InProcessPrefill)
    native.__dict__.update(session=SimpleNamespace(trim=lambda: trimmed.append(True)), min_tokens=32, max_tokens=8192, full_card=True, direct=True,
                           learned={8192: (1, 1)}, last={}, map_tables=lambda: None)

    def prefill(ids, slot=0):
        if native.max_tokens > fits:
            raise RuntimeError("workspace needs 64 MiB more GPU memory and 23 MiB are free for it: weights 27568 MiB held of 0 MiB needed")
        ran.append((len(ids), native.window(len(ids))))
        return [0.0]
    native.prefill = prefill
    execution = object.__new__(sycl.SyclExecution)
    execution.context_size, execution._native_prefill = 49152, native
    execution.program = SimpleNamespace(mtp=None, MAX_CHUNK=8192, reset=lambda: None, keep_token_tables=lambda: None, release_prefill_rows=lambda: None,
                                        weights=SimpleNamespace(expert_bytes=0, statistics=lambda: {"device_bytes": 29 << 30},
                                                                device=SimpleNamespace(trim_scratch=lambda: 0)))
    if fits < native.LEAST_WINDOW:
        with pytest.raises(RuntimeError, match="cannot run a prompt of 8192 tokens"):
            execution.warm()
        return
    execution.warm()
    assert ran == [(8192, fits), (64, 0)] and execution._piece == native.max_tokens == fits and trimmed and not native.learned
    assert f"Prompts run {fits} tokens at a time instead of 8192" in caplog.text
    assert all(native.window(n) for n in range(fits + 1, 40000, 37))       # every longer prompt has its windows


class Ledger:
    """The card's ledger: SharedByteBudget as Python sees it."""
    def __init__(self, limit): self.limit, self.used, self.idle = limit, 0, []      # idle: what decode steps left in the scratch pool
    def allocate(self, size):
        from types import SimpleNamespace
        assert self.used + size <= self.limit
        self.used += size
        return SimpleNamespace(free=lambda: setattr(self, "used", self.used - size))
    def device(self, owed=0):
        """The store's view of it: what other regions are still owed is not free for the session."""
        from types import SimpleNamespace
        return SimpleNamespace(region_room=lambda name: self.limit - self.used - owed, charge_region=lambda name, size: self.allocate(size),
                               trim_scratch=lambda: self.idle.pop().free() if self.idle else None)


def test_the_prefill_session_is_charged_beside_the_engine():
    MIB = 1 << 20
    native, budgets = object.__new__(sycl_prefill.InProcessPrefill), []
    from types import SimpleNamespace
    native.__dict__.update(ledger=Ledger(1000 * MIB), full_card=True, fixed_share=True, fixed_need=0, token_need=1, slice=0, max_tokens=8192, margin=0,
                           arena=None, learned={}, session=SimpleNamespace(set_budget=lambda *a, **k: budgets.append((a[0] // MIB, k)), trim=lambda: None))
    native.program = SimpleNamespace(weights=SimpleNamespace(device=native.ledger.device()), release_prefill_rows=lambda: None, stage_prefill=None, chunk_prefill=None)
    native.ledger.allocate(400 * MIB)                                       # the engine's weights and state
    native._grant(100)
    assert budgets == [(536, {"keep": True})] and native.ledger.used == 936 * MIB      # all that is left but the engine's margin
    native._settle({"gpu_peak": 300 * MIB})
    assert native.ledger.used == 700 * MIB                                  # what it held at its peak stays charged
    native.ledger.allocate(290 * MIB)                                       # decoding grew: only the session's own room is left
    native._grant(100)
    assert budgets[-1][0] == 300
    native._settle()                                                        # the prompt failed
    assert native.ledger.used == 990 * MIB
    native.LEAST_WINDOW = 2048
    assert native.narrow() and native.ledger.used == 690 * MIB and native.max_tokens == 4096
    native.program.weights.device = native.ledger.device(owed=100 * MIB)    # a drafter that is not loaded yet keeps its bytes
    native._grant(100)
    assert budgets[-1][0] == 146


def test_decode_steps_and_the_prefill_session_take_turns_with_the_same_memory():
    """Many prompts at once: decode steps run between the chunks of a prompt, and the card has room for one of the two at a time."""
    from types import SimpleNamespace
    MIB = 1 << 20
    native, budgets, left = object.__new__(sycl_prefill.InProcessPrefill), [], []
    ledger = Ledger(1000 * MIB)
    native.__dict__.update(ledger=ledger, full_card=True, fixed_share=True, fixed_need=0, token_need=1, slice=0, max_tokens=8192, margin=0, arena=None,
                           learned={}, session=SimpleNamespace(set_budget=lambda *a, **k: budgets.append(a[0] // MIB), trim=lambda: None))
    stage = SimpleNamespace(held=3, leave=lambda slots: (left.append(slots), setattr(stage, "held", None)))
    native.program = SimpleNamespace(weights=SimpleNamespace(device=ledger.device()), release_prefill_rows=lambda: None, stage_prefill=None, chunk_prefill=stage)
    ledger.allocate(400 * MIB)
    native._grant(100)
    native.step_aside()                                     # a step asks while the prompt runs: its memory is in use
    assert ledger.used == 936 * MIB and not left
    native._settle({"gpu_peak": 500 * MIB})
    assert ledger.used == 900 * MIB
    native.step_aside()                                     # between two chunks: the state goes back to the engine before its memory does
    assert ledger.used == 400 * MIB and left == [(3,)]
    ledger.idle.append(ledger.allocate(450 * MIB))          # the step has ended and keeps its buffers for the next one
    native._grant(100)
    assert budgets[-1] == 536 and not ledger.idle           # the next chunk gets all of it, not what the idle buffers left
    native._settle({"gpu_peak": 500 * MIB})


def test_a_chunk_never_runs_in_the_session_without_its_memory():
    native = object.__new__(sycl_prefill.InProcessPrefill)
    native.__dict__.update(_grant=lambda n: None, _last_grant=(50 << 20, 80 << 20, 0, 0))
    with pytest.raises(MemoryError, match="needs 80 MiB of the GPU memory budget and 50 MiB are free"):
        native.lend(128)


def test_the_native_sessions_share_grows_with_the_expert_format():
    from types import SimpleNamespace
    weights = SimpleNamespace(_expert_banks=[(0, 1), (2, 3)], _extents={0: (0, 300 << 20), 1: (0, 100 << 20), 2: (0, 352 << 20), 3: (0, 209 << 20)})
    assert sycl_prefill.largest_layer(weights) == 561 << 20
    assert sycl_prefill.largest_layer(SimpleNamespace(_expert_banks=(), _extents={})) == 0      # every expert is on the card


@pytest.mark.parametrize("filled", (True, False))
def test_the_warm_up_fills_the_expert_cache_before_the_native_session_runs(caplog, filled):
    from types import SimpleNamespace


    log, execution = [], object.__new__(sycl.SyclExecution)

    def prefill(ids, slot=0):
        log.append(("native", len(ids)))
        return [0.0] if filled and "token" in log else None
    execution.program = SimpleNamespace(mtp=None, reset=lambda: log.append("reset"), advance_slots=lambda slots, ids: log.append("token"),
                                        keep_token_tables=lambda: log.append("tables"),      # behind every prompt that read experts
                                        weights=SimpleNamespace(statistics=lambda: {"device_bytes": 0}))
    execution.context_size = 8192
    execution._native_prefill = SimpleNamespace(min_tokens=1024, prefill=prefill, last={"fallback": "misses"}, map_tables=lambda: None, ledger=None)
    execution._program_prefill = lambda slot, chunk, *_: log.append(("general", len(chunk)))
    execution.warm()
    assert log == [("native", 8191), ("general", 8191), "token", "reset", "tables", ("native", 8191), "reset",
                   ("general", 64), "token", "reset", "tables"]
    assert ["misses" in record.getMessage() for record in caplog.records if record.levelname == "WARNING"] == [True] * (not filled)
    log.clear()
    execution._native_prefill = None        # its warm-up still sizes the cache for the longest prompt
    execution.warm()
    assert log == [("general", 8191), "token", "reset", "tables", ("general", 64), "token", "reset", "tables"]


@pytest.mark.parametrize("change, reason", [
    (dict(expert_store_bytes=0), "not in the block store.*other than blocks"),
    (dict(device_budget=12 << 30), "VRAM limit is too small.*at least 16 GiB"),
    (dict(capacity=4096), "4096 tokens is too short.*more than 6144")])
def test_a_model_without_the_native_prefill_says_why(monkeypatch, caplog, change, reason):
    from types import SimpleNamespace


    monkeypatch.setattr(sycl, "lane_formats", lambda *_: True)
    monkeypatch.setattr(sycl.SyclExecution, "_target_verifier", lambda self: None)
    monkeypatch.setattr(sycl.SyclExecution, "warm", lambda self: None)
    monkeypatch.setattr(sycl, "_MtpExecution", lambda *_, **__: None)
    monkeypatch.setattr(sycl.SharedSyclExecution, "kernel_runs", lambda self: [])
    values = dict(expert_store_bytes=20 << 30, device_budget=29 << 30, capacity=8192, mtp=None) | change
    weights = SimpleNamespace(reader=SimpleNamespace(banks={}, config={"num_hidden_layers": 40}), expert_bytes=20 << 30,
                              expert_store_bytes=values["expert_store_bytes"], device_budget=values["device_budget"])
    program = SimpleNamespace(weights=weights, mtp=values["mtp"], capacity=values["capacity"], slots=1, _host_stage_first=None,
                              config={"vocab_size": 10}, external_verification=lambda *_: None, has_media=lambda slot: False,
                              stage_prefill=None, chunk_prefill=None, window_runs={("one queue", "a reason"): 2})
    config = dict(context_size=values["capacity"], batch_size=4096, capacity=1, mtp_depth=0, device_uuid="", memory={}, optimized_prefill=True,
                  expert_adapt_rounds=512)
    off = sycl.native_prefill_off(config, program)
    execution = sycl.SyclExecution(SimpleNamespace(configuration=config), program)
    warning, = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert re.search(reason, off) and warning.endswith(off)
    assert execution._native_scores(0, [1] * 2000, 0, None, False) is None      # and every prompt reports it as a fallback
    assert execution.kernel_runs() == [("whole prompts", "prefill", "general", "", off, 1),
                                       ("verification passes", "verify", "one queue", "", "a reason", 2)]


@pytest.mark.parametrize("weights, form, repeatable, reason", [
    (dict(), None, True, ""), (dict(expert_bytes=1), None, True, "experts are not all"), (dict(cpu_expert_layers=(3,)), None, True, "experts are not all"),
    (dict(), "off", True, "=off"), (dict(), None, False, "not repeatable")])
def test_verification_passes_read_ahead_unless_there_is_a_reason(monkeypatch, weights, form, repeatable, reason):
    from types import SimpleNamespace


    monkeypatch.delenv("SHIFTER_NATIVE_CHAIN", raising=False)
    if form:
        monkeypatch.setenv("SHIFTER_NATIVE_CHAIN", form)
    log, program = [], object.__new__(sycl.SyclProgram)
    program.__dict__.update(stage_prefill=None, chunk_prefill=None, window_runs={}, snapshot_slots=8, _snapshots_armed=True, _batched=True, _gdn_layers={0: (SimpleNamespace(repeatable=repeatable), None)},
                            weights=SimpleNamespace(**dict(expert_bytes=0, cpu_expert_layers=()) | weights, kick=lambda: None,
                                                    device=SimpleNamespace(chain_begin=lambda rows, form: log.append((rows, form)))))
    program._chain_pass(8)
    assert reason in program.window_refusal() and bool(reason) == bool(program.window_refusal())
    assert log == ([] if reason else [(8, "readers")]) and program.chain_form == ("off" if reason else "readers")
    program._chain_pass(9)
    assert len(log) == (not reason) and sum(program.window_runs.values()) == 2


@pytest.mark.parametrize("layers, trees", [({0: True}, True), ({0: False}, False), ({}, True)])
def test_windows_can_be_draft_trees_wherever_the_experts_are(layers, trees):
    from types import SimpleNamespace
    program = object.__new__(sycl.SyclProgram)
    for weights in (dict(expert_bytes=0, cpu_expert_layers=()), dict(expert_bytes=1, cpu_expert_layers=(3,))):
        program.__dict__.update(weights=SimpleNamespace(**weights), _gdn_layers={layer: (SimpleNamespace(repeatable=kept), None) for layer, kept in layers.items()})
        assert program.takes_trees == trees


def test_a_model_with_the_native_prefill_has_no_reason_against_it(monkeypatch):
    from types import SimpleNamespace


    monkeypatch.setattr(sycl, "lane_formats", lambda *_: True)
    for budget, expert_bytes, store in ((0, 0, 0), (29 << 30, 0, 0), (29 << 30, 20 << 30, 21 << 30)):
        weights = SimpleNamespace(reader=SimpleNamespace(banks={}, config={"num_hidden_layers": 40}), expert_bytes=expert_bytes,
                                  expert_store_bytes=store, device_budget=budget)
        assert not sycl.native_prefill_off({"capacity": 1}, SimpleNamespace(weights=weights, mtp=None, capacity=8192, _host_stage_first=None))


@pytest.mark.parametrize("in_ram, pieces", [((), [8, 8, 4]), ((3,), [20])])
def test_a_short_prompt_is_cut_into_decode_steps_only_when_every_expert_is_on_the_card(in_ram, pieces):
    from types import SimpleNamespace


    ran, execution = [], object.__new__(sycl.SyclExecution)
    execution.speculative_program = None
    execution.program = SimpleNamespace(mtp=None, MAX_CHUNK=4096, BATCH_LIMIT=8, has_media=lambda slot: False,
                                        weights=SimpleNamespace(cpu_expert_layers=in_ram),
                                        advance=lambda piece, **_: ran.append(len(piece)) or [])
    execution._program_prefill(0, list(range(20)), 0, [19], False)
    assert ran == pieces


def test_prefill_rows_hold_only_the_latest_size():
    from types import SimpleNamespace


    held = []
    program = object.__new__(sycl.SyclProgram)
    program._rows, program._wide, program.width, program.streams = {}, False, 4, 2
    device = SimpleNamespace(create_rows=lambda n: held.append([size for size in program._rows if size > 8]) or SimpleNamespace(nbytes=n), bf16_residual_supported=lambda n: False)
    program.weights = SimpleNamespace(device=device, reader=SimpleNamespace(banks={}))
    for count in (8, 4096, 1594, 4096, 1599):
        program._step_rows(count)
    assert not any(held)                    # the previous size is gone before the new one is allocated
    program._step_rows(8)
    assert sorted(program._rows) == [8, 1599]


def test_the_general_prefill_takes_pieces_the_card_has_room_for(caplog):
    """With MTP on SQ4_K_XL and a 49,152-token context the first 8,192 tokens of a long prompt failed."""
    from types import SimpleNamespace


    log, execution, room = [], object.__new__(sycl.SyclExecution), 2048

    def advance(piece, scored_positions, slot, tap):
        if len(piece) > room:
            raise RuntimeError("SYCL allocation would exceed the shared GPU memory budget")
        log.append(len(piece))
        return [0.0] * len(scored_positions)
    weights = SimpleNamespace(device=SimpleNamespace(create_rows=lambda elements: object()))
    execution.program = SimpleNamespace(MAX_CHUNK=8192, BATCH_LIMIT=8, mtp=None, advance=advance, weights=weights, reset=lambda: log.append("reset"))
    execution.speculative_program, execution.context_size = None, 49152
    execution.fit_pieces()
    assert log == ["reset", "reset", 2048, 2048, "reset"] and "2048 tokens at a time" in caplog.text
    log.clear()
    execution._program_prefill(0, list(range(5000)), 0, [4999], False)
    assert log == [2048, 2048, 904]
    room = 100
    with pytest.raises(RuntimeError, match="cannot run a prompt.*shared GPU memory budget.*memory.vram_limit_gib"):
        execution.fit_pieces()


class _StageSession:
    """The native session of a stage as StagePrefill uses it: it keeps the chunks it was given."""

    def __init__(self, layers, last):
        self.layers, self.last, self.chunks, self.end, self.dropped = layers, last, [], 0, 0

    def start_chunk(self, tokens, first, rows, row_values, scores, layers, limit, reader):
        self.readers = [*getattr(self, "readers", ()), reader]
        assert first in (0, self.end)
        self.chunks.append((tokens.tolist(), first, scores))
        self.end = len(tokens)

    def layer(self, index):
        return {}

    def finish(self):
        done = {"seconds": 0, "miss_bytes": 0, "file_bytes": 0, "copied_dense_bytes": 0, "stats": {}, "logits": np.arange(4, dtype=np.float32)}
        return done if self.last else {**done, "rows": np.zeros((self.end - self.chunks[-1][1]) * 8, np.uint16)}

    def chunk_end(self):
        return self.end

    def drop_state(self):
        self.end, self.dropped = 0, self.dropped + 1

    def trim(self):
        pass


# What a program says of a prompt without images.
TEXT = {"has_media": lambda slot: False, "media_of": lambda slot: None, "media_positions": lambda slot, start, count: nullcontext()}


def _stage(monkeypatch, layers, last):
    from types import SimpleNamespace

    from shifter.recipes.shifter.qwen4_moe import sycl_prefill

    adopted = []
    monkeypatch.setattr(sycl_prefill, "adopt_layer", lambda program, layer, n, read, timings, windowed, slot=0: adopted.append((layer, n, windowed)))
    program = SimpleNamespace(config={"layer_types": ["linear_attention"] * 4, "hc_count": 4, "hidden_size": 2, "vocab_size": 4}, mtp=None,
                              capacity=4096, _history=[()], positions=[0], _tap_ring=None, _tap_rings={}, TAP_LAYERS={}, ple_layer=9, _failed=False, changes=0,
                              **TEXT, release_prefill_rows=lambda: None,
                              weights=SimpleNamespace(device=SimpleNamespace(trim_scratch=lambda: 0), host_inputs=SimpleNamespace(order=3)))
    session = _StageSession(layers, last)
    native = SimpleNamespace(program=program, session=session, layers=layers, lend=lambda n: 0, _bind_states=lambda n, slot=0: None, _bind_media=lambda slot: None, last={}, ledger=None, _settle=lambda held: None)
    return sycl_prefill.StagePrefill(native), program, session, adopted


def test_a_prompt_in_chunks_stays_on_the_native_prefill():
    """A single B70 took every chunk after the first through the general prefill: 4,924 tok/s instead of 12,483 in chunks of 4,096."""
    from types import SimpleNamespace

    log, execution = [], object.__new__(sycl.SyclExecution)
    chunks = SimpleNamespace(refusal=lambda slot, ids, start, outputs: "fewer than 32 tokens" if len(ids) < 32 else "", lead=lambda *_: None, leave=lambda slots: log.append("leave"),
                             run=lambda slot, ids, start, rows, outputs: log.append(("chunk", start, len(ids), outputs)) or [[0.5]] * len(outputs))
    execution.program = SimpleNamespace(chunk_prefill=chunks, cancel_ahead=lambda: None, settle_drafter=lambda: None)
    execution.context_size, execution.capacity, execution._prompt_paths = 8192, 2, {}
    execution._native_prefill = SimpleNamespace(min_tokens=32, prefill=lambda ids, slot=0: log.append(("whole", len(ids))) or [0.5], last={})
    none, last = np.empty(0, np.int32), lambda n: np.array([n - 1])
    assert execution._native_scores(1, [1] * 512, 0, none, True) == []                      # the prompt goes on: no scores, and not declined
    assert execution._native_scores(1, [1] * 512, 512, none, True) == []
    assert execution._native_scores(1, [1] * 40, 1024, last(40), True) == [[0.5]]
    assert execution._native_scores(1, [1] * 9, 1064, last(9), True) is None               # too short: the general one
    assert execution._native_scores(0, [1] * 600, 0, last(600), True) == [[0.5]]
    assert log == [("chunk", 0, 512, ()), ("chunk", 512, 512, ()), ("chunk", 1024, 40, (39,)), "leave", ("whole", 600)]


def test_the_session_steps_aside_for_the_general_prefill_on_a_nearly_full_card():
    """SQ6_K_XL on 32 GB: a prompt the session declined found 18 MiB free beside it."""
    from types import SimpleNamespace

    log, execution = [], object.__new__(sycl.SyclExecution)
    execution._native_prefill = SimpleNamespace(step_aside=lambda: log.append("aside"), _settle=lambda: log.append("back"))
    execution.speculative_program, execution._piece = None, 256
    execution.program = SimpleNamespace(BATCH_LIMIT=8, MAX_CHUNK=8192, has_media=lambda slot: False, weights=SimpleNamespace(
        cpu_expert_layers=(), device=SimpleNamespace(trim_scratch=lambda: log.append("trim"))), release_prefill_rows=lambda: log.append("rows"),
        advance=lambda piece, **_: log.append(len(piece)) or [])
    execution._program_prefill(0, [1] * 600, 0, [], False)
    assert log == [256, 256, 88]                    # room enough: the session keeps what it holds
    log.clear()
    execution._session_yields = True
    execution._program_prefill(0, [1] * 600, 0, [], False)
    execution._program_prefill(0, [1] * 8, 600, [], False)
    assert log == ["aside", 256, 256, 88, "rows", "trim", "back", 8] and execution._session_yields


def test_stage_prefill_continues_chunk_by_chunk(monkeypatch):
    stage, program, session, adopted = _stage(monkeypatch, range(0, 2), False)
    assert stage.run(0, list(range(1, 257)), 0, None, ()).shape == (256 * 8,)
    assert stage.run(0, list(range(257, 300)), 256, None, ()).shape == (43 * 8,)
    assert program.positions[0] == 299 and program._history[0] == (298, 299)
    tokens, first, scores = session.chunks[1]
    assert first == 256 and not scores and tokens[254:] == list(range(255, 300)) and not any(tokens[:254])
    assert adopted[-1] == (1, 299, (0, 43, True))
    assert stage.runs == {"": 2}


def test_stage_prefill_serves_a_method_that_reads_the_final_rows(monkeypatch):
    """The prompt path does not depend on the method; what it asked for is complete after every chunk, and only the last stage has it."""
    from types import SimpleNamespace

    from shifter.recipes.shifter.qwen4_moe.prompt_features import PromptFeatures

    for layers, last in ((range(0, 2), False), (range(2, 4), True)):
        stage, program, session, _ = _stage(monkeypatch, layers, last)
        log = []
        program.mtp = SimpleNamespace(prompt_features=lambda: PromptFeatures(
            reader="mtp" if last else "", window=lambda *at: log.append(at), finish=lambda ids, at, read: log.append((ids, at))))
        for start, count in ((0, 256), (256, 43)):
            assert stage.run(0, [1] * count, start, np.zeros(1) if last else None, ()) is not None
        assert session.readers == (["mtp"] * 2 if last else [""] * 2)
        assert log == ([(0, 0, 256), ([1] * 256, 0), (0, 256, 43), ([1] * 43, 256)] if last else []) and stage.runs == {"": 2}


def test_stage_prefill_says_why_it_declines(monkeypatch):
    stage, program, session, _ = _stage(monkeypatch, range(2, 4), True)
    ids = list(range(256))
    assert stage.run(0, ids, 0, np.zeros(1), (3,)) is None                     # a row in the middle
    assert stage.run(0, ids[:20], 0, np.zeros(1), (19,)) is None
    assert stage.run(0, ids, 256, np.zeros(1), (255,)) is None                 # nothing before it is held
    assert stage.run(0, ids, 0, np.zeros(1), (255,)).tolist() == [[0, 1, 2, 3]]
    stage.leave((0,))                                                         # the engine decoded a token
    assert session.dropped == 1 and stage.run(0, ids, 256, np.zeros(1), ()) is None
    assert stage.runs[""] == 1 and stage.runs["it continues a prompt that this prefill did not begin"] == 2


@pytest.mark.parametrize("layers, scored", [(range(0, 2), False), (range(2, 4), False), (range(4, 6), True)])
def test_only_the_last_stage_scores_whatever_positions_the_chain_names(layers, scored):
    from types import SimpleNamespace

    asked = []

    def finish():
        return dict(rows="rows", logits=np.ones(10, "<f4"), seconds=0, miss_bytes=0, file_bytes=0, copied_dense_bytes=0, stats=None)

    session = SimpleNamespace(start_chunk=lambda *args: asked.append(args), layer=lambda layer: {}, finish=finish)
    program = SimpleNamespace(config={"hc_count": 4, "hidden_size": 8, "layer_types": [0] * 6, "vocab_size": 10}, capacity=4096, positions=[0], mtp=None,
                              _history=[()], _tap_ring=None, _tap_rings={}, ple_layer=None, changes=0, **TEXT, release_prefill_rows=lambda: None,
                              weights=SimpleNamespace(host_inputs=SimpleNamespace(order=1), device=SimpleNamespace(trim_scratch=lambda: None)))
    stage = sycl_prefill.StagePrefill(SimpleNamespace(program=program, session=session, layers=range(0), lend=lambda rows: None,
                                                      _bind_states=lambda rows, slot=0: None, _bind_media=lambda slot: None, ledger=None,
                                                      _settle=lambda held: None))
    stage.layers, stage.last_stage = range(0), layers.stop == 6       # no layer state to adopt here
    result = stage.run(0, [1] * 64, 0, None if layers.start == 0 else "rows before", (3, 63) if not scored else (63,))
    assert stage.runs == {"": 1} and asked[0][4] is scored            # the native session is asked for scores by the last one only
    assert result.shape == (1, 10) if scored else result == "rows"


def test_a_prompt_with_images_keeps_the_native_prefill():
    """The session gets the image rows and the position of every cell once a prompt, and a text prompt after it clears them."""
    from types import SimpleNamespace

    from shifter.processing.media import MediaSpan, PromptMedia

    rows = np.arange(6, dtype=np.uint16).reshape(3, 2)
    media = PromptMedia((MediaSpan(2, rows, "digest"),), np.repeat(np.arange(8, dtype=np.int32)[:, None], 3, 1), 0)
    told, slots = [], {0: media}
    prefill = object.__new__(sycl_prefill.InProcessPrefill)
    prefill.program = SimpleNamespace(media_of=slots.get)
    prefill.session = SimpleNamespace(set_media=lambda positions, spans: told.append((positions.shape, spans)))
    for slot in (0, 0, 1, 1):
        prefill._bind_media(slot)
    assert [shape for shape, _ in told] == [(8, 3), (0, 3)] and told[1][1] == []
    (start, values), = told[0][1]
    assert start == 2 and np.array_equal(values, rows)
