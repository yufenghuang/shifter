from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.configuration import Profile
from shifter.recipes.contracts import Artifact, DecodeToken, ExecutionBatch, RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.recipes.stages import StagedExecution


@pytest.mark.parametrize("width, mib", [(2048, 1536), (4096, 3072), (8192, 3072)])
def test_partial_reserves_scratch_before_expert_placement(width, mib):
    from shifter.recipes.split.stages import SyclStage

    calls = []
    weights = SimpleNamespace(expert_bytes=1, prepare_partial=calls.append)
    program = SimpleNamespace(weights=weights, prefill_workspace_bytes={2048: 1536 << 20, 4096: 3 << 30, 8192: 3 << 30}.get, slots=1,
                              capacity=64, slot_bytes=lambda capacity: 128)
    stage = SyclStage(None, SimpleNamespace(execution=SimpleNamespace(program=program)), width)
    stage.prepare_partial()
    assert calls == [(mib << 20) + 128]


def test_sycl_stage_reserves_only_its_owned_sequence_state():
    from shifter.recipes.shifter.qwen4_moe.weight_layout import sequence_slot_bytes

    config = {
        "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
        "linear_num_value_heads": 8,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 4,
        "num_key_value_heads": 2,
        "indexer_budget": 1024,
        "indexer_compress_ratio": 4,
    }
    capacity = 262144
    complete = sequence_slot_bytes(config, capacity, 8192)
    owned = sequence_slot_bytes(config, capacity, 8192, owned={0, 1})
    streamed = sequence_slot_bytes(config, capacity, 8192, owned={0, 1}, host_qsa={1})
    assert 2 * owned - complete == 1 << 20
    assert owned - streamed == 2 * 516 * capacity


@pytest.mark.parametrize("partial", [False, True])
def test_staged_profile_resolves_contiguous_owned_layers(monkeypatch, partial):
    from shifter.recipes.split import resolve as staged

    child_profiles = []

    def resolve_child(context, recipes):
        child_profiles.append(context.profile)
        assert [recipe.id for recipe in recipes] == [context.profile["recipe"]]
        return SimpleNamespace(configuration={"precision": {},
            "context_size": 8512, "batch_size": context.profile["scheduling"].get("prefill_chunk_size", 2072),
        })

    monkeypatch.setattr(staged, "resolve_recipe", resolve_child)
    profile = Profile.model_validate({
        "model": "model.gguf",
        "memory": {"ram_limit_gib": 64},
        "layer_split": {"head_rows": 108000, "stages": [
            {"backend": "hip", "device_uuid": "00000000-0300-0000-0000-000000000000",
             "stop_layer": 20, "vram_limit_gib": 6},
            {"backend": "cuda", "device_uuid": "b6678f7a-8dc7-2233-1a8c-f86423406257",
             "stop_layer": 40, "vram_limit_gib": 6},
        ]},
    })
    if partial:
        for stage in profile.layer_split.stages:
            stage.expert_ram_mib = 6400
    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq", "config": {"vocab_size": 248320, "num_hidden_layers": 40,
                                                                   "hidden_size": 2048, "hc_count": 4},
    })
    context = RecipeContext(artifact, profile.model_dump(exclude_unset=True), Path("."))
    plan = resolve_recipe(context)
    assert plan.recipe_id == "shifter/qwen4_moe/layer-split"
    assert [p["dev_overrides"]["owned_layers"] for p in child_profiles] == [
        list(range(20)), list(range(20, 40))]
    assert sum(stage.host_bytes for stage in plan.configuration["stages"]) == (20 if partial else 64) << 30
    assert plan.configuration["partial"] is partial
    assert not child_profiles[-1]["cuda_graphs"]
    if partial:
        assert [p["memory"]["expert_ram_mib"] for p in child_profiles] == [6400, 6400]
        assert all(p["memory"]["expert_store"] == "partial" for p in child_profiles)
        assert not any(p["memory"]["cpu_experts"] for p in child_profiles)
    assert all(stage.device_bytes == 6 << 30 for stage in plan.configuration["stages"])
    assert [p["recipe"] for p in child_profiles[:2]] == ["shifter/qwen4_moe/hip", "shifter/qwen4_moe/cuda"]
    context.profile["scheduling"] = {"prefill_chunk_size": 8192}
    wavefront = resolve_recipe(context)
    assert wavefront.configuration["batch_size"] == 8192
    assert wavefront.configuration["prefill_width"] == 2048
    assert [p["scheduling"]["prefill_chunk_size"] for p in child_profiles[-2:]] == [2048, 2048]
    topology = context.profile["layer_split"]
    context.profile["context_size"] = 262144
    assert resolve_recipe(context).configuration["prefill_width"] == (2688 if partial else 2048)
    for stage in topology["stages"]:
        stage["vram_limit_gib"] = 8
    assert resolve_recipe(context).configuration["prefill_width"] == (4096 if partial else 2048)
    for stage in topology["stages"]:
        stage["vram_limit_gib"] = 6
    del context.profile["context_size"]
    topology["prefill_stage_tokens"] = 8192
    assert resolve_recipe(context).configuration["prefill_width"] == 8192
    topology["prefill_stage_tokens"] = 4096
    topology["prefill_stage_edge_tokens"] = 2048
    edged = resolve_recipe(context).configuration
    assert (edged["batch_size"], edged["prefill_width"], edged["prefill_edge_width"]) == (8192, 4096, 2048)
    for narrow in (4096, 8):    # not narrower than the stage width, or too narrow to rebalance a final chunk
        topology["prefill_stage_edge_tokens"] = narrow
        with pytest.raises(ValueError, match="prefill_stage_edge_tokens"):
            resolve_recipe(context)
    topology["prefill_stage_edge_tokens"] = 2048
    context.profile["scheduling"]["prefill_chunk_size"] = 4096   # stage width = logical chunk: the pipeline still runs
    equal = resolve_recipe(context).configuration
    assert (equal["batch_size"], equal["prefill_width"], equal["prefill_edge_width"]) == (4096, 4096, 2048)
    context.profile["scheduling"]["prefill_chunk_size"] = 8192
    del topology["prefill_stage_edge_tokens"]
    topology["prefill_stage_tokens"] = 8192
    context.profile["scheduling"]["prefill_chunk_size"] = 4096
    with pytest.raises(ValueError, match="prefill chunk of at least"):
        resolve_recipe(context)
    topology["prefill_stage_tokens"] = 9
    with pytest.raises(ValueError, match="rebalance the final prefill chunk"):
        resolve_recipe(context)
    del topology["prefill_stage_tokens"]
    for change in ({"layer_split": {**topology, "retain_wide_expert_staging": True}},
                   {"memory": {**context.profile["memory"], "backing": {"engram": "device"}}},
                   {"memory": {**context.profile["memory"], "backing": {"experts": "file"}, "ssd_offload": True}},
                   {"memory": {**context.profile["memory"], "cpu_experts": True}},
                   {"memory": {**context.profile["memory"], "prefix_cache_mib": 2048}}):
        with pytest.raises(ValueError, match="does not support this yet"):
            resolve_recipe(RecipeContext(artifact, {**context.profile, **change}, Path(".")))
    with pytest.raises(ValueError, match="needs the target's MTP draft weights"):
        resolve_recipe(RecipeContext(artifact, {**context.profile, "speculative": {"method": "mtp"}}, Path(".")))
    del context.profile["scheduling"]
    if not partial:
        from copy import deepcopy
        resident_profile = deepcopy(context.profile)
        resident_profile["memory"]["backing"] = {"experts": "device"}
        for stage in resident_profile["layer_split"]["stages"]:
            stage["vram_limit_gib"] = 16
        resident = resolve_recipe(RecipeContext(artifact, resident_profile, Path(".")))
        assert resident.configuration["resident_experts"]
        assert [p["memory"]["backing"]["experts"] for p in child_profiles[-2:]] == ["device", "device"]

        assert child_profiles[-1]["cuda_graphs"]
        resolve_recipe(RecipeContext(artifact, {**resident_profile, "cuda_graphs": False}, Path(".")))
        assert not child_profiles[-1]["cuda_graphs"]
    stages = context.profile["layer_split"]["stages"]
    for stage, grant in zip(stages, (9, 11)):               # each stage's own part of the RAM grant
        stage["ram_limit_gib"] = grant
    assert [stage.host_bytes >> 30 for stage in resolve_recipe(context).configuration["stages"]] == [9, 11]
    for wrong in (None, 60, 6) if partial else (None, 60):  # not on every stage, over the grant, no room beside the pool
        stages[0]["ram_limit_gib"] = wrong
        with pytest.raises(ValueError, match="ram_limit_gib of the stages"):
            resolve_recipe(context)
    for stage in stages:
        del stage["ram_limit_gib"]
    if partial:
        second = context.profile["layer_split"]["stages"][1]
        grant = second.pop("expert_ram_mib")
        with pytest.raises(ValueError, match="bounded expert RAM pools on every stage"):
            resolve_recipe(context)
        second["expert_ram_mib"] = grant
    context.profile["layer_split"]["stages"][1]["stop_layer"] = 39
    with pytest.raises(ValueError, match="layer coverage"):
        resolve_recipe(context)


def test_staged_execution_handoffs_and_drains_before_reuse():
    events = []
    edge = object()

    class Stage:
        def __init__(self, name):
            self.name = name

        def reset(self):
            events.append(("reset", self.name))

        def prefill(self, ids, start, outputs, incoming, outgoing):
            events.append((self.name, incoming, outgoing))
            if incoming is not None:
                return np.array([[0, 1, 2]])

    class Bridge:
        def begin_prefill(self):
            events.append("prefill")

        def prefill_edge(self, index):
            assert index == 0
            return edge

        def decode(self, token, position, *, greedy, scored):
            assert greedy and scored
            events.append(("decode", token, position))
            return 1

        def drain(self):
            events.append("drain")

    execution = StagedExecution((Stage("first"), Stage("last")), Bridge(), None,
                                context_size=8, batch_size=4, vocabulary=3, min_prefill=2,
                                close=lambda: events.append("close"))
    assert execution.reserve(1) == [0]
    batch = ExecutionBatch([1, 2], [0, 1], [0, 0], [0, 1], request_argmax=True, return_scores=False)
    assert execution.execute_batch(batch, mode="default").greedy_tokens == (2,)
    with pytest.raises(ValueError, match="leased sequence"):
        execution.execute_token(DecodeToken(2, 1, 0, True, False), mode="default")
    assert execution.execute_token(DecodeToken(2, 2, 0, True, False), mode="default").greedy_tokens == (1,)
    assert execution.frontiers() == [3]
    execution.release([0])
    assert execution.reserve(1) == [0]
    assert execution.frontiers() == [0]
    execution.close()
    assert events == [("reset", "first"), ("reset", "last"), "prefill", ("first", None, edge),
                      ("last", edge, None), ("decode", 2, 2), "drain", ("reset", "first"),
                      ("reset", "last"), "drain", "close"]


def test_first_and_last_batches_use_the_narrow_edge_width():
    seen = []

    class Bridge:
        defers_prefill = True

        def begin_prefill(self, pipelined=False):
            seen.append(("begin", pipelined))

        def prefill_chunks(self, chunks, defer=False):
            seen.append(([(len(ids), start, outputs) for ids, start, outputs in chunks], defer))
            return np.zeros((1, 8)) if not defer else None

        def drain(self):
            pass

    stage = SimpleNamespace(reset=lambda slot=0: None)
    execution = StagedExecution((stage, stage), Bridge(), None, context_size=40, batch_size=12, vocabulary=64,
                                min_prefill=2, prefill_width=6, edge_width=4, close=lambda: None)
    assert execution.reserve(1) == [0]
    for first, count, scored in ((0, 12, False), (12, 12, False), (24, 6, True)):
        outputs = [0] * (count - 1) + [int(scored)]
        batch = ExecutionBatch(range(first, first + count), range(first, first + count), [0] * count, outputs,
                               request_argmax=False, return_scores=True)
        execution.execute_batch(batch, mode="default")
    assert seen == [("begin", True), ([(4, 0, []), (4, 4, []), (4, 8, [])], True),
                    ("begin", True), ([(6, 12, []), (6, 18, [])], True),
                    ("begin", True), ([(4, 24, []), (2, 28, [1])], False)]

    # stage width equal to the logical chunk: the middle batches are single full-width chunks that still pipeline
    seen.clear()
    execution = StagedExecution((stage, stage), Bridge(), None, context_size=40, batch_size=6, vocabulary=64,
                                min_prefill=2, prefill_width=6, edge_width=4, close=lambda: None)
    assert execution.reserve(1) == [0]
    for first, scored in ((0, False), (6, False), (12, True)):
        outputs = [0] * 5 + [int(scored)]
        batch = ExecutionBatch(range(first, first + 6), range(first, first + 6), [0] * 6, outputs,
                               request_argmax=False, return_scores=True)
        execution.execute_batch(batch, mode="default")
    assert seen == [("begin", True), ([(4, 0, []), (2, 4, [])], True),
                    ("begin", True), ([(6, 6, [])], True),
                    ("begin", True), ([(4, 12, []), (2, 16, [1])], False)]


def test_packed_stages_preserve_order_across_slots_and_reuse():
    from shifter.recipes.stages import PackedStagedExecution

    calls = []

    class Bridge:
        def drain(self):
            pass

        def decode_slots(self, slots, ids, *, positions, greedy):
            calls.append((slots, ids, positions))
            return ids

        def prefill_slot(self, slot, ids, start, outputs):
            return np.eye(8)[np.array(ids)[outputs]]

    stage = SimpleNamespace(reset=lambda slot: None)
    e = PackedStagedExecution([stage], Bridge(), None, capacity=3, context_size=12,
                              batch_size=10, vocabulary=8, min_prefill=3, close=lambda: None)
    assert e.reserve(3) == [0, 1, 2]
    assert e.reserve(1) == []
    batch = ExecutionBatch([4, 1, 3, 5, 2, 6], [0, 0, 0, 1, 1, 2],
                           [2, 0, 1, 2, 0, 0], [1, 0, 1, 1, 1, 1],
                           request_argmax=True, return_scores=False)
    result = e.execute_batch(batch, mode="default")
    assert result.greedy_tokens == (4, 3, 5, 2, 6)
    assert calls == [([2, 1], [4, 3], [0, 0]), ([2], [5], [1])]
    assert e.frontiers() == [3, 1, 2]
    with pytest.raises(ValueError, match="positions"):
        e.execute_batch(batch, mode="default")
    assert e.frontiers() == [3, 1, 2]
    e.release([1])
    assert e.reserve(1) == [1]
    assert e.frontiers() == [3, 0, 2]
    e.release([0, 1, 2])
    e.close()


def test_packed_prompts_overlap_the_stages_and_everything_else_waits():
    from shifter.recipes.stages import PackedStagedExecution

    calls = []

    class Bridge:
        defers_prefill = True

        def drain(self):
            calls.append("drain")

        def prefill_chunks(self, chunks, defer=False, slot=0):
            calls.append((slot, [(start, len(ids), outputs) for ids, start, outputs in chunks], defer))
            return np.eye(8)[[1]] if not defer else np.empty((0, 0), np.float32)

    stage = SimpleNamespace(reset=lambda slot: calls.append(("reset", slot)))
    e = PackedStagedExecution([stage, stage], Bridge(), None, capacity=2, context_size=12,
                              batch_size=4, vocabulary=8, min_prefill=2, close=lambda: None)
    assert e.reserve(1) == [0]
    for first, scored in ((0, 0), (4, 1)):
        batch = ExecutionBatch([1] * 4, range(first, first + 4), [0] * 4, [0, 0, 0, scored],
                               request_argmax=True, return_scores=False)
        result = e.execute_batch(batch, mode="default")
    assert result.greedy_tokens == (1,)
    assert e.reserve(1) == [1]          # a stage may still run the first sequence's chunk: its reset waits
    assert calls == ["drain", ("reset", 0), ("reset", 0), (0, [(0, 4, [])], True), (0, [(4, 4, [3])], False),
                     "drain", ("reset", 1), ("reset", 1)]


def test_device_inputs_are_explicit_and_reject_unbound_profiles():
    from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4MoeRecipe

    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq",
        "config": {"max_position_embeddings": 262144, "mtp_draft_layers": 1},
    })
    profile = Profile.model_validate({
        "model": "model.gguf", "scheduling": {"max_sequences": 1}, "speculative": {"method": "none"},
        "memory": {"backing": {"engram": "device", "experts": "device", "kv": "device"}},
    }).model_dump(exclude_unset=True)
    context = RecipeContext(artifact, profile, Path("."))
    recipe = Qwen4MoeRecipe()
    assert recipe.resolve(context).configuration["device_inputs"]
    profile["memory"]["backing"]["experts"] = "slots"
    with pytest.raises(ValueError, match="standalone resident"):
        recipe.resolve(context)


def resident_profile():
    profile = {
        "model": "model.gguf", "context_size": 4096,
        "speculative": {"method": "none"},
        "scheduling": {"max_sequences": 1, "prefill_chunk_size": 2048},
        "memory": {"ram_limit_gib": 64, "backing": {"experts": "device"}},
        "layer_split": {"head_rows": 108000, "stages": [
            {"backend": "sycl", "device_uuid": "868023e2-0000-0000-0600-000000000000",
             "stop_layer": 12, "vram_limit_gib": 16},
            {"backend": "hip", "device_uuid": "00000000-0300-0000-0000-000000000000",
             "stop_layer": 24, "vram_limit_gib": 16},
            {"backend": "cuda", "device_uuid": "b6678f7a-8dc7-2233-1a8c-f86423406257",
             "stop_layer": 40, "vram_limit_gib": 16},
        ]},
    }
    artifact = Artifact(Path("model.gguf"), "qwen4_moe", False, {"default": None}, {
        "artifact_format": "qwen4exp-mapped-sq",
        "config": {"vocab_size": 248320, "num_hidden_layers": 40, "hidden_size": 2048, "hc_count": 4, "ple_layer_ids": [2], "max_position_embeddings": 262144},
    })

    return profile, artifact


def resolve_resident(profile, artifact, **context):
    """The plan's configuration. The file does not exist and the cards may: what they have room for is not asked."""
    from unittest.mock import patch

    validated = Profile.model_validate(profile).model_dump(exclude_unset=True)
    with patch("shifter.recipes.resolution._resident_stages", lambda selected, context: (context, None)):
        return resolve_recipe(RecipeContext(artifact, validated, Path("."), **context)).configuration


@pytest.mark.parametrize("order", ["IA", "NI", "ANI", "NN"])
def test_the_chunk_that_a_placement_was_judged_with_is_the_one_every_stage_prepares(order):
    profile, artifact = resident_profile()
    stages, names = dict(zip("IAN", profile["layer_split"]["stages"])), {"I": "sycl", "A": "hip", "N": "cuda"}
    stops = [8 + 32 * i // (len(order) - 1) for i in range(len(order))]
    profile["layer_split"].update(transport="generic", stages=[dict(stages[key], backend=names[key], stop_layer=stop) for key, stop in zip(order, stops)])
    profile["layer_split"].pop("head_rows", None)
    profile["scheduling"] = {key: value for key, value in profile.get("scheduling", {}).items() if key not in ("prefill_chunk_size", "max_batch_tokens")}
    free, narrow = resolve_resident(profile, artifact), resolve_resident(profile, artifact, prefill_limit=1024)
    assert min(plan.configuration["batch_size"] for plan in free["stage_plans"]) > 1024
    assert {plan.configuration["batch_size"] for plan in narrow["stage_plans"]} == {1024} and narrow["batch_size"] == narrow["prefill_width"] == 1024


@pytest.mark.parametrize("order", "IA AI IN NI AN NA IAN INA ANI AIN NAI NIA".split())
def test_every_order_of_stages_accepts_bounded_expert_pools(order):
    profile, artifact = resident_profile()
    stages = dict(zip("IAN", profile["layer_split"]["stages"]))
    names = {"I": "sycl", "A": "hip", "N": "cuda"}
    stops = [20, 40] if len(order) == 2 else [12, 24, 40]
    profile["memory"] = {"ram_limit_gib": 32, "backing": {"experts": "ram"}}
    profile["layer_split"]["head_rows"] = {"rows": [0] * (len(order) - 1) + [248320]}
    profile["layer_split"]["stages"] = [
        dict(stages[key], backend=names[key], stop_layer=stop, vram_limit_gib=7, expert_ram_mib=pool)
        for key, stop, pool in zip(order, stops, (3500, 4000, 4500))]
    config = resolve_resident(profile, artifact)
    assert config["partial"] and not config["resident_experts"]
    for key, plan, pool in zip(order, config["stage_plans"], (3500, 4000, 4500)):
        granted = plan.configuration if key != "I" else plan.configuration["memory"]
        assert granted["expert_ram_mib"] == pool
    assert sum(stage.host_bytes for stage in config["stages"]) <= 32 << 30
    del profile["layer_split"]["stages"][0]["expert_ram_mib"]
    with pytest.raises(ValueError, match="on every stage"):
        resolve_resident(profile, artifact)


@pytest.mark.parametrize("order", "IA AI IN NI AN NA IAN INA ANI AIN NAI NIA".split())
def test_ordered_resident_plans(order):
    profile, artifact = resident_profile()
    stages = dict(zip("IAN", profile["layer_split"]["stages"]))
    names = {"I": "sycl", "A": "hip", "N": "cuda"}
    stops = [20, 40] if len(order) == 2 else [12, 24, 40]
    profile["layer_split"]["stages"] = [
        dict(stages[key], backend=names[key], stop_layer=stop)
        for key, stop in zip(order, stops)
    ]
    config = resolve_resident(profile, artifact)
    assert tuple(stage.backend for stage in config["stages"]) == tuple(names[key] for key in order)
    assert sum(stage.host_bytes for stage in config["stages"]) == 64 << 30
    for key, first, last, child in zip(order, [0] + stops[:-1], stops, config["stage_plans"]):
        if key == "I":
            assert child.configuration["stage_first"] == first
            assert child.configuration["stage_stop"] == (last if last < 40 else None)
        else:
            assert list(child.configuration["owned_layers"]) == list(range(first, last))


@pytest.mark.parametrize("order", "IAN INA ANI AIN NAI NIA".split())
def test_a_stage_may_hold_one_layer_except_the_one_that_reads_the_engram_table(order):
    def resolve(stops):
        profile, artifact = resident_profile()
        stages = dict(zip("IAN", profile["layer_split"]["stages"]))
        names = {"I": "sycl", "A": "hip", "N": "cuda"}
        profile["layer_split"]["stages"] = [dict(stages[key], backend=names[key], stop_layer=stop)
                                            for key, stop in zip(order, stops)]
        return resolve_resident(profile, artifact)

    for stops in ((2, 21, 40), (20, 21, 40), (20, 39, 40)):
        assert resolve(stops)
    with pytest.raises(ValueError, match="at least the first 2 layers.*Engram.*stop_layer is 1"):
        resolve((1, 20, 40))


@pytest.mark.parametrize("order", (("hip", "cuda"), ("cuda", "hip"), ("sycl", "cuda"), ("cuda", "sycl"), ("hip", "sycl"), ("sycl", "hip")))
def test_a_split_keeps_the_requested_formats_or_refuses_them(order):
    def resolve(**settings):
        profile, artifact = resident_profile()
        stages = {stage["backend"]: stage for stage in profile["layer_split"]["stages"]}
        profile["layer_split"] = {"stages": [dict(stages[name], stop_layer=stop) for name, stop in zip(order, (20, 40))]}
        return resolve_resident({**profile, **settings}, artifact)

    def chosen(config):
        for record, child in zip(config["precision"], config["stage_plans"], strict=True):      # what is reported is what the stage runs
            own = child.configuration
            assert {name: record[name] for name in own["precision"]} == own["precision"] and own["kv_dtype"] == own["precision"]["kv"][0]
            if record["backend"] != "sycl":
                assert (own["prefill_arithmetic"] == "protected-a8", own["decode_arithmetic"] == "protected-a8") == tuple(
                    own["precision"][phase][0] == "a8" for phase in ("prefill", "decode"))
            else:
                assert own["optimized_prefill"] == (own["precision"]["prefill"][0] == "a8")
        assert [record["backend"] for record in config["precision"]] == list(order)
        return [[record[name] for name in ("prefill", "decode", "kv")] for record in config["precision"]]

    automatic = chosen(resolve())
    assert all(choice[:2] == [("a8", "automatic"), ("a16", "automatic")] for choice in automatic)
    assert all(kv == ("int8-protected" if name == "sycl" else "auto", "automatic") for name, (_, _, kv) in zip(order, automatic))
    asked = chosen(resolve(kv_cache={"dtype": "int8-protected"}, precision={"prefill": "bf16", "decode": "bf16"}))
    assert asked == [[("a16", "requested"), ("a16", "requested"), ("int8-protected", "requested")]] * 2
    for settings, name in (({"kv_cache": {"dtype": "bf16"}}, "bf16 kv"), ({"precision": {"decode": "int8"}}, "a8 decode")):
        if "sycl" in order:
            with pytest.raises(ValueError, match=f"the sycl stage of layers .* has no {name}: it offers"):
                resolve(**settings)
        else:
            assert all(name.split()[0] in dict(zip(("a", "b", "c"), (value for value, by in choice if by == "requested"))).values()
                       for choice in chosen(resolve(**settings)))


def test_one_card_has_one_backend():
    profile, artifact = resident_profile()
    first, _, last = profile["layer_split"]["stages"]
    last["device_uuid"] = first["device_uuid"]
    with pytest.raises(ValueError, match="device assignment"):
        resolve_resident(profile, artifact)


@pytest.mark.parametrize("order", ["AA", "AB", "ABA", "BCB", "ABCA", "ABAB"])
def test_repeated_vendors_and_cards_resolve_like_any_other_stages(order):
    """A and B are two AMD cards, C is the CUDA card; a letter that returns is the same card again."""
    profile, artifact = resident_profile()
    _, amd, cuda = profile["layer_split"]["stages"]
    cards = {"A": dict(amd),
             "B": {**amd, "device_uuid": "00000000-0a00-0000-0000-000000000000"},
             "C": dict(cuda)}
    vocab = artifact.metadata["config"]["vocab_size"]
    layers = artifact.metadata["config"]["num_hidden_layers"]
    first = 8
    stops = [first + (layers - first) * i // (len(order) - 1) for i in range(len(order))]
    stages = [{**cards[card], "stop_layer": stop} for card, stop in zip(order, stops)]
    rows = [0] * (len(order) - 1) + [vocab]
    profile["layer_split"].update(stages=stages, head_rows={"rows": rows})
    config = resolve_resident(profile, artifact)
    assert config["head_counts"][-1] == vocab
    assert [s.stop_layer for s in config["stages"]] == stops
    owned = [layer for plan in config["stage_plans"] for layer in plan.configuration["owned_layers"]]
    assert owned == list(range(layers))

    profile["layer_split"]["head_rows"] = {"rows": [16] + rows[1:-1] + [vocab - 16]}
    assert resolve_resident(profile, artifact)["head_counts"] == (16, *rows[1:-1], vocab - 16)


def test_three_resident_stages_bind_distinct_contiguous_ranges():
    profile, artifact = resident_profile()

    def resolve():
        return resolve_resident(profile, artifact)

    config = resolve()
    assert [(s.first_layer, s.stop_layer) for s in config["stages"]] == [(0, 12), (12, 24), (24, 40)]
    assert sum(s.host_bytes for s in config["stages"]) == 64 << 30
    assert [stage.backend for stage in config["stages"]] == ["sycl", "hip", "cuda"]
    assert config["stage_plans"][0].configuration["stage_stop"] == 12
    assert config["stage_plans"][1].configuration["owned_layers"] == tuple(range(12, 24))
    stages = profile["layer_split"]["stages"]
    for key, value in (("stop_layer", 12), ("device_uuid", stages[0]["device_uuid"])):
        original = stages[1][key]
        stages[1][key] = value
        with pytest.raises(ValueError, match="layer coverage"):
            resolve()
        stages[1][key] = original
    profile["scheduling"]["max_sequences"] = 4
    config = resolve()
    assert config["capacity"] == 4 and [p.configuration["batch_size"] for p in config["stage_plans"]] == [2048] * 3
    profile["layer_split"]["prefill_stage_tokens"] = 1024
    with pytest.raises(ValueError, match="single active sequence"):
        resolve()


@pytest.mark.parametrize("setting,counts", [
    ("even", (82768, 82784, 82768)),
    ([1, 1, 1], (82768, 82784, 82768)),
    ([0.3, 0.3, 0.4], (74496, 74496, 99328)),
    ([3, 3, 4], (74496, 74496, 99328)),
    ([0, 0, 1], (0, 0, 248320)),
    ([1, 0, 0], (248320, 0, 0)),
    ([0, 1, 0], (0, 248320, 0)),
    ([1, 0, 1], (124160, 0, 124160)),
    ([0, 1, 1], (0, 124160, 124160)),
    ([1, 1, 0], (124160, 124160, 0)),
    ("layers", (74496, 74496, 99328)),
    ([64000, 80000, 104320], (64000, 80000, 104320)),
])
@pytest.mark.parametrize("order", "IAN INA AIN ANI NIA NAI".split())
def test_three_way_head_counts_follow_device_order(setting, counts, order):
    profile, artifact = resident_profile()
    split = profile["layer_split"]
    stages = dict(zip("IAN", split["stages"]))
    names = {"I": "sycl", "A": "hip", "N": "cuda"}
    split["stages"] = [dict(stages[k], backend=names[k], stop_layer=stop)
                       for k, stop in zip(order, (12, 24, 40))]
    split["head_rows"] = setting
    plan = resolve_resident(profile, artifact)
    assert plan["head_counts"] == counts
    assert plan["head_rows"] == sum(counts) - counts[order.index("N")]


@pytest.mark.parametrize("setting", ["bad", 0, [16, 32], [0, 0, 0], [-1, 2, 2], [1, 2, 3, 4],
                                     [1, 2, float("nan")], [True, 1, 1], [1, 1, float("inf")]])
def test_invalid_head_partition(setting):
    profile, artifact = resident_profile()
    profile["layer_split"]["head_rows"] = setting
    with pytest.raises(ValueError):
        resolve_resident(profile, artifact)


@pytest.mark.parametrize("weights,counts", [([0, 1], (0, 248320)), ([3, 2], (148992, 99328)),
                                             ([1, 0], (248320, 0))])
def test_two_stage_head_ratios(weights, counts):
    profile, artifact = resident_profile()
    split = profile["layer_split"]
    split["stages"].pop(0)
    split["head_rows"] = weights
    assert resolve_resident(profile, artifact)["head_counts"] == counts


def test_head_ratios_profile_and_legacy_conflict():
    profile, artifact = resident_profile()
    split = profile["layer_split"]
    split["head_ratios"] = [0.5, 0, 1.5]
    with pytest.raises(ValueError, match="at most one"):
        resolve_resident(profile, artifact)
    del split["head_rows"]
    assert resolve_resident(profile, artifact)["head_counts"] == (62080, 0, 186240)


def test_a_split_without_a_head_setting_keeps_the_whole_head_on_the_last_stage():
    profile, artifact = resident_profile()
    del profile["layer_split"]["head_rows"]
    assert resolve_resident(profile, artifact)["head_counts"] == (0, 0, 248320)


def history_in_ram(monkeypatch, gib_per_layer):
    from dataclasses import replace

    from shifter.recipes.placement import GIB, LayerDemand
    from shifter.recipes.shifter.qwen4_moe.staged.bindings import MODEL
    from shifter.recipes.shifter.qwen4_moe.staged.recipe import RECIPE

    monkeypatch.setattr(RECIPE, "_model", replace(MODEL, layer_sizes=lambda *_: ((), LayerDemand(
        (0,) * 40, (GIB // 4,) * 40, host_per_stage=GIB, host_resident=GIB // 2, host=tuple(int(g * GIB) for g in gib_per_layer)))))


def test_explicit_stages_share_ram_by_what_their_layers_keep_there(monkeypatch):
    """No stage names its grant. Even parts are kept while they suffice; otherwise each stage gets what it needs first."""
    profile, artifact = resident_profile()
    stops = [stage["stop_layer"] for stage in profile["layer_split"]["stages"]]

    def grants(kv, ram, first=0.0):
        history_in_ram(monkeypatch, [first / stops[0]] * stops[0] + [0] * (40 - stops[0]))
        profile["memory"].update(ram_limit_gib=ram, backing={**profile["memory"]["backing"], "kv": kv})
        config = resolve_resident(profile, artifact)
        return [stage.host_bytes >> 30 for stage in config["stages"]]
    assert grants("device", 10, 5) == [3, 3, 4]             # nothing is kept in RAM
    assert grants("ram", 10, 2) == [3, 3, 4]
    assert grants("ram", 10, 5) == [7, 2, 1]                # 5.5, 0.5 and 0.5 GiB: 6 + 1 + 1, and 2 to share
    with pytest.raises(ValueError, match=r"the stages need 8 GiB of RAM \(6, 1, 1\), 7 GiB is granted"):
        grants("ram", 7, 5)


def test_every_engine_keeps_kv_history_in_ram_when_asked(monkeypatch):
    history_in_ram(monkeypatch, [0] * 40)
    profile, artifact = resident_profile()
    vocab = artifact.metadata["config"]["vocab_size"]
    stages = profile["layer_split"]["stages"]
    assert [stage["backend"] for stage in stages] == ["sycl", "hip", "cuda"]
    profile["memory"]["backing"].update(kv="ram", experts="ram")
    config = resolve_resident(profile, artifact)
    assert config["stage_plans"][0].configuration["memory"]["backing"]["kv"] == "ram"
    assert all(plan.configuration["kv_placement"] == "streamed" for plan in config["stage_plans"][1:])

    amd, cuda = stages[1:]
    stop = cuda["stop_layer"]
    profile["layer_split"].update(stages=[dict(amd), cuda], head_rows={"rows": [0, vocab]})
    config = resolve_resident(profile, artifact)
    assert config["stage_plans"][1].configuration["kv_placement"] == "streamed"
    profile["memory"]["arbitration"] = "shared"
    config = resolve_resident(profile, artifact)               # every engine's stage takes the same arbiter
    assert config["profile"]["memory"]["arbitration"] == "shared"
    assert config["stage_plans"][1].configuration["arbitration"] == "shared"
    del profile["memory"]["arbitration"]

    profile["layer_split"].update(stages=[{**cuda, "stop_layer": 20}, {**cuda, "stop_layer": stop}])
    config = resolve_resident(profile, artifact)
    assert {plan.configuration["kv_placement"] for plan in config["stage_plans"]} == {"streamed"}


def test_a_split_leaves_short_blocks_to_the_decode_rows():
    """A block that a stage runs on its decode rows has no wide rows to hand over, so the bridge decodes it row by row."""
    from shifter.recipes.split import resolve as staged
    from shifter.recipes.shifter.qwen4_moe.sycl import SyclProgram

    assert staged.MIN_STAGE_PREFILL == SyclProgram.WIDE_LIMIT + 1


def test_a_bounded_cuda_stage_reports_its_pool_counters():
    from types import SimpleNamespace
    from shifter.recipes.split.stages import NativeStage

    stage = NativeStage.__new__(NativeStage)
    budget = SimpleNamespace(device_used=1, device_peak=1, overhead=2, host_used=3, device_limit=4, host_limit=5)
    stage.partial, stage.arbitration = True, None
    stage.program = SimpleNamespace(
        _allocation_budget=budget, kv_streamed=False, _partial_layer_statistics=lambda: tuple(range(10, 18)),
        _residency_counters=lambda: (1, 2, 3), _expert_replay_counters=lambda: tuple(range(7)))
    stats = stage.memory_statistics()
    assert stats["expert_file_bytes"] == 10 and stats["expert_exchanges"] == 17 and stats["residency_swaps"] == 1


@pytest.mark.parametrize("order,bounded", [
    *((order, False) for order in "IA AI IN NI AN NA IAN INA ANI AIN NAI NIA NN ANA NAIN".split()),
    *((order, True) for order in "AN IAN NAI ANA".split())])
def test_the_shared_bridge_serves_any_stages_and_any_head_split(order, bounded):
    profile, artifact = resident_profile()
    stages = dict(zip("IAN", profile["layer_split"]["stages"]))
    names = {"I": "sycl", "A": "hip", "N": "cuda"}
    stops = [8 + 32 * i // (len(order) - 1) for i in range(len(order))]
    limits = {"vram_limit_gib": 7, "expert_ram_mib": 3000} if bounded else {}
    if bounded:
        profile["memory"] = {"ram_limit_gib": 32, "backing": {"experts": "ram"}}
    profile["layer_split"].update(
        transport="generic", head_rows={"rows": [16] + [0] * (len(order) - 2) + [248304]},
        stages=[dict(stages[key], backend=names[key], stop_layer=stop, **limits) for key, stop in zip(order, stops)])
    config = resolve_resident(profile, artifact)
    assert config["head_counts"][0] == 16 and sum(config["head_counts"]) == 248320
    profile["layer_split"]["transport"] = "auto"            # another name for the same bridge
    assert resolve_resident(profile, artifact)["head_counts"] == config["head_counts"]


def test_bounded_pools_accept_speculation_on_every_engine(tmp_path, monkeypatch):
    from shifter.recipes.shifter.qwen4_moe.staged import speculation as staged_speculation

    monkeypatch.setattr(staged_speculation.Qwen4Drafting, "drafter_bytes", lambda *_: 1 << 30)
    draft = tmp_path / "draft.safetensors"
    draft.touch()
    profile, artifact = resident_profile()
    stages = profile["layer_split"]["stages"]
    profile["memory"] = {"ram_limit_gib": 32, "backing": {"experts": "ram"}}
    profile["scheduling"]["max_sequences"] = 2
    profile["speculative"] = {"method": "dflash2", "max_tokens": 7, "draft_model": str(draft)}
    profile["layer_split"]["stages"] = [dict(stage, backend=name, stop_layer=stop, vram_limit_gib=12, expert_ram_mib=3000)
                                        for stage, name, stop in zip(stages, ("sycl", "hip", "cuda"), (12, 24, 40))]
    plans = resolve_resident(profile, artifact)["stage_plans"]
    assert plans[0].configuration["memory"]["expert_ram_mib"] == 3000
    assert all(plan.configuration["external_drafter"] and plan.configuration["prepare_partial_pool"] for plan in plans[1:])
    # The prompt width is the target's own choice: a drafter that reads features changes neither the default nor the widest.
    del profile["scheduling"]["prefill_chunk_size"]
    assert resolve_resident(profile, artifact)["batch_size"] == 4096
    profile["scheduling"]["prefill_chunk_size"] = 4096
    assert resolve_resident(profile, artifact)["batch_size"] == 4096
    profile["scheduling"]["prefill_chunk_size"] = 8192
    widest = resolve_resident(profile, artifact)["batch_size"]
    del profile["scheduling"]["prefill_chunk_size"]
    default = resolve_resident(profile, artifact)["batch_size"]
    profile["speculative"] = {"method": "none"}
    assert resolve_resident(profile, artifact)["batch_size"] == default
    profile["scheduling"]["prefill_chunk_size"] = 8192
    assert resolve_resident(profile, artifact)["batch_size"] == widest


def test_no_profile_selects_an_earlier_bridge():
    profile, artifact = resident_profile()
    for name in ("optimized", "fastest"):
        profile["layer_split"]["transport"] = name
        with pytest.raises(ValueError):
            resolve_resident(profile, artifact)


@pytest.mark.parametrize("backends,cut,counts,parts", [
    (("hip", "cuda"), 108000, None, [(0, 108000), (1, 140320)]),
    (("sycl", "hip", "cuda"), 108000, None, [(1, 108000), (2, 140320)]),
    (("cuda", "hip"), 108000, None, [(1, 108000), (0, 140320)]),
    (("sycl", "hip"), 108000, None, [(1, 108000), (0, 140320)]),
    (("sycl", "hip", "cuda"), 0, (16, 0, 248304), [(0, 16), (2, 248304)])])
def test_generic_head_ranges_cover_the_vocabulary_once(backends, cut, counts, parts):
    from shifter.recipes.split.kernels import head_parts

    config = {"stages": [SimpleNamespace(backend=name) for name in backends], "head_rows": cut, "head_counts": counts, "vocabulary": 248320}
    assert head_parts(config, backends) == parts


@pytest.mark.parametrize("offloaded,count,packed", [(True, 1, True), (True, 2048, False), (False, 1, False)])
def test_offloaded_stages_decode_through_the_expert_cache(offloaded, count, packed):
    from contextlib import nullcontext
    from shifter.recipes.split.stages import SyclStage as RowStage

    seen = []
    program = SimpleNamespace(_lock=nullcontext(), _failed=False, positions=[0], capacity=4096, _slot_list=(),
                              weights=SimpleNamespace(cpu_expert_layers=(0,) if offloaded else ()))
    program._run = lambda n, enter, outputs, greedy, tap: seen.append(program._slot_list) or (None, "row")
    program.advance = lambda ids, **k: seen.append(()) or "row"
    program.advance_slots = lambda slots, ids, greedy: seen.append(tuple(slots)) or "row"
    stage = RowStage.__new__(RowStage)
    stage.program = program
    for row in (None, "incoming"):                       # the first stage and a later one
        for outputs in ((), (0,)):                       # greedy and full-score steps
            program.positions[0] = 0
            assert stage.run([7] * count, 0, outputs, row, False) == "row"
    assert seen == [(0,) if packed else ()] * 4 and program._slot_list == ()


@pytest.mark.parametrize("linear", [True, False])
def test_wide_bf16_rows_enter_as_they_are_only_when_the_engine_keeps_them_in_plain_order(linear):
    from threading import RLock
    from types import SimpleNamespace
    from shifter.recipes.split.stages import SyclStage as RowStage

    written = []
    device = SimpleNamespace(write_rows=lambda rows, values: written.append((rows, np.array(values))),
                             convert_residual=lambda *args: written.append(("convert", args)))
    program = SimpleNamespace(weights=SimpleNamespace(cpu_expert_layers=()), _lock=RLock(), _failed=False,
                              positions=[0], capacity=64, LINEAR_BF16_ROWS=linear)
    program._run = lambda count, enter, outputs, greedy, tap: (None, enter(device, ["fp32"] + [None] * 7 + ["bf16"]))
    stage = RowStage.__new__(RowStage)
    stage.program = program
    values = np.arange(32, dtype=np.float32)
    row = (values.view(np.uint32) >> 16).astype(np.uint16)
    stage.run(list(range(16)), 0, (), row, False)
    if linear:
        assert written[0][0] == "bf16" and np.array_equal(written[0][1].view(np.uint16), row)
        assert written[1] == ("convert", ("fp32", "bf16", False))
    else:
        assert len(written) == 1 and written[0][0] == "fp32" and np.array_equal(written[0][1], values)


def prepared_kernel(fails=None):
    """A row kernel whose program logs what it is asked, with work recorded ahead as the real one keeps it."""
    from concurrent.futures import Future
    from shifter.recipes.split.kernels import SyclKernel

    log = []
    program = SimpleNamespace(positions=[4], _ahead=None)

    def record(head):
        log.append(("record", head))
        if fails:
            raise fails
        program._ahead = ["head", "step"] if head else ["step"]

    def cancel():
        if program._ahead:
            log.append("cancel")
        program._ahead = None

    def finish_head(hidden):
        program._ahead.pop(0)
        return 2.0, 3

    def finish_step(token, row):
        program._ahead = None
        log.append(("finish", token))
        return np.full(4, token, np.float32)
    program.record_ahead, program.cancel_ahead = record, cancel
    program.finish_head, program.finish_step = finish_head, finish_step
    stage = SimpleNamespace(program=program, reset=lambda slot: log.append("reset"))
    stage.run = lambda ids, start, outputs, row, greedy, slot: log.append(("run", len(ids))) or np.zeros(4 * len(ids), np.float32)
    kernel = SyclKernel(stage, 4)
    kernel.head_range = (10, 20)

    def start(function, *arguments):
        done = Future()
        try:
            done.set_result(function(*arguments))
        except Exception as error:
            done.set_exception(error)
        return done
    out = SimpleNamespace(handle=SimpleNamespace(put=lambda rows: setattr(out.handle, "data", np.array(rows))))
    return kernel, program, log, start, out


def test_a_prepared_step_serves_exactly_the_next_token():
    kernel, program, log, start, out = prepared_kernel()
    kernel.prepare(start)
    assert kernel.head_winner(np.zeros(4), 10, 20) == (2.0, 13)
    kernel.run(0, [7], 4, None, out, ())
    assert log == [("record", (10, 20)), ("finish", 7)] and list(out.handle.data) == [7.0] * 4


@pytest.mark.parametrize("ids,start_at,left", [([7, 8], 4, "step"), ([7], 9, "step"), ([7], 4, "head")])
def test_prepared_work_is_dropped_when_something_else_is_asked(ids, start_at, left):
    kernel, program, log, start, out = prepared_kernel()
    kernel.prepare(start)
    if left == "step":
        kernel.head_winner(np.zeros(4), 10, 20)
    kernel.run(0, ids, start_at, None, out, ())
    assert log[1:] == ["cancel", ("run", len(ids))] and program._ahead is None


def test_a_failed_preparation_is_reported_unless_the_sequence_is_reset():
    kernel, _, log, start, out = prepared_kernel(fails=RuntimeError("device lost"))
    kernel.prepare(start)
    with pytest.raises(RuntimeError, match="device lost"):
        kernel.run(0, [7], 4, None, out, ())
    kernel.prepare(start)
    kernel.reset(0)
    assert log[-1] == "reset"


def test_a_final_cuda_stage_takes_the_scores_queued_behind_its_step_once(monkeypatch):
    from shifter.recipes.split import kernels as generic
    from shifter.recipes.split.kernels import NativeKernel

    monkeypatch.setattr(generic, "narrow", lambda row, convert, out=None: row)      # needs no CUDA module
    log = []
    program = SimpleNamespace(
        _set_head_export=lambda *a: log.append(("export", *a)),
        _set_layer_split_input=lambda row: None,
        execute_argmax=lambda ids, position, a, b: log.append("step"),
        _head_input=lambda: np.zeros(4, np.uint16),
        _take_head_best=lambda: (5.0, 23),
        _head_winner=lambda hidden, first, stop: log.append(("winner", first, stop)) or (1.0, first))
    kernel = NativeKernel(SimpleNamespace(program=program, native=SimpleNamespace(rows_to_bf16=None),
                                          prepared=SimpleNamespace(execution=SimpleNamespace(chained_steps=False))), 4)
    kernel._load = lambda incoming: None
    kernel.own_range = (20, 30)
    kernel.head = SimpleNamespace(winner=lambda hidden: kernel.head_winner(hidden, 20, 30)[1])
    assert kernel.greedy(0, 7, 4, None) == 23
    assert log == [("export", True, 20, 30), "step"]
    assert kernel.head_winner(np.zeros(4, np.float32), 20, 30) == (1.0, 20)       # never the previous step's scores

    def fail(*_):
        raise RuntimeError("lost")
    kernel._scored, program.execute_argmax = True, fail
    with pytest.raises(RuntimeError, match="lost"):
        kernel.greedy(0, 7, 5, None)
    assert not kernel._scored


def test_a_final_native_stage_picks_the_winners_of_windows_and_of_single_rows(monkeypatch):
    from shifter.recipes.split.kernels import NativeKernel

    log, vocabulary = [], 9
    program = SimpleNamespace(
        adopt_proposals=lambda *a: log.append(("adopt", *a)),
        verify_greedy=lambda slots, ids, width: log.append(("greedy", slots, ids, width)) or [i % vocabulary for i in ids],
        verify=lambda slot, ids: log.append(("row", slot, ids)) or (np.eye(vocabulary, dtype=np.float32)[ids], None),
        commit=lambda slot, count: log.append(("commit", slot, count)),
        commit_batch=lambda slots, counts: log.append(("commit batch", slots, counts)))
    kernel = NativeKernel(SimpleNamespace(program=program, external_drafts=True), 4)
    kernel._load = lambda incoming, count, row=None: log.append(("load", count, row))
    winners = np.full(5, -1, np.int32)
    kernel.verify_greedy([1, 0], [[3, 10], [4, 5]], [0, 0], None, None, winners.ctypes.data)
    kernel.commit([1, 0], [2, 1])
    assert winners.tolist() == [3, 1, 4, 5, -1]
    assert log == [("adopt", [1, 0], [3, 10, 4, 5], 2), ("load", 4, None), ("greedy", [1, 0], [3, 10, 4, 5], 2),
                   ("commit batch", [1, 0], [2, 1])]
    log.clear()
    kernel.verify_greedy([1, 0], [[7], [2]], [0, 0], None, None, winners.ctypes.data)       # a round without a draft
    kernel.verify_greedy([2], [[5]], [0], None, None, winners[2:].ctypes.data)              # and its last pass, of one sequence
    kernel.commit([1, 0, 2], [1, 1, 1])
    assert winners.tolist() == [7, 2, 5, 5, -1]
    assert log == [("adopt", [1, 0], [7, 2], 1), ("load", 2, None), ("greedy", [1, 0], [7, 2], 1),
                   ("adopt", [2], [5], 1), ("load", 1, 0), ("row", 2, [5]), ("commit", 2, 1), ("commit batch", [1, 0], [1, 1])]


def prepared_tail(own, split=True):
    """A final stage with its step recorded ahead, logging what its program is asked."""
    kernel, program, log, start, _ = prepared_kernel()
    program.weights = SimpleNamespace(device=None)
    program.record_ahead = lambda head, tail: (log.append(("record", tail)), setattr(program, "_ahead", ["tail"]))
    program.start_tail = lambda row: log.append("start") or (np.zeros(4, np.float32) if split else None)
    program.finish_tail = lambda: setattr(program, "_ahead", None) or log.append("finish") or (2.0, 3)
    program.abandon_ahead = lambda: log.append("abandon")
    kernel.own_range, kernel.head_range = own, None
    kernel._wide = lambda incoming: None
    kernel.head = SimpleNamespace() if split else None
    kernel.prepare(start)
    return kernel, log


def test_a_prepared_final_step_scores_its_own_rows_behind_the_step():
    kernel, log = prepared_tail((10, 20))
    kernel.head.winner = lambda hidden: log.append("others") or kernel.head_winner(hidden, 10, 20)[1]
    assert kernel.greedy(0, 7, 4, None) == 13
    assert log == [("record", (10, 20, True)), "start", "others", "finish"]


def test_a_prepared_final_step_is_finished_without_rows_of_its_own_and_with_all_of_them():
    kernel, log = prepared_tail((0, 0))
    kernel.head.winner = lambda hidden: 99
    assert kernel.greedy(0, 7, 4, None) == 99 and log[-1] == "finish"
    kernel, log = prepared_tail((0, 50), split=False)
    assert kernel.greedy(0, 7, 4, None) == 3 and log == [("record", (0, 50, False)), "start", "finish"]


def test_a_failure_of_another_head_part_abandons_the_prepared_final_step():
    kernel, log = prepared_tail((10, 20))

    def fail(hidden):
        raise RuntimeError("device lost")
    kernel.head.winner = fail
    with pytest.raises(RuntimeError, match="device lost"):
        kernel.greedy(0, 7, 4, None)
    assert log[-1] == "abandon" and not kernel._scoring


def test_a_split_prices_a_round_of_drafts_over_all_its_stages(tmp_path, monkeypatch):
    from shifter.recipes.split.speculation import draft_ms
    from shifter.recipes.shifter.qwen4_moe.staged import speculation as staged_speculation

    monkeypatch.setattr(staged_speculation.Qwen4Drafting, "drafter_bytes", lambda *_: 1 << 30)
    draft = tmp_path / "draft.safetensors"
    draft.touch()
    profile, artifact = resident_profile()
    profile["speculative"] = {"method": "dflash2", "max_tokens": 7, "draft_model": str(draft)}
    speculation = resolve_resident(profile, artifact)["speculation"]
    del profile["scheduling"]["prefill_chunk_size"]
    assert resolve_resident(profile, artifact)["batch_size"] == 4096       # every expert on the cards: one ring of feature rows
    costs = speculation["round_ms"]
    assert len(costs) == 8 and list(costs) == sorted(costs)
    parts = [able.round_ms for able in speculation["verifiers"]]
    assert costs[0] == pytest.approx(sum(part[1] for part in parts) + draft_ms(staged_speculation.Qwen4Drafting(), speculation["declaration"], speculation["card"]))
