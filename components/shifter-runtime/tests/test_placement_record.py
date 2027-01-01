from types import SimpleNamespace

from shifter.recipes.types.memory.planner import (
    Backing, Bytes, Placed, Placement, PlacementOption, Plan, Reason, Requirements,
)
from shifter.runtime.budgets import Instance
from shifter.runtime.service import InferenceService
from test_memory_ledger import FakeNative

G = 1 << 30


def test_placement_record_lists_budget_usage_requirements_and_bindings():
    option = PlacementOption("slots", Backing.HOST, Bytes(0, 18 * G), True)
    plan = Plan((Placement("trunk experts", option, "device", Reason.DEVICE_LIMIT),), Bytes(3 * G, 18 * G))
    budget = FakeNative.MemoryBudget(10 * G, 60 * G, True, False, None, None)
    owner = SimpleNamespace(cache_sizes=lambda: {"expert cache": 6 * G})
    reqs = Requirements(Bytes(3 * G, 18 * G), Bytes(24 * G, 18 * G), Bytes(2 * G, 0), True, False)
    record = Instance(SimpleNamespace(configuration={"batch_size": 1024}), owner, SimpleNamespace(ordinal=0, runtime="cuda", key="uuid"), budget, reqs, Placed(plan, ["trunk experts=device: no room"]),
                      passed_over=("prompt chunks of 4096: no room",)).record()
    assert record["prompt_chunk"] == 1024 and record["passed_over"] == ["prompt chunks of 4096: no room"]
    assert (record["device"], record["backend"], record["device_uuid"]) == (0, "cuda", "uuid")
    assert record["placements"] == [{"resource": "trunk experts", "binding": "slots", "backing": "host",
                                     "preferred": "device", "reason": "VRAM budget"}]
    assert record["budget"]["device_limit"] == 10 * G
    assert record["requirements"]["floor"] == {"device": 3 * G, "host": 18 * G}
    assert record["caches"] == {"expert cache": 6 * G}
    assert record["refused"] == ["trunk experts=device: no room"]


def test_models_endpoint_carries_the_placement_and_binding_records():
    row = SimpleNamespace(id="m", logical_model="m", physical_model="p", recipe_id="r", context_size=8,
                          defaults={}, locks=set(), processor=object(), execution=SimpleNamespace(), vision=None)
    service = InferenceService.__new__(InferenceService)
    service.deployments, service.placements, service.created = {"m": row}, {"m": {"device": 0}}, 0
    service.bindings = {"m": {"kernels": {"linear": "native"}}}
    service._draining = service._closed = False
    service.scheduler = SimpleNamespace(health=lambda: {"status": "ready"})
    (model,) = service.models()
    assert model["pquant"]["placement"] == {"device": 0}
    assert model["pquant"]["bindings"] == {"kernels": {"linear": "native"}}


def test_kernel_paths_group_the_native_answers_by_region_and_format():
    from shifter.recipes.shifter.qwen4_moe.sycl_engine import SharedPreparedWeights

    def bank(codec, *shape, residency="device"):
        return {"codec": codec, "shape": shape, "residency": residency}

    layer = "model.language_model.layers.{}."
    banks = {"lm_head.weight": bank("SQ6-G4A1S1", 100, 2048), "mtp.fc_hidden.weight": bank("SQ4-G4A1S1", 2048, 2048),
             "model.language_model.embed_tokens.weight": bank("SQ5-G4A1S1", 100, 2048, residency="host")}
    for index in range(2):
        base = layer.format(index)
        banks |= {base + "self_attn.q_proj.weight": bank("SQ8", 2048, 2048),
                  base + "self_attn.indexer.index_qk_proj.weight": bank("BF16", 256, 2048),
                  base + "mlp.experts.gate_up_proj": bank("SIQ4.25", 256, 1024, 2048),
                  base + "mlp.experts.down_proj": bank("SQ4-G4A1S1", 256, 2048, 512),
                  base + "mlp.shared_expert.gate_proj.weight": bank("SQ9", 512, 2048)}
    weights = SharedPreparedWeights.__new__(SharedPreparedWeights)
    weights.include_mtp, weights.owned_layers = False, {1}
    weights.reader = SimpleNamespace(banks=banks, config={"hc_count": 4})
    weights._operand = weights._native_operand = lambda name, **_: name
    weights._view = lambda name, part, expert: name
    weights.device = SimpleNamespace(moe_paths=lambda *_: ("grouped matrix", "fused"),
                                     dense_paths=lambda name: ("int8 matrix", "general" if "head" in name else "format kernel"))
    assert weights.kernel_paths() == {
        "output head": {"prefill": {"general": {"SQ6": 1}}, "decode": {"general": {"SQ6": 1}}},
        "attention": {"prefill": {"int8 matrix": {"SQ8": 1}}, "decode": {"format kernel": {"SQ8": 1}}},
        "experts": {"prefill": {"grouped matrix": {"SIQ4.25/SQ4/SQ9": 1}}, "decode": {"fused": {"SIQ4.25/SQ4/SQ9": 1}}}}
