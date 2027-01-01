import os
from pathlib import Path

import pytest

cuda = pytest.importorskip("shifter._cuda")

from shifter.configuration import Profile
from shifter.recipes.contracts import RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.recipes.types.memory.planner import Backing, Bytes, Limits, candidate_plans, validate_declaration
from shifter.weights import inspect_artifact


def resolve(model, **settings):
    profile = Profile(model=model, **settings)
    artifact = inspect_artifact(profile.model)
    return resolve_recipe(RecipeContext(artifact, profile.model_dump(exclude_unset=True), Path(model).parent))


def qwen4_model():
    root = os.environ.get("SHIFTER_QWEN4_MODEL")
    if not root or not Path(root).exists():
        pytest.skip("Set SHIFTER_QWEN4_MODEL to a Qwen4 release GGUF")
    return root


def test_qwen4_declaration_reads_metadata_without_allocating():
    plan = resolve(qwen4_model(), memory={"ram_limit_gib": 64})
    free_before = cuda.device_memory(0)["free"]
    declaration = plan.recipe.declare_resources(plan)
    assert cuda.device_memory(0)["free"] == free_before
    assert plan.memory_limits.host_bytes == 64 << 30
    assert "ram_limit_gib" not in plan.configuration
    validate_declaration(declaration)
    experts = next(r for r in declaration.resources if r.id == "trunk experts")
    assert [o.backing for o in experts.options] == [Backing.DEVICE, Backing.HOST, Backing.FILE]
    assert declaration.priority[:2] == ("Engram", "trunk experts")
    # Under a 16 GiB card the experts move to RAM; with room they stay resident.
    small = next(candidate_plans(declaration, Limits(Bytes(16 << 30, 64 << 30), True, False)))
    assert small.binding("trunk experts") == "slots"
    large = next(candidate_plans(declaration, Limits(Bytes(80 << 30, 64 << 30), True, False)))
    assert large.binding("trunk experts") == "device"


def test_qwen4_explicit_placement_narrows_the_options():
    plan = resolve(qwen4_model(), memory={"backing": {"experts": "device", "kv": "device"}})
    declaration = plan.recipe.declare_resources(plan)
    by_id = {r.id: r for r in declaration.resources}
    assert [o.binding for o in by_id["trunk experts"].options] == ["device"]
    assert [o.binding for o in by_id["sparse KV"].options] == ["device"]
    assert by_id["trunk experts"].user_selected


def test_qwen4_device_kv_admission_accounts_for_every_sequence():
    plan = resolve(qwen4_model(), context_size=8192,
                   scheduling={"max_sequences": 4},
                   memory={"ram_limit_gib": 64, "backing": {"kv": "device", "experts": "device"}})
    declaration = plan.recipe.declare_resources(plan)
    kv = next(resource for resource in declaration.resources if resource.id == "sparse KV")
    per_sequence = plan.recipe._sizes(plan)["kv_context"]
    assert kv.options[0].minimum.device == 4 * per_sequence == kv.logical_bytes
    other_bytes = declaration.resident.device + sum(
        resource.options[0].minimum.device for resource in declaration.resources if resource is not kv)
    other_bytes += declaration.preparation({r.id: r.options[0].binding for r in declaration.resources})
    too_small = Limits(Bytes(other_bytes + per_sequence, 64 << 30), True, False)
    assert [p for p in candidate_plans(declaration, too_small) if p.binding("Engram") == "host"] == []       # from the file they need less
    fits = Limits(Bytes(other_bytes + kv.logical_bytes, 64 << 30), True, False)
    assert next(candidate_plans(declaration, fits)).binding("sparse KV") == "device"


def test_qwen4_resident_experts_need_the_room_the_engine_checks():
    """The engine once refused such a plan only after it had read every weight (native/program.cpp, the KV page pool)."""
    plan = resolve(qwen4_model(), context_size=8192, scheduling={"max_sequences": 4}, speculative={"method": "mtp"},
                   memory={"ram_limit_gib": 64, "backing": {"experts": "device"}})
    size, declaration = plan.recipe._sizes(plan), plan.recipe.declare_resources(plan)
    roomy = next(candidate_plans(declaration, Limits(Bytes(80 << 30, 64 << 30), True, False)))
    assert roomy.binding("sparse KV") == ""
    extra = declaration.preparation(roomy.bindings())
    assert extra >= size["request_reserve"] + size["kv_context"] + size["draft_state"] > size["request_reserve"]

    def kv(device):
        return [p.binding("sparse KV") for p in candidate_plans(declaration, Limits(Bytes(device, 64 << 30), True, False))
                if p.binding("Engram") == "host"]

    need = roomy.minimum.device + extra
    assert "" in kv(need) and "" not in kv(need - 1)
    offloaded = {**roomy.bindings(), "trunk experts": "slots"}
    assert declaration.preparation(offloaded) >= size["draft_state"] + size["expert_staging"] > 0             # their pools on the card


def test_qwen4_plans_the_drafter_beside_resident_experts(tmp_path, monkeypatch):
    """The drafter is loaded last. Unplanned, a card that just held the experts refused the model instead of offloading some."""
    from shifter.recipes.shifter.qwen4_moe import cuda_block_drafter
    from shifter.recipes.shifter.qwen4_moe.cuda_block_drafter import RING_BYTES

    monkeypatch.setattr(cuda_block_drafter, "block_drafter_bytes", lambda path, sequences: sequences * (500 << 20))
    drafter = tmp_path / "dflash2.gguf"
    drafter.touch()

    def smallest(sequences, **speculative):
        plan = resolve(qwen4_model(), context_size=8192, scheduling={"max_sequences": sequences},
                       speculative=speculative, memory={"backing": {"experts": "device"}})
        size = plan.recipe._sizes(plan)
        return plan.recipe.declare_resources(plan).resident.device - size["linear_state"] - size["kv_tables"] - size["workspace"] - size["resident"] + size["experts"]

    assert smallest(4, method="dflash2", draft_model=str(drafter)) == 4 * ((500 << 20) + RING_BYTES)
    assert smallest(4, method="none") == 0


@pytest.mark.parametrize("cuts", [(21,), (14, 27), (10, 20, 30), (6, 14, 26), (14, 26, 34), (13, 26, 39)])
@pytest.mark.parametrize("sequences, context", [(1, 262144), (8, 4096)])
def test_qwen4_stages_pay_only_for_the_kv_of_their_own_layers(cuts, sequences, context):
    """Every CUDA stage once kept KV for all the model's attention layers, so a split refused budgets that suffice."""
    root = qwen4_model()

    def kv(layers):
        return cuda.qwen4_resource_sizes(root, context, 1024, sequences, 0, "q8", "int8-protected", False, False, 1,
                                         list(layers), False)["kv_context"]

    bounds = [0, *cuts, 40]
    parts = [kv(range(first, stop)) for first, stop in zip(bounds, bounds[1:])]
    assert sum(parts) == kv(range(40)) == kv([])
    assert kv([0]) == kv([3]) > 0           # a stage without an attention layer keeps the page tables of one


@pytest.mark.parametrize("cuts", [(21,), (14, 27), (10, 20, 30), (6, 14, 26), (13, 26, 39)])
@pytest.mark.parametrize("sequences", [1, 8])
def test_qwen4_stages_pay_only_for_the_recurrent_state_of_their_own_layers(cuts, sequences):
    root = qwen4_model()

    def state(layers):
        return cuda.qwen4_resource_sizes(root, 4096, 1024, sequences, 0, "q8", "int8-protected", False, False, 1,
                                         list(layers), False)["linear_state"]

    per_layer = 32 * 128 * 128 * 4 + 8192 * 3 * 2       # value heads of 128 x 128 FP32, three BF16 taps of 8,192 channels
    bounds = [0, *cuts, 40]
    for first, stop in zip(bounds, bounds[1:]):
        linear = sum(layer % 4 != 3 for layer in range(first, stop))
        assert abs(state(range(first, stop)) - sequences * max(linear, 1) * per_layer) <= sequences * 4096
    assert state([]) == state(range(40))
    assert state([3]) == state([0]) > 0         # a stage without a recurrent layer keeps one, so its code paths stay whole


def test_qwen4_workspace_accounts_for_output_rows_and_parallel_verifier():
    root = qwen4_model()

    def workspace(sequences, output_rows):
        return cuda.qwen4_resource_sizes(
            root, 8192, 128, sequences, 3, "indexed", "int8-protected", False, True, output_rows,
        )["workspace"]

    assert workspace(1, 8) < workspace(1, 128)
    assert workspace(1, 128) < workspace(8, 128)


def test_qwen35_moe_declares_movable_routed_weights():
    model = os.environ.get("SHIFTER_QWEN35_MOE_MODEL")
    if not model or not Path(model).exists():
        pytest.skip("Set SHIFTER_QWEN35_MOE_MODEL to a Qwen3.5 MoE GGUF")
    plan = resolve(model, memory={"ram_limit_gib": 64})
    declaration = plan.recipe.declare_resources(plan)
    validate_declaration(declaration)
    (experts,) = declaration.resources
    assert [o.binding for o in experts.options] == ["resident", "slots"]
    assert experts.logical_bytes > declaration.resident.device
    resident = resolve(model, memory={"backing": {"experts": "device"}})
    assert [o.binding for o in resident.recipe.declare_resources(resident).resources[0].options] == ["resident"]


@pytest.mark.parametrize("memory, ram, place", [
    ({}, 96, "host"),                              # no settings: RAM, if the machine has it
    ({}, 8, "file"),
    ({"ram_limit_gib": 96}, 96, "host"),
    ({"ram_limit_gib": 8}, 8, "file"),
    ({"vram_limit_gib": 40}, 96, "file"),          # limits that do not grant RAM: none is taken
])
def test_qwen4_token_tables_have_a_place_without_a_setting(memory, ram, place):
    plan = resolve(qwen4_model(), **({"memory": memory} if memory else {}))
    limits = Limits(Bytes(80 << 30, ram << 30), "ram_limit_gib" in memory, False)
    chosen = next(candidate_plans(plan.recipe.declare_resources(plan), limits))
    assert (chosen.binding("Engram"), chosen.binding("trunk experts")) == (place, "device")
