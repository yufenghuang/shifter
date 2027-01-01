"""Automatic layer splits from memory demand and the cards present."""
from collections import Counter
from dataclasses import replace
from itertools import combinations, permutations
from math import ceil, inf
from random import Random
from pathlib import Path
from types import SimpleNamespace

import pytest

from shifter.configuration import LayerSplit
from shifter.recipes import resolution
from shifter.recipes.contracts import Artifact, RecipeContext
from shifter.recipes.placement import (
    GIB, MIB, POOL_LEAST, POOL_SLACK, CardOffer, LayerDemand, StageChoice, automatic_split, describe, offered_cards, pool_bytes,
    share_ram, split_layers, stage_ram,
)
from shifter.runtime.devices import ApiView, build_inventory


def card(name, gib, seconds=1.0, backend="cuda"):
    return CardOffer(name, backend, gib * GIB, seconds, name)


def demand(layers=8, fixed=0.25, experts=1.0, **change):
    values = dict(every=GIB, cache=GIB // 2, host_per_stage=GIB, host_resident=0)
    return LayerDemand((int(fixed * GIB),) * layers, (int(experts * GIB),) * layers, **{**values, **change})


def cuts(choice):
    return [(stage.card.name, stage.first_layer, stage.stop_layer) for stage in choice.stages]


def test_the_fastest_card_gets_all_it_can_hold_and_runs_last():
    choice = split_layers(demand(), [card("fast", 8), card("slow", 12, 2.0)], 0)
    assert choice.experts == "device" and cuts(choice) == [("slow", 0, 3), ("fast", 3, 8)]


def test_no_card_is_used_without_need():
    choice = split_layers(demand(), [card("fast", 8), card("slow", 12, 2.0), card("slowest", 12, 3.0)], 0)
    assert {name for name, *_ in cuts(choice)} == {"fast", "slow"}
    assert "fast" in describe(split_layers(demand(), [card("fast", 40), card("slow", 12, 2.0)], 0)).split(";")[-1]


def test_missing_experts_are_spread_over_equal_cards():
    choice = split_layers(demand(), [card("a", 5), card("b", 5)], 64 * GIB)
    assert choice.experts == "ram" and cuts(choice) == [("a", 0, 4), ("b", 4, 8)]
    assert choice.stages[0].missing == choice.stages[1].missing == GIB
    assert "2.0 GiB of experts do not fit in VRAM" in choice.rejected["device"]


def test_experts_from_ram_need_staging_room_and_resident_ones_do_not():
    need, tight, roomy = demand(staging={"cuda": GIB // 2}), [card("a", 5), card("b", 5)], [card("a", 6), card("b", 6)]
    assert [stage.missing for stage in split_layers(need, tight, 64 * GIB).stages] == [GIB * 3 // 2] * 2
    assert split_layers(need, roomy, 0).experts == split_layers(demand(), roomy, 0).experts == "device"


def test_a_stage_that_could_hold_its_experts_still_pays_for_serving_them_from_ram():
    """Four RTX 3060 at 7/6/5/4 GiB: a stage whose experts just fit was planned without staging, and was 308 experts short."""
    need = LayerDemand((0, 0), (4 * GIB, GIB), staging={"cuda": GIB // 2})
    cards = [card("large", 3), replace(card("small", 1), bytes=GIB * 5 // 4)]      # a quarter GiB more than its layer's experts
    choice = split_layers(need, cards, 64 * GIB)
    assert choice.experts == "ram" and cuts(choice) == [("large", 0, 1), ("small", 1, 2)]
    assert [stage.missing for stage in choice.stages] == [GIB * 3 // 2, GIB // 4]


MIXED_EXPERTS = (1478 << 10,) * 24 + (1670 << 10,) * 16      # one expert of each layer: the layers' formats differ
KEPT = 17                                                   # 16 staging slots and a spare, for two sequences


def mixed_demand(**change):
    """About Qwen4 SQ3_K_XL with two sequences of 4,096 tokens and MTP."""
    experts = tuple(256 * size for size in MIXED_EXPERTS)
    engines = "sycl", "hip"
    values = dict(last=625 * MIB, every=399 * MIB, workspace=dict.fromkeys(engines, 3712 * MIB), cache=GIB, first_layers=2,
                  host_per_stage=1152 * MIB, layer_staging=dict.fromkeys(engines, tuple(KEPT * size for size in MIXED_EXPERTS)),
                  pool_blocks=dict.fromkeys(engines, MIXED_EXPERTS))
    return LayerDemand((55 * MIB,) * 40, experts, **{**values, **change})


def uncovered(stage, need, pool):
    """Experts without a place once the engine has filled its slots and then its pool, by the reference of its policy."""
    from shifter.recipes.types.memory.residency import Geometry, Grants, Residency

    sizes = MIXED_EXPERTS[stage.first_layer:stage.stop_layer]
    room = stage.card.bytes - need.every - need.workspace[stage.card.backend] - sum(need.fixed[stage.first_layer:stage.stop_layer])
    room -= need.last if stage.stop_layer == 40 else 0
    resident = Residency(Geometry(len(sizes), 256, sizes), Grants(room - (KEPT - 1) * sum(sizes), 256 - KEPT)).fill()
    return max(0, 256 * len(sizes) - len(resident) - (pool - POOL_LEAST) // max(sizes))


@pytest.mark.parametrize("backend", ["sycl", "hip"])
def test_a_bounded_pool_holds_what_staging_slots_and_equal_blocks_displace(backend):
    """7 + 10 GiB with 14 GiB of RAM: the plan left out both, and the stages were 78 and 423 experts short at load."""
    cards = [card("a", 7, backend=backend), card("b", 10, backend=backend)]

    def short(need):
        choice = split_layers(need, cards, 14 * GIB)
        assert choice.experts == "pools"
        grants = share_ram([stage_ram(stage, need, "pools") for stage in choice.stages], 14)
        return [uncovered(stage, need, pool_bytes(stage, need, grant * GIB)) for stage, grant in zip(choice.stages, grants)]
    assert short(mixed_demand()) == [0, 0]
    assert min(short(mixed_demand(layer_staging={}, pool_blocks={}))) > 0
    with pytest.raises(ValueError, match="bounded pools need 13 GiB"):
        split_layers(mixed_demand(), cards, 12 * GIB)


def test_a_stage_with_room_for_every_expert_still_pools_those_its_staging_slots_displace():
    need = mixed_demand()
    choice = split_layers(need, [card("a", 24, backend="sycl"), card("b", 24, backend="sycl")], 64 * GIB, "ram")
    assert [stage.missing for stage in choice.stages] == [
        KEPT * sum(MIXED_EXPERTS[stage.first_layer:stage.stop_layer]) for stage in choice.stages]


def test_bounded_pools_only_when_ram_cannot_hold_a_full_copy():
    need, cards = demand(), [card("a", 5), card("b", 5)]
    choice = split_layers(need, cards, 6 * GIB)
    assert choice.experts == "pools"
    held = 4 * GIB
    for stage in choice.stages:
        assert stage.missing < pool_bytes(stage, need) < held
    with pytest.raises(ValueError, match="cannot hold the experts"):
        split_layers(need, cards, 4 * GIB)
    assert sum(pool_bytes(stage, need) for stage in choice.stages) < 3.75 * GIB
    with pytest.raises(ValueError, match="bounded pools need 6 GiB"):       # a stage's RAM grant is whole GiB
        split_layers(need, cards, int(3.75 * GIB) + 2 * need.host_per_stage)
    with pytest.raises(ValueError, match="bounded expert pools do not work"):
        split_layers(demand(pools=False), cards, 6 * GIB)


def test_an_explicit_expert_placement_is_kept_or_refused():
    cards = [card("a", 5), card("b", 5)]
    with pytest.raises(ValueError, match="no split keeps the experts in VRAM: 2.0 GiB"):
        split_layers(demand(), cards, 64 * GIB, "device")
    roomy = [card("a", 20), card("b", 20)]
    assert split_layers(demand(), roomy, 64 * GIB, "ram").experts == "ram"


def test_layers_that_must_come_first_and_cards_that_are_too_small():
    choice = split_layers(demand(first_layers=5), [card("fast", 30), card("slow", 30, 2.0)], 0)
    assert cuts(choice)[0] == ("slow", 0, 5)
    with pytest.raises(ValueError, match="no split fits the cards: .*a offers 1.0 GiB"):
        split_layers(demand(), [card("a", 1), card("b", 1)], 64 * GIB)
    with pytest.raises(ValueError, match="at least two cards"):
        split_layers(demand(), [card("a", 100)], 0)


def test_an_engine_can_reserve_more_than_another():
    cards = [card("fast", 8), card("slow", 12, 2.0, backend="hip")]
    split_layers(demand(layers=13), cards, 0)
    with pytest.raises(ValueError, match="do not fit in VRAM"):
        split_layers(demand(layers=13, workspace={"hip": 2 * GIB}), cards, 0, "device")


def test_another_order_is_used_when_the_fastest_card_cannot_run_last():
    """Review 002, R03: 6 and 2 GiB of layers on a slow card of 4 GiB and a fast one of 8 GiB."""
    need = LayerDemand((6 * GIB, 2 * GIB), (0, 0))
    assert cuts(split_layers(need, [card("slow", 4, 2.0), card("fast", 8)], 0)) == [("fast", 0, 1), ("slow", 1, 2)]
    with pytest.raises(ValueError, match="no split fits the cards: .*the last stage must run on sycl"):
        split_layers(replace(need, last_backends=("sycl",)), [card("slow", 4, 2.0), card("fast", 8)], 0)


def test_a_pool_backs_every_expert_the_card_does_not_hold():
    """Review 002, R03: 31 of 32 GiB outside VRAM once got a pool of 30 GiB."""
    stage = StageChoice(card("a", 8), 0, 32, 31 * GIB)
    assert pool_bytes(stage, demand(layers=32)) == 31 * GIB + POOL_SLACK
    assert pool_bytes(replace(stage, missing=32 * GIB - POOL_LEAST // 2), demand(layers=32)) is None


def test_a_pool_gives_up_slack_to_fit_a_grant():
    """Two RTX 3060 Ti with MTP: this split served within 12 GiB of RAM, but the planner once asked for 16."""
    need = LayerDemand((0,) * 40, (389 * MIB,) * 40, host_per_stage=1152 * MIB, host=(8 * MIB,) * 40)
    stages = [StageChoice(card("a", 8), 0, 22, 4485 * MIB), StageChoice(card("b", 8), 22, 40, 4157 * MIB)]
    grants = [stage_ram(stage, need, "pools") for stage in stages]
    assert grants == [6, 6]
    pools = [pool_bytes(stage, need, grant * GIB) // MIB for stage, grant in zip(stages, grants)]
    assert pools == [6144 - 1152 - 22 * 8, 4157 + 512]
    assert 12 * 1024 - sum(pools) >= 2622                   # what the two stages had beside their pools


def test_a_cut_is_chosen_that_the_ram_grant_covers():
    """The cut with the least traffic needs one GiB more, in whole GiB per stage, than another one."""
    need = LayerDemand((0,) * 4, (GIB,) * 4, cache=GIB // 2, host_per_stage=GIB)
    cards = [card("a", 1), card("b", 1)]
    free = split_layers(need, cards, 64 * GIB, "ram")
    assert cuts(free) == [("a", 0, 2), ("b", 2, 4)]
    results = {ram: outcome(need, cards, ram * GIB) for ram in range(3, 9)}
    assert results == {ram: exhaustive(need, cards, ram * GIB) for ram in range(3, 9)}


def exhaustive(need, cards, ram):
    """Whether any order and cut works, by trying them all: the best mode and its least traffic."""
    layers, found = len(need.fixed), {}
    for count in range(2, len(cards) + 1):
        for order in permutations(cards, count):
            if need.last_backends and order[-1].backend not in need.last_backends:
                continue
            for stops in combinations(range(max(1, need.first_layers), layers), count - 1):
                for from_ram in (False, True):
                    traffic, copies, pools, resident = 0, 0, 0, 0
                    for offer, first, stop in zip(order, (0, *stops), (*stops, layers)):
                        experts = sum(need.experts[first:stop])
                        room = offer.bytes - offer.reserved - need.every - need.workspace.get(offer.backend, 0) - sum(need.fixed[first:stop])
                        room -= (need.first if not first else 0) + (need.last if stop == layers else 0)
                        room -= need.staging.get(offer.backend, 0) if from_ram else 0       # by the plan's mode, not by the stage
                        if room < min(experts, need.cache) or room < experts and not from_ram:
                            break
                        beside = sum(need.host[first:stop]) + (need.host_last.get(offer.backend, 0) if stop == layers else 0)
                        lack, own = max(0, experts - room), need.host_per_stage + beside
                        traffic += lack * lack // experts if lack else 0
                        copies += ceil((experts + own) / GIB)
                        resident += ceil(((need.host_per_stage if need.host_resident is None else need.host_resident) + beside) / GIB)
                        pool = lack + POOL_LEAST + (0 if lack else MIB)         # the least that works
                        pools += ceil((pool + own) / GIB) if pool < experts else inf
                    else:
                        modes = (("ram", copies * GIB <= ram), ("pools", pools * GIB <= ram)) if from_ram else (("device", resident * GIB <= ram),)
                        for mode, works in modes:
                            if works:
                                found[mode] = min(found.get(mode, inf), traffic)
    mode = next((mode for mode in ("device", "ram", "pools") if mode in found), None)
    return mode, found[mode] // GIB if mode else 0


def outcome(need, cards, ram):
    try:
        choice = split_layers(need, cards, ram)
    except ValueError:
        return None, 0
    experts = [sum(need.experts[stage.first_layer:stage.stop_layer]) for stage in choice.stages]
    grants = [stage_ram(stage, need, choice.experts) for stage in choice.stages]
    assert sum(grants) * GIB <= ram
    if choice.experts == "pools":
        for stage, grant in zip(choice.stages, grants):
            pool, own = pool_bytes(stage, need, grant * GIB), need.host_per_stage + sum(need.host[stage.first_layer:stage.stop_layer])
            own += need.host_last.get(stage.card.backend, 0) if stage.stop_layer == len(need.fixed) else 0
            assert pool >= stage.missing + (POOL_LEAST if stage.missing else 0) and pool + own <= grant * GIB
    return choice.experts, sum(stage.missing ** 2 // held if held else 0 for stage, held in zip(choice.stages, experts)) // GIB


def test_nothing_feasible_is_missed():
    """Against every order and cut, on small random machines: equal and mixed vendors, tight VRAM and tight RAM."""
    random, seen = Random(2), Counter()
    for _ in range(1500):
        layers, eighth = random.randint(2, 6), GIB // 8
        need = LayerDemand(
            tuple(random.randint(0, 12) * eighth for _ in range(layers)), tuple(random.randint(0, 24) * eighth for _ in range(layers)),
            first=random.randint(0, 4) * eighth, last=random.choice((0, 0, 8)) * eighth, every=random.randint(0, 6) * eighth,
            workspace={"hip": random.randint(0, 8) * eighth}, staging={"cuda": random.randint(0, 4) * eighth},
            host_resident=random.randint(0, 6) * eighth, host_last=random.choice(({}, {"hip": 6 * eighth})),
            cache=random.randint(0, 6) * eighth, first_layers=random.choice((1, 1, 2)), host_per_stage=random.randint(0, 2) * GIB,
            host=random.choice(((), (eighth,) * layers)), last_backends=random.choice((None, None, ("cuda",))))
        cards = [card(name, random.randint(1, 9), random.choice((1.0, 1.0, 2.0)), random.choice(("cuda", "hip")))
                 for name in "abcd"[:random.randint(2, 4)]]
        cards[0] = replace(cards[0], reserved=random.choice((0, 0, GIB)))
        need = replace(need, host=need.host or (0,) * layers)
        ram = random.randint(0, 18) * GIB
        mode, traffic = outcome(need, cards, ram)
        expected, least = exhaustive(need, cards, ram)
        seen[mode] += 1
        assert mode == expected and traffic <= least, (need, cards, ram)
    assert min(seen[mode] for mode in ("device", "ram", "pools", None)) > 50, seen


def test_the_drafter_has_its_own_share_and_can_decide_the_last_card():
    cards = [card("fast", 12, backend="hip"), card("slow", 12, 2.0)]
    assert cuts(split_layers(demand(), cards, 0))[-1][0] == "fast"
    assert cuts(split_layers(demand(last_backends=("cuda",)), cards, 0))[-1][0] == "slow"
    with pytest.raises(ValueError, match="last stage must run on sycl"):
        split_layers(demand(last_backends=("sycl",)), cards, 0)


UUIDS = {name: f"00000000-0000-0000-0000-00000000000{i}" for i, name in enumerate(("nv", "amd", "intel", "igpu"), 1)}


def inventory():
    def view(api, name, vendor, bus, free, kind="discrete"):
        return ApiView(api, 0, name, pci=f"0000:{bus}:00.0", uuid=UUIDS[name], vendor_id=vendor, kind=kind,
                       total_bytes=32 * GIB, free_bytes=free)
    return build_inventory([view("cuda", "nv", 0x10DE, "01", 10 * GIB), view("hip", "amd", 0x1002, "02", 9 * GIB),
                            view("level_zero", "intel", 0x8086, "03", None),
                            view("hip", "igpu", 0x8086, "04", 9 * GIB, "integrated")])


def test_cards_come_from_the_profile_or_from_what_is_free():
    found = {c.name: (c.backend, (c.bytes - c.reserved) // GIB) for c in offered_cards(None, inventory())}       # the limit is rounded up, the room is not
    assert found == {"nv": ("cuda", 9), "amd": ("hip", 8), "intel": ("sycl", 30)}
    listed = offered_cards([{"device_uuid": UUIDS["amd"], "vram_limit_gib": 4, "layer_seconds": 2.5}], inventory())
    assert [(c.backend, c.bytes // GIB, c.seconds) for c in listed] == [("hip", 4, 2.5)]


def test_a_limit_above_the_free_memory_offers_only_what_is_free():
    """A limit of the whole card is what users write; the driver's share of it cannot hold layers or a drafter."""
    entries = [{"device_uuid": UUIDS["nv"], "vram_limit_gib": 12}, {"device_uuid": UUIDS["amd"], "vram_limit_gib": 9},
               {"device_uuid": UUIDS["intel"], "vram_limit_gib": 31}]
    assert [(c.bytes // GIB, c.reserved) for c in offered_cards(entries, inventory())] == [(12, 2 * GIB), (9, 0), (31, 0)]
    memory = {"ram_limit_gib": 0}
    full = {"memory": memory, "layer_split": {"stages": "auto", "devices": entries[:2]}}
    exact = {"memory": memory, "layer_split": {"stages": "auto", "devices": [{**entries[0], "vram_limit_gib": 10}, entries[1]]}}
    for need, spec in ((demand(), {}), (demand(drafter=2 * GIB), {"speculative": {"method": "dflash2", "device": UUIDS["nv"]}})):
        split = [automatic_split(need, {**profile, **spec}, inventory()) for profile in (full, exact)]
        assert cuts(split[0][1]) == cuts(split[1][1])
        assert {s["vram_limit_gib"] for s in split[0][0]["layer_split"]["stages"]} == {12, 9}     # the limit itself stays


def test_the_result_is_an_ordinary_profile():
    profile = {"memory": {"ram_limit_gib": 6}, "layer_split": {"stages": "auto", "devices": [
        {"device_uuid": UUIDS["nv"], "vram_limit_gib": 5}, {"device_uuid": UUIDS["amd"], "vram_limit_gib": 5}]}}
    resolved, choice = automatic_split(demand(host_per_stage=0), profile, inventory())
    split = LayerSplit.model_validate(resolved["layer_split"])
    assert split.stages[-1].stop_layer == 8 and split.head_ratios == [0.0, 1.0]
    assert choice.experts == "pools" and all(stage.expert_ram_mib for stage in split.stages)
    assert resolved["memory"]["backing"]["experts"] == "ram"


def test_a_drafter_takes_room_from_the_card_that_runs_it():
    profile = {"memory": {"ram_limit_gib": 0}, "layer_split": {"stages": "auto", "devices": [
        {"device_uuid": UUIDS["nv"], "vram_limit_gib": 8}, {"device_uuid": UUIDS["amd"], "vram_limit_gib": 12, "layer_seconds": 2}]}}
    need = demand(drafter=2 * GIB)
    last = lambda target: [s.stop_layer for s in automatic_split(
        need, {**profile, "speculative": {"method": "dflash2", "device": target}}, inventory())[1].stages][0]
    assert last("auto") == last(UUIDS["nv"]) == 4 and last(UUIDS["amd"]) == 3
    twice = {"stages": "auto", "devices": [{"device_uuid": UUIDS["nv"]}, {"device_uuid": "0000:01:00.0"}]}
    with pytest.raises(ValueError, match="twice"):
        automatic_split(need, {"layer_split": twice}, inventory())


def test_settings_of_fixed_and_automatic_stages_do_not_mix():
    fixed = [{"backend": "cuda", "device_uuid": UUIDS["nv"], "stop_layer": 4, "vram_limit_gib": 5}] * 2
    devices = [{"device_uuid": UUIDS["nv"]}, {"device_uuid": UUIDS["amd"]}]
    LayerSplit.model_validate({"stages": "auto", "head_ratios": "layers"})
    LayerSplit.model_validate({"stages": fixed})                # the last stage keeps the whole head
    for bad in ({"stages": "auto", "head_rows": 100}, {"stages": "auto", "head_ratios": [1.0, 1.0]},
                {"stages": fixed, "devices": devices, "head_ratios": "even"},
                {"stages": fixed, "head_rows": 100, "head_ratios": "even"}):
        with pytest.raises(ValueError):
            LayerSplit.model_validate(bad)


def test_resolution_records_what_was_chosen(monkeypatch):
    import shifter.runtime.devices as devices
    seen = {}

    class Recipe:
        id, priority, layer_stages, supports_resource_limits = "r", 1, True, True

        def supports(self, context):
            return True

        def layer_demand(self, context):
            return demand()

        def resolve(self, context):
            from shifter.recipes.contracts import RecipePlan
            seen.update(context.profile)
            return RecipePlan("r", "cuda", "m", {"default": None}, {}, {}, self)

    monkeypatch.setattr(devices, "discover", inventory)
    monkeypatch.setattr("shifter.recipes.card.unusable", lambda backend, view: "")      # whatever backends this checkout has
    context = RecipeContext(Artifact(Path("m"), "m", False, {"default": None}),
                            {"layer_split": {"stages": "auto"}, "memory": {"ram_limit_gib": 20}}, Path("."))
    plan = resolution.resolve_recipe(context, [Recipe()])
    record = plan.configuration["automatic_split"]
    assert record["layer_split"] == seen["layer_split"] and seen["layer_split"]["stages"][-1]["stop_layer"] == 8
    assert "layers 0-" in record["reason"]


def test_an_exported_automatic_split_is_replayed_and_not_planned_again(tmp_path, monkeypatch):
    from shifter import cli
    from shifter.configuration import Profile
    monkeypatch.setattr("shifter.weights.identity.artifact_identity", lambda path: "0" * 64)
    profile = Profile.model_validate({"model": str(tmp_path / "m.gguf"), "layer_split": {"stages": "auto"},
                                                "memory": {"ram_limit_gib": 20}})
    chosen, _ = automatic_split(demand(), profile.model_dump(exclude_unset=True), inventory())
    split = {"reason": "", "layer_split": chosen["layer_split"], "memory": chosen["memory"]}
    export = cli.replayable_profile(profile, [{"id": "m", "pquant": {"placement": {"automatic_split": split}}}])
    replay = Profile.model_validate(export).model_dump(exclude_unset=True, mode="json")
    assert replay["layer_split"]["stages"] == chosen["layer_split"]["stages"]
    assert replay["memory"] == chosen["memory"]


def test_measured_speeds_are_used_when_every_card_has_one(tmp_path):
    from shifter.runtime import calibration

    artifact, cards = Artifact(Path("m"), "m", False, {"default": None}), inventory()
    record, views = tmp_path / "calibration.json", {d.name: d for d in cards}
    entries = [{"device_uuid": UUIDS["nv"], "vram_limit_gib": 5}, {"device_uuid": UUIDS["amd"], "vram_limit_gib": 5}]
    profile = {"memory": {"ram_limit_gib": 6}, "layer_split": {"stages": "auto", "devices": entries}}

    def plan(devices=entries):
        split = {**profile, "layer_split": {"stages": "auto", "devices": devices}}
        return automatic_split(demand(host_per_stage=0), split, cards, calibration.layer_seconds(artifact, record))[1]

    nv, amd = views["nv"].view("cuda"), views["amd"].view("hip")
    calibration.save(artifact, {(nv, "cuda"): {"decode_layer_s": 2e-4}}, record)
    assert "not all of them are measured" in plan().speeds
    calibration.save(artifact, {(amd, "hip"): {"decode_layer_s": 1e-4}}, record)
    measured = plan()
    assert [stage.card.name for stage in measured.stages] == ["nv", "amd"]         # the faster card runs last
    assert measured.speeds == "measured layer times: nv 200 us, amd 100 us" and measured.speeds in describe(measured)
    given = plan([{**entries[0], "layer_seconds": 1}, {**entries[1], "layer_seconds": 3}])
    assert given.stages[-1].card.name == "nv" and given.speeds == "card speeds from the profile"

    other_model = Artifact(Path("n"), "another", False, {"default": None})
    assert calibration.layer_seconds(other_model, record)(nv, "cuda") is None
    assert calibration.layer_seconds(artifact, record)(replace(nv, driver="next"), "cuda") is None


def test_qwen4_counts_the_scratch_for_history_kept_in_ram():
    """At a long context a CUDA stage holds two layers of a prompt's KV on the card although the KV is in RAM."""
    import os

    path = os.environ.get("SHIFTER_QWEN4_MODEL")
    if not path:
        pytest.skip("needs the Qwen4 file")
    from shifter.recipes.shifter.qwen4_moe.staged.recipe import RECIPE
    from shifter.weights.adapters.ggml_qwen4 import reader_for

    artifact = SimpleNamespace(path=path, metadata={"config": reader_for(path).config})
    def cuda(context, slots=1, **memory):
        profile = {"context_size": context, "scheduling": {"max_sequences": slots}, "memory": memory}
        return RECIPE.layer_demand(SimpleNamespace(profile=profile, artifact=artifact)).workspace["cuda"]
    kept = {"backing": {"kv": "ram"}}
    assert cuda(262144) == cuda(8192)                                   # KV on the card is counted by layer
    assert 500 * MIB < cuda(262144, **kept) - cuda(262144) < 560 * MIB
    assert cuda(8192, **kept) - cuda(8192) < 20 * MIB
    assert cuda(262144, slots=4, **kept) == cuda(262144, **kept)        # one sequence's prompt at a time


def test_an_automatic_split_counts_the_drafter(monkeypatch, tmp_path):
    """The planner reads speculation as the split does: resolved, with where the drafter goes left out."""
    from shifter.recipes.shifter.qwen4_moe.staged import speculation
    from shifter.recipes.shifter.qwen4_moe.staged.recipe import RECIPE

    class Known(Exception):
        pass
    seen, draft = [], tmp_path / "d.gguf"
    draft.touch()

    def size(declaration, model, slots):
        seen.append((declaration.method, declaration.needs.max_window, declaration.beside_layer, slots))
        return 0

    def stop(path):
        raise Known             # the tensors come next, and need the file
    monkeypatch.setattr(speculation.Qwen4Drafting, "drafter_bytes", lambda self, *args: size(*args))
    monkeypatch.setattr("shifter.weights.adapters.ggml_qwen4.reader_for", stop)
    config = {"max_position_embeddings": 262144, "num_hidden_layers": 40, "mtp_draft_layers": 1, "vocab_size": 248320, "hidden_size": 2048, "hc_count": 4}
    artifact = SimpleNamespace(path=Path("model.gguf"), metadata={"config": config})
    for asked in ({"method": "mtp", "max_tokens": 3}, {"method": "dflash2", "max_tokens": 7, "draft_model": str(draft), "device": "auto"}, {"method": "none"}):
        with pytest.raises(Known):
            RECIPE.layer_demand(SimpleNamespace(profile={"speculative": asked, "scheduling": {"max_sequences": 2}}, artifact=artifact))
    assert seen == [("mtp", 4, 39, 2), ("dflash2", 8, None, 2)]


def grants(profile):
    return [stage["ram_limit_gib"] for stage in profile["layer_split"]["stages"]]


def ram_split(host, vram, ram, experts="device", monkeypatch=None, **change):
    """An automatic split over two cards, for layers whose experts fit in VRAM and whose other data is partly in RAM."""
    layers = len(host)
    need = LayerDemand((0,) * layers, (GIB,) * layers, host=tuple(int(gib * GIB) for gib in host),
                       **{"host_per_stage": GIB, "host_resident": 0, **change})
    monkeypatch.setattr("shifter.recipes.placement.offered_cards", lambda *_: [card("a", vram[0], 2.0), card("b", vram[1])])
    return automatic_split(need, {"layer_split": {"stages": "auto"}, "memory": {"ram_limit_gib": ram, "backing": {"experts": experts}}},
                           SimpleNamespace())


def test_an_automatic_split_plans_with_the_ram_that_is_free(monkeypatch):
    """A grant of 22 GiB where 6 are free: full copies would fail while they load, bounded pools fit."""
    monkeypatch.setattr("shifter.recipes.placement.offered_cards", lambda *_: [card("a", 7), card("b", 7)])
    need = LayerDemand((0,) * 16, (GIB,) * 16, host_per_stage=0)
    profile = {"layer_split": {"stages": "auto"}, "memory": {"ram_limit_gib": 22}}
    assert automatic_split(need, profile, SimpleNamespace(), available=30 * GIB)[1].experts == "ram"
    planned, choice = automatic_split(need, profile, SimpleNamespace(), available=8 * GIB)
    assert choice.experts == "pools" and sum(grants(planned)) == 8
    assert "8.0 GiB of RAM is free" in choice.speeds


def test_a_container_offers_what_its_limit_leaves(tmp_path):
    from shifter.host.platform import _group_memory

    assert _group_memory(tmp_path) == float("inf")
    for name, text in {"memory.max": "max\n", "memory.current": "900\n", "memory.stat": "anon 300\ninactive_file 500\n"}.items():
        (tmp_path / name).write_text(text)
    assert _group_memory(tmp_path) == float("inf")
    (tmp_path / "memory.max").write_text("1000\n")
    assert _group_memory(tmp_path) == 600


def test_resident_experts_leave_each_stage_the_ram_its_own_layers_need(monkeypatch):
    """Two layers of history in RAM, 7 and 3 GiB, on two cards that hold one layer each: a grant of 10 fits, 5/5 did not."""
    profile, choice = ram_split((7, 3), (1, 1), 10, monkeypatch=monkeypatch)
    assert choice.experts == "device" and grants(profile) == [7, 3]
    assert grants(ram_split((7, 3), (1, 1), 13, monkeypatch=monkeypatch)[0]) == [9, 4]       # what is left is shared
    with pytest.raises(ValueError, match="fit in VRAM, but the stages need 10 GiB of RAM for other data, 9.0 GiB is granted"):
        ram_split((7, 3), (1, 1), 9, monkeypatch=monkeypatch)


def test_a_cut_moves_when_only_that_fits_the_ram(monkeypatch):
    """Whole GiB per stage: 1.5 + 1.5 + 1 + 1 GiB need 6 GiB when cut 1.5 | 3.5, and 5 GiB when cut 3 | 2."""
    host = (1.5, 1.5, 1, 1)
    free, _ = ram_split(host, (3, 3), 6, monkeypatch=monkeypatch)
    tight, choice = ram_split(host, (3, 3), 5, monkeypatch=monkeypatch)
    assert choice.experts == "device" and tight["layer_split"]["stages"][0]["stop_layer"] == 2 and grants(tight) == [3, 2]
    assert sum(grants(free)) == 6
    with pytest.raises(ValueError, match="need 5 GiB of RAM"):
        ram_split(host, (3, 3), 4, monkeypatch=monkeypatch)


def test_a_grant_that_no_mode_fits_names_the_ram_and_not_the_cards(monkeypatch):
    with pytest.raises(ValueError, match="RAM") as refused:
        ram_split((7, 3), (1, 1), 9, "auto", monkeypatch=monkeypatch)
    assert "do not fit in VRAM" not in str(refused.value)


def test_a_refusal_counts_what_a_stage_works_in_and_names_the_drafter():
    demand = LayerDemand(fixed=(GIB // 8,) * 4, experts=(GIB,) * 4, workspace={"cuda": 2 * GIB}, staging={"cuda": GIB}, cache=GIB, last=GIB, drafter=GIB)
    cards = [CardOffer(name, "cuda", 2 * GIB) for name in ("a", "b")]
    with pytest.raises(ValueError, match=r"need 1.5 GiB beside the experts \(1.0 GiB of it for the drafter\) and each stage 4.0 GiB more"):
        split_layers(demand, cards, 64 * GIB)


from shifter.recipes.placement import stages_hold_experts  # noqa: E402


def chunked(workspace, layers=8, experts=1.0, **change):
    """A model whose workspace is ``workspace[chunk]`` GiB for each prompt chunk, 0 for the plan's own."""
    whole = demand(layers, experts=experts, **change)
    return replace(whole, every=int(workspace[0] * GIB), resident=tuple((chunk, replace(whole, every=int(size * GIB))) for chunk, size in workspace.items()))


@pytest.mark.parametrize("cards,ram,experts,chunk", [
    ((10, 10), 0, "device", 0),                 # fits
    ((7, 7), 64, "device", 2048),               # fits with a narrower prompt chunk
    ((10, 5), 64, "device", 2048),               # the same on uneven cards
    ((6, 6), 64, "ram", 0),                     # no chunk is narrow enough: then experts leave
])
def test_a_split_narrows_the_prompt_chunk_before_an_expert_leaves(cards, ram, experts, chunk):
    offers = [card(f"c{index}", size) for index, size in enumerate(cards)]
    choice = split_layers(chunked({0: 4, 4096: 3, 2048: 1.9}), offers, ram * GIB)
    assert (choice.experts, choice.chunk) == (experts, chunk)
    assert experts == "device" or "prompt chunks of 2048" in choice.rejected["device"]
    if experts == "ram":
        with pytest.raises(ValueError, match="keeps the experts in VRAM"):
            split_layers(chunked({0: 4, 4096: 3, 2048: 1.9}), offers, ram * GIB, "device")
        with pytest.raises(ValueError, match="two cards"):
            split_layers(chunked({0: 4, 4096: 3, 2048: 1.9}), [card("c", 1)], 0)
    else:
        assert split_layers(chunked({0: 4, 4096: 3, 2048: 1.9}), offers, 64 * GIB, "ram").experts == "ram"      # what the user asked for


def test_named_stages_follow_the_same_rule_also_when_a_card_holds_two():
    nv, amd = UUIDS["nv"], UUIDS["amd"]
    need = chunked({0: 4, 4096: 3, 2048: 1}, layers=8, experts=0.75)

    def ask(*stages):
        entries = [{"device_uuid": uuid, "vram_limit_gib": limit, "stop_layer": stop} for uuid, limit, stop in stages]
        return stages_hold_experts(need, {"layer_split": {"stages": entries}}, inventory())
    assert ask((amd, 8, 4), (nv, 9, 8)) == (0, "")
    assert ask((amd, 6, 4), (nv, 9, 8)) == (2048, "")
    chunk, why = ask((amd, 4, 4), (nv, 9, 8))
    assert chunk is None and "layers 0-3" in why and "prompt chunks of 2048" in why
    assert ask((nv, 5, 3), (amd, 8, 5), (nv, 5, 8))[0] == 2048        # two stages of one card share what is free there: 10 GiB
    assert ask((nv, 9, 5), (amd, 8, 6), (nv, 9, 8))[0] == 2048
    assert ask((nv, 9, 7), (nv, 9, 8))[0] is not None


@pytest.mark.parametrize("second", ["fits", "refused"])
def test_a_refused_preparation_of_a_split_tries_the_next_placement_once(monkeypatch, second):
    from types import SimpleNamespace

    from shifter.recipes.contracts import RecipePlan
    from shifter.recipes.split import prepare
    from shifter.recipes.split.recipe import LayerSplitRecipe
    from shifter.recipes.types.memory.planner import CapacityError

    tried = []

    def plan(name, **more):
        return RecipePlan(name, "split", "m", {"m": None}, {"host_ledger": "ledger", **more}, {}, None)

    def attempt(each):
        tried.append((each.recipe_id, each.configuration["host_ledger"]))
        if each.recipe_id == "resident" or second == "refused":
            raise CapacityError(f"{each.recipe_id} finds no room")
        return SimpleNamespace()
    monkeypatch.setattr(prepare, "prepare_split", attempt)
    recipe = LayerSplitRecipe.__new__(LayerSplitRecipe)
    first = plan("resident", lower_placement=lambda: plan("offloaded", host_ledger="its own"))
    if second == "fits":
        assert recipe.prepare(first).plan.recipe_id == "offloaded"
    else:
        with pytest.raises(CapacityError, match="offloaded finds no room"):
            recipe.prepare(first)
    assert tried == [("resident", "ledger"), ("offloaded", "ledger")]


# --- the user's own order and shares

def fixed(names, **split):
    return {"layer_split": {"stages": "auto", "device_order": "fixed", "devices": [{"device_uuid": name} for name in names], **split}}


def stages_of(names, layers=8, **split):
    profile, _ = automatic_split(demand(), fixed(names, **split), inventory())
    return profile["layer_split"]["stages"], profile


def test_ratios_give_whole_layers_that_add_up():
    from shifter.recipes.placement import partition_layers

    assert list(partition_layers([4, 3, 3], 40, 0)) == [16, 28, 40]
    assert partition_layers([1, 1, 1], 40, 0)[-1] == 40 and partition_layers([1, 1, 1], 40, 0) == partition_layers([7, 7, 7], 40, 0)
    stops = partition_layers([1000, 1, 1], 40, 0)
    assert list(stops) == [38, 39, 40]              # every share that is asked for gets a layer


def test_listed_cards_all_run_in_their_order_without_any_memory_setting():
    names = [device.key for device in inventory().devices if device.kind == "discrete"][:2]
    for order in (names, names[::-1]):
        stages, profile = stages_of(order, layer_ratios=[1, 1])
        assert [stage["stop_layer"] for stage in stages] == [4, 8]
        assert [inventory().resolve(stage["device_uuid"]).key for stage in stages] == order
        assert not {"devices", "device_order", "layer_ratios"} & profile["layer_split"].keys()        # the export names what ran


def test_a_card_named_twice_or_unknown_is_refused():
    names = [device.key for device in inventory().devices if device.kind == "discrete"]
    with pytest.raises(ValueError, match="twice|same|once"):
        automatic_split(demand(), fixed([names[0], names[0]]), inventory())
    with pytest.raises(ValueError, match="no GPU|unknown|present"):
        automatic_split(demand(), fixed([names[0], "cuda:17"]), inventory())


def test_a_card_without_kernels_is_passed_over_or_refused_by_name():
    names = [device.key for device in inventory().devices if device.kind == "discrete"][:2]
    barred = lambda backend, view: "no kernels" if backend == inventory().resolve(names[0]).views[0].api else ""  # noqa: E731
    with pytest.raises(ValueError, match="cannot hold layers: no kernels"):
        automatic_split(demand(), fixed(names), inventory(), unusable=barred)


def test_head_shares():
    from shifter.recipes.placement import head_share

    shares = lambda setting: [head_share(setting, index, 3, first, stop, 40) for index, (first, stop) in enumerate([(0, 16), (16, 28), (28, 40)])]  # noqa: E731
    assert shares(None) == [0, 0, 1] and shares("even") == pytest.approx([1 / 3] * 3) and shares("layers") == pytest.approx([.4, .3, .3])
    assert shares([2, 1, 1]) == [.5, .25, .25] and shares([0, 1, 0]) == [0, 1, 0]
