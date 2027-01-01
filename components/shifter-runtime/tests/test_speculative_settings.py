"""The same profile asks for the same speculation on every engine and behind every split, or is refused before anything is loaded."""
import itertools

import pytest
from test_staged_recipe import resident_profile, resolve_resident

ENGINES = ("cuda", "hip", "sycl")
RECIPES = {name: f"shifter/qwen4_moe/{name}" for name in ENGINES}
PLACES = [(name,) for name in ENGINES] + list(itertools.permutations(ENGINES, 2)) + list(itertools.permutations(ENGINES, 3))


def plan(place, speculative, draft_layers=1, **settings):
    profile, artifact = resident_profile()
    artifact.metadata["config"].update(mtp_draft_layers=draft_layers, layer_types=["full_attention"] * 40)
    stages = {stage["backend"]: stage for stage in profile["layer_split"]["stages"]}
    if len(place) == 1:
        del profile["layer_split"]
        profile.update(recipe=RECIPES[place[0]], device_uuid=stages[place[0]]["device_uuid"], memory={"vram_limit_gib": 29})
    else:
        profile["layer_split"] = {"stages": [dict(stages[name], stop_layer=40 * (i + 1) // len(place)) for i, name in enumerate(place)]}
    del profile["speculative"]
    if speculative is not None:
        profile["speculative"] = speculative
    return resolve_resident({**profile, **settings}, artifact)


@pytest.mark.parametrize("place", PLACES, ids="-".join)
def test_every_place_resolves_the_same_request(place, monkeypatch):
    from shifter.recipes.shifter.qwen4_moe.staged import mtp
    monkeypatch.setattr(mtp, "device_bytes", lambda *_: 1 << 30)

    def choice(speculative, **options):
        return plan(place, speculative, **options)["speculation_choice"]

    automatic = {"method": "mtp", "depth": 3, "chosen": "automatic", "head": "auto", "windows": "lines", "width": "adaptive"}
    assert choice(None) == choice({"method": "auto"}) == choice({}) == automatic
    assert choice({"max_tokens": 2}) == {**automatic, "depth": 2}
    assert choice({"method": "none"}) == {"method": "none", "depth": 0, "chosen": "requested"}
    for depth, head in itertools.product((1, 3, 7, 8), ("auto", "full", "optimized")):
        asked = {"method": "mtp", "max_tokens": depth, "mtp_draft_head": head}
        assert choice(asked) == {"method": "mtp", "depth": depth, "chosen": "requested", "head": head, "windows": "lines", "width": "adaptive"}
    drafter = {"method": "dflash2", "draft_model": __file__}
    if len(place) == 1:
        assert choice(drafter) == {"method": "dflash2", "depth": 7, "chosen": "requested", "windows": "draft trees", "width": "adaptive"}
    # A file without draft weights: an automatic choice decodes in the ordinary way, a request is refused.
    assert choice(None, draft_layers=0) == {"method": "none", "depth": 0, "chosen": "automatic"}
    refused = (({"method": "mtp"}, 0, "needs the target's MTP draft weights"), ({"method": "mtp", "max_tokens": 9}, 1, "between 1 and 8"),
               ({"method": "mtp", "max_tokens": 0}, 1, "between 1 and 8"), ({"method": "mtp", "mtp_draft_head": "INT4"}, 1, "must be auto, full, optimized"),
               ({**drafter, "max_tokens": 8}, 1, "between 1 and 7"), ({"method": "dflash2"}, 1, "must name the DFlash2 weights file"),
               ({"method": "eagle"}, 1, "MTP or DFlash2"))
    for speculative, layers, why in refused:
        with pytest.raises(ValueError, match=why):
            plan(place, speculative, layers)


@pytest.mark.parametrize("place", [place for place in PLACES if place[-1] != "sycl"], ids="-".join)
def test_the_head_and_the_depth_reach_the_stage_that_drafts(place):
    config = plan(place, {"method": "mtp", "max_tokens": 8, "mtp_draft_head": "full"})
    last = config["stage_plans"][-1].configuration if "stage_plans" in config else config
    assert (last["mtp_draft_head"], last["mtp_depth"]) == ("full", 8)


def test_the_head_reaches_an_intel_drafter(monkeypatch):
    from shifter.recipes.shifter.qwen4_moe.staged import mtp
    monkeypatch.setattr(mtp, "device_bytes", lambda *_: 1 << 30)
    asked = {"method": "mtp", "max_tokens": 8, "mtp_draft_head": "full"}
    alone, behind = plan(("sycl",), asked), plan(("cuda", "sycl"), asked)
    assert (alone["mtp_draft_head"], alone["mtp_depth"]) == ("full", 8)
    declaration = behind["speculation"]["declaration"]
    assert declaration.settings["head"] == "full" and declaration.needs.max_window == 9


# ---- one rule for the width of shared rounds (Review 008 R06, R08) ----

def _replay(cost, rounds=200, fixed=0, sequences=4, depth=3):
    """The proposals a round, for a fixed history: drafts are right for 100 rounds, then wrong."""
    from types import SimpleNamespace

    from shifter.recipes.proposals import ProposalStrategy, SharedWidth
    from shifter.recipes.speculation import BatchedSpeculation

    speculation = object.__new__(BatchedSpeculation)
    speculation.depth, speculation.width_rule = depth, cost and SharedWidth(cost, fixed=fixed)
    sessions = [SimpleNamespace(acceptance=None) for _ in range(sequences)]
    widths = []
    for at in range(rounds):
        width = speculation._adapt(sessions, (depth,) * sequences)[0]
        widths.append(width)
        verified = [SimpleNamespace(proposal=SimpleNamespace(tokens=(1,) * width))] * sequences
        accepted = width if at < 100 else 0
        speculation._observe(sessions, verified, [((1,) * (accepted + 1), accepted, True)] * sequences)
    return widths, speculation, sessions


@pytest.mark.parametrize("method", ["mtp", "dflash2"])
def test_equal_costs_give_equal_widths_and_a_cost_explains_a_difference(method):
    from dataclasses import replace

    from shifter.recipes.shifter.qwen4_moe.staged.speculation import Qwen4Drafting

    costs = {backend: Qwen4Drafting().rounds(backend).costs[method] for backend in ("cuda", "hip", "sycl")}
    shared = costs["cuda"]
    for cost in costs.values():
        same = replace(cost, **{name: getattr(shared, name) for name in shared.__dataclass_fields__})
        assert _replay(same)[0] == _replay(shared)[0]
        widths = _replay(cost)[0]
        assert max(widths[20:100]) >= 2 and sum(widths[150:]) < sum(widths[50:100])       # deep while drafts are right
    dear = replace(shared, row_ms=shared.row_ms * 20)
    assert max(_replay(dear)[0][20:100]) < max(_replay(shared)[0][20:100])


def test_a_skipped_draft_is_tried_again_after_a_fixed_number_of_rounds():
    from shifter.recipes.proposals import ProposalStrategy, SharedWidth

    widths = _replay(lambda sequences, rows, drafted: rows if drafted else 0.9, rounds=100 + 4 * SharedWidth.PROBE)[0]
    tried = [at for at, width in enumerate(widths) if width and at > 120]
    assert tried and all(b - a == SharedWidth.PROBE + 1 for a, b in zip(tried, tried[1:]))


def test_a_fixed_width_a_missing_cost_and_a_lone_request_keep_what_was_asked():
    cost = lambda sequences, rows, drafted: rows * 10.0       # nothing pays here
    assert set(_replay(cost, fixed=2)[0]) == {2}
    assert set(_replay(None)[0]) == {3}
    assert set(_replay(cost, sequences=1)[0]) == {3}


def test_a_cancelled_request_teaches_the_rule_nothing():
    from types import SimpleNamespace

    _, speculation, sessions = _replay(lambda sequences, rows, drafted: 5.0 + rows, rounds=50)
    before = [session.acceptance.curve() for session in sessions]
    verified = [SimpleNamespace(proposal=SimpleNamespace(tokens=(1, 1)))] * len(sessions)
    speculation._observe(sessions, verified, [None] * len(sessions))
    assert [session.acceptance.curve() for session in sessions] == before


def test_a_width_that_the_profile_names_goes_before_the_drafters_confidence():
    from shifter.recipes.proposals import WindowPolicy
    from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning

    assert WindowPolicy(Tuning(fixed_rows=4)).window(7, [0.01] * 7) == 3
    assert WindowPolicy(Tuning()).window(7, [0.01] * 7) == 1


def test_the_report_says_who_chooses_the_width():
    from types import SimpleNamespace

    from shifter.recipes.drafting import RoundCost
    from shifter.recipes.proposals import ProposalStrategy, SharedWidth
    from shifter.recipes.execution_report import _drafter_row
    from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning
    from shifter.recipes.shifter.qwen4_moe.staged.dflash2 import StagedDflash2Drafter

    def described(rule=None, **tuning):
        drafter = object.__new__(StagedDflash2Drafter)
        drafter.strategy, drafter.record = ProposalStrategy(Tuning(**tuning), None, rule), {"activations": "FP16"}
        return drafter.described()

    rule = SharedWidth(RoundCost(6.0, 0.3, 0.5, 32))
    assert described(rule, fixed_rows=0, tree=False) == {"activations": "FP16", "one sequence": "by the drafter's confidence", "shared rounds": "by measured costs, or no draft",
                                                "windows": "lines, as configured"}
    assert described()["windows"] == "lines, FALLBACK, the target takes no draft trees"
    assert described(rule, fixed_rows=4)["shared rounds"].startswith("4 rows")
    assert described()["one sequence"] == "by the drafter's confidence"
    execution = SimpleNamespace(drafter_record=lambda: {"api": "hip", "device_uuid": "b", "device": "hip", "head": "all tokens"})
    speculation = SimpleNamespace(depth=3, method="mtp", width_rule=rule, statistics={"rounds": 0, "drafted": 0, "accepted": 0})
    row = _drafter_row(execution, speculation, {"device": "x", "device_uuid": "a", "backend": "cuda"}, {"b": "Radeon"})
    assert (row["device"], row["backend"], row["head"]) == ("Radeon", "hip", "all tokens") and "rounds" not in row      # none ran yet
    speculation.statistics = {"rounds": 4, "drafted": 12, "accepted": 9, "draft_calls": 4}
    execution.speculative_statistics = lambda: {"drafter": {"tree_rounds": 3}}
    assert _drafter_row(execution, speculation, {}, {})["rounds"] == {"rounds": 4, "drafted": 12, "accepted": 9, "tree_rounds": 3}
