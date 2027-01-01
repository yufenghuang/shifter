"""One configuration, one strategy, several native implementations (Review 008): what a user does not set is the same on every GPU and in every
split, and the same request state, capabilities and costs lead to the same decision. Costs, kernels and layouts may differ, decisions may not."""
import ast
from pathlib import Path

import pytest
from test_speculative_settings import PLACES, plan

from shifter.recipes import contracts
from shifter.recipes.contracts import ExternalVerification
from shifter.recipes.proposals import Candidates, best_first
from shifter.recipes.types.memory.cache_arbitration import ADAPT_ROUNDS, adapt_rounds
from shifter.recipes.proposals import WindowPolicy
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning, tuning_from

RECIPES = Path(__file__).resolve().parents[1] / "src/shifter/recipes"
QWEN4 = RECIPES / "shifter/qwen4_moe"


def of(config, name):
    """A setting as the plan has it, in a split as every stage has it."""
    values = {repr(stage.configuration[name]) for stage in config["stage_plans"]} if "stage_plans" in config else {repr(config[name])}
    assert len(values) == 1, (name, values)
    return values.pop()


@pytest.mark.parametrize("place", PLACES, ids="-".join)
def test_what_a_profile_leaves_out_is_the_same_everywhere(place, monkeypatch):
    from shifter.recipes.shifter.qwen4_moe.staged import mtp
    monkeypatch.setattr(mtp, "device_bytes", lambda *_: 1 << 30)
    bare = plan(place, None, scheduling={}, context_size="auto")
    assert of(bare, "capacity") == repr(contracts.DEFAULT_SEQUENCES) and of(bare, "context_size") == repr(contracts.DEFAULT_CONTEXT)
    # How often the experts on a card are chosen again.
    assert adapt_rounds(bare.get("profile", {})) == ADAPT_ROUNDS and of(bare, "expert_adapt_rounds") == repr(ADAPT_ROUNDS)
    assert of(plan(place, None, dev_overrides={"expert_adapt_rounds": 64}), "expert_adapt_rounds") == "64"
    named = plan(place, None, scheduling={"max_sequences": 3}, context_size=4096)
    assert (of(named, "capacity"), of(named, "context_size")) == ("3", "4096")


@pytest.mark.parametrize("backend", ["cuda", "hip", "sycl"])
def test_the_draft_window_has_the_settings_of_the_shared_policy(backend):
    """What each engine gives its drafter, from a profile that sets nothing and from one that sets everything."""
    def tuning(overrides, **settings):
        config = plan((backend,), {"method": "dflash2", "draft_model": __file__, **settings}, dev_overrides=overrides)
        return config["dflash2_tuning"] if backend == "sycl" else tuning_from(config["dflash2"]["overrides"], config["dflash2"]["tree"], config["dflash2"]["rows"])

    assert tuning({}) == tuning({}, draft_tree=True) == Tuning() and Tuning().tree is True      # trees, unless the profile asks for lines
    assert tuning({}, draft_tree=False) == Tuning(tree=False)
    assert tuning({}, verify_width=4) == Tuning(fixed_rows=4) and tuning({}, verify_width=4, draft_tree=False) == Tuning(tree=False, fixed_rows=4)
    asked = {"draft_tree_temp": 20, "window_time_price": 250, "window_trust": 0, "window_lowest": 2}
    assert tuning(asked, draft_tree=True) == Tuning(tree_temperature=2.0, time_price=250, trust=False, lowest=2)


def test_the_same_costs_lead_to_the_same_window():
    """Costs come from the backends' own tables. Two backends with the same table decide alike, and a uniformly slower card decides alike too:
    a round is priced by the time of that card's own rounds."""
    offer = Candidates([[100 * d + c for c in range(16)] for d in range(7)],
                       [[[3.0 - 0.4 * c + 0.1 * ((c * 7 + p * 3 + d) % 5) for c in range(16)] for p in range(16 if d else 1)] for d in range(7)])
    table = {1: 6.0, 4: 8.0, 8: 10.3}
    windows = []
    for scale in (1.0, 0.5, 5.0):
        costs = ExternalVerification(round_ms={rows: ms * scale for rows, ms in table.items()}, draft_ms=1.1 * scale).drafted_costs(8)
        policy = WindowPolicy(Tuning(), costs=costs)
        windows.append((policy.kept(best_first(offer, 7, 1.5), 7), policy.window(7, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])))
    assert windows[0] == windows[1] == windows[2] and windows[0][0]


def test_only_the_shared_policy_names_values_of_the_draft_window():
    """A recipe or an engine that brings a value of its own for a policy setting is a second strategy."""
    policy = {"draft_tree", "draft_tree_temp", "verify_width", "fixed_rows", "alone_window", "adaptive_window", *(name for name in Tuning.__dataclass_fields__ if name.endswith("worth"))}
    for path in (*QWEN4.rglob("*.py"), *(RECIPES / "split").glob("*.py")):
        if path.name == "dflash2_policy.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            pairs = zip(node.keys, node.values) if isinstance(node, ast.Dict) else ()
            named = [key.value for key, value in pairs if isinstance(key, ast.Constant) and isinstance(value, ast.Constant)]
            named += [keyword.arg for keyword in node.keywords if isinstance(keyword.value, ast.Constant)] if isinstance(node, ast.Call) else []
            assert not policy & set(named), f"{path.name}:{node.lineno} sets {policy & set(named)}"


def test_a_card_that_grows_no_tree_is_an_error_not_a_line():
    """The Intel drafter for several sequences once left the tree out, and every window quietly became a line."""
    from types import SimpleNamespace
    from shifter.recipes.native_tree import GROWN_WORDS
    from shifter.recipes.proposals import ProposalStrategy
    from shifter.recipes.shifter.qwen4_moe.staged.dflash2 import StagedDflash2Drafter

    drafter = object.__new__(StagedDflash2Drafter)
    drafter.strategy = ProposalStrategy(Tuning(), SimpleNamespace(takes_trees=True, tree_side_depth=lambda *window: -1))
    drafter.drafter = SimpleNamespace(grown=lambda state: [0] * GROWN_WORDS)
    sequence = SimpleNamespace(history=[1] * 10, policy=drafter.strategy.policy(), state=None, curve=None)
    offer = drafter._offered(sequence, [5] * 7, [0.9] * 7)
    with pytest.raises(RuntimeError, match="without a draft tree"):
        drafter.strategy.propose([sequence], [offer], [3], 7)
    drafter.strategy.tuning = Tuning(tree=False)
    assert drafter._offered(sequence, [5] * 7, [0.9] * 7).branches is None


def test_every_drafter_of_a_target_with_trees_grows_them():
    """Every construction of the Intel block drafter for a target that takes trees passes the shared temperature."""
    for name in ("sycl_dflash2.py", "sycl_batched_dflash2.py", "staged/dflash2.py"):
        calls = [node for node in ast.walk(ast.parse((QWEN4 / name).read_text())) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "BlockDrafter"]
        assert calls
        for call in calls:
            assert "self.tuning.grown_at" in {ast.unparse(keyword.value) for keyword in call.keywords if keyword.arg == "temperature"}, name


@pytest.mark.parametrize("place", PLACES, ids="-".join)
def test_draft_trees_are_the_default_and_lines_are_asked_for(place):
    """Trees on every GPU and split; only speculative.draft_tree: false asks for lines, and only DFlash2 has the setting."""
    from shifter.recipes.shifter.qwen4_moe import speculative
    request = lambda **settings: speculative.resolve({"speculative": {"method": "dflash2", "draft_model": __file__, **settings}}, {})
    assert request().tree and request().record()["windows"] == "draft trees"
    assert not (lines := request(draft_tree=False)).tree and lines.record()["windows"] == "lines"
    with pytest.raises(ValueError, match="true or false"):
        plan(place, {"method": "dflash2", "draft_model": __file__, "draft_tree": 7})
    with pytest.raises(ValueError, match="draft_tree"):
        plan(place, {"method": "mtp", "draft_tree": True})
