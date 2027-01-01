"""Draft trees belong to no drafting method. A drafter that is nothing like DFlash2 supplies branches through the shared interface, and the windows, the
verification on every stage, the acceptance, the commits and the recovery are the shared ones: this file writes none of them."""
import ast
from pathlib import Path

import numpy as np
import pytest

import test_synthetic_engine as synthetic
from shifter.recipes.drafting import RoundCost
from shifter.recipes.proposals import CandidateDrafter, Candidates, Offer, ProposalStrategy, ProposalTuning, SharedWidth, WindowRequest
from test_synthetic_engine import DEPTH, PROMPTS, VOCAB, Engine, TreeKernel, answers, finished, known  # noqa: F401

RECIPES = Path(__file__).resolve().parents[1] / "src/shifter/recipes"


class StepDrafter(CandidateDrafter):
    """As an MTP head drafts: one guess after another along its likeliest path, each with the chances of a few alternatives that it does not go on
    from. Its guesses come from the known answers and are wrong at times; the right token is then often its second choice."""

    method, concurrent, KEPT = "steps", True, 3

    def __init__(self, features, answers, tuning, measured):
        self.features, self.answers, self.read = features, answers, {}
        self.draws, self.before_draft, self.aside = np.random.default_rng(7), lambda slots: None, 0
        shared = SharedWidth(RoundCost(5.0, 0.2, 0.3, 32), may_skip=False)
        super().__init__(3, DEPTH, ProposalStrategy(tuning, shared=shared if measured else None),
                         tuple(5.0 + 0.4 * rows for rows in range(DEPTH + 2)) if measured else ())

    def offer(self, slots, pending, count):
        self.before_draft(slots)
        offers = []
        for slot, token in zip(slots, pending):
            known_ = [*self.sequences[slot].history, token]
            for _, rows in self.features.rows(slot, self.read.get(slot, 0), len(known_) - 1):
                self.read[slot] = self.read.get(slot, 0) + rows.shape[1]
            rest = next(a[len(known_):] for a in self.answers if a[:len(known_)] == known_)
            tokens, chances = [], []
            for step in range(count):
                right = rest[step] if step < len(rest) else 0
                others = [(right + 1 + n) % VOCAB for n in range(self.KEPT - 1)]
                tokens.append([right, *others] if self.draws.random() < 0.6 else [others[0], right, *others[1:]])
                first = self.draws.uniform(0.4, 0.8)
                chances.append([first, 0.9 - first, 0.05])
            # Behind the first choice of a step comes the next step; behind the others the drafter knows nothing.
            scores = [[row if not step or previous == 0 else () for previous in range(self.KEPT if step else 1)] for step, row in enumerate(chances)]
            offers.append(Offer([row[0] for row in tokens], [row[0] for row in chances], Candidates(tokens, scores, shares=True)))
        return offers

    def reset(self, slot):
        super().reset(slot)
        self.read[slot] = 0

    def close(self):
        pass


class Watched:
    """Notes the rows of every window that a stage verified, and whether it was a line."""

    def verify(self, slots, windows, positions, incoming, outgoing, scores, trees=None):
        noted = self.noted = getattr(self, "noted", [])
        noted += [(len(window), not (trees and trees[i])) for i, window in enumerate(windows)]
        return super().verify(slots, windows, positions, incoming, outgoing, scores, **({"trees": trees} if trees else {}))


class WatchedTrees(Watched, TreeKernel):
    pass


class WatchedLines(Watched, synthetic.CapturingKernel):
    takes_trees = False


@pytest.mark.parametrize("cuts,devices", [((), "a"), ((3,), "ab"), ((2, 5), "abc")])
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("tree", [True, False])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("measured", [True, False])
def test_structure_and_width_are_chosen_apart(cuts, devices, count, tree, rows, measured, answers, monkeypatch):
    """Trees or lines, of a fixed width or one chosen round by round: all four, on one device and on splits, for one request and for several, with
    measured costs or none. The shared code windows, verifies, accepts, commits and recovers."""
    got, drafter, noted = run(cuts, devices, count, ProposalTuning(tree=tree, fixed_rows=rows), WatchedTrees, measured, answers, monkeypatch)
    assert got == [answer[:24] for answer in answers[:count]] and drafter.statistics["accepted"] > 0
    drafted = [(width, line) for width, line in noted if width > 1]
    assert drafted and all(line for _, line in drafted) != tree
    if rows:        # a round of a request's last tokens has room for fewer
        assert sum(width == rows for width, _ in drafted) > 0.7 * len(drafted) and max(width for width, _ in drafted) == rows
    elif measured:
        assert len({width for width, _ in drafted}) > 1
    described = drafter.described()
    assert described["windows"] == ("draft trees" if tree else "lines, as configured")
    assert described["one sequence"] == (f"{rows} rows, as the profile asks" if rows else "by the drafter's confidence")


@pytest.mark.parametrize("rows", [0, 3])
def test_a_target_without_trees_is_named_and_the_width_stays(rows, answers, monkeypatch):
    got, drafter, noted = run((3,), "ab", 1, ProposalTuning(fixed_rows=rows), WatchedLines, True, answers, monkeypatch)
    assert got == [answers[0][:24]] and all(line for _, line in noted)
    assert drafter.described()["windows"].startswith("lines, FALLBACK, the target takes no draft trees")
    assert not rows or max(width for width, _ in noted) == rows


def run(cuts, devices, count, tuning, kernel, measured, answers, monkeypatch):
    monkeypatch.setattr(synthetic, "Drafter", lambda features, texts: StepDrafter(features, texts, tuning, measured))
    monkeypatch.setattr(synthetic, "CapturingKernel", kernel)
    engine = Engine(cuts, devices, known(answers))
    try:
        ends = [finished(request) for request in engine.submit(*PROMPTS[:count])]
        assert [end.error for _, end in ends] == [None] * count
        return [tokens for tokens, _ in ends], engine.backend.program.drafter, engine.kernels[0].noted
    finally:
        engine.close()


def test_a_profile_sets_structure_width_and_budget_apart():
    asked = lambda branches=True, **settings: WindowRequest.of(settings, branches=branches, usual=3, most=7, drafter="this drafter")
    assert asked() == WindowRequest(3, True) and asked(branches=False) == WindowRequest(3, False)
    assert asked(verify_width=4) == WindowRequest(3, True, 4) and asked(verify_width=4, draft_tree=False) == WindowRequest(3, False, 4)
    assert asked(max_tokens=7, verify_width=4) == WindowRequest(7, True, 4)                # three nodes of a tree up to seven guesses deep
    assert asked(verify_width=6) == WindowRequest(5, True, 6)
    assert asked(max_tokens=5, adaptive_depth=False) == WindowRequest(5, True, 6) and asked(verify_width="adaptive", max_tokens=5) == WindowRequest(5, True)
    for wrong, told in ((dict(verify_width=9), "from 2 to 8"), (dict(verify_width=5, max_tokens=3), "max_tokens"), (dict(verify_width=1), "from 2"),
                        (dict(verify_width=True), "verify_width"), (dict(verify_width=4, adaptive_depth=True), "adaptive_depth"), (dict(max_tokens=8), "between 1 and 7"),
                        (dict(verify_width="adaptive", adaptive_depth=False), "contradict"), (dict(branches=False, draft_tree=True), "one candidate")):
        with pytest.raises(ValueError, match=told):
            asked(**wrong)


def test_the_models_own_mtp_verifies_four_rows_in_every_round():
    from shifter.recipes.shifter.qwen4_moe import speculative

    request = speculative.resolve({"speculative": {"method": "mtp", "verify_width": 4}}, {"mtp_draft_layers": 1})
    assert (request.depth, request.adaptive, request.tree, request.rows) == (3, False, False, 4)       # it drafts no more than it verifies
    assert request.record()["width"] == "4 rows" and request.record()["windows"] == "lines"
    with pytest.raises(ValueError, match="needs a drafter"):
        speculative.resolve({"speculative": {"method": "none", "verify_width": 4}}, {})


def names_and_numbers(path):
    tree = ast.parse(path.read_text())
    docs = {id(node.body[0].value) for node in ast.walk(tree) if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body and isinstance(node.body[0], ast.Expr)}
    return [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and id(node) not in docs]


def test_the_shared_code_knows_no_method_model_or_kernel_limit():
    """Rows and candidates of today's kernels are written in native_tree.py and in the model's own files."""
    values = names_and_numbers(RECIPES / "proposals.py")
    assert not {7, 8, 16, 24} & {value for value in values if type(value) is int}
    for name in ("proposals.py", "speculation.py", "staged_speculation.py", "contracts.py", "split/resolve.py", "split/kernels.py", "split/stages.py"):
        found = [value for value in names_and_numbers(RECIPES / name) if isinstance(value, str) and any(word in value.lower() for word in ("dflash", "qwen", "dspark"))]
        assert not found, f"{name}: {found}"


def test_a_round_that_fits_the_narrow_kernels_is_cheaper_and_chosen_for_it():
    from shifter.recipes.drafting import RoundCost
    from shifter.recipes.proposals import SharedWidth

    plain = RoundCost(pass_ms=7.0, sequence_ms=0.28, row_ms=0.53, pass_rows=32)
    narrow = RoundCost(pass_ms=7.0, sequence_ms=0.28, row_ms=0.53, pass_rows=32, narrow_rows=8, narrow_ms=2.0)
    assert plain(2, 4) - narrow(2, 4) == pytest.approx(2.0) and plain(2, 5) == narrow(2, 5) and plain(4, 4) == narrow(4, 4)
    curves = [[1.0, 1.8, 2.4, 2.9, 3.25, 3.5]] * 2
    assert SharedWidth(plain).width(curves, 5) == 4 and SharedWidth(narrow).width(curves, 5) == 3
