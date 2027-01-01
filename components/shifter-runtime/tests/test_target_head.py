"""The screened output head that every backend's greedy verifier shares (recipes/target_head.py)."""
import re
from pathlib import Path

import numpy as np
import pytest

from shifter.recipes import target_head
from shifter.recipes.target_head import SPAN, TargetHead


@pytest.mark.parametrize("rows, columns", [(4096, 2048), (1024, 1536), (640, 512)])       # another model brings its own shape
def test_the_screened_head_finds_the_best_token_of_the_full_head(rows, columns):
    rng = np.random.default_rng(rows)
    weights = rng.normal(size=(rows, columns)).astype(np.float32) / np.sqrt(columns)
    targets = rng.integers(0, rows, 8)
    hidden = 24 * weights[targets] + rng.normal(size=(8, columns)).astype(np.float32)
    exact = np.argmax(hidden @ weights.T, axis=1)
    assert target_head.best_tokens(hidden, weights).tolist() == exact.tolist()


def test_a_step_is_the_root_mean_square_of_its_span():
    weights = np.concatenate([np.full((1, SPAN), 3.0), np.tile([1.0, -1.0], (1, SPAN // 2))], axis=1)
    signs, steps = target_head.fit(weights)
    assert steps.tolist() == [[3.0, 1.0]]
    assert (signs[0, SPAN:] == weights[0, SPAN:]).all()


def test_the_shortlist_joins_the_rows_of_every_hidden_row():
    scores = np.array([[20.0, 11.0, 9.0, 0.0], [0.0, 0.0, 0.0, 5.0]])
    assert target_head.shortlist(scores).tolist() == [0, 1, 2, 3]
    assert target_head.shortlist(scores[:1]).tolist() == [0, 1]
    assert target_head.shortlist([[20.0, np.nan, 1.0]]).tolist() == [0, 1]


MADE = dict(setting=1, bits=6, verifies=True, whole=True, on_card=True, experts_on_card=True, kernel=True, needed=10, room=10, bytes=9)


def test_every_condition_has_a_reason_and_none_means_the_copy_is_made():
    assert target_head.refusal(**MADE) is None
    against = [{"setting": 0}, {"verifies": False}, {"whole": False}, {"on_card": False}, {"experts_on_card": False}, {"kernel": False}, {"room": 9}]
    reasons = [target_head.refusal(**{**MADE, **one}) for one in against]
    assert len(set(reasons)) == len(reasons) and all(reasons)


def test_the_report_names_the_screen_or_the_reason_against_it():
    assert target_head.describe(MADE)["refinement"] == "rows within 10 logits, SQ6 weights" and target_head.describe(MADE)["copy bytes"] == 9
    assert target_head.describe({**MADE, "bits": 8, "setting": 0}) == {"head": "every row, SQ8 weights", "not screened": "switched off"}


def test_the_native_engines_use_the_same_plan():
    text = (Path(__file__).resolve().parents[1] / "src/shifter/native/host/screened_head.h").read_text()
    margin, rows = re.search(r"kMargin = ([\d.]+)f", text)[1], re.search(r"kColumns = (\d+)", text)[1]
    assert TargetHead(float(margin), int(rows)) == TargetHead()


def test_a_plan_without_a_margin_is_refused():
    with pytest.raises(ValueError):
        TargetHead(margin=0)
