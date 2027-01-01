"""Adaptive choices of speculation: which costs they use, what they do without any, and that no target sees another's."""
from types import SimpleNamespace

import pytest

from shifter.recipes import speculation
from shifter.recipes.contracts import ExternalVerification
from shifter.recipes.drafting import VerifierCapability, common_verification
from shifter.recipes.proposals import WindowPolicy
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning
from shifter.recipes.shifter.qwen4_moe.sycl_speculation import SpeculationTargetMixin
from shifter.recipes.speculation import AdaptiveDepthSpeculation
from shifter.runtime.lookup import PromptLookup

SURE, UNSURE = [0.97] * 15, [0.5] * 15


def policy(round_ms, rows=16, **tuning):
    return WindowPolicy(Tuning(**tuning), costs=ExternalVerification(round_ms=round_ms).costs(rows))


def test_a_window_weighs_each_row_by_what_it_costs_here():
    cheap, steep = {1: 8.0, 16: 9.5}, {1: 8.0, 16: 60.0}
    assert policy(cheap).window(15, [0.85] * 15) == 15 and policy(steep, round_worth=2.8).window(15, [0.85] * 15) == 3
    assert policy(cheap).window(15, UNSURE) > policy(steep).window(15, UNSURE) == 1
    assert policy(cheap, rows=8).window(15, SURE) == 7          # no row that was not priced


def test_both_sides_of_a_windows_boundary():
    # The second guess adds 0.5 x 0.5 tokens. It is kept while its row costs less than that share of a usual round.
    share = [0.5, 0.5]
    for third, kept in ((0.8, 2), (0.9, 1)):
        costs = (9.0, 9.3, 9.3 + third, 9.3)
        assert WindowPolicy(Tuning(round_worth=2.8), costs=costs).window(2, share) == kept


def test_a_slower_placement_prices_its_time_by_its_own_rounds():
    fast = {1: 6.4, 4: 9.3, 8: 12.1, 16: 18.1}
    slow = {rows: 5 * ms for rows, ms in fast.items()}
    for share in (SURE, UNSURE, [0.9, 0.8, 0.7, 0.6] + [0.3] * 11):
        assert policy(slow).window(15, share) == policy(fast).window(15, share) == policy(fast, time_price=1000 * Tuning.round_worth / 9.3).window(15, share)
    assert policy(slow, time_price=250).window(15, SURE) < policy(slow).window(15, SURE)       # an explicit price is taken as it is
    assert policy(fast, time_price=0).window(15, UNSURE) == 15


def test_without_measurements_the_relative_rule_decides():
    assert ExternalVerification().costs(16) == () and ExternalVerification(round_ms={}).costs(8) == ()
    assert policy(None).window(7, SURE) == WindowPolicy().window(7, SURE) == 7
    assert WindowPolicy().window(7, None) >= 3                  # nor a confidence


def test_costs_hold_for_the_placement_they_were_measured_at():
    class Program(SpeculationTargetMixin):
        VERIFY_MS, DFLASH2_MS, verification_rows = {1: 6.0, 8: 12.0}, 1.1, 16

        def __init__(self, **weights):
            self.weights = SimpleNamespace(**weights)

    class Other(Program):
        VERIFY_MS = {1: 9.0, 8: 14.0}

    resident = Program(expert_bytes=0).external_verification("dflash2")
    assert resident.costs(8)[-1] == 12.0 and Other(expert_bytes=0).external_verification().costs(8)[-1] == 14.0
    for elsewhere in (Program(expert_bytes=1 << 30), Program(expert_bytes=0, owned_layers=(0, 1))):        # offloaded, or one stage of a split
        external = elsewhere.external_verification("dflash2")
        assert external.greedy_rows == resident.greedy_rows and external.costs(8) == () and external.draft_ms == 0
    # A split adds the times of its own stages, and has none if one of them was not measured.
    parts = [VerifierCapability(rows=8, window=8, round_ms={1: 3.0, 8: 6.0}), VerifierCapability(rows=8, window=8)]
    assert common_verification(parts).costs(8) == () and common_verification(parts[:1] * 2).costs(8)[-1] == 12.0


def test_a_lookup_does_not_expect_more_from_a_draft_than_its_depth():
    external = ExternalVerification((2, 4, 8))
    assert PromptLookup(external, 1)._usual[0] == 4 * 2 and PromptLookup(external, 3)._usual[0] == 4 * 3


def trials(monkeypatch, depths, depth, tokens, adaptive=True, rounds=300):
    """Draft lengths of batches of two sequences where a round of length n commits tokens[n] tokens in (10 + n) ms."""
    now = [0.0]
    monkeypatch.setattr(speculation, "perf_counter", lambda: now[0])
    chosen = AdaptiveDepthSpeculation(SimpleNamespace(resources=SimpleNamespace(capacity=4)), depth, adaptive_depth=adaptive,
                                      trial_depths=depths)
    sessions, lengths = [SimpleNamespace(slot=0), SimpleNamespace(slot=1)], []
    for _ in range(rounds):
        length = chosen._adapt(sessions, (depth,) * 2)[0]
        lengths.append(length)
        now[0] += (10 + length) / 1000
        chosen._record(sessions, [([0] * tokens[length], 0, True)] * 2)
    return lengths


def test_a_recipe_names_the_draft_lengths_worth_comparing(monkeypatch):
    lengths = trials(monkeypatch, (2, 3), 3, {2: 3, 3: 3})      # Qwen4: a third draft that is never accepted
    assert lengths[:32] == [3] * 16 + [2] * 16 and set(lengths[32:256]) == {2} and lengths[256:272] == [3] * 16
    assert set(trials(monkeypatch, (2, 3), 3, {2: 3, 3: 4})[32:256]) == {3}
    deep = trials(monkeypatch, (1, 4, 6), 6, {1: 2, 4: 5, 6: 5})
    assert deep[:48] == [6] * 16 + [4] * 16 + [1] * 16 and set(deep[48:256]) == {4}
    assert set(trials(monkeypatch, (), 6, {6: 5})) == set(trials(monkeypatch, (2, 3), 6, {6: 5})) == {6}
    assert set(trials(monkeypatch, (2, 3), 3, {3: 3}, adaptive=False)) == {3}
    with pytest.raises(ValueError, match="draft lengths"):
        trials(monkeypatch, (0, 3), 3, {})
