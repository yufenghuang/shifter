"""The shared speculation contracts: features, drafter placement and target verification, without a GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.recipes.drafting import common_verification
from shifter.recipes.drafting import Card, DrafterDeclaration, DrafterNeeds, VerifierCapability, check_speculation, check_verification, place_drafter
from shifter.recipes.features import FeatureCollector, FeatureSpec, producers


def stage(first, stop):
    return SimpleNamespace(first_layer=first, stop_layer=stop)


SPEC = FeatureSpec(layers=(2, 5, 9), representation="block-input", elements=4, history=300)
STAGES = [stage(0, 4), stage(4, 8), stage(8, 12)]


class Kernel:
    """Keeps rows in a ring; row p of layer l holds ``slot * 1000 + l * 100 + p`` (mod 65536)."""

    def __init__(self, kept=400):
        self.kept, self.layers, self.reads = kept, (), []

    def capture_features(self, spec, layers, max_window):
        self.layers = layers
        return self.kept

    def read_features(self, slot, layer, first, last, out):
        assert layer in self.layers
        self.reads.append((slot, layer, first, last))
        out[:] = (slot * 1000 + layer * 100 + np.arange(first, last))[:, None]


def collector(kernels=None, **options):
    kernels = kernels or [Kernel(), Kernel(), Kernel()]
    return kernels, FeatureCollector(SPEC, STAGES, kernels, slots=2, max_window=8, **options)


def test_every_requested_layer_has_the_stage_that_computes_it():
    assert producers(SPEC, STAGES) == {2: 0, 5: 1, 9: 2}
    assert producers(SPEC, [stage(0, 9), stage(9, 12)]) == {2: 0, 5: 0, 9: 1}
    with pytest.raises(ValueError, match="no stage computes layer 9"):
        producers(SPEC, STAGES[:2])
    with pytest.raises(ValueError, match="layers 4:8 cannot supply .* 5: no capture"):
        producers(SPEC, STAGES, lambda index, layers: "no capture" if index == 1 else None)


@pytest.mark.parametrize("change", [dict(layers=()), dict(layers=(5, 2)), dict(layers=(2, 2)), dict(history=0),
                                    dict(dtype="int8")])
def test_a_malformed_feature_request_is_refused(change):
    with pytest.raises(ValueError):
        FeatureSpec(**{**dict(layers=(2,), representation="x", elements=4, history=8), **change})


def test_rows_of_several_stages_arrive_by_layer_and_position():
    kernels, rows = collector()
    rows.commit(1, 0, 290)
    got = np.concatenate([part.copy() for _, part in rows.rows(1, 10, 290)], axis=1)
    for i, layer in enumerate(SPEC.layers):
        assert (got[i, :, 0] == 1000 + layer * 100 + np.arange(10, 290)).all()
    assert [read[1] for read in kernels[1].reads] == [5, 5]       # two bounded copies, each from the owner only
    assert rows.statistics == {"feature_rows": 840, "feature_bytes": 840 * 8}


def test_tentative_expired_and_foreign_rows_are_refused():
    _, rows = collector()
    rows.commit(0, 0, 320)
    with pytest.raises(ValueError, match="not committed"):        # a verification window that has not been accepted
        list(rows.rows(0, 318, 324))
    with pytest.raises(ValueError, match="no longer kept"):
        list(rows.rows(0, 19, 30))
    assert next(iter(rows.rows(0, 20, 30)))[0] == 20
    with pytest.raises(ValueError, match="committed up to 320"):  # a gap would shift every later position
        rows.commit(0, 322, 1)
    old = rows.generation(0)
    rows.reset(0)
    rows.commit(0, 0, 30)
    with pytest.raises(RuntimeError, match="another sequence"):
        list(rows.rows(0, 0, 10, generation=old))


def test_a_producer_must_keep_the_history_and_an_open_window():
    with pytest.raises(ValueError, match="keeps 307 feature rows; .* need 308"):
        collector([Kernel(), Kernel(307), Kernel()])


def test_the_host_buffer_is_bounded_and_charged():
    held = []
    account = SimpleNamespace(allocate=lambda size: held.append(size) or SimpleNamespace(free=held.clear))
    _, rows = collector(account=account)
    assert len(held) == 1 and held[0] >= 3 * FeatureCollector.CHUNK * 8
    rows.close()
    assert not held


def declaration(executors, beside=None, window=4, features=None):
    return DrafterDeclaration("m", DrafterNeeds(features=features, max_window=window), executors, beside_layer=beside)


CARDS = [Card("GPU-a", "amd"), Card("GPU-i", "intel"), Card("GPU-n", "nvidia")]


def test_the_drafter_is_placed_apart_from_the_final_stage():
    both = declaration({"amd": None, "nvidia": None})
    assert place_drafter(both, STAGES, CARDS).device == "GPU-n"
    assert place_drafter(both, STAGES, CARDS, "GPU-a").device == "GPU-a"
    assert place_drafter(declaration({"amd": None}), STAGES, CARDS).device == "GPU-a"
    assert place_drafter(both, STAGES, list(reversed(CARDS))).device == "GPU-a"       # an AMD final stage
    extra = [*CARDS, Card("GPU-x", "nvidia")]                                         # a card that runs no layer
    assert place_drafter(both, STAGES, extra, "GPU-x").device == "GPU-x"


def test_an_explicit_drafter_card_is_honoured_or_refused():
    some = declaration({"nvidia": None, "amd": "its kernels need driver 9"})
    with pytest.raises(ValueError, match="no m implementation for intel"):
        place_drafter(some, STAGES, CARDS, "GPU-i")
    with pytest.raises(ValueError, match="driver 9"):
        place_drafter(some, STAGES, CARDS, "GPU-a")
    with pytest.raises(ValueError, match="not a usable GPU"):
        place_drafter(some, STAGES, CARDS, "GPU-z")
    with pytest.raises(ValueError, match="no GPU of the split"):
        place_drafter(declaration({"intel": "no kernels"}), STAGES, CARDS)


def test_a_drafter_that_shares_target_state_stays_on_that_card():
    shares = declaration({"amd": None, "nvidia": None}, beside=11)
    assert place_drafter(shares, STAGES, CARDS).device == "GPU-n"
    with pytest.raises(ValueError, match="shares state with layer 11"):
        place_drafter(shares, STAGES, CARDS, "GPU-a")


def test_verification_is_checked_for_every_stage_and_names_what_is_missing():
    needs = DrafterNeeds(max_window=4)
    able = VerifierCapability(rows=8, window=8, sequences=4)
    check_verification(needs, STAGES, [able] * 3, 4)
    with pytest.raises(ValueError, match="layers 4:8: no snapshots"):
        check_verification(needs, STAGES, [able, VerifierCapability(reason="no snapshots"), able], 1)
    with pytest.raises(ValueError, match="layers 8:12: it verifies windows of up to 3 rows, not 4"):
        check_verification(needs, STAGES, [able, able, VerifierCapability(rows=8, window=3)], 1)
    with pytest.raises(ValueError, match="up to 4 sequences, not 5"):
        check_verification(needs, STAGES, [able] * 3, 5)


def test_verification_and_features_are_independent_of_the_drafters_card():
    able = [VerifierCapability(rows=8, window=8)] * 3
    asked = []
    check_speculation(declaration({}, features=SPEC), STAGES, able, 1,
                      lambda index, layers: asked.append((index, layers)))
    assert asked == [(0, (2,)), (1, (5,)), (2, (9,))]


class WindowKernel(Kernel):
    """Its rows change with every pass over a position, as those of a rejected and rewritten token do."""

    copies_windows, window_done = True, None

    def __init__(self):
        super().__init__()
        self.written, self.passes = {}, 0

    def run(self, slot, start, count, window=True):
        self.passes += 1
        self.written.update({(slot, start + i): (self.passes * 16 + i) % 65536 for i in range(count)})
        if window:
            self.window_done([slot], [start], count)

    def read_features(self, slot, layer, first, last, out):
        self.reads.append((slot, layer, first, last))
        out[:] = np.array([self.written[slot, p] for p in range(first, last)])[:, None]


def _follow(rows, kernel, slot, first, last):
    got = np.concatenate([part[0, :, 0].copy() for _, part in rows.rows(slot, first, last)])
    assert got.tolist() == [kernel.written[slot, p] for p in range(first, last)]


def _windowed():
    kernel = WindowKernel()
    return kernel, FeatureCollector(FeatureSpec((0,), "x", 4, 64), [stage(0, 1)], [kernel], slots=2, max_window=8)


def test_accepted_rows_of_a_window_need_no_read_from_a_busy_stage():
    kernel, rows = _windowed()
    kernel.run(0, 0, 10, window=False)
    rows.commit(0, 0, 10)
    rows.open_window(0, 10)
    kernel.run(0, 10, 4)
    rows.commit(0, 10, 3)
    kernel.reads.clear()
    _follow(rows, kernel, 0, 10, 13)
    _follow(rows, kernel, 0, 11, 12)
    assert not kernel.reads
    _follow(rows, kernel, 0, 9, 13)                 # reaches behind the window: the stage has it
    assert kernel.reads == [(0, 0, 9, 13)]


def test_a_copy_made_too_late_or_overtaken_is_never_used():
    kernel, rows = _windowed()
    rows.open_window(0, 0)
    kernel.window_done, late = (lambda *args: None), kernel.window_done
    kernel.run(0, 0, 4)
    rows.commit(0, 0, 0)                            # nothing accepted, so the next window has the same first position
    rows.open_window(0, 0)
    late([0], [0], 4)                               # the first window's copy arrives now: it is not the second's
    kernel.run(0, 0, 4)
    rows.commit(0, 0, 2)
    _follow(rows, kernel, 0, 0, 2)
    late([0], [0], 4)
    kernel.window_done = late
    rows.open_window(0, 2)
    kernel.run(0, 2, 4)
    rows.commit(0, 2, 1)
    kernel.run(0, 3, 2, window=False)               # ordinary tokens replace the rejected rows
    rows.commit(0, 3, 2)
    _follow(rows, kernel, 0, 0, 5)
    _follow(rows, kernel, 0, 2, 5)
    rows.reset(0)
    kernel.run(0, 0, 5, window=False)
    rows.commit(0, 0, 5)
    _follow(rows, kernel, 0, 2, 3)


def test_window_copies_follow_the_stage_through_random_sequences():
    random = np.random.default_rng(4)
    kernel, rows = _windowed()
    served = 0
    for _ in range(3000):
        slot, at = int(random.integers(2)), None
        at = rows.committed(slot)
        choice = random.random()
        if at > 200 or choice < 0.02:
            rows.reset(slot)
        elif choice < 0.75:
            width = int(random.integers(1, 9))
            rows.open_window(slot, at)
            kernel.run(slot, at, width)
            rows.commit(slot, at, int(random.integers(0, width + 1)))
        else:
            count = int(random.integers(1, 5))
            kernel.run(slot, at, count, window=False)
            rows.commit(slot, at, count)
        end = rows.committed(slot)
        first = max(0, end - int(random.integers(1, 12)))
        before = len(kernel.reads)
        if end:
            _follow(rows, kernel, slot, first, end)
            served += len(kernel.reads) == before
    assert served > 300


def test_the_stages_common_windows_come_from_their_declarations_alone():
    wide = VerifierCapability(rows=8, window=32, sampled_window=8, round_ms={1: 3.0, 8: 6.0, 32: 14.0})
    narrow = VerifierCapability(rows=8, window=8, round_ms={1: 4.0, 8: 7.0})
    alone, mixed = common_verification([wide, wide], draft_ms=1.5), common_verification([wide, narrow])
    assert alone.greedy_rows == tuple(range(2, 33)) and alone.sampled_rows == tuple(range(2, 9))
    assert (alone.cost(1), alone.cost(32), alone.draft_ms) == (6.0, 28.0, 1.5)
    assert mixed.greedy_rows == mixed.sampled_rows == tuple(range(2, 9)) and mixed.cost(8) == 13.0
    # Widths may have gaps, and a stage without a measurement leaves the round without one.
    gaps = VerifierCapability(rows=8, window=16, widths=(2, 4, 8, 16))
    assert common_verification([wide, gaps]).greedy_rows == (2, 4, 8, 16) and common_verification([wide, gaps]).round_ms is None
    assert common_verification([wide, VerifierCapability(reason="no snapshots")]).greedy_rows == ()


def test_a_drafters_depth_does_not_limit_supplied_windows():
    able = [VerifierCapability(rows=8, window=32)] * 3
    check_verification(DrafterNeeds(max_window=4), STAGES, able, 1)
    assert common_verification(able).greedy_rows[-1] == 32
    with pytest.raises(ValueError, match="up to 8 rows, not 12"):       # several sequences share a pass of 8 rows
        check_verification(DrafterNeeds(max_window=12), STAGES, able, 1)


def test_a_wide_window_of_one_sequence_does_not_widen_a_pass_over_several():
    from shifter.recipes.shifter.qwen4_moe.sycl_speculation import SpeculationTargetMixin
    from shifter.recipes.shifter.qwen4_moe.windows import VerifiedWindows

    class Program(SpeculationTargetMixin):
        BATCH_LIMIT, verify_limit, GROUP_ROWS = 8, 32, 16
        passes = []

        def mark(self, slot):
            return slot

        def verify_windows_scored(self, slots, windows, greedy=False):
            self.passes.append((len(slots), len(windows[0])))
            return [0] * (len(slots) * len(windows[0]))

    windows = VerifiedWindows(Program())
    assert len(windows._verify([0, 1, 2, 3], [[1] * 8] * 4, True)) == 32
    assert Program.passes == [(2, 8), (2, 8)]
    windows._verify([4], [[1] * 32], True)
    assert Program.passes[-1] == (1, 32)


def test_a_sampled_step_asks_for_candidates_only_when_every_request_can_draw_from_them():
    from types import SimpleNamespace

    from shifter.processing.sampling import CandidateScores, GenerationSampler
    from shifter.runtime.scheduler import ContinuousBatchScheduler

    def request(**policy):
        values = dict(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0, repeat_penalty=1, repeat_last_n=-1,
                      presence_penalty=1.0, frequency_penalty=0.0, seed=3)
        sampler = GenerationSampler(SimpleNamespace(**{**values, **policy}))
        return SimpleNamespace(sampler=sampler, verification_history=[5, 6, 7])

    lane = SimpleNamespace(execution=SimpleNamespace(candidate_width=32))
    asked = ContinuousBatchScheduler._candidates(lane, [request(), request()])
    assert [(row.history, row.presence) for row in asked] == [([5, 6, 7], 1.0)] * 2
    assert ContinuousBatchScheduler._candidates(lane, [request(), request(top_k=0)]) is None
    assert ContinuousBatchScheduler._candidates(SimpleNamespace(execution=SimpleNamespace()), [request()]) is None

    scores = np.random.default_rng(0).normal(size=300).astype(np.float32)
    full = scores.copy()
    full[[5, 6, 7]] -= 1.0
    best = np.argsort(-full)[:32]
    row = CandidateScores(full[best][None], best[None])
    draws = [[request(seed=seed).sampler.sample(source, [5, 6, 7]) for seed in range(400)] for source in (scores, row)]
    assert set(draws[1]) <= set(best[:20])
    counts = [np.bincount(d, minlength=300) for d in draws]
    assert np.abs(counts[0] - counts[1]).max() < 45


def test_the_b70s_lane_layout_takes_every_format_with_a_kernel():
    from shifter.recipes.shifter.qwen4_moe.sycl_weights import lane_formats

    def banks(gate_up, down, shared="SQ8"):
        base = "model.language_model.layers.0.mlp."
        return {base + "experts.gate_up_proj": {"codec": gate_up}, base + "experts.down_proj": {"codec": down},
                **{base + f"shared_expert.{part}_proj.weight": {"codec": shared} for part in ("gate", "up", "down")}}

    assert lane_formats(banks("SIQ3.50", "SQ4-G4A1S1"), 1) and lane_formats(banks("SIQ4.25", "SQ4-G4A1S1"), 1)
    assert lane_formats(banks("SIQ3.00", "SIQ3.50", "SQ5-G4A1S1"), 1) and lane_formats(banks("SQ4-G4A1S1", "SQ5-G4A1S1"), 1)
    assert lane_formats(banks("SQ5", "SQ6", "SQ9"), 1) and lane_formats(banks("SQ8", "SQ8"), 1)
    assert not lane_formats(banks("SQ4", "SIQ3.00"), 1)                  # no kernel for down in SIQ3.00
    assert not lane_formats(banks("SIQ3.50", "SQ4", "SQ5"), 1)           # its gate / up kernel is fixed to an SQ8 shared expert
    assert lane_formats(banks("SQ8", "SQ8", "BF16"), 1)
    plain = {name: bank for name, bank in banks("SQ8", "SQ8").items() if "shared_expert" not in name}
    assert lane_formats(plain, 1)                                      # plain BF16 rows are no bank
