from threading import Lock
from types import SimpleNamespace

import pytest

from shifter.recipes.drafting import Drafter, NativeMtpDrafter
from shifter.recipes.proposals import Draft, ProposalStrategy, Window


def test_chain_window_is_linear_and_tree_parents_must_point_back():
    window = Window.chain(5, [6, 7])
    assert window.tokens == (5, 6, 7) and window.parents == (-1, 0, 1) and window.linear
    tree = Window((5, 6, 9), (-1, 0, 0))
    assert not tree.linear
    with pytest.raises(ValueError):
        Window((5, 6), (-1, 1))
    with pytest.raises(ValueError):
        Window((5,), (0,))


def test_native_mtp_drafter_forwards_drafts_under_the_lock():
    calls = []

    class Program:
        def draft_batch(self, slots, pending, count, overlapped=False):
            calls.append((slots, pending, count))
            return [[1] * count for _ in slots]

    drafter = NativeMtpDrafter(Program(), 3, Lock())
    assert isinstance(drafter, Drafter)
    assert drafter.needs.max_window == 4
    assert drafter.draft_batch((0, 2), (7, 8), 2) == [[1, 1], [1, 1]]
    assert calls == [([0, 2], [7, 8], 2)]


def test_block_drafter_merge_interleaves_sequences_and_keeps_one_barrier_per_step():
    import numpy as np
    from shifter.recipes.shifter.qwen4_moe.sycl_dflash2 import BlockDrafter

    def seq(pipes, barriers):
        rows = np.zeros((len(pipes), 21), np.uint32)
        rows[:, 0] = pipes
        rows[:, 4] = barriers
        return rows.view(np.float32).ravel()

    merged = BlockDrafter._merge([seq([1, 2, 3], [0, 1, 1]), seq([1, 2, 3], [0, 1, 1]), seq([5], [1])])
    rows = merged.view(np.uint32).reshape(-1, 21)
    assert rows[:, 0].tolist() == [1, 1, 5, 2, 2, 3, 3]
    assert (rows[:, 4] >> 8).tolist() == [0, 1, 2, 0, 1, 0, 1]
    assert (rows[:, 4] & 0xff).tolist() == [0, 0, 1, 0, 1, 0, 1]


def test_staged_dflash2_cohort_window_fills_producer_passes():
    from shifter.recipes.drafting import RoundCost
    from shifter.recipes.proposals import SharedWidth

    chooser = SharedWidth(RoundCost(pass_ms=5.0, sequence_ms=0.0, row_ms=0.0, pass_rows=8, draft_ms=5.0)).width
    confident = [1.0, 1.9, 2.7, 3.4, 4.0, 4.5, 4.9, 5.2]
    # one sequence: every window up to eight rows is one pass, so a confident drafter verifies all seven
    assert chooser([confident], 7) == 7
    # four sequences: windows of four rows pack two per pass; five rows would take one pass each
    assert chooser([confident] * 4, 7) == 3
    weak = [1.0, 1.5, 1.7, 1.8, 1.85, 1.9, 1.92, 1.93]
    assert chooser([weak] * 8, 7) == 1


def test_dflash2_program_routes_drafts_and_commits():
    from shifter.recipes.shifter.qwen4_moe.cuda_dflash2 import Dflash2Program

    class Native:
        def __init__(self):
            self.calls = []

        def adopt_proposals(self, slots, ids, width):
            self.calls.append(("adopt", slots, ids, width))

        def verify_batch(self, slots, ids, scores):
            self.calls.append(("verify", slots, ids))

        def commit_batch(self, slots, counts):
            self.calls.append(("commit", slots, counts))

        def propose_verify_batch(self, *a):
            raise AssertionError("the native MTP entry point must be hidden")

        def frontier_of(self, slot):
            return 5

    class Drafter:
        strategy = ProposalStrategy()

        def __init__(self):
            self.committed, self.extended = [], []

        def draft_batch(self, slots, pending, count, overlapped=False):
            return [[7] * 2 for _ in slots]

        def commit(self, slot, tokens):
            self.committed.append((slot, tokens))

        def extend(self, slot, tokens, start):
            self.extended.append((slot, tokens, start))

        def reset(self, slot):
            pass

    native, drafter = Native(), Drafter()
    rows = {0: 5, 3: 0}
    features = SimpleNamespace(committed=rows.get, commit=lambda slot, start, count: rows.update({slot: start + count}))
    program = Dflash2Program(native, drafter, features)
    assert program.propose_verify_batch is None and program.frontier_of(0) == 5
    assert program.draft_batch([0, 3], [1, 2], 4) == [[7, 7], [7, 7]]
    program.verify_batch([0, 3], [[1, 7, 7], [2, 7, 7]], 123)
    assert native.calls[0] == ("adopt", [0, 3], [1, 7, 7, 2, 7, 7], 3)
    program.commit_batch([0, 3], [2, 0])
    assert drafter.committed == [(0, [1, 7])] and rows == {0: 7, 3: 0}
    program.processed(3, [4, 5], 0)
    assert drafter.extended == [(3, [4, 5], 0)]
    # a sequence alone runs the kernels of several, and one row keeps the single-token pass
    native.verify = lambda slot, ids, scores: native.calls.append(("one", slot, ids))
    program.verify(0, [1, 7], 123)
    program.verify(0, [1], 123)
    assert [call[0] for call in native.calls[-4:]] == ["adopt", "verify", "adopt", "one"]


def test_a_row_without_drafts_verifies_as_a_window_of_two_where_steps_must_agree():
    from shifter.recipes.shifter.qwen4_moe.cuda_dflash2 import Dflash2Program

    calls, committed = [], []

    class Native:
        def adopt_proposals(self, slots, ids, width):
            calls.append(("adopt", slots, ids, width))

        def verify_greedy(self, slots, ids, width):
            calls.append(("greedy", slots, ids, width))
            return [100 + i for i in range(len(ids))]

        def verify(self, slot, ids):
            calls.append(("one", slot, ids))
            return SimpleNamespace(reshape=lambda _: SimpleNamespace(argmax=lambda: 9)), 0

        def commit_batch(self, slots, counts):
            calls.append(("commit", slots, counts))

        def commit(self, slot, count):
            calls.append(("commit one", slot, count))

    history = {0: [1] * 6, 3: [1] * 2}
    drafter = SimpleNamespace(follows=True, strategy=ProposalStrategy(), sequences={slot: SimpleNamespace(history=tokens) for slot, tokens in history.items()},
                              commit=lambda slot, tokens: committed.append((slot, tokens)))
    program = Dflash2Program(Native(), drafter, None, padded_rows=8)
    # the repeated token is no draft: its answer is dropped, and it is never committed
    assert program.propose_verify_greedy_batch([0, 3], [5, 6], 0, [[], []]) == ([[], []], [(100,), (102,)])
    assert calls == [("adopt", [0, 3], [5, 5, 6, 6], 2), ("greedy", [0, 3], [5, 5, 6, 6], 2)]
    program.commit_batch([0, 3], [1, 1])
    assert calls[-1] == ("commit", [0, 3], [1, 1]) and committed == [(0, [5]), (3, [6])]
    # no room for a second row, or no such rule: the single-token pass
    history[0].append(1)
    assert program.propose_verify_greedy_batch([0], [5], 0, [[]]) == ([[]], [(9,)]) and calls[-1] == ("one", 0, [5])
    program.commit_batch([0], [1])
    assert calls[-1] == ("commit one", 0, 1)
    assert Dflash2Program(Native(), drafter, None).propose_verify_greedy_batch([3], [6], 0, [[]])[1] == [(9,)] and calls[-1] == ("one", 3, [6])


def test_an_nvidia_card_drafts_on_cuda_or_not_at_all():
    from shifter.recipes.shifter.qwen4_moe.cuda_dflash2 import require_drafter

    whole, part = SimpleNamespace(supports_block_drafter=True), SimpleNamespace(supports_block_drafter=False)
    require_drafter(whole, {})
    for program, overrides in ((part, {}), (None, {}), (whole, {"dflash2_head_rows": 0})):
        with pytest.raises(ValueError, match="DFlash2 on an NVIDIA GPU"):
            require_drafter(program, overrides)


class _DrafterFile:
    """Every matrix a small INT8 one in a shared basis; `odd` names one with signs of its own."""

    def __init__(self, odd=None, quantized=True):
        import numpy as np

        self.np, self.odd, self.banks = np, odd, self if quantized else {}

    def __contains__(self, name):
        return "kernel_projection" in name or name.startswith("fc") or "_proj." in name and "hidden" not in name

    def codes(self, name):
        np = self.np
        signs = np.ones(32, np.int8)
        signs[0] = -1 if name == self.odd else 1
        return np.arange(16 * 32).reshape(16, 32).astype(np.int8), np.full(16, 0.5, np.float32), signs

    def bf16(self, name):
        return self.np.full((16, 32), 0x3F80, self.np.uint16)


def test_the_cuda_drafter_packs_the_codes_scales_and_signs_of_the_file():
    import numpy as np

    from shifter.recipes.shifter.qwen4_moe.cuda_block_drafter import pack_weights

    mask = np.zeros(706, np.uint16)
    weights, offsets = pack_weights(_DrafterFile(), mask)
    at = offsets["0.down"]
    packed = weights[at:at + 512].view(np.int8).reshape(1, 1, 32, 2, 8)
    codes = np.arange(512).reshape(16, 32).astype(np.int8)
    assert sorted(packed.ravel()) == sorted(codes.ravel())
    assert packed[0, 0, 0, 0].tolist() == codes[[0, 0, 8, 8, 0, 0, 8, 8], [0, 1, 0, 1, 8, 9, 8, 9]].tolist()
    assert packed[0, 0, 0, 1].tolist() == codes[[0, 0, 8, 8, 0, 0, 8, 8], [16, 17, 16, 17, 24, 25, 24, 25]].tolist()
    assert weights[offsets["0.qkv_scale"]:offsets["0.qkv_scale"] + 192].view(np.float32).tolist() == [0.5] * 48
    assert "gate_scale" not in offsets and "0.down_signs" in offsets        # the selector stays BF16
    assert all(offset % 256 == 0 for offset in offsets.values())
    with pytest.raises(ValueError, match="basis"):
        pack_weights(_DrafterFile("layers.0.self_attn.k_proj.weight"), mask)
    assert not any(name.endswith(("_scale", "_signs")) for name in pack_weights(_DrafterFile(quantized=False), mask)[1])


def test_batched_sycl_program_rolls_back_rejected_rows():
    from shifter.recipes.shifter.qwen4_moe.sycl_batched_dflash2 import BatchedDflash2Program

    events = []

    class Weights:
        def begin_batch(self):
            events.append("begin")
            return True

        def end_batch(self, abort=False):
            events.append("end")

    class Program:
        weights = Weights()

        def mark(self, slot):
            return SimpleNamespace(start=10 * slot)

        def verify_windows_scored(self, slots, windows, greedy=False, trees=()):
            events.extend([("trees", *trees)] if trees else [])
            return [1] * sum(map(len, windows)) if greedy else [[0.0, 1.0]] * sum(map(len, windows))

        def keep_paths(self, moves):
            events.append(("keep", *moves))

        def defer_restore(self, count, position, slot, path=()):
            events.append(("restore", slot, count, position, *path))

        def rewind(self, mark, window, count, slot):
            events.append(("rewind", slot, count))

    class Drafter:
        committed = []

        def draft_batch(self, slots, pending, count, overlapped=False):
            return [[5, 6] for _ in slots]

        def commit(self, slot, tokens):
            self.committed.append((slot, tokens))

    drafter = Drafter()
    program = BatchedDflash2Program(Program(), drafter)
    drafts, winners = program.propose_verify_greedy_batch([1, 2], [3, 4], 2)
    assert drafts == [[5, 6], [5, 6]] and winners == [(1, 1, 1), (1, 1, 1)]
    program.commit_batch([1, 2], [3, 1])
    assert events == [("restore", 2, 1, 21), ("rewind", 2, 1)]
    assert drafter.committed == [(1, [3, 5, 6]), (2, [4])]
    # A draft tree: 6 stands beside 5. The first sequence's text goes on with 6, the second one's with 5, which already has its place.
    events.clear(), drafter.committed.clear()
    tree = Window((3, 5, 6), (-1, 0, 0)).tree
    drafter.draft_batch = lambda slots, pending, count: [Draft([5, 6], tree) for _ in slots]
    program.propose_verify_greedy_batch([1, 2], [3, 4], 2)
    program.commit_batch([1, 2], [2, 2], [(0, 2), (0, 1)])
    assert events == [("trees", tree, tree), ("keep", (10, (0, 2), 1)), ("restore", 1, 2, 12, 0, 2), ("rewind", 1, 2), ("restore", 2, 2, 22), ("rewind", 2, 2)]
    assert drafter.committed == [(1, [3, 6]), (2, [4, 5])]


def test_slot_taps_park_other_rows_past_the_window():
    from shifter.recipes.shifter.qwen4_moe.sycl import SyclProgram

    calls = []
    device = SimpleNamespace(record_taps=lambda *a: calls.append(a))
    fake = SimpleNamespace(_verify_slots=(4, 6), _slot_list=(), _slot=0, TAP_LAYERS={20: 0},
                           weights=SimpleNamespace(device=device), positions={4: 100, 6: 7},
                           _tap_rings={4: "r4", 6: "r6"})
    SyclProgram._record_slot_taps(fake, 20, "h", 6)
    assert calls[0][1] == "r4" and calls[0][5] == [100, 101, 102, 103, 104, 105]
    assert calls[1][1] == "r6" and calls[1][5] == [10, 11, 12, 7, 8, 9]


def test_sequences_that_share_a_round_share_the_width_with_the_best_rate():
    from shifter.recipes.drafting import RoundCost
    from shifter.recipes.proposals import SharedWidth

    confident = [1.0, 1.9, 2.7, 3.4, 4.0, 4.5, 4.9, 5.2]
    weak = [1.0, 1.5, 1.7, 1.8, 1.85, 1.9, 1.92, 1.93]
    cost = RoundCost(pass_ms=6.0, sequence_ms=0.0, row_ms=0.7, pass_rows=8, draft_sequence_ms=1.0)
    assert cost(2, 4) == 6.0 + 8 * 0.7 + 2 and cost(2, 5) == 12.0 + 10 * 0.7 + 2 and cost(8, 1, False) == 6.0 + 8 * 0.7
    rule = SharedWidth(cost)
    # two windows of four rows are one pass; of five rows or more, two
    assert rule.width([confident] * 2, 7) == 3 and rule.width([weak] * 4, 7) == 1 and rule.width([confident] * 2, 2) == 2


def test_not_drafting_is_chosen_by_cost_and_tried_again():
    from shifter.recipes.proposals import SharedWidth

    curve = [1.0, 1.5, 1.8]
    dear = SharedWidth(lambda sequences, rows, drafted: 1.0 if not drafted else 10.0)
    assert dear.drafts([None, curve], 2)                    # nothing is known of one sequence yet
    assert not any(dear.drafts([curve] * 8, 2) for _ in range(SharedWidth.PROBE))
    assert dear.drafts([curve] * 8, 2) and not dear.drafts([curve] * 8, 2)
    cheap = SharedWidth(lambda sequences, rows, drafted: 1.0)
    assert cheap.drafts([curve] * 32, 2)                    # no number of sequences rules a draft out
    assert SharedWidth(dear.cost, may_skip=False).drafts([curve], 2)
    assert SharedWidth.remember(None, curve) == curve
    assert SharedWidth.remember([1.0, 2.0], [1.0, 1.0]) == [1.0, 1.8]


def test_several_sequences_without_drafts_step_together_where_passes_are_known():
    from shifter.recipes.shifter.qwen4_moe.cuda_dflash2 import Dflash2Program

    calls = []
    native = SimpleNamespace(adopt_proposals=lambda slots, ids, width: calls.append(("adopt", slots, ids, width)),
                             verify_greedy=lambda slots, ids, width: calls.append(("greedy", slots, ids, width)) or [8, 9])
    drafter = SimpleNamespace(follows=True, strategy=ProposalStrategy(shared=object()), draft_batch=lambda slots, pending, count: [[] for _ in slots])
    program = Dflash2Program(native, drafter, None)
    assert program.propose_verify_greedy_batch([2, 5], [3, 4], 7) == ([[], []], [(8,), (9,)])
    assert calls == [("adopt", [2, 5], [3, 4], 1), ("greedy", [2, 5], [3, 4], 1)]


def test_a_reused_slot_keeps_no_window_statistics():
    from shifter.recipes.proposals import WindowPolicy
    from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning
    from shifter.recipes.shifter.qwen4_moe.staged.dflash2 import _Sequence

    sequence = _Sequence(None, WindowPolicy(Tuning(lowest=2)))
    sequence.policy.observe(7, 0)
    sequence.reset()
    assert sequence.policy == WindowPolicy(Tuning(lowest=2))


def test_a_quantized_drafter_keeps_its_codes_and_a_bf16_one_its_words(monkeypatch):
    import numpy as np
    from shifter.configuration import sycl as sycl_config
    from shifter.recipes.shifter.qwen4_moe import sycl_dflash2 as dflash2
    from shifter.weights.companion_banks import SQ4, SQ8

    codes = np.array([[-128, -1, 0, 127]], np.int8)
    assert dflash2._pack_codes(codes).tolist() == [[0, 128, 127, 255]]

    projection, books = "layers.0.mlp.up_proj.weight", "candidate_selector.successor_codebook"
    shapes = {projection: (512, 2048), books: (248320, 256), "norm.weight": (2048,)}
    quantized = SimpleNamespace(shapes=shapes, banks={projection: SimpleNamespace(block=512, codec=SQ4), books: SimpleNamespace(block=1, codec=SQ8)})
    plain = SimpleNamespace(shapes=shapes, banks={})
    assert set(dflash2._matrix_formats(plain).values()) == {"bf16"}
    assert dflash2._matrix_formats(quantized) == {projection: "codes", books: "codes", "norm.weight": "bf16"}
    assert dflash2._matrix_formats(quantized, True) == {projection: "sq4", books: "codes", "norm.weight": "bf16"}

    def weights(source, direct_sq4=False):
        monkeypatch.setattr(dflash2, "open_drafter", lambda path: source)
        return dflash2.block_drafter_bytes("drafter", 0, direct_sq4=direct_sq4)[0]

    assert weights(plain) == 512 * 2048 * 2 + 248320 * 256 * 2 + 4096
    # codes, a scale a row (whole 256 bytes) and the signs of the one rotated width
    assert weights(quantized) == 512 * 2048 + 2048 + 248320 * 256 + 248320 * 4 + 4096 + 2048
    # two codes a byte and a state plane of an eighth of that
    assert weights(quantized) - weights(quantized, True) == 512 * (2048 - 1024 - 128)

    monkeypatch.setattr(sycl_config, "overrides", SimpleNamespace(dflash2_runtime_q8=True))
    assert dflash2._matrix_formats(quantized) == {projection: "q8", books: "bf16", "norm.weight": "bf16"}


def test_a_drafter_reads_sq4_codes_where_the_engine_has_kernels_for_them():
    from shifter.recipes.shifter.qwen4_moe.sycl_dflash2 import reads_sq4

    assert not reads_sq4(SimpleNamespace())                                     # an engine without the question
    assert not reads_sq4(SimpleNamespace(d2_native_forms=lambda: False))        # a card without matrix units: the expanded codes
    assert reads_sq4(SimpleNamespace(d2_native_forms=lambda: True))


def test_a_native_drafter_that_fails_to_load_returns_its_memory_and_a_refused_one_never_takes_any(monkeypatch):
    from shifter.recipes.shifter.qwen4_moe import cuda_block_drafter
    from shifter.recipes.shifter.qwen4_moe.staged import speculation as staged_speculation
    from shifter.recipes.types.cuda import devices

    events = []

    class Engine:
        def reserve(self, name, device, size):
            events.append(("reserve", name, device, size))
            return SimpleNamespace(budget="own", close=lambda: events.append(("close",)))

    def broken(*args, round_ms, options=None):
        events.append(("load", args[-1].budget))
        raise RuntimeError("bad file")

    monkeypatch.setattr(devices, "cuda_device_uuids", lambda: ["other", "card"])
    monkeypatch.setattr(cuda_block_drafter, "CudaDflash2Drafter", broken)
    stages = [SimpleNamespace(placement=SimpleNamespace(device_uuid="card"), program=SimpleNamespace(supports_block_drafter=whole))
              for whole in (False, True)]
    split = SimpleNamespace(stages=stages, bridge=SimpleNamespace(stages=[SimpleNamespace(lock=i) for i in range(2)]), capacity=2)
    card = SimpleNamespace(backend="cuda", device="card")
    build = lambda: staged_speculation.Qwen4Drafting().drafter(
        split, SimpleNamespace(method="dflash2", settings={"overrides": {}, "draft_model": "file", "tree": False, "rows": 0}), card, None, 7,
        {"engine": Engine(), "bytes": 5, "model": "target", "round_ms": ()}, 8)
    with pytest.raises(RuntimeError, match="bad file"):
        build()
    assert events == [("reserve", "drafter", "card", 5), ("load", "own"), ("close",)]
    stages[1].program.supports_block_drafter = False
    events.clear()
    with pytest.raises(ValueError, match="DFlash2 on an NVIDIA GPU"):
        build()
    assert not events


def test_the_cuda_drafter_packs_sq4_codes_without_loss():
    import numpy as np

    from shifter.recipes.shifter.qwen4_moe.cuda_block_drafter import _int8_fragments, _sq4_fragments

    random = np.random.default_rng(0)
    states, bases = random.integers(0, 4, (32, 64, 1)), random.integers(-8, 8, (32, 64, 4))
    codes = ((2 * bases + (states & 1)) << (states >> 1)).astype(np.int8).reshape(32, 256)
    pairs, words = _sq4_fragments(codes)
    expected = _int8_fragments(codes).transpose(0, 1, 3, 2, 4).reshape(2, 16, 32, 8)    # [16 rows][16 columns][lane][code]
    tile, lane, at = np.ogrid[:16, :32, :8]
    base = ((pairs[:, tile // 4, lane, tile % 4, at // 2] >> (at % 2 * 4) & 15).astype(int) ^ 8) - 8
    state = words[:, tile // 8, lane // 2, tile % 8] >> (at // 2 * 2) & 3
    np.testing.assert_array_equal((2 * base + (state & 1)) << (state >> 1), expected)

    codes[3, 7] = 65                    # not a code that SQ4 has: the matrix stays INT8
    assert _sq4_fragments(codes) is None


def test_a_method_without_an_estimate_of_its_own_gets_its_width_from_what_was_accepted():
    from shifter.recipes.drafting import RoundCost
    from shifter.recipes.proposals import Acceptance, SharedWidth

    good, bad = Acceptance(3), Acceptance(3)
    for _ in range(40):
        good.observe(3, 3)
        bad.observe(3, 0)
    assert good.curve()[3] > 3.5 and bad.curve()[3] < 1.3
    assert Acceptance(3, good).curve() == Acceptance(3, good).curve() and Acceptance(3, good).curve()[3] > 3.5
    rule = SharedWidth(RoundCost(pass_ms=6.0, sequence_ms=0.35, row_ms=0.55, pass_rows=32))
    assert rule.plan([good.curve()] * 8, 3) == 3            # 32 rows are one pass
    assert rule.plan([Acceptance(3).curve()] * 16, 3) == 1  # 64 rows are two passes, which seven in ten do not pay for
    assert rule.plan([bad.curve()] * 8, 3) == 0
    assert rule.plan([good.curve()] * 8, 0) == 0


def test_a_round_over_stages_costs_what_their_backends_measured():
    from shifter.recipes.drafting import RoundCost, StagedRoundCost

    fast = RoundCost(pass_ms=6.0, sequence_ms=0.2, row_ms=0.5, pass_rows=32, draft_ms=1.0, draft_sequence_ms=0.25)
    slow = RoundCost(pass_ms=8.0, sequence_ms=0.4, row_ms=0.6, pass_rows=16, draft_ms=9.0)
    whole = StagedRoundCost(((fast, 0.5), (fast, 0.5)), fast, 1)
    assert whole(4, 4) == pytest.approx(fast(4, 4)) and whole(4, 1, False) == pytest.approx(fast(4, 1, False))
    mixed = StagedRoundCost(((fast, 0.5), (slow, 0.5)), fast, 0)
    assert mixed.pass_rows == 16                                        # a pass fits every stage
    assert mixed(4, 4) == pytest.approx((fast(4, 4) + slow(4, 4, False)) / 2 + fast(4, 4) / 2 - fast(4, 4, False) / 2)
    first, second = (3 * 0.5 * cost.pass_ms + 0.5 * 12 * (cost.sequence_ms + 4 * cost.row_ms) for cost in (fast, slow))
    assert mixed(12, 4, False) == pytest.approx((first + second + 2 * max(first, second)) / 3)      # passes overlap between stages
    rounds = StagedRoundCost(((fast, 0.5), (slow, 0.5)), fast, 0, overlapped=True)
    assert rounds(4, 4) == pytest.approx(max(fast(4, 4, False) / 2 + 2.0, slow(4, 4, False) / 2))


def test_a_split_shares_the_width_by_the_costs_of_its_engines():
    from types import SimpleNamespace

    from shifter.recipes.drafting import Card
    from shifter.recipes.shifter.qwen4_moe.staged.speculation import Qwen4Drafting
    from shifter.recipes.split.speculation import BACKENDS, pass_rows, shared_width

    qwen4 = Qwen4Drafting()

    stages = [SimpleNamespace(backend="hip", device_uuid="a", first_layer=0, stop_layer=20),
              SimpleNamespace(backend="cuda", device_uuid="b", first_layer=20, stop_layer=40)]
    for method in ("mtp", "dflash2"):
        rule = shared_width(qwen4, SimpleNamespace(method=method), Card("b", "cuda"), stages, False)
        assert rule.may_skip and rule.cost.drafter == 1 and rule.cost.pass_rows == 16
        assert [share for _, share in rule.cost.stages] == [0.5, 0.5]
    assert shared_width(qwen4, SimpleNamespace(method="lookup"), Card("b", "cuda"), stages, False) is None
    assert {backend: pass_rows(qwen4, backend, True) for backend in BACKENDS} == {"cuda": 32, "hip": 16, "sycl": 32}
    assert {pass_rows(qwen4, backend, False) for backend in BACKENDS} == {8}
