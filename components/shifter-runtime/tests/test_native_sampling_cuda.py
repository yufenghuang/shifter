"""GPU regressions for the recipe's narrow native sampling operations."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from shifter.processing.cuda.native_sampling import NativeGenerationSampler
from shifter.processing.sampling import GenerationSampler

torch = pytest.importorskip('torch')
pytest.importorskip('shifter._cuda')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA device required')


_folder = Path(__file__).resolve().parents[3] / "tools/probes"
sys.path.insert(0, str(_folder))
_spec = importlib.util.spec_from_file_location("sampler_calibration_probe", _folder / "sampler_calibration_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)
sys.path.remove(str(_folder))


def policy(**updates):
    values = dict(seed=17, repeat_penalty=1.0, frequency_penalty=0.0,
                  presence_penalty=0.0, repeat_last_n=-1, temperature=0.0,
                  top_k=0, top_p=1.0, min_p=0.0)
    values.update(updates)
    return SimpleNamespace(**values)


def scores_on_current_stream(logits):
    return SimpleNamespace(
        device=logits.device.index,
        shape=logits.shape,
        data_ptr=logits.data_ptr,
        producer_stream=torch.cuda.current_stream(logits.device).cuda_stream,
    )


class TensorSampler(NativeGenerationSampler):
    """Feed Torch-allocated test data through the production native adapter."""

    def sample(self, logits, history):
        return super().sample(scores_on_current_stream(logits), history)

    def verify(self, logits, history, proposals):
        return super().verify(scores_on_current_stream(logits), history, proposals)


def sampler(*, cuda_graphs=False, **updates):
    native = pytest.importorskip('shifter._cuda')
    if not native.device_capabilities(torch.cuda.current_device())['compatible']:
        pytest.skip('installed native recipe build is incompatible with this device')
    return TensorSampler(policy(**updates), cuda_graphs)


@pytest.mark.parametrize('temperature', [0.0, 0.6])
def test_odd_vocabulary_and_last_token(temperature):
    s = sampler(temperature=temperature, top_k=1)
    logits = torch.full((248077,), -20., device='cuda', dtype=torch.bfloat16)
    logits[-1] = 20.
    assert s.sample(logits, []) == 248076
    assert s._sampler is not None


@pytest.mark.parametrize('window', [-1, 0, 2])
def test_history_penalties_match_cpu_after_append_and_replacement(window):
    settings = dict(presence_penalty=2., frequency_penalty=.75, repeat_last_n=window)
    native = sampler(**settings)
    reference = GenerationSampler(policy(**settings))
    logits = torch.tensor([2., 3., 4., 1.], device='cuda', dtype=torch.bfloat16)
    for history in ([2], [2, 2], [2, 2, 1], [0, 1], [], [3, 3, 3]):
        assert native.sample(logits, history) == reference.sample(logits.float().cpu().numpy(), history)


@pytest.mark.parametrize('proposals,expected', [([1, 2], ([1, 0], 1)),
                                               ([1, 0], ([1, 0, 2], 2)),
                                               ([0, 2], ([1], 0))])
def test_verify_commits_exact_greedy_prefix(proposals, expected):
    s = sampler()
    logits = torch.tensor([[0., 3., 1.], [4., 0., 1.], [0., 1., 5.]],
                          device='cuda', dtype=torch.bfloat16)
    committed, accepted = s.verify(logits, [0], proposals)
    assert (list(committed), accepted) == expected


def test_verification_penalties_include_accepted_proposals():
    settings = dict(presence_penalty=3., frequency_penalty=.5)
    native = sampler(**settings)
    reference = GenerationSampler(policy(**settings))
    logits = torch.tensor([[4., 3., 2.], [4., 3., 2.], [4., 3., 2.]],
                          device='cuda', dtype=torch.bfloat16)
    expected = reference.verify(logits.float().cpu().numpy(), [2], [0, 1])
    actual = native.verify(logits, [2], [0, 1])
    assert (list(actual[0]), actual[1]) == expected


def test_producer_stream_handoff():
    s = sampler()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        logits = torch.zeros(513, device='cuda', dtype=torch.bfloat16)
        logits[-1] = 10.
        assert s.sample(logits, []) == 512


def test_seeded_sampling_is_request_reproducible():
    left = sampler(temperature=.7, top_k=3, top_p=.95)
    right = sampler(temperature=.7, top_k=3, top_p=.95)
    logits = torch.tensor([.1, .3, .7, .9], device='cuda', dtype=torch.bfloat16)
    assert [left.sample(logits, [1]) for _ in range(32)] == [
        right.sample(logits, [1]) for _ in range(32)]


def test_native_capabilities_match_actual_device_and_reject_invalid_ordinal():
    native=pytest.importorskip('shifter._cuda')
    actual=torch.cuda.get_device_properties(0)
    info=native.device_capabilities(0)
    assert info['architecture']==f'sm_{actual.major}{actual.minor}'
    from shifter.installation.native_components import architecture_supports
    targets = info['compiled_architecture'].split(';')
    assert info['compatible'] == any(
        architecture_supports(target, (actual.major, actual.minor))
        for target in targets)
    with pytest.raises(ValueError,match='ordinal'):
        native.device_capabilities(-1)


@pytest.mark.parametrize('concurrency', [2, 4, 8])
def test_batched_verification_preserves_scalar_request_streams(concurrency):
    native = pytest.importorskip('shifter._cuda')
    left, right = [], []
    for index in range(concurrency):
        settings = dict(seed=71+index, temperature=0. if index % 3 == 0 else .6,
                        top_k=3, top_p=.95, presence_penalty=1.,
                        frequency_penalty=.25, repeat_last_n=(-1 if index % 2 else 4))
        left.append(sampler(**settings));right.append(sampler(**settings))
    histories = [[1, 2, index] for index in range(concurrency)]
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        for round_index in range(3):
            logits = torch.arange(concurrency*4*513, device='cuda', dtype=torch.float32)
            logits = logits.sin().reshape(concurrency, 4, 513).bfloat16()
            proposals = [[index, index+1, index+2] for index in range(concurrency)]
            expected = [s.verify(logits[i], histories[i], proposals[i]) for i, s in enumerate(left)]
            order = list(reversed(range(concurrency))) if round_index % 2 else list(range(concurrency))
            actual = native.NativeSampler.verify_many(
                [right[i]._native_for(scores_on_current_stream(logits[i])) for i in order],
                [logits[i].data_ptr() for i in order], 513,
                [proposals[i] for i in order], [histories[i] for i in order],
                [right[i].policy.repeat_last_n for i in order], producer.cuda_stream)
            assert [(list(tokens), count) for tokens, count in actual] == [expected[i] for i in order]
            for i, (tokens, _) in enumerate(expected):histories[i].extend(tokens)


def test_batched_verification_rejects_duplicate_sampler_before_state_changes():
    native = pytest.importorskip('shifter._cuda')
    s = sampler(temperature=.6, top_k=3)
    reference = sampler(temperature=.6, top_k=3)
    logits = torch.ones((3, 513), device='cuda', dtype=torch.bfloat16)
    handle = s._native_for(scores_on_current_stream(logits))
    stream = torch.cuda.current_stream().cuda_stream
    with pytest.raises(ValueError, match='independent samplers'):
        native.NativeSampler.verify_many([handle, handle], [logits.data_ptr()]*2,
            513, [[1, 2]]*2, [[0]]*2, [-1]*2, stream)
    assert s.verify(logits, [0], [1, 2]) == reference.verify(logits, [0], [1, 2])


@pytest.mark.parametrize("window", [-1, 2])
def test_packed_mtp3_history_matches_list_across_graph_replays(window):
    from array import array

    settings = policy(temperature=.6, top_k=4, presence_penalty=.75,
                      frequency_penalty=.25, repeat_last_n=window)
    baseline = TensorSampler(settings, False)
    graphed = TensorSampler(settings, True)
    logits = torch.empty((4, 512), device='cuda', dtype=torch.bfloat16)
    ids = torch.arange(512, device='cuda')
    for step, history in enumerate(([1], [1, 2], [1, 2, 2, 4], [3, 3], [])):
        logits.copy_(((ids + step) % 9).expand_as(logits))
        proposals = [1, 2, 3]
        expected = baseline.verify(logits, list(history), proposals)
        assert graphed.verify(logits, array("i", history), proposals) == expected


@pytest.mark.parametrize("batch", [2, 4, 8])
def test_batched_graph_reuses_scores_with_new_histories(batch):
    from array import array
    native = pytest.importorskip("shifter._cuda")
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        scores = torch.empty((batch, 4, 513), device="cuda", dtype=torch.bfloat16)
        target = []
        reference = []
        for row in range(batch):
            settings = policy(seed=71+row, temperature=.6, top_k=3,
                              presence_penalty=1., frequency_penalty=.25)
            target.append(TensorSampler(settings, True))
            reference.append(TensorSampler(settings, False))
        ids = torch.arange(scores.numel(), device="cuda").reshape_as(scores)
        proposals = [[row, row+1, row+2] for row in range(batch)]
        for step in range(4):
            scores.copy_(((ids + step) % 17).float())
            histories = [array("i", [row, step, step]) for row in range(batch)]
            expected = [s.verify(scores[i], list(histories[i]), proposals[i]) for i,s in enumerate(reference)]
            actual = native.NativeSampler.verify_many(
                [s._native_for(scores_on_current_stream(scores[i])) for i,s in enumerate(target)],
                [v.data_ptr() for v in scores], scores.shape[-1], proposals,
                histories, [-1]*batch, producer.cuda_stream)
            assert actual == expected


@pytest.mark.parametrize("options", [
    dict(temperature=1.0), dict(temperature=0.7, top_p=0.9), dict(temperature=0.6, top_k=20, top_p=0.95),
    dict(temperature=1.0, presence_penalty=0.5, frequency_penalty=0.01)])
def test_window_draws_follow_their_rows(options):
    """A row's token is a draw from its own scores, whether a proposal matched it or not."""
    native = pytest.importorskip("shifter._cuda")
    window, calibration = sampler(seed=29, **options), probe.Calibration()
    # The random number of a draw depends on the seed and the position, so the history must grow as a request's does.
    generator, history = torch.Generator("cuda").manual_seed(4), [1, 2, 3]
    for _ in range(3000):
        rows = (1.5 * torch.randn(4, 65, device="cuda", generator=generator)).bfloat16()
        proposals = rows[:3].argmax(-1).tolist()
        view = scores_on_current_stream(rows)
        ((committed, accepted),) = native.NativeSampler.verify_many(
            [window._native_for(view)], [rows.data_ptr()], 65, [proposals], [history], [-1], view.producer_stream)
        assert list(committed[:accepted]) == proposals[:accepted] and len(committed) == accepted + 1
        host = rows.float().cpu().numpy()
        for i, token in enumerate(committed):
            p = probe.probabilities(host[i], [*history, *committed[:i]], window.policy)
            calibration.add("case", i, p, token, proposals[i] if i < 3 else None)
        history.extend(committed)
    report = calibration.report(1e-4)
    assert calibration.outside == 0
    assert all(row["passed"] is not False for row in report) and sum(row["passed"] is True for row in report) >= 3, report


@pytest.mark.parametrize("options", [
    dict(temperature=1.0), dict(temperature=0.7, top_p=0.9), dict(temperature=0.6, top_k=20, top_p=0.95),
    dict(temperature=0.8, top_k=40, min_p=0.02), dict(temperature=1.0, presence_penalty=0.5, frequency_penalty=0.01),
    dict(temperature=0.6, repeat_penalty=1.1)])
def test_a_seeded_answer_does_not_depend_on_the_rounds(options):
    """Windows of any length, right or wrong proposals, commit the tokens that single draws give."""
    window, single = sampler(seed=31, **options), sampler(seed=31, **options)
    generator = torch.Generator("cuda").manual_seed(5)
    scores = (3 * torch.randn(96, 65, device="cuda", generator=generator)).bfloat16()
    expected = [1, 2, 3]
    for row in scores[:80]:
        expected.append(int(single.sample(row, expected)))
    history, round_index = [1, 2, 3, int(window.sample(scores[0], [1, 2, 3]))], 0
    while len(history) < 70:
        at, count = len(history) - 3, round_index % 8
        proposals = expected[len(history):len(history) + count]
        if round_index % 3 == 0 and count:
            proposals[-1] = (proposals[-1] + 1) % 65
        committed, accepted = window.verify(scores[at:at + count + 1], history, proposals)
        assert accepted == count - (round_index % 3 == 0 and count > 0)
        history.extend(committed)
        round_index += 1
    assert history == expected[:len(history)]
