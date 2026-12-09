from array import array
from types import SimpleNamespace

import numpy as np
import pytest

import shifter
from shifter.processing.cuda.scores import NativeScorePool


def test_score_views_keep_storage_leased_until_the_last_view_retires(monkeypatch):
    class Storage:
        created = 0

        def __init__(self, device, words):
            Storage.created += 1
            self.address = Storage.created * 100
            self.words = words

    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(ScoreStorage=Storage), raising=False)
    pool = NativeScorePool(0, 7, 4)
    scores = pool.allocate(4)
    view = scores.view(2, 2, 4)[1][0]
    assert view.data_ptr() == scores.data_ptr() + 16
    assert view.shape == (4,) and view.producer_stream == 7
    del scores
    second = pool.allocate(4)
    assert Storage.created == 2
    del view
    assert pool.allocate(4).data_ptr() == 100
    assert second.data_ptr() == 200


@pytest.fixture
def cuda_sampling():
    native = pytest.importorskip("shifter._cuda")
    from shifter_quant.cuda import DeviceBuffer, available

    if not available():
        pytest.skip("CUDA device required")
    if not native.device_capabilities(0)["compatible"]:
        pytest.skip("compatible CUDA build required")
    return native, DeviceBuffer


def bf16_words(values):
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_cuda_unrestricted_draw_includes_vocab_tail_and_ignores_padding(cuda_sampling):
    native, buffer = cuda_sampling
    domain = 2053
    logits = np.zeros(2072, dtype=np.float32)
    logits[domain:] = 99
    words = bf16_words(logits)
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        sampler = native.NativeSampler(0, domain, 1.0, 0, 1.0, 0, 0, 0, 17)
        tokens = [sampler.sample(data.address, words.size, [0] * position, -1, 0)
                  for position in range(64)]
    assert all(0 <= token < domain for token in tokens)
    assert len(set(tokens)) > 20 and any(token >= 1024 for token in tokens)


@pytest.mark.parametrize("window", [-1, 0, 2])
def test_cuda_packed_ordinary_sampling_matches_list_history(cuda_sampling, window):
    native, buffer = cuda_sampling
    words = bf16_words(np.array([1.0, 3.0, 2.0, 0.5], dtype=np.float32))
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        args = (0, len(words), 0.6, 3, 0.95, 0.0, 1.0, 0.75, 123)
        ordinary = native.NativeSampler(*args)
        packed = native.NativeSampler(*args)
        for history in ([], [1], [1, 2], [1, 2, 2], [3, 2], [], [2, 0, 1]):
            expected = ordinary.sample(data.address, len(words), history, window, 0)
            assert packed.sample_packed(data.address, len(words), array("i", history), window, 0) == expected


def test_cuda_unrestricted_mtp_keeps_prefix_and_draws_correction_or_bonus(cuda_sampling):
    native, buffer = cuda_sampling
    domain = 2053
    proposals = [1400, 2017, 4]
    winners = [[1400, 1024, 4, 2052], [*proposals, 2052]]
    logits = np.full((2, 4, domain), -90, dtype=np.float32)
    for request, columns in enumerate(winners):
        logits[request, np.arange(4), columns] = 90
    words = bf16_words(logits)
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        samplers = [native.NativeSampler(0, domain, 1.0, 0, 1.0, 0, 0, 0, 17, True)
                    for _ in winners]
        size = words[0].nbytes
        for position in (1, 4):
            result = native.NativeSampler.verify_many(
                samplers, [data.address, data.address + size], domain,
                [proposals, proposals], [[0] * position] * 2, [-1, -1], 0,
            )
            assert result == [([1400, 1024], 1), ([*proposals, 2052], 3)]


@pytest.mark.parametrize(("window", "favorite", "expected"), [(0, 4, 4), (1, 6, 6), (2, 6, 1)])
@pytest.mark.parametrize(("temperature", "top_k"), [(0, 0), (1, 1), (1, 0)])
def test_cuda_mtp_slides_penalty_window(cuda_sampling, window, favorite, expected, temperature, top_k):
    native, buffer = cuda_sampling
    logits = np.full((2, 8), -90, dtype=np.float32)
    logits[0, 4] = 90
    logits[1, 1] = 0
    logits[1, favorite] = 0.8
    words = bf16_words(logits)
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        sampler = native.NativeSampler(0, 8, temperature, top_k, 1.0, 0, 2.5, 0, 1)
        assert sampler.verify(data.address, 8, [4], [6], window, 0) == ([4, expected], 1)


def test_cuda_narrow_batch_updates_each_window_on_graph_replay(cuda_sampling):
    native, buffer = cuda_sampling
    domain = 8
    drafts = [4, 5, 7]
    logits = np.full((2, 4, domain), -90, dtype=np.float32)
    logits[:, np.arange(3), drafts] = 90
    logits[:, 3, [1, 6, 4]] = [0, .8, 1.6]
    words = bf16_words(logits)
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        samplers = [native.NativeSampler(0, domain, temp, k, 1, 0, 2.5, 0, 1, True)
                    for temp, k in ((0, 0), (1, 1))]
        for windows, expected in (([0, 3], [4, 6]), ([3, 0], [6, 4])):
            actual = native.NativeSampler.verify_many(
                samplers, [data.address, data.address + words[0].nbytes], domain,
                [drafts, drafts], [[6], [6]], windows, 0,
            )
            assert actual == [([*drafts, token], 3) for token in expected]


def test_cuda_greedy_repeat_penalty_honors_the_window(cuda_sampling):
    native, buffer = cuda_sampling
    words = bf16_words(np.array([2, 3, 1], dtype=np.float32))
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        sampler = native.NativeSampler(0, 3, 0, 0, 1, 0, 0, 0, 17, True, 2)
        assert sampler.sample(data.address, 3, [1], -1, 0) == 0
        assert sampler.sample(data.address, 3, [1], 0, 0) == 1


def test_cuda_wide_top_k_top_p_and_min_p_keep_the_requested_support(cuda_sampling):
    native, buffer = cuda_sampling
    domain = 2053
    # The top 64 are tied. Top-p keeps only 32 of those at p=0.5.
    values = np.zeros(domain, dtype=np.float32)
    values[-64:] = 4
    words = bf16_words(values)
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        sampler = native.NativeSampler(0, domain, 1, 64, .5, .04, 0, 0, 17)
        tokens = [sampler.sample(data.address, domain, [0] * pos, -1, 0) for pos in range(64)]
    assert all(domain - 64 <= token < domain - 32 for token in tokens)
    assert len(set(tokens)) > 20


def test_cuda_filtered_mtp_draws_from_the_residual_support(cuda_sampling):
    native, buffer = cuda_sampling
    domain = 2053
    logits = np.zeros((4, domain), dtype=np.float32)
    logits[0, 1400] = logits[1, 1024] = logits[2, 11] = logits[3, 2052] = 90
    words = bf16_words(logits)
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        sampler = native.NativeSampler(0, domain, 1, 64, .9, .04, 0, 0, 17, True, 1.05)
        for pos in (1, 4):
            assert sampler.verify(data.address, domain, [1400, 2017, 11], [0] * pos, 2, 0) == ([1400, 1024], 1)
