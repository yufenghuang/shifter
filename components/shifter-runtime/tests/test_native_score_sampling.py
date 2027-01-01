import threading
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

import shifter
from shifter.processing.cuda.native_sampling import NativeGenerationSampler, NativeSamplerPool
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


def test_reserved_scores_serve_every_window_without_another_allocation(monkeypatch):
    class Storage:
        created = 0

        def __init__(self, device, words):
            Storage.created += 1
            self.address, self.words = Storage.created * 1000, words

    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(ScoreStorage=Storage), raising=False)
    pool = NativeScorePool(0, 7, 4)
    pool.reserve(32, 2)
    for rows in (2, 8, 5, 32, 16, 1):
        first, second = pool.allocate(rows), pool.allocate(32)
        assert first.shape == (rows, 4) and first.data_ptr() != second.data_ptr()
        del first, second
    assert Storage.created == 2


def test_a_finished_request_leaves_its_native_sampler_to_the_next_one_of_its_policy(monkeypatch):
    class Native:
        made = []

        def __init__(self, *args):
            self.seeds = [args[8]]
            Native.made.append(self)

        def restart(self, seed):
            self.seeds.append(seed)

        def sample(self, address, words, history, window, stream):
            return self.seeds[-1]

    def request(seed, temperature):
        policy = SimpleNamespace(seed=seed, temperature=temperature, top_k=20, top_p=.9, min_p=0., presence_penalty=0.,
                                 frequency_penalty=0., repeat_penalty=1., repeat_last_n=-1)
        return NativeGenerationSampler(policy, False, pool=pool)

    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(NativeSampler=Native), raising=False)
    scores = SimpleNamespace(device=0, shape=(1, 8), data_ptr=lambda: 1, producer_stream=7)
    pool = NativeSamplerPool(1)
    for seed in (3, 4, 5):
        assert request(seed, .6).sample(scores, [1]) == seed
    assert [native.seeds for native in Native.made] == [[3, 4, 5]]
    request(6, .6)                                              # sampled nothing: nothing to leave
    first, second = request(7, .6), request(8, .6)
    assert (first.sample(scores, [1]), second.sample(scores, [1])) == (7, 8) and len(Native.made) == 2
    del first, second                                           # one slot keeps one sampler, the one released last
    assert request(9, .8).sample(scores, [1]) == 9 and len(Native.made) == 3        # another policy
    assert request(10, .8).sample(scores, [1]) == 10 and len(Native.made) == 3
    last = request(11, .8)
    last.sample(scores, [1])
    pool.close()
    del last
    assert pool.take(("anything",)) is None and not pool._idle


def test_native_samplers_are_freed_by_the_thread_that_takes_the_next_one():
    freed = []

    class Native:
        def __del__(self):
            freed.append(threading.get_ident())

    pool = NativeSamplerPool(2)

    def finish(requests):
        for policy in requests:
            pool.recycle(policy, Native())

    threads = [threading.Thread(target=finish, args=([(n, i) for i in range(50)],)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not freed                                            # other threads only return them
    pool.recycle("last", kept := Native())
    assert pool.take("last") is kept
    assert freed == [threading.get_ident()] * 199 and len(pool._idle) == 1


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


@pytest.mark.parametrize("policy", [(0.6, 20, 0.95, 0.0, 0, 0), (1.0, 0, 1.0, 0.0, 0, 0), (0.8, 3, 1.0, 0.0, 1.0, 0.75), (0, 0, 1.0, 0.0, 2.5, 0)])
def test_cuda_restarted_sampler_draws_as_a_new_one(cuda_sampling, policy):
    native, buffer = cuda_sampling
    logits = np.random.default_rng(3).normal(size=(4, 2053)).astype(np.float32)
    words = bf16_words(logits)

    def answer(sampler, address):
        history, out = [5, 9], []
        for step in range(12):
            if step % 3 == 2:
                tokens, _ = sampler.verify(address, 2053, [int(logits[0].argmax()), 7, 11], history, -1, 0)
            else:
                tokens = [sampler.sample(address, 2053, history, -1, 0)]
            history += tokens
            out += tokens
        return out
    with buffer(words.nbytes, device=0) as data:
        data.upload(words)
        used = native.NativeSampler(0, 2053, *policy, 1)
        answer(used, data.address)
        for seed in (2, 3):
            used.restart(seed)
            assert answer(used, data.address) == answer(native.NativeSampler(0, 2053, *policy, seed), data.address)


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
@pytest.mark.parametrize(("temperature", "top_k"), [(0, 0), (1, 1), (.01, 0)])      # the last draws from all tokens, with one likely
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


def test_more_requests_than_one_native_call_takes_are_drawn_in_groups_and_stay_in_order(monkeypatch):
    calls = []

    class Native:
        sampled_requests = 8

        def __init__(self, *args):
            pass

        @staticmethod
        def sample_many(samplers, scores, vocabulary, histories, windows, stream):
            calls.append(len(samplers))
            assert len(samplers) == len(scores) == len(histories) == len(windows) <= Native.sampled_requests
            return [history[0] for history in histories]

    class Storage:
        def __init__(self, device, words):
            self.address, self.words = 1000, words

    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(ScoreStorage=Storage, NativeSampler=Native), raising=False)
    policy = SimpleNamespace(seed=1, temperature=1., top_k=0, top_p=1., min_p=0., presence_penalty=0., frequency_penalty=0.,
                             repeat_penalty=1., repeat_last_n=-1)
    samplers = [NativeGenerationSampler(policy, False) for _ in range(20)]
    scores = NativeScorePool(0, 7, 4).allocate(20)
    assert samplers[0].batch_sample(samplers, scores, [array("i", [i]) for i in range(20)]) == list(range(20))
    assert calls == [8, 8, 4]
