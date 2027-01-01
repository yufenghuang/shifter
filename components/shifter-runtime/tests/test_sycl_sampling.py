"""The host side of the Intel card's sampling candidates (sycl_sampling.py), against a device that runs its kernels in NumPy."""
import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.processing.sampling import GenerationSampler
from shifter.recipes.contracts import SpeculativeProposal
from shifter.recipes.proposals import Window
from shifter.recipes.shifter.qwen4_moe import sycl_sampling as sampling

VOCAB = 300
TREE = Window((9, 4, 4, 7, 4, 9), (-1, 0, 1, 2, 0, 4))


class Device:
    """The kernels as sample_rows.cpp states them: every row's scores less the penalties of the counts and of the rows it has seen."""

    def __init__(self):
        self.names, self.order = [], []

    def d2_kernel(self, name, entry):
        self.names.append(name)
        return len(self.names) - 1

    def create_rows(self, count):
        return np.zeros(count, np.float32)

    def create_host_rows(self, size):
        return np.zeros(size // 4, np.float32)

    def write_bytes(self, rows, offset, values):
        rows[offset // 4:offset // 4 + len(values)] = values

    write_host_rows = write_bytes

    def read_host_rows(self, rows, offset, size):
        return rows[offset // 4:(offset + size) // 4].copy()

    def d2_run(self, buffers, steps, first_set):
        for step in steps.view(np.uint32).reshape(-1, 21):
            name, k = self.names[step[0]], step[4] >> 8
            _, _, ctl, counts, _, _, _, logits = buffers[8 * k:8 * k + 8]
            words, table = ctl.view(np.uint32), counts.view(np.uint32)
            self.order.append((name, int(k), int(step[4] & 1)))
            if name == "d2_sample_counts":
                np.add.at(table, words[sampling.CTL_DELTA_IDS // 4:][:words[3]], 1)
            elif name == "d2_sample_partial":
                assert step[1] == words[2] and step[5] == VOCAB
                for row in range(words[2]):
                    seen = table.copy()
                    for j in range(words[2]):
                        if words[sampling.CTL_MASKS // 4 + row] >> j & 1:
                            seen[words[sampling.CTL_WINDOW // 4 + j]] += 1
                    x = logits[step[6] + row] - ctl[1] * seen - ctl[0] * (seen > 0)
                    best = np.lexsort((np.arange(VOCAB), -x))[:sampling.WIDTH]
                    ctl[sampling.CTL_VALUES // 4 + row * sampling.WIDTH:][:sampling.WIDTH] = x[best]
                    words[sampling.CTL_IDS // 4 + row * sampling.WIDTH:][:sampling.WIDTH] = best


def program():
    from types import SimpleNamespace
    return SimpleNamespace(weights=SimpleNamespace(device=Device()), config={"vocab_size": VOCAB})


def policy(**settings):
    return resolve_generation({"max_tokens": 8, "temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 5, "presence_penalty": 0.6, "repeat_last_n": -1,
                               "frequency_penalty": 0.3, **settings}, {}, set(), 100)


def test_a_row_has_seen_its_ancestors_and_itself():
    assert sampling.seen_masks([1, 2, 3]) == [1, 3, 7]
    assert sampling.seen_masks(TREE.tokens, TREE.tree) == [1, 3, 7, 15, 17, 49]


def test_windows_of_several_sequences_draw_as_from_whole_rows():
    """Lines and trees, over rounds in which the counts follow the history by a few tokens or are built anew."""
    target, rng = program(), np.random.default_rng(2)
    samplers = [sampling.DeviceSampler(target) for _ in range(3)]
    texts = [[int(t) for t in rng.integers(0, 12, 40)] for _ in samplers]
    for round_ in range(6):
        windows = [(TREE.tokens, TREE.tree), ((3, 3, 5, 3), ()), ((8,), ())]
        plans = [sampler.plan(text, window, 0.6, 0.3, tree) for sampler, text, (window, tree) in zip(samplers, texts, windows)]
        logits = rng.normal(0, 1, (11, VOCAB)).astype(np.float32)
        logits[:, :12] += 3
        batch = sampling.BatchPlan(plans)
        batch.record(logits)
        first = 0
        for text, (window, tree), found in zip(texts, windows, batch.read()):
            proposal = SpeculativeProposal(tuple(window[1:]), state=None, tree=tree)
            follow = {"follow": proposal.follow} if tree else {}
            rows = logits[first:first + len(window)]
            first += len(window)
            settings = policy(seed=round_)
            assert GenerationSampler(settings).device_candidates(sampling.WIDTH)
            expected = GenerationSampler(settings).verify(rows, [*text, window[0]], list(window[1:]), **follow)
            assert GenerationSampler(settings).verify(found, [*text, window[0]], list(window[1:]), **follow) == expected
            text += [window[0]] * (1 + 40 * (round_ == 3))          # more than the device adds in a round
    assert [name for name, _, _ in target.weights.device.order[:6]] == ["d2_sample_partial"] * 3 + ["d2_sample_merge"] * 3
    assert [last for *_, last in target.weights.device.order[:6]] == [0, 0, 1, 0, 0, 1]      # sequences side by side, stages in turn


def test_a_window_wider_than_the_kernels_is_an_error():
    with pytest.raises(ValueError, match="32 rows"):
        sampling.DeviceSampler(program()).plan([], [1] * 33, 0, 0)
