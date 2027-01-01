"""What speculation draws is what ordinary decode draws: same scores and same seed, whatever a drafter proposes."""
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.processing.sampling import GenerationSampler

VOCABULARY, TOKENS = 24, 200
NEUTRAL = dict(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_last_n=-1, repeat_penalty=1.0,
               presence_penalty=0.0, frequency_penalty=0.0, seed=5)
CASES = {
    "temperature": {}, "top_k": {"top_k": 5}, "top_p": {"top_p": 0.7}, "min_p": {"min_p": 0.1}, "greedy": {"temperature": 0.0},
    "penalties": {"presence_penalty": 0.8, "frequency_penalty": 0.4},
    "short repeat window": {"repeat_penalty": 1.3, "repeat_last_n": 6},
}


def scores(history):
    """A target whose scores depend on the last three tokens."""
    seed = int(np.dot(history[-3:], (1, 31, 961)[:len(history[-3:])]))
    return np.random.default_rng(seed).normal(scale=1.5, size=VOCABULARY).astype(np.float32)


def ordinary(settings):
    sampler, history = GenerationSampler(SimpleNamespace(**settings)), [1, 2, 3]
    while len(history) < TOKENS:
        history.append(sampler.sample(scores(history), history))
    return history


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("skill", [0.0, 0.6, 1.0])
def test_speculation_draws_the_tokens_of_ordinary_decode(case, skill):
    settings = {**NEUTRAL, **CASES[case]}
    truth, drafter = ordinary(settings), np.random.default_rng(11)
    sampler, history, accepted = GenerationSampler(SimpleNamespace(**settings)), [1, 2, 3], 0
    while len(history) < TOKENS:
        width = int(drafter.integers(0, 8))             # the drafter guesses the true token with probability `skill`
        proposals = [truth[i] if i < TOKENS and drafter.random() < skill else int(drafter.integers(VOCABULARY))
                     for i in range(len(history), len(history) + width)]
        rows = [scores([*history, *proposals[:i]]) for i in range(width + 1)]
        committed, count = sampler.verify(rows, history, proposals)
        assert committed[:count] == proposals[:count] and len(committed) == count + 1
        history, accepted = [*history, *committed], accepted + count
    assert history[:TOKENS] == truth
    assert accepted or not skill
