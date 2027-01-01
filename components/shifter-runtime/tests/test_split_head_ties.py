"""A split LM head where scores nearly tie: D020, rule 2, for any number of participants and any rows.

Found on four RTX 3060: a whole head on a CUDA stage rounds to BF16 and gives a tie to the lower id, while a split compares
FP32 scores. The answers part there. What must hold is that no split changes the choice of another split, and that a choice
is never farther from the best rounded score than rounding explains."""
from random import Random

import numpy as np

from shifter.recipes.head import DistributedHead


def bf16(values):
    bits = np.asarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def crowded(random, rows):
    """Scores with several rivals for the best: some equal in FP32, some only in BF16, some one BF16 step below."""
    top = random.choice((0.75, 10.6875, 16.5, 18.0, -3.0))
    step = float(np.spacing(np.float32(abs(top)))) * 65536
    scores = np.array([top - random.uniform(2, 9) for _ in range(rows)], np.float32)
    for index in random.sample(range(rows), random.randint(2, 6)):
        scores[index] = top + random.choice((0.0, 0.0, 0.3, -0.3, 0.49, -0.49, -1.0)) * step
    return scores


def split(random, rows):
    cuts = sorted(random.choice(range(0, rows + 1, 16)) for _ in range(random.randint(1, 5)))
    return [b - a for a, b in zip([0, *cuts], [*cuts, rows])]


def test_no_split_changes_the_choice_and_rounding_explains_the_rest():
    random, rows, parted = Random(4), 256, 0
    for _ in range(400):
        scores = crowded(random, rows)
        def scorer(hidden, first, stop):
            return scores[None, first:stop]
        def native(hidden, first, stop):            # a participant that reduces on its own card
            best = int(scores[first:stop].argmax())
            return float(scores[first + best]), first + best
        rounded, choices = bf16(scores), set()
        for _ in range(4):
            counts = split(random, rows)
            head = DistributedHead(counts, [scorer] * len(counts), [random.choice((None, native)) for _ in counts])
            choices.add(head.winner(None))
            head.close()
        assert choices == {int(scores.argmax())}
        (choice,), whole = choices, int(rounded.argmax())
        assert rounded[choice] == rounded[whole]    # rounding keeps the order, so another choice needs a tie
        parted += choice != whole
    assert parted > 40                              # the scores do reach the case
