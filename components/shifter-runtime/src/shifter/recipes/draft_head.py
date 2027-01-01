"""The draft head that every drafter and every backend shares (design.md 6.5): which rows of the target's output head a draft scores, how a
2-bit proxy screens them, and which are scored again with the packed weights. A method takes the candidates and chooses.

1. Base vocabulary: the model's frequency list up to `tokens` rows, its control tokens included.
2. Context rows: the `context` newest distinct tokens of the sequence's own text that the base lacks (ProposalTail).
3. Screen: every row by its proxy (proxy_rows) against the hidden row in INT8 with one scale (quantize_hidden), in the basis the head is stored
   in. What a method adds to a row's score (penalties) is added here already.
4. Refinement: the `candidates` best rows of all, with the original packed weights.
5. Proposal: the method's own. MTP takes the best row and its share; DFlash2 runs its selector over the best 16.

Equal scores go to the lower token ID, everywhere. The verifier never uses this head: it scores the whole vocabulary. The NumPy functions below
define the arithmetic; the kernels are checked against them.
"""
from dataclasses import dataclass
from itertools import chain

import numpy as np

UNUSED = 0xffffffff         # the token of a row that stands for none


@dataclass(frozen=True)
class DraftHead:
    """The plan of a draft head. `tokens` 0 scores the whole vocabulary (a control for measurements), without context rows. A model's own class
    names its default (Qwen4: 65,536)."""

    tokens: int
    context: int = 1024
    candidates: int = 32

    def __post_init__(self):
        if min(self.tokens, self.context) < 0 or self.candidates < 1:
            raise ValueError("a draft head needs row counts of zero or more and at least one candidate")

    @classmethod
    def resolve(cls, tokens=None, vocabulary=None):
        """The model's default, or `tokens` base rows; never more than the vocabulary has."""
        tokens = cls.tokens if tokens is None else int(tokens)
        if vocabulary is not None and tokens >= vocabulary:
            tokens = 0
        return cls(tokens, cls.context if tokens else 0)

    @property
    def rows(self):
        return self.tokens + self.context


def describe(plan, bits):
    """What a bound draft head reports; `bits` of the packed output head that refines."""
    if not plan.tokens:
        return {"head": "all tokens"}
    return {"head": f"{plan.tokens:,} frequent and up to {plan.context:,} context tokens", "head_tokens": plan.tokens, "context_tokens": plan.context,
            "screen": "2-bit proxy, INT8 activations", "refinement": f"best {plan.candidates}, SQ{bits} weights", "candidates": plan.candidates}


def hold_control_tokens(ids, vocabulary, control):
    """The base vocabulary `ids`, most frequent first, with the model's control tokens: those it lacks take the places of its rarest tokens."""
    ids = np.array(ids)
    held = set(ids.tolist())
    missing = [token for token in control if token < vocabulary and token not in held]
    if missing:
        fixed, at = set(control), len(ids) - 1
        for token in reversed(missing):
            while at >= 0 and int(ids[at]) in fixed:
                at -= 1
            if at < 0:
                raise ValueError("the base vocabulary has no room for the control tokens")
            ids[at] = token
            at -= 1
    return ids


def proxy_rows(weights):
    """Rows of integer head weights as four levels: codes 0 to 3 standing for (2 code - 3) / 2 steps, and the step of each row.

    The levels are cut at the row's root mean square. The step is that times sqrt(|w|^2 / <w, proxy>): half of what least squares takes off the
    scores of the rows near the best, which would otherwise look closer to the others than they are."""
    weights = np.asarray(weights, np.float32)
    square = (weights * weights).sum(-1)
    step = np.sqrt(square / weights.shape[-1])
    codes = np.clip(np.floor(weights / np.where(step > 0, step, 1)[..., None]) + 2, 0, 3).astype(np.uint8)
    product = (weights * (codes - 1.5)).sum(-1) * step
    return codes, step * np.sqrt(np.divide(square, product, out=np.ones_like(square), where=product > 0))


def quantize_hidden(hidden):
    """Hidden rows in the head's basis as INT8 with one scale a row."""
    hidden = np.asarray(hidden, np.float32)
    scale = np.abs(hidden).max(-1, keepdims=True) / 127
    scale = np.where(scale > 0, scale, 1)
    return np.clip(np.rint(hidden / scale), -127, 127).astype(np.int8), scale[..., 0]


def screen(hidden, codes, steps, gains):
    """The approximate scores of proxy rows for hidden rows in the head's basis."""
    rows, scale = quantize_hidden(hidden)
    return (rows.astype(np.int32) @ (2 * codes.astype(np.int32) - 3).T) * (np.asarray(steps * gains, np.float32) / 2) * scale[..., None]


def best_first(scores, ids):
    """The order of candidates: the higher score, then the lower token ID."""
    return np.lexsort((ids, -np.asarray(scores)))


@dataclass(frozen=True)
class Selection:
    """What a head hands to the method for one hidden row: tokens with their exact scores, best first."""

    ids: np.ndarray             # none when every row is masked
    scores: np.ndarray
    share: float                # softmax share of the first: the screened scores of all rows, with the refined rows' exact ones in their place

    @property
    def token(self):
        """The proposal of a method that takes the best row; token 0 when every row is masked."""
        return int(self.ids[0]) if self.ids.size else 0


def select(approximate, ids, exact, count=DraftHead.candidates):
    """The candidates of one hidden row, the definition that every backend's kernels are checked against.

    `approximate` and `ids`: score and token of every row. A row with a negative or UNUSED token or the score -inf is masked. What a method adds to
    a row's score is in `approximate` and in what `exact(rows)` returns. Nothing depends on the order of the rows."""
    approximate, ids = np.asarray(approximate, np.float32).copy(), np.asarray(ids).astype(np.int64)
    approximate[(ids < 0) | (ids == UNUSED)] = -np.inf
    rows = best_first(approximate, ids)[:count]
    rows = rows[approximate[rows] > -np.inf]
    scores = np.asarray(exact(rows), np.float32) if rows.size else np.empty(0, np.float32)
    order = best_first(scores, ids[rows])
    if not rows.size or scores[order[0]] == -np.inf:
        return Selection(np.empty(0, np.int64), np.empty(0, np.float32), 1.0)
    rest = np.ones(len(ids), bool)
    rest[rows] = False
    peak = scores[order[0]]
    with np.errstate(over="ignore"):
        total = np.exp(approximate[rest] - peak).sum(dtype=np.float64) + np.exp(scores - peak).sum(dtype=np.float64)
    return Selection(ids[rows][order], scores[order], float(1 / total))


def propose(hidden, ids, weights, gains, count=DraftHead.candidates, bias=None):
    """The whole head for hidden rows in its basis over integer rows `weights` with their `gains`: a Selection each. `bias`: what a method adds to
    the score of each row."""
    codes, steps = proxy_rows(weights)
    bias = np.zeros(len(ids), np.float32) if bias is None else np.asarray(bias, np.float32)
    hidden = np.atleast_2d(np.asarray(hidden, np.float32))
    return [select(row + bias, ids, lambda rows: (np.asarray(weights[rows], np.float32) @ x) * gains[rows] + bias[rows], count)
            for x, row in zip(hidden, screen(hidden, codes, steps, gains))]


class ProposalTail:
    """A sequence's context rows: the `rows` newest distinct tokens of its text (prompt and output) that the base vocabulary lacks, so a draft can
    propose them again (names, identifiers, number pieces). A token that appears again counts as new; when no place is free the one that was
    last seen longest ago leaves. `reset` clears it for the slot's next request, `undo` takes a refresh back; a refresh at an unchanged text does so
    itself, because the pending token of the one before was given up. The first look at a text reads at most its last `reach` tokens."""

    def __init__(self, static, rows=DraftHead.context, reach=32768):
        self.static, self.rows, self.reach = static, rows, reach
        self.table = np.full(rows, UNUSED, np.uint32)
        self.reset()

    def reset(self):
        self.table[:] = UNUSED
        self.place_of = {}          # token to place, the one seen longest ago first
        self.seen = 0
        self.before = None
        self.dirty = True

    def undo(self):
        """As it was in front of the last refresh; the table goes to the card again."""
        self.table[:], self.place_of, self.seen = self.before
        self.before = None
        self.dirty = True

    def refresh(self, history, pending):
        """Take in the tokens since the last call; returns True when the table changed."""
        known, limit = len(history), len(self.static)
        if self.before is not None and known == self.seen:
            self.undo()
        before = self.table.copy(), self.place_of.copy(), self.seen
        if self.seen > known:       # another text, or one that was cut
            self.reset()
        newest = {}                 # distinct tokens, newest first
        for token in chain((pending,), (history[i] for i in range(known - 1, max(self.seen, known - self.reach) - 1, -1))):
            if 0 <= token < limit and not self.static[token]:
                newest.setdefault(int(token))
                if len(newest) == self.rows:
                    break
        self.seen = known
        for token in reversed(newest):
            place = self.place_of.pop(token, None)
            if place is None:
                if len(self.place_of) < self.rows:
                    place = len(self.place_of)
                else:
                    place = self.place_of.pop(next(iter(self.place_of)))
                self.table[place] = token
                self.dirty = True
            self.place_of[token] = place
        self.before = before
        changed, self.dirty = self.dirty, False
        return changed
