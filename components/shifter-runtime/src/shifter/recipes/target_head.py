"""The screened output head that greedy verification shares on every backend: the best token of a hidden row, without the packed head's score of
every row. It is a capability of the engine, not of a model; draft_head.py is its counterpart for drafters, which score a part of the vocabulary.

1. Fit, once at load: the sign of every weight, and for every SPAN columns one step, the root mean square of the weights it covers.
2. Screen: the whole vocabulary by the copy against the hidden row in INT8 with one scale (draft_head.quantize_hidden), in the basis the head is
   stored in.
3. Refinement: every row within `margin` logits of the best approximate score of any hidden row of the pass, again with the packed weights and the
   arithmetic of the full head. The verifier takes the best of these.

The packed head stays: it refines, and it scores every row wherever the copy does not serve (sampling, penalties, scores that a caller reads, wider
passes) or was not made (`refusal`). The copy only saves time. So it is made last, from memory that nothing else asked for, and counts as weights.

The NumPy functions define the arithmetic. A backend may list more rows than they do, never fewer: CUDA finds the best score in bins of 1/8 logit.
"""
from dataclasses import dataclass

import numpy as np

from .draft_head import quantize_hidden

SPAN = 128          # columns that share a step
OFF, ON, AUDIT = 0, 1, 2        # `screened_head`: the packed head alone; screened; screened, and the packed head checks every pass


@dataclass(frozen=True)
class TargetHead:
    """The plan of a screened head. On six prompts margin 4 missed the exact best row 14 times in 3,902 and margin 5 five times in 3,906; 8 missed
    none of 4,064, and 10 none of 29,192 on 24 prompts (two checkpoints)."""

    margin: float = 10.0
    rows: int = 8               # hidden rows of one pass

    def __post_init__(self):
        if not self.margin > 0 or self.rows < 1:
            raise ValueError("a screened head needs a positive margin and at least one hidden row")


def copy_bytes(rows, columns):
    """The copy: a bit for every weight and an FP16 step for every span."""
    return rows * (columns // 8 + columns // SPAN * 2)


def refusal(setting, *, verifies, whole, on_card, experts_on_card, kernel, room, needed, bits=0, bytes=0):
    """Why the packed head scores every row, or None where the copy is made. The conditions are the same on every backend, and the arguments are the
    record that each engine keeps of them (`screened_head_state`; native/host/screened_head.h). `kernel`: the backend's kernels take the head's
    format and shape. `needed`: the copy with what has to stay free beside it."""
    if setting == OFF:
        return "switched off"
    if not verifies:
        return "no windows are verified"
    if not whole:
        return "the output head is divided among cards"
    if not on_card:
        return "the output head is not in device memory"
    if not experts_on_card:
        return "experts in RAM need the memory"
    if not kernel:
        return "no screening kernel for this head's format or shape"
    if needed > room:
        return "no memory is left for the copy"
    return None


def describe(state, plan=TargetHead()):
    """What a bound verifier reports about its output head, from the engine's record."""
    packed = f"SQ{state['bits']} weights" if state["bits"] else "packed weights"
    reason = refusal(**state)
    if reason or not state["bytes"]:
        return {"head": f"every row, {packed}", "not screened": reason or "the copy was not made"}
    return {"head": "greedy rows screened", "screen": "1-bit copy, INT8 activations", "refinement": f"rows within {plan.margin:g} logits, {packed}",
            "up to rows": plan.rows, "copy bytes": state["bytes"]}


def fit(weights):
    """Signs (1 or -1) and the step of every span of head weights [rows][columns]."""
    weights = np.asarray(weights, np.float32)
    spans = weights.reshape(len(weights), -1, SPAN)
    return np.where(weights >= 0, 1, -1).astype(np.int8), np.sqrt((spans * spans).mean(-1))


def screen(hidden, signs, steps):
    """The approximate scores [hidden rows][rows] of hidden rows in the head's basis."""
    codes, scale = quantize_hidden(np.atleast_2d(hidden))
    products = codes.reshape(len(codes), 1, -1, SPAN).astype(np.int32) * signs.reshape(1, len(signs), -1, SPAN)
    return (products.sum(-1) * steps[None]).sum(-1) * scale[:, None]


def shortlist(approximate, margin=TargetHead.margin):
    """The rows that a pass scores again: near the best of any hidden row. A score that is not a number counts as near."""
    approximate = np.atleast_2d(approximate)
    best = np.fmax.reduce(approximate, axis=1, keepdims=True)
    return np.flatnonzero((~(approximate < best - margin)).any(0))


def best_tokens(hidden, weights, margin=TargetHead.margin):
    """The whole head: the best token of every hidden row, equal scores to the lower one."""
    hidden, weights = np.atleast_2d(np.asarray(hidden, np.float32)), np.asarray(weights, np.float32)
    rows = shortlist(screen(hidden, *fit(weights)), margin)
    return rows[np.argmax(hidden @ weights[rows].T, axis=1)]
