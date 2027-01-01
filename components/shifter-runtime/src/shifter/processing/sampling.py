"""Resolved generation sampling independent of request orchestration."""

from __future__ import annotations

import numpy as np


class CandidateScores:
    """The best scores of every verification row, chosen on the device: `values` float32 [rows][k] (after the sequence's
    presence and frequency penalties, before the temperature), best first, with their token ids `ids` [rows][k]. A sampler with
    a top-k of at most k draws exactly as it would from the full row."""

    def __init__(self, values, ids):
        self.values = values
        self.ids = ids

    def __len__(self):
        return len(self.values)

    @property
    def width(self):
        return self.values.shape[1]


def verify_along(verify, history, proposals, follow, first=None):
    """A window that is a draft tree, for a sampler that verifies lines: its leading chain, and from a drawn token that another branch holds, the chain there.
    ``verify(row, history, chain)`` draws behind ``row`` and on along ``chain``; ``first``: what it gave for the whole window taken as a line, whose rows
    behind the leading chain do not count."""
    committed, accepted, row = [], 0, 0
    while row is not None:
        end = row
        while end < len(proposals) and follow(end, proposals[end]) == end + 1:
            end += 1
        tokens, held = first or verify(row, [*history, *committed] if committed else history, list(proposals[row:end]))
        if held > end - row:
            held = end - row
            tokens = tokens[:held + 1]
        first = None
        committed += [int(token) for token in tokens]
        row = follow(row + held, committed[-1])
        accepted += held + (row is not None)
    return committed, accepted


class GenerationSampler:
    """Apply a resolved generation policy to CPU scores."""

    def __init__(self, policy):
        self.policy = policy
        self._numpy_rng = None

    @classmethod
    def for_execution(cls, policy, execution):
        factory = getattr(execution, "create_sampler", None)
        if callable(factory):
            sampler = factory(policy)
            if sampler is not None:
                return sampler
        return cls(policy)

    def sample(self, scores, history):
        if isinstance(scores, CandidateScores):
            return self._sample_candidates(scores.values[0], scores.ids[0])
        return self._sample_numpy(scores, history)

    uses_packed_history = False

    @property
    def greedy(self):
        return self.policy.temperature < 1e-5

    @property
    def can_reuse_argmax(self):
        """Whether an existing completed argmax already satisfies this policy."""
        p = self.policy
        return p.temperature == 0 and (p.repeat_last_n == 0 or (
            p.repeat_penalty == 1 and p.frequency_penalty == 0
            and p.presence_penalty == 0))

    def prepare_speculation(self, depth, vocabulary):
        pass

    def sample_draft(self, scores, slot):
        return int(np.argmax(np.asarray(scores))), None

    def draft_probabilities(self, count):
        return None

    def verify(self, scores, history, proposals, draft_probabilities=None, follow=None):
        """Draw behind the pending token, and on behind every drawn token that was proposed: (tokens, how many of them were proposed).
        ``follow(row, token)``: the window's row that holds ``token`` behind ``row``, or None; without it the proposals are a line."""
        if follow is None:
            follow = lambda row, token: row + 1 if row < len(proposals) and proposals[row] == token else None
        committed = []
        accepted = index = 0
        candidates = isinstance(scores, CandidateScores)
        while index is not None:
            if candidates:
                token = self._sample_candidates(scores.values[index], scores.ids[index])
            else:
                token = self._sample_numpy(
                    np.asarray(scores[index]), [*history, *committed]
                )
            committed.append(token)
            index = follow(index, token)
            accepted += index is not None
        return committed, accepted

    def device_candidates(self, width):
        """Whether this policy can draw from the `width` best penalized scores of a row (the device's candidate rows):
        sampled, a top-k of at most `width`, and only the penalties the device applies (presence and frequency over the whole
        history)."""
        p = self.policy
        return (type(self) is GenerationSampler and p.temperature > 1e-5 and 0 < p.top_k <= width and p.repeat_penalty == 1
                and (p.repeat_last_n == -1 or (p.presence_penalty == 0 and p.frequency_penalty == 0)))

    @staticmethod
    def sample_batch(samplers, scores, histories):
        """One token for each request from its row of scores, drawn together; None when the backend draws them one by one."""
        backend = getattr(samplers[0], "batch_sample", None) if samplers else None
        return None if backend is None else backend(samplers, scores, histories)

    @staticmethod
    def verify_batch(samplers, verifications, histories, proposals):
        """Queue compatible independent CUDA requests; None selects scalar fallback."""
        backend = getattr(samplers[0], "batch_verify", None) if samplers else None
        if backend is not None:
            return backend(samplers, verifications, histories, proposals)
        return None

    def _sample_numpy(self, logits, history):
        policy = self.policy
        scores = np.asarray(logits, dtype=np.float32).copy()
        window = (
            history if policy.repeat_last_n == -1 else
            [] if policy.repeat_last_n == 0 else
            history[-policy.repeat_last_n:]
        )
        if window:
            ids, counts = np.unique(np.asarray(window, dtype=np.int64), return_counts=True)
            if policy.repeat_penalty != 1:
                values = scores[ids]
                scores[ids] = np.where(
                    values < 0,
                    values * policy.repeat_penalty,
                    values / policy.repeat_penalty,
                )
            scores[ids] -= policy.frequency_penalty * counts
            scores[ids] -= policy.presence_penalty
        if policy.temperature == 0:
            return int(np.argmax(scores))
        scores /= policy.temperature
        if policy.top_k and policy.top_k < scores.size:
            ids = np.argpartition(scores, -policy.top_k)[-policy.top_k:]
            ids = ids[np.lexsort((ids, -scores[ids]))]          # best first, as a device gives its candidates: a seed draws the same token from both
            candidate_scores = scores[ids]
        else:
            ids = np.arange(scores.size, dtype=np.int64)
            candidate_scores = scores
        return self._draw(ids, candidate_scores)

    def _sample_candidates(self, values, ids):
        """Draw from the best `top_k` of a device candidate row (penalties already applied, best first)."""
        policy = self.policy
        top = policy.top_k
        return self._draw(ids[:top], np.asarray(values[:top], dtype=np.float32) / np.float32(policy.temperature))

    def _draw(self, ids, candidate_scores):
        """Truncate and draw from temperature-scaled candidate scores (the part of sampling after the top-k)."""
        policy = self.policy
        probabilities = np.exp(candidate_scores - np.max(candidate_scores))
        probabilities /= probabilities.sum()
        if policy.min_p:
            probabilities[probabilities < probabilities.max() * policy.min_p] = 0
            probabilities /= probabilities.sum()
        if policy.top_p < 1:
            order = np.argsort(probabilities)[::-1]
            ordered = probabilities[order]
            cut = np.cumsum(ordered) - ordered >= policy.top_p
            probabilities[order[cut]] = 0
        probabilities /= probabilities.sum()
        if self._numpy_rng is None:
            self._numpy_rng = np.random.default_rng(policy.seed)
        return int(ids[int(self._numpy_rng.choice(probabilities.size, p=probabilities))])


__all__ = ["CandidateScores", "GenerationSampler"]
