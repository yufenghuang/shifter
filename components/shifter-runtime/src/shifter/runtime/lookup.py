"""Prompt lookup: when the text repeats an earlier passage of the conversation, propose what followed it there.

It needs no model and knows none. The scheduler asks for a copy before a round of a request; the target verifies it like any
other proposal, and a round without a sound copy goes to the drafter, or is an ordinary step. What the target can verify, and what
a round of so many rows costs, comes from the prepared execution (`shifter.recipes.contracts.ExternalVerification`). The longer the
match, the better a copy holds; how well it does in this very text is counted for each range of match lengths.
"""
from __future__ import annotations

import numpy as np

from shifter.recipes.proposals import likeliest

LEAST = 3                       # shortest match that is followed: a shorter one is right less than half the time
DIRECT = 32                     # from this length on, or after a copy that held, no draft is made to confirm it
AGREE = 2                       # else the drafter's first guesses must say the same
LONGEST = 64                    # longer matches count the same
CANDIDATES = 16                 # latest occurrences compared
WINDOW = 1 << 16                # latest tokens searched
BUCKETS = (3, 4, 5, 6, 8, 12, 16, 24, 32)
FIRST = (0.51, 0.63, 0.68, 0.76, 0.80, 0.86, 0.91, 0.94, 0.96)      # chance of a copy's first token before this text has said anything ...
LATER = (0.82, 0.87, 0.90, 0.91, 0.92, 0.94, 0.96, 0.97, 0.97)      # ... and of each further one
WEIGHT, DECAY = 12.0, 0.97                  # observations a prior is worth; how fast old ones fade
DRAFTED = 3.0                               # tokens of a drafted round before this text has shown any


class PromptLookup:
    """The copies of one request. `depth` is the drafter's, 0 without one."""

    def __init__(self, external, depth=0):
        self.external, self.depth = external, depth
        self._tokens, self._known = np.empty(0, np.int32), 0
        self._first = [[p * WEIGHT, WEIGHT] for p in FIRST]
        self._later = [[p * WEIGHT, WEIGHT] for p in LATER]
        # Tokens and time of the rounds that a copy must beat.
        tokens, time = (min(DRAFTED, depth + 1.0), external.cost(depth + 1) + external.draft_ms) if depth else (1.0, external.cost(1))
        self._usual = [4 * tokens, 4 * time]
        self._copy, self._bucket = (), 0
        self._held = False                              # the last round was a copy, and all of it was right
        self.direct = False                             # this copy needs no confirmation
        self.rounds = self.proposed = self.accepted = self.longest = self.drafts_avoided = 0

    def _follow(self, prompt, output):
        """Keep the text as one array; both parts only ever grow."""
        size = len(prompt) + len(output)
        if size > len(self._tokens):
            grown = np.empty(max(1024, size * 3 // 2), np.int32)
            grown[:self._known] = self._tokens[:self._known]
            self._tokens = grown
        if not self._known:
            self._tokens[:len(prompt)] = prompt
            self._known = len(prompt)
        self._tokens[self._known:size] = output[self._known - len(prompt):]
        self._known = size
        return self._tokens[max(0, size - WINDOW):size]

    @staticmethod
    def _match(text):
        """(length of the longest earlier match of the text's end, the index after it)."""
        if len(text) <= LEAST:
            return 0, 0
        found = np.flatnonzero(text[LEAST - 1:-1] == text[-1]) + LEAST - 1
        for back in range(1, LEAST):
            if not found.size:
                return 0, 0
            found = found[text[found - back] == text[-1 - back]]
        best, after = 0, 0
        for end in found[-CANDIDATES:][::-1].tolist():
            length, most = LEAST, min(LONGEST, end + 1)
            while length < most and text[end - length] == text[-1 - length]:
                length += 1
            if length > best:
                best, after = length, end + 1
        return best, after

    def propose(self, prompt, output, count, greedy=True):
        """Up to `count` tokens to verify instead of a draft or a step, or none. The text ends with the pending token."""
        self._copy = ()
        widths = [rows for rows in self.external.rows(greedy) if 2 <= rows <= count + 1]
        if not widths:
            return ()
        text = self._follow(prompt, output)
        length, after = self._match(text)
        if not length:
            return ()
        # A copy that reaches the end of the text goes on with itself: the text is periodic.
        period = len(text) - after
        self._copy = tuple(int(text[after + k % period]) for k in range(widths[-1] - 1))
        self.direct = not self.depth or self._held or length >= DIRECT
        self._bucket = max(i for i, least in enumerate(BUCKETS) if length >= least)
        first, later = (cell[self._bucket][0] / cell[self._bucket][1] for cell in (self._first, self._later))
        # Expected tokens less what the usual rounds would commit in the same time.
        rate = self._usual[0] / self._usual[1]
        reach, expected, best, chosen, verified = first, 1.0, 0.0, 0, 1
        for rows in widths:
            while verified < rows:
                expected, reach, verified = expected + reach, reach * later, verified + 1
            gain = expected - rate * (self.external.cost(rows) + (0 if self.direct else self.external.draft_ms))
            if gain > best:
                best, chosen = gain, rows
        return self._copy[:max(0, chosen - 1)]

    @staticmethod
    def confirmed(copied, drafted):
        """Whether the drafter begins as the copy does."""
        return bool(drafted) and tuple(copied[:AGREE]) == tuple(likeliest(drafted)[:AGREE])[:len(copied)]

    def settle(self, tokens, copied=0, rows=1):
        """The round committed `tokens`, after verifying `rows` rows: those of a copy of `copied` tokens, or of anything else."""
        for k, (guess, token) in enumerate(zip(self._copy, tokens)):
            cell = (self._later if k else self._first)[self._bucket]
            cell[0], cell[1] = cell[0] * DECAY + (guess == token), cell[1] * DECAY + 1
            if guess != token:
                break
        self._held = False
        if copied:
            matched = next((k for k, (a, b) in enumerate(zip(self._copy, tokens)) if a != b), min(len(self._copy), len(tokens)))
            self.rounds += 1
            self.proposed += copied
            self.longest = max(self.longest, copied)
            self.accepted += min(matched, copied)
            self.drafts_avoided += bool(self.depth and self.direct)
            self._held = matched >= copied
        elif tokens:
            spent = self.external.cost(rows) + (self.external.draft_ms if self.depth else 0)
            self._usual = [self._usual[0] * 0.9 + len(tokens), self._usual[1] * 0.9 + spent]
        self._copy = ()

    def record(self):
        return {"rounds": self.rounds, "proposed_tokens": self.proposed, "accepted_tokens": self.accepted,
                "longest_proposal": self.longest, "drafts_avoided": self.drafts_avoided}
