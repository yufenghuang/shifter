"""An optional record of what the scheduler executed: every step, and every commit with its exact tokens.

``SHIFTER_ROUND_LOG=FILE`` turns it on. Times are `time.monotonic`, so a client on the same machine can place its own measurements on the
same axis. The worker only appends to a list; the file is written when it has nothing to do, and at the end. Lines, as JSON arrays:

    ["step", start, end, operation, running, ready, waiting, selected, tokens]      requests in slots, those able to decode, those queued,
                                                                                    those in this step, and the tokens it was planned for
    ["commit", time, slot, proposed, accepted, committed, tree]                     per request; proposed is null for an ordinary step, tree is
                                                                                    the parent rows of a window with branches, else []

A round without a proposal on a server with a drafter has proposed 0: the policy skipped the draft. Rejected drafts are proposed - accepted. A round
that an engine runs whole (CUDA and HIP, one sequence) reports the path it kept: its trees are in the drafter's own statistics.

The log never disturbs serving: one that cannot be written says so once and records nothing more, and between two writes it keeps at most
MOST_EVENTS (a server that is never idle); how many it left out is written as ["dropped", count].
"""
import json
import logging
import os
import time

MOST_EVENTS = 1 << 20
logger = logging.getLogger(__name__)


class RoundLog:
    def __init__(self, path):
        self.path, self.events, self.dropped, self.failure = path, [], 0, None
        try:
            open(path, "w").close()
        except OSError as error:
            self._disable(error)

    def _disable(self, error):
        self.failure, self.events, self.dropped = error, [], 0
        logger.warning("the round log %s is off, serving goes on: %s: %s", self.path, type(error).__name__, error)

    def _record(self, *event):
        if self.failure is not None:
            return
        if len(self.events) < MOST_EVENTS:
            self.events.append(event)
        else:
            self.dropped += 1

    def step(self, start, operation, running, ready, waiting, selected, tokens):
        self._record("step", start, time.monotonic(), operation, running, ready, waiting, selected, tokens)

    def commit(self, slot, proposed, accepted, committed, tree=()):
        self._record("commit", time.monotonic(), slot, proposed, accepted, committed, tree)

    def flush(self):
        if not self.events:
            return
        events, self.events = self.events, []
        if self.dropped:
            events.append(("dropped", self.dropped))
            self.dropped = 0
        try:
            with open(self.path, "a") as file:
                file.writelines(json.dumps(event) + "\n" for event in events)
        except Exception as error:
            self._disable(error)


def from_environment():
    path = os.environ.get("SHIFTER_ROUND_LOG")
    return RoundLog(path) if path else None
