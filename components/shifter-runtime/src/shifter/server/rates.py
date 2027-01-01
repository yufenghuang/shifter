"""Rates of the server and of a request, from two snapshots of the scheduler (`ServingSnapshot`). Numbers only: `live.py` words them.

A rate of the server is work divided by the time that passed. An active rate is work divided by the seconds in which that phase worked."""

QUALIFYING = .5         # active seconds of a phase before a sample can be a peak, or a rate of one request is shown
PHASES = ("prefill", "decode")


def ratio(work, seconds):
    return work / seconds if seconds > 0 else None


class Meter:
    def __init__(self, first, interval):
        self.first = self.last = first
        self.interval = interval
        self.peaks = {}
        self._seen = {}         # request number: (output tokens, time) at the last refresh

    def sample(self, now):
        """The rates since the last sample. A whole interval can set a peak; a shorter one, as at the end, cannot."""
        before, self.last = self.last, now
        elapsed = now.at - before.at
        result = {"window": elapsed, "requests": []}
        for phase in PHASES:
            work = getattr(now, phase) - getattr(before, phase)
            seconds = getattr(now, phase + "_seconds") - getattr(before, phase + "_seconds")
            result[phase] = {"work": work, "rate": ratio(work, elapsed), "active": ratio(work, seconds), "seconds": seconds}
            if work and seconds >= QUALIFYING and elapsed >= self.interval:
                self.peaks[phase] = max(self.peaks.get(phase, 0), work / seconds)
        for name in ("proposed", "accepted", "rounds", "verified", "reused"):
            result[name] = getattr(now, name) - getattr(before, name)
        seen = {}
        for request in now.requests:
            count, at = self._seen.get(request.number, (1, request.first_at))       # the first token is not one of its decoding
            seconds = now.at - at if at is not None else 0
            tokens = request.output - count
            result["requests"].append((request, tokens / seconds if tokens >= 2 and seconds >= QUALIFYING else None))
            if at is not None:
                seen[request.number] = (request.output, now.at)
        self._seen = seen
        return result

    def averages(self, now):
        """Of the active seconds since the start."""
        return {phase: ratio(getattr(now, phase) - getattr(self.first, phase),
                             getattr(now, phase + "_seconds") - getattr(self.first, phase + "_seconds")) for phase in PHASES}

    def drafts(self, now):
        """(accepted share of the proposed tokens, tokens a round) since the start; None without drafts."""
        since = {name: getattr(now, name) - getattr(self.first, name) for name in ("proposed", "accepted", "rounds", "verified")}
        return ratio(since["accepted"], since["proposed"]), ratio(since["verified"], since["rounds"])
