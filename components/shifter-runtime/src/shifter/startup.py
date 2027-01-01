"""Numbered progress for the foreground serving startup path."""

from contextlib import contextmanager
from contextvars import ContextVar
import logging
from threading import Event, RLock, Thread
from time import monotonic

logger = logging.getLogger(__name__)
_observer = ContextVar("startup_progress_observer", default=None)
_TERMINAL_REFRESH = .25
_LOG_REFRESH = 10
_SETTLED = 2            # seconds before a rate is worth telling


def _amount(current, total, unit):
    if unit == "bytes":
        scale, suffix = next(
            (scale, suffix) for scale, suffix in
            ((2**30, "GiB"), (2**20, "MiB"), (2**10, "KiB"), (1, "B"))
            if max(current, total or 0, 1) >= scale
        )
        count = f"{current / scale:,.1f}" if scale > 1 else f"{current:,}"
        if total is not None:
            limit = f"{total / scale:,.1f}" if scale > 1 else f"{total:,}"
            count += f" / {limit}"
        return f"{count} {suffix}"
    return f"{current:,}" + (f" / {total:,}" if total is not None else "") + f" {unit}"


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


class Startup:
    def __init__(self, console, total):
        self.console = console
        self.total = total
        self.index = 0
        self._held = None       # (name, number, start) of a step whose failure may lead to another attempt
        self._quiet = False
        self._cached, self._row, self.note = [], None, ""
        self.launched_at = monotonic()
        self.step_seconds = {}
        self._lock = RLock()

    @property
    def elapsed(self):
        return monotonic() - self.launched_at

    def failed(self):
        """No other attempt follows the one that a step held back."""
        if self._held is not None:
            (name, index, started), self._held = self._held, None
            self.console.finish_progress(self._outcome(index, name, "FAILED", monotonic() - started))
            self.console.starting = False

    @contextmanager
    def step(self, name, holds=()):
        """``holds``: errors after which another attempt may follow. The step then stays open: what the next attempt repeats before it has no
        number of its own, and its time covers all attempts. The caller ends it with `failed` if no attempt follows."""
        held = self._held
        if held is not None and held[0] != name:
            self.started = monotonic()
            self._quiet = True          # a step before the one that failed, once more
            try:
                yield self
            finally:
                self._quiet = False
            return
        self._held = None
        if held is None:
            self.index += 1
        self.name = name
        self.activity = ""
        self._cached, self._row, self.note = [], None, ""
        self.console.starting = True
        if held is None and self.console.interactive:
            self.console.heading = self._prefix()
        self.activity_started = monotonic()
        self.started = held[2] if held is not None else self.activity_started
        self.current = self.limit = None
        self.activity_origin = 0
        self.activity_finished = None
        self.unit = "tensors"
        self.last = self.activity_started
        self.bucket = -1
        if self.console.interactive:
            self._render()
        stop = Event()

        def heartbeat():
            interval = _TERMINAL_REFRESH if self.console.interactive else _LOG_REFRESH
            while not stop.wait(interval):
                with self._lock:
                    refresh = self.console.interactive or not self.limit
                    if (self.activity_finished is None
                            and refresh and monotonic() - self.last >= interval):
                        self._render()

        thread = Thread(target=heartbeat, name="shifter-startup-progress", daemon=True)
        thread.start()
        token = _observer.set(self)
        outcome = "FAILED"
        try:
            yield self
            outcome = "done"
        except holds:
            outcome = None
            raise
        finally:
            _observer.reset(token)
            stop.set()
            thread.join()
            self._keep_progress()
            elapsed = monotonic() - self.started
            self.step_seconds[name] = elapsed
            if outcome is None:
                self._held = name, self.index, self.started
                self.console.finish_progress()
            else:
                self.console.finish_progress(self._outcome(self.index, self.name, outcome, elapsed))

    def _outcome(self, index, name, outcome, elapsed):
        done, shapes = outcome == "done", self.console.shapes
        mark = self.console.tick(outcome) if done else self.console.paint(outcome, "red")
        note = self.note if done else ""
        if done and self._cached:
            names = self._cached if len(self._cached) < 2 else [", ".join(self._cached[:-1]), self._cached[-1]]
            note = f"{' and '.join(names)} cached".capitalize()
        self._cached, self.note = [], ""
        took = f"{elapsed * 1000:.0f} ms" if elapsed < 1 else f"{elapsed:.1f} s"
        return f"[{index}/{self.total}] {name:<26} {mark}  " + (f"{note:<34} " if note else "") + (f"{took:>8}" if shapes or not note else took)

    def about(self, text):
        """What the open step works on, below its line if anything else comes there."""
        if self.console.heading is not None:
            self.console.heading += f"\n      {text}\n"

    def cached(self, what):
        """A file of this step that needed no download."""
        if not self._quiet and what not in self._cached:
            self._cached.append(what)

    def reused(self, note):
        """What made this step short; "" if it did not hold."""
        self.note = note

    def _prefix(self):
        return f"[{self.index}/{self.total}] {self.name}"

    def _keep_progress(self):
        if self.console.interactive and self.current is not None:
            self._render()
            self.console.finish_progress(keep=True)

    def _render(self):
        now = monotonic()
        self.last = now
        self.bucket = -1
        elapsed = (self.activity_finished if self.activity_finished is not None else now) - self.activity_started
        width = self.console.progress_width
        # A file has a row of its own below the step; anything else is told on the line of the step.
        head = f"      {self._row:<8}" if self._row else f"{self._prefix()}  {self.activity}".rstrip()
        fields = []
        if self.current is not None:
            advance = self.current - self.activity_origin
            fraction = min(1.0, self.current / self.limit) if self.limit else None
            if fraction is not None:
                self.bucket = int(4 * fraction)
                percent = f"{int(100 * fraction):3d}%"
                fields.append(self.console.bar(fraction) if self.console.interactive and (width is None or width >= 76) else percent)
            fields.append(_amount(self.current, self.limit, self.unit))
            if advance > 0 and elapsed >= _SETTLED:
                rate = advance / elapsed
                fields.append(f"{_amount(int(rate), None, 'bytes')}/s" if self.unit == "bytes" else f"{rate:,.0f} {self.unit}/s")
                if self.limit and self.current < self.limit:
                    left = (self.limit - self.current) / rate
                    fields.append(f"ETA {_clock(left) if left >= 60 else f'{left:.0f}s'}")
        if len(fields) < 3 or not self.limit:
            fields.append(f"elapsed {_clock(elapsed)}")
        tail = "  ".join(fields)
        if width is not None:
            head = head[:max(len(f"[{self.index}/{self.total}]"), width - len(tail) - 2)].rstrip() if not self._row else head
        self.console.progress(f"{head}  {tail}")

    def update(self, activity, current=None, total=None, *, unit="tensors", row=None):
        """Progress of the open step. ``row``: the file it is about."""
        if self._quiet:
            return
        with self._lock:
            changed = (activity != self.activity or unit != self.unit
                       or total != self.limit or row != self._row
                       or (current is not None and self.current is not None and current < self.current))
            now = monotonic()
            if changed:
                self._keep_progress()
                self.activity_started = now
                self.activity_origin = current or 0
                self.activity_finished = None
                if row is not None and self.console.interactive and self.console.heading is not None:
                    self.console.above()        # the step's own line, which its files stand below
            self._row = row
            self.activity, self.current, self.limit, self.unit = activity, current, total, unit
            percent = min(100, 100 * current // total) if current is not None and total else None
            if percent == 100 and self.activity_finished is None:
                self.activity_finished = now
            elapsed = now - self.last
            if self.console.interactive:
                due = elapsed >= _TERMINAL_REFRESH or percent == 100 and self.bucket < 4
            else:
                due = elapsed >= _LOG_REFRESH if percent is None else percent // 25 > self.bucket
            if (changed or due) and (self.console.interactive or current is not None):
                self._render()


def startup_progress(label, current=None, total=None, *, unit="tensors"):
    if observer := _observer.get():
        observer.update(label, current, total, unit=unit)


def startup_byte_progress(label, row=None):
    """Called with the bytes so far and in all. ``row``: the short name of the file they belong to."""
    if observer := _observer.get():
        return lambda current, total: observer.update(label, current, total, unit="bytes", row=row)
    return None


def startup_cached(what):
    if observer := _observer.get():
        observer.cached(what)


def startup_reused(note):
    if observer := _observer.get():
        observer.reused(note)


def startup_detail(message):
    """A line for whoever looks into a launch."""
    if _observer.get():
        logger.debug("%s", message)
