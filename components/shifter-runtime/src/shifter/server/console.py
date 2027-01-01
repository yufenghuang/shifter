"""The one writer of the console: whole lines, colors and shapes where the terminal has them, log records in the same style."""

from contextlib import contextmanager
import logging
import os
import textwrap
from threading import Lock
from time import localtime, strftime

_STYLES = {"dim": "2", "cyan": "36", "green": "32", "yellow": "33", "red": "31", "prefill": "96", "decode": "92"}
_ASCII = str.maketrans({"█": "#", "░": "-", "─": "-", "→": "->", "·": "|", "—": "-", "–": "-", "…": "...", "≥": ">=", "✓": "+"})
INDENT = 6              # of what belongs to a start-up step, below its line


class Console:
    def __init__(self, stream):
        self.stream = stream
        self._lock = Lock()
        self.interactive = stream.isatty() and os.environ.get("TERM") != "dumb"
        self.colored = self.interactive and "NO_COLOR" not in os.environ
        self.shapes = self.interactive and "utf" in (getattr(stream, "encoding", None) or "utf-8").lower()
        self.starting = False           # records belong to a step of the start and have no clock
        self.heading = None             # the open step, written before the first record below it
        self._progress = ""

    def paint(self, text, style):
        return f"\x1b[{_STYLES[style]}m{text}\x1b[0m" if self.colored and style else text

    def tick(self, word):
        """`✓`, or ``word`` where that cannot be drawn."""
        return self.paint("✓" if self.shapes else word, "green")

    def bar(self, fraction, cells=20):
        """Full only when all is there, empty only when nothing is."""
        filled = min(max(round(fraction * cells), 1 if fraction > 0 else 0), cells if fraction >= 1 else cells - 1)
        return "█" * filled + "░" * (cells - filled)

    def rule(self, title, right=""):
        """A section divider with its title, and perhaps a caption at its right end."""
        width = min(71, self.width)
        middle = width - len(title) - len(right) - 4 - bool(right)
        return self.paint(f"── {title} {'─' * max(middle, 2)}{' ' * bool(right)}{right}", "cyan")

    @property
    def width(self):
        return self.progress_width or 100

    @property
    def progress_width(self):
        if not self.interactive:
            return None
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns or 80
        except (OSError, ValueError):
            columns = 80
        return max(20, columns - 1)

    def _clear_progress(self):
        if self._progress:
            self.stream.write("\r" + " " * len(self._progress) + "\r")

    def _drawn(self, text):
        return text if self.shapes or not self.interactive else text.translate(_ASCII)

    def line(self, line):
        """One record. Its lines stay together."""
        with self._lock:
            self._clear_progress()
            if self.heading is not None:
                print(self.heading, file=self.stream)
                self.heading = None
            print(self._drawn(line), file=self.stream)
            self.stream.write(self._progress)
            self.stream.flush()

    def above(self):
        """Write the open step's line now: what follows stands below it."""
        with self._lock:
            self._clear_progress()
            self._progress = ""
            if self.heading is not None:
                print(self.heading, file=self.stream)
                self.heading = None

    def record(self, label, text, style=None, at=None):
        """A label, its text and, while serving, the time. Lines of ``text`` after the first are aligned below it."""
        clock = strftime("%H:%M:%S", localtime(at))
        if not self.interactive:
            self.line(f"{clock} {label} {' '.join(text.split())}")
            return
        head = " " * INDENT if self.starting else self.paint(clock, "dim") + "  "
        hang = (INDENT if self.starting else 10) + len(label) + 2
        lines = [part for each in text.splitlines() for part in textwrap.wrap(each, max(20, min(self.width, 100) - hang), break_long_words=False, break_on_hyphens=False)]
        self.line(f"{head}{self.paint(label, style)}  " + ("\n" + " " * hang).join(lines))

    def progress(self, line):
        if not self.interactive:
            self.line(line)
            return
        with self._lock:
            line = self._drawn(line).replace("\n", " ").replace("\r", " ")[:self.progress_width]
            if line == self._progress:
                return
            self._clear_progress()
            self._progress = line
            self.stream.write(line)
            self.stream.flush()

    def finish_progress(self, line=None, *, keep=False):
        with self._lock:
            if keep and self._progress:
                print(file=self.stream)
            else:
                self._clear_progress()
            self._progress = ""
            if line is not None:
                self.heading = None
                print(self._drawn(line), file=self.stream)
            self.stream.flush()


@contextmanager
def console_logging(console, level):
    class Handler(logging.Handler):
        def emit(self, record):
            label = {"WARNING": "WARN", "CRITICAL": "ERROR"}.get(record.levelname, record.levelname)
            console.record(label, self.format(record), {"INFO": "cyan", "WARN": "yellow", "ERROR": "red"}.get(label, "dim"), record.created)

    logger = logging.getLogger("shifter")
    handler = Handler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    previous = logger.level, logger.propagate
    hub = logging.getLogger("huggingface_hub")
    hub_level = hub.level
    # Hub retry messages can contain signed download URLs.
    hub.setLevel(logging.CRITICAL)
    logger.setLevel(level.upper())
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        hub.setLevel(hub_level)
        logger.removeHandler(handler)
        logger.setLevel(previous[0])
        logger.propagate = previous[1]
