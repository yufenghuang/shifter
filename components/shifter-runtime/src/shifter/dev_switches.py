"""Development switches: one resident server measures several implementations without loading the model again
(tools/rtx5090/screen.py).  SHIFTER_SWITCHES names a file of "name=value" lines, read again when it changes; native code
reads the same file (native/host/dev_switches.h).  Without SHIFTER_SWITCHES, value() is the default and nothing changes."""
from __future__ import annotations

import os
import time

_PATH = os.environ.get("SHIFTER_SWITCHES", "")
_values: dict[str, str] = {}
_reported: set[str] = set()
_generation, _checked, _content = 1, 0.0, None


def generation() -> int:
    """A number that changes whenever a switch value changed."""
    global _values, _generation, _checked, _content
    if not _PATH or (_content is not None and time.monotonic() - _checked < 0.02):
        return _generation
    _checked = time.monotonic()
    try:
        with open(_PATH, encoding="utf-8") as file:
            text = file.read()
    except OSError:
        return _generation          # being replaced: the next look finds it
    if text != _content:
        values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#"))
        if _content is not None and values != _values:
            _generation += 1
            _reported.clear()
        _values, _content = values, text
    return _generation


def value(name: str, default: str | None = None) -> str | None:
    """The current value of a switch, as written.  The first read after a change is printed, for the screen to check."""
    if _PATH and _content is None:
        generation()
    found = _values.get(name)
    if found is None:
        return default
    if name not in _reported:
        _reported.add(name)
        print(f"dev switch read: {name}={found}", flush=True)
    return found
