from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


DEFAULTS = dict(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=None,
    repeat_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0,
    repeat_last_n=-1, stop=[], stop_token_ids=[], ignore_eos=False)


@dataclass(frozen=True)
class GenerationPolicy:
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    seed: int | None
    repeat_penalty: float
    frequency_penalty: float
    presence_penalty: float
    repeat_last_n: int
    stop: tuple[str, ...]
    stop_token_ids: tuple[int, ...]
    ignore_eos: bool


def _finite(name, value, low=None, high=None, open_low=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if low is not None and (value <= low if open_low else value < low):
        raise ValueError(f"invalid {name}")
    if high is not None and value > high:
        raise ValueError(f"invalid {name}")
    return float(value)


class ContextOverflow(OverflowError):
    """A request longer than the context. ``output`` tokens were asked for; the service adds what the prompt and the context hold."""

    def __init__(self, message, output=1):
        super().__init__(message)
        self.output, self.requested, self.limit = output, None, None


def resolve_generation(body: Mapping[str, Any], defaults: Mapping[str, Any], locks: set[str], remaining: int) -> GenerationPolicy:
    aliases = {"max_completion_tokens": "max_tokens"}
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("max_tokens and max_completion_tokens are mutually exclusive")
    values = dict(DEFAULTS); values.update(defaults)
    supplied = {aliases.get(k, k): v for k, v in body.items() if aliases.get(k, k) in {*DEFAULTS, "max_tokens"}}
    for name, value in supplied.items():
        if name in locks and value != values.get(name):
            raise PermissionError(f"{name} is fixed by the virtual model")
        values[name] = value
    limit = values.get("max_tokens", remaining)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if limit > remaining:
        raise ContextOverflow("prompt and requested output exceed the context size", limit)
    temperature = _finite("temperature", values["temperature"], 0)
    top_k = values["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0: raise ValueError("top_k must be a nonnegative integer")
    top_p = _finite("top_p", values["top_p"], 0, 1, open_low=True)
    min_p = _finite("min_p", values["min_p"], 0, 1)
    seed = values["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64): raise ValueError("seed must be an unsigned 64-bit integer")
    repeat_penalty = _finite("repeat_penalty", values["repeat_penalty"], 0, open_low=True)
    frequency = _finite("frequency_penalty", values["frequency_penalty"], -2, 2)
    presence = _finite("presence_penalty", values["presence_penalty"], -2, 2)
    repeat_last_n = values["repeat_last_n"]
    if isinstance(repeat_last_n, bool) or not isinstance(repeat_last_n, int) or repeat_last_n < -1: raise ValueError("repeat_last_n must be -1 or nonnegative")
    stop = values["stop"]
    if isinstance(stop, str): stop = [stop]
    if not isinstance(stop, list) or any(not isinstance(x, str) or not x for x in stop): raise ValueError("stop must be a string or array of nonempty strings")
    stop_ids = values["stop_token_ids"]
    if not isinstance(stop_ids, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in stop_ids): raise ValueError("stop_token_ids must contain nonnegative integers")
    ignore_eos = values["ignore_eos"]
    if not isinstance(ignore_eos, bool): raise ValueError("ignore_eos must be boolean")
    return GenerationPolicy(limit, temperature, top_k, top_p, min_p, seed, repeat_penalty, frequency, presence, repeat_last_n, tuple(stop), tuple(stop_ids), ignore_eos)
