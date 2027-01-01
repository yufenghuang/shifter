"""The arithmetic and the cache formats that a profile asks for, resolved the same way for every engine and every stage of a split.

An engine states what it can run (`Able`, its automatic choice first). An explicit request is kept or refused before anything is loaded;
it is never replaced. The result says for each choice whether the profile or the engine made it.
"""
from dataclasses import dataclass

PHASES = {"a8": "a8", "int8": "a8", "a16": "a16", "bf16": "a16"}
KV = {"bf16": "bf16", "bfloat16": "bf16", "int8-protected": "int8-protected"}


@dataclass(frozen=True)
class Able:
    """The formats of one engine. ``kv`` and ``indexer`` may begin with "auto": the engine then decides by the model's geometry."""
    engine: str
    prefill: tuple = ("a8", "a16")
    decode: tuple = ("a16", "a8")
    kv: tuple = ("auto", "int8-protected", "bf16")
    indexer: tuple = ("auto", "int8-protected", "bf16")


def requested(profile):
    """What the profile names, in this module's terms: {} for what it leaves to the engine."""
    precision = profile.get("precision", {})
    if precision.keys() - {"activations", "prefill", "decode", "indexer"}:
        raise ValueError("unsupported Qwen4 activation setting")
    if precision.get("indexer", "auto") not in ("auto", "bf16", "int8-protected"):
        raise ValueError("Qwen4 indexer precision requires auto, bf16 or int8-protected")
    activations = precision.get("activations", "auto")
    if activations not in ("auto", *PHASES):
        raise ValueError("Qwen4 activation precision requires BF16 or INT8")
    asked = {}
    for phase in ("prefill", "decode"):
        value = precision.get(phase, "auto")
        value = activations if value == "auto" else value
        if value not in ("auto", *PHASES):
            raise ValueError("Qwen4 phase activation precision requires BF16 or INT8")
        asked[phase] = PHASES.get(value)
    kv = profile.get("kv_cache", {}).get("dtype", "auto")
    if kv not in ("auto", *KV):
        raise ValueError("Qwen4 requires BF16 or protected INT8 KV")
    asked["kv"] = KV.get(kv)
    asked["indexer"] = {"auto": None}.get(precision.get("indexer", "auto"), precision.get("indexer"))
    return {name: value for name, value in asked.items() if value is not None}


def resolve(profile, able):
    """{name: (value, "requested" or "automatic")} for prefill, decode, kv and indexer."""
    asked = requested(profile)
    for name, value in asked.items():
        if value not in getattr(able, name):
            offers = ", ".join(option for option in getattr(able, name) if option != "auto")
            raise ValueError(f"Qwen4 on {able.engine} has no {value} {name}: it offers {offers}")
    return {name: (asked[name], "requested") if name in asked else (getattr(able, name)[0], "automatic")
            for name in ("prefill", "decode", "kv", "indexer")}
