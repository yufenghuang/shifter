"""Measured layer times of this machine's cards, kept between runs for automatic placement.

A record holds for one model file, card, engine and driver. After a change of any of them there is no record until
somebody measures again (`tools/calibrate_cards.py`). A plan made with records can be exported and replayed without them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

VERSION = 1


def default_path() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "shifter" / "calibration.json"


def model_key(artifact) -> str:
    path = Path(artifact.path)
    return f"{artifact.architecture}:{path.stat().st_size if path.is_file() else 0}"


def _card_key(view, backend) -> str:
    return f"{view.uuid}|{backend}|{view.driver or ''}"


def _read(path) -> dict:
    try:
        content = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return content.get("models", {}) if content.get("version") == VERSION else {}


def save(artifact, measured, path=None) -> Path:
    """``measured``: (view, backend) -> {"decode_layer_s": ..., "prefill_layer_s": ...}. Other records stay."""
    path = Path(path or default_path())
    models = _read(path)
    models.setdefault(model_key(artifact), {}).update(
        {_card_key(view, backend): {"name": view.name, **values} for (view, backend), values in measured.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    written = path.with_suffix(".new")
    written.write_text(json.dumps({"version": VERSION, "models": models}, indent=1))
    written.replace(path)
    return path


def layer_seconds(artifact, path=None):
    """A function from (view, backend) to the seconds one layer takes in decode, or None if nobody measured it."""
    records = _read(path or default_path()).get(model_key(artifact), {})
    return lambda view, backend: records.get(_card_key(view, backend), {}).get("decode_layer_s")


__all__ = ["default_path", "layer_seconds", "model_key", "save"]
