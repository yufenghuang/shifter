"""Local artifact identity for prepared profiles and checkpoint-specific tuning."""

import hashlib
import json
from pathlib import Path

from .adapters.sq.deferred_cache import fingerprint_file


def artifact_identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    files = [("model", fingerprint_file(path))]
    digest.update(json.dumps(files, sort_keys=True).encode())
    return "local-stat-v1:" + digest.hexdigest()
