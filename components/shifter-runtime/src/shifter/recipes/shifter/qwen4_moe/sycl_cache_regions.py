"""What a SYCL program's caches offer the shared arbiter: the interface a CUDA program has natively.

Two caches share one envelope, fixed when they were first planned: the expert slots, and the pages that mirror KV history
from RAM. Everything else on the card, prompt workspace included, was reserved before them and never moves, so a round
only shifts bytes between the two. An engine without a history mirror (SYCL reads that history in RAM directly) has
one region: it can shrink and grow back, and has nobody to trade with.
"""
from __future__ import annotations

from shifter.runtime.memory import MemoryLimitError

MIN_PAGES = 16
MAX_PAGES = 4096
STAGING_PAGES = 65              # a zero page and the bounded staging pages of a mirror


class SyclCacheRegions:
    def __init__(self, weights, slots):
        self.weights, self.device, self.slots = weights, weights.device, slots
        self.page_bytes = getattr(weights, "qsa_page_bytes", 0)
        self.pages = weights.cache_grants["history"] // self.page_bytes if self.page_bytes else 0
        self._experts = weights.cache_grants["experts"]
        self.envelope = self._experts + self.history_cache_bytes
        self._seen = {}

    def extend(self, size):
        try:
            self.device.extend_device_budget(size)      # it refuses before it changes anything
        except RuntimeError as error:
            raise MemoryLimitError(str(error)) from error
        self.envelope += size

    @property
    def filled(self):
        """Whether the expert slots exist: a planned size changes nothing on the card."""
        return bool(self.device.statistics()["expert_cache_device_bytes"])

    @property
    def move_room(self):
        """What a shrinking cache needs beside itself. A layer that is whole in RAM leaves the card before it returns; one
        with experts only in VRAM needs its new slots beside the old ones."""
        return self.weights.expert_bytes // max(1, len(self.weights.cpu_expert_layers)) if self.weights.expert_store_bytes else 0

    # A cache is allocated by the first step that uses it. Until then its grant stays reserved.
    @property
    def cache_bytes(self):
        return self._experts

    @property
    def history_cache_bytes(self):
        return (self.pages + STAGING_PAGES) * self.page_bytes if self.pages else 0

    def _window(self, stats, *names):
        change = [stats.get(name, 0) - self._seen.get(name, 0) for name in names]
        self._seen.update({name: stats.get(name, 0) for name in names})
        return [max(0, value) for value in change]

    def sample_cache_regions(self, tokens):
        stats = self.device.statistics()
        w = self.weights
        count = max(1, w.reader.config["num_experts"] * len(w.cpu_expert_layers))
        one = w.expert_bytes // count
        staging = w.expert_staging_slots * one * len(w.cpu_expert_layers)
        hits, misses = self._window(stats, "residency_hits", "residency_misses")
        held, whole = self._experts, w.expert_bytes + staging + one * len(w.cpu_expert_layers)
        if w.strict_partial:        # an expert may leave only if RAM holds it too
            floor = max(0, held - self.device.partial_layer_statistics()[4] * one)
        else:
            floor = max(staging, min(held, staging + 8 * one * len(w.cpu_expert_layers)))
        experts = {"current": held, "minimum": floor, "wanted": max(held, whole),
                   "missed": misses * one / max(1, whole - held), "hit": hits * one / max(1, held - staging)}
        history = dict.fromkeys(("current", "minimum", "wanted"), 0) | {"missed": 0.0, "hit": 0.0}
        if self.pages:
            found, read = self._window(stats, "qsa_gpu_tokens", "qsa_cpu_tokens")
            pages = min(max(MIN_PAGES, self.slots * -(-max(1, tokens) // 64)), MAX_PAGES)
            token = self.page_bytes / 64 / max(1, len(w.host_qsa_layers))
            current, wanted = self.history_cache_bytes, (pages + STAGING_PAGES) * self.page_bytes
            history = {"current": current, "minimum": (MIN_PAGES + STAGING_PAGES) * self.page_bytes, "wanted": wanted,
                       "missed": read * token / max(1, wanted - current), "hit": found * token / max(1, current)}
        return {"experts": experts, "history": history, "free": self.envelope - held - self.history_cache_bytes,
                "headroom": 0}

    def settle_cache_regions(self, after_prompt):
        """The shared residency policy already replaces experts between steps."""

    def resize_expert_tier(self, size):
        held = self.device.resize_expert_cache(int(size))
        # Nothing is allocated before the first fill, or after a resize between two fills: the grant holds then.
        self._experts = held or int(size)
        return self._experts

    def resize_history_cache(self, size):
        if self.pages:
            pages = min(max(int(size) // self.page_bytes - STAGING_PAGES, MIN_PAGES), MAX_PAGES)
            if pages != self.pages:
                self.device.resize_history_cache(pages)
                self.pages = pages
        return self.history_cache_bytes
