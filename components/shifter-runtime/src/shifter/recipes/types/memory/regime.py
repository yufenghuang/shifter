"""The copy regime of a read-only resource (docs/2-front-direction/offloading.md A4), from the grants alone.

One rule: every entry that is not in VRAM must be in RAM, or in the file when RAM cannot hold it; spare RAM
duplicates the coldest VRAM entries, so their demotion costs no copy. Nobody selects a regime by hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Regime(str, Enum):
    RESIDENT = "resident"      # everything fits in VRAM: no offload machinery
    INCLUSIVE = "inclusive"    # RAM holds every entry; VRAM holds extra copies
    PARTIAL = "partial"        # RAM holds the entries VRAM lacks, and duplicates the coldest VRAM entries
    EXCLUSIVE = "exclusive"    # RAM plus VRAM cannot hold every entry: the coldest live only in the file


@dataclass(frozen=True)
class CopyPlan:
    regime: Regime
    vram_entries: int          # entries VRAM holds (all of them when resident)
    ram_places: int            # entries RAM holds, duplicates included
    ram_duplicates: int        # RAM places that copy a VRAM entry: demoting those costs nothing
    file_entries: int          # entries only the file holds

    @property
    def ram_only(self) -> int:
        return self.ram_places - self.ram_duplicates

    @property
    def demotion_copies(self) -> str:
        """What a swap costs beyond the promotion: nothing when a duplicate exists, one copy to RAM otherwise."""
        return {Regime.RESIDENT: "none", Regime.INCLUSIVE: "none", Regime.PARTIAL: "when no duplicate",
                Regime.EXCLUSIVE: "always"}[self.regime]


def copy_plan(entries: int, entry_bytes: int, vram_bytes: int, ram_bytes: int) -> CopyPlan:
    """Plan the copies of `entries` equal entries given the VRAM and RAM bytes granted to them."""
    if min(entries, entry_bytes) <= 0 or min(vram_bytes, ram_bytes) < 0:
        raise ValueError("invalid copy plan inputs")
    vram = min(entries, vram_bytes // entry_bytes)
    ram = min(entries, ram_bytes // entry_bytes)
    if vram == entries:
        return CopyPlan(Regime.RESIDENT, entries, 0, 0, 0)
    if ram == entries:
        return CopyPlan(Regime.INCLUSIVE, vram, entries, vram, 0)
    if vram + ram >= entries:
        return CopyPlan(Regime.PARTIAL, vram, ram, ram - (entries - vram), 0)
    return CopyPlan(Regime.EXCLUSIVE, vram, ram, 0, entries - vram - ram)
