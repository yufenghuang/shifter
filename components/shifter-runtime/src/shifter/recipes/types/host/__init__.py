"""Host resources the engine grants to every primary: the CPU expert worker's thread team.

The team is a host resource, not a recipe's: each primary receives it from the profile and hands it to its
native CPU expert worker unchanged.
"""
from typing import NamedTuple


class CpuTeam(NamedTuple):
    cores: str = ""          # seven CPU IDs, comma separated; empty: unpinned pool threads
    warm: bool = False       # keep the vector units warm while a request is active
    active_us: int = -1      # spin window after a request in microseconds; negative: the worker's default


def cpu_team(profile) -> CpuTeam:
    """The thread team that profile's dev_overrides grant the CPU expert worker."""
    overrides = profile.get("dev_overrides", {})
    return CpuTeam(overrides.get("expert_team_cores", ""), overrides.get("expert_team_warm", False),
                   overrides.get("expert_team_active_us", -1))
