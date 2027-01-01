"""Reference for recipes/shared/native/common/assignment_cost.h: split missed routes between the CPU worker and GPU
staging from calibrated costs. Integer arithmetic only, so the native header must agree exactly."""
from __future__ import annotations

from typing import NamedTuple


class AssignCalibration(NamedTuple):
    stage_us_per_expert: int = 0    # H2D copy + queue wait of one expert
    cpu_us_per_route: int = 0       # one expert-route on one CPU lane
    cpu_lanes: int = 1
    overlap_us: int = 0             # GPU time the CPU and copy work can hide behind


class Split(NamedTuple):
    cpu: int = 0
    stage: int = 0
    finish_us: int = 0
    exposed_us: int = 0


def cpu_total_us(c: AssignCalibration, routes: int) -> int:
    lanes = c.cpu_lanes if c.cpu_lanes > 0 else 1
    return (routes + lanes - 1) // lanes * c.cpu_us_per_route


def split_for(c: AssignCalibration, misses: int, cpu_routes: int) -> Split:
    stage = misses - cpu_routes
    finish = max(cpu_total_us(c, cpu_routes), stage * c.stage_us_per_expert)
    return Split(cpu_routes, stage, finish, max(0, finish - c.overlap_us))


def assign(c: AssignCalibration, misses: int) -> Split:
    """Smallest exposed time; fewest CPU routes among equals."""
    if misses <= 0:
        return Split()
    best = split_for(c, misses, 0)
    if c.cpu_us_per_route <= 0 or c.stage_us_per_expert <= 0:
        return best
    for k in range(1, misses + 1):
        s = split_for(c, misses, k)
        if s.exposed_us < best.exposed_us or (s.exposed_us == best.exposed_us and s.finish_us < best.finish_us):
            best = s
    return best


def cpu_min_misses(c: AssignCalibration, limit: int = 4096) -> int:
    for n in range(1, limit + 1):
        s = assign(c, n)
        if s.cpu > 0 and s.exposed_us < split_for(c, n, 0).exposed_us:
            return n
    return 0


def decode_quotas(owner: AssignCalibration, peer: AssignCalibration, *, cpu_setup_us: int,
                  peer_setup_us: int, owner_queue_us: int = 0, peer_queue_us: int = 0) -> tuple[int, int]:
    """Pack one helper count per miss count and a bit per batch size served by the peer.

    One notice has one service thread. CPU and peer service serialize there,
    while the owner stages concurrently. Ties stay on the owner, then CPU.
    """
    if min(cpu_setup_us, peer_setup_us, owner_queue_us, peer_queue_us) < 0 or min(
            owner.stage_us_per_expert, peer.stage_us_per_expert, owner.cpu_us_per_route) <= 0:
        raise ValueError("invalid worker timing")
    helper = [0]
    peer_sizes = quotas = 0
    for n in range(1, 9):
        host = cpu_setup_us + cpu_total_us(owner, n)
        remote = peer_queue_us + peer_setup_us + n * peer.stage_us_per_expert
        if remote < host:
            peer_sizes |= 1 << n
        helper.append(min(host, remote))

        def arrival(k):
            local = owner_queue_us + (n - k) * owner.stage_us_per_expert if k < n else 0
            return max(0, max(local, helper[k]) - owner.overlap_us)

        quotas |= min(range(n + 1), key=arrival) << (4 * (n - 1))
    return quotas, peer_sizes
