"""Measured expert-offloading parameters of each primary.

The native policy takes these thresholds as parameters, so measurement (and later autotuning) changes them without
code changes. The defaults are the values each primary was qualified with on the 16 GiB replay; the profile's
dev_overrides replace any of them.
"""
from typing import NamedTuple

from shifter.recipes.types.host.calibration import HEAT_ONE, calibration, hysteresis
from shifter.recipes.types.memory.assignment import AssignCalibration

# The counters of a stage's bounded expert pool, in the order in which every engine returns them.
POOL_COUNTERS = ("expert_file_bytes", "expert_file_experts", "vram_only_experts",
                 "ram_only_experts", "duplicated_experts", "uncovered_experts", "vram_only_hits", "expert_exchanges")


class OffloadParameters(NamedTuple):
    seed_tokens: int = 512           # prompt tokens whose routes seed the expert cache
    promotion_bytes: int = 8 << 20   # bytes promoted into the cache per visit
    admission_window: int = 16       # visits an expert's use counts toward admission
    # GPU time per layer visit that the CPU and copy work of its misses can hide behind (calibration record).
    overlap_us: int | None = None   # None: the calibration record's value
    # The shared placement policy (recipes/shared/native/common/residency_policy.h):
    lag: int = 2                     # steps between a swap's decision and its publication
    hysteresis: int = 2 * HEAT_ONE   # heat units (one visit is HEAT_ONE) a swap must gain; replaced from the calibration record
    heat_keep: int = 55706           # share of heat an expert keeps per visit of its layer, of 65536 (0.85)
    max_slots: int = 0               # most slots one layer may hold (0: every expert, less the staging and spare slots)
    exchange: bool = True            # an expert held only in VRAM may trade places with one held in RAM


# Qualified on the 16 GiB SQ3 replay (KL 0 on all three primaries). One set for every primary: what differs between
# them is measured in the calibration record (recipes/types/host/calibration.py), not written per primary here.
DEFAULT = OffloadParameters()

OVERRIDES = {"expert_seed_tokens": "seed_tokens", "expert_promotion_bytes": "promotion_bytes",
             "expert_admission_window": "admission_window", "expert_overlap_us": "overlap_us",
             "expert_lag": "lag", "expert_hysteresis": "hysteresis", "expert_heat_keep": "heat_keep",
             "expert_max_slots": "max_slots",
             "expert_exchange": "exchange"}


def offload_parameters(primary: str, profile) -> OffloadParameters:
    overrides = profile.get("dev_overrides", {})
    chosen = {field: overrides[name] for name, field in OVERRIDES.items() if name in overrides}
    # The swap bar comes from the primary's calibration record unless the profile names one.
    chosen.setdefault("hysteresis", hysteresis(calibration(primary)))
    return DEFAULT._replace(**chosen)


def assignment_calibration(primary: str, parameters: OffloadParameters) -> AssignCalibration:
    """The cost record of the miss assignment (recipes/shared/native/common/assignment_cost.h): what a CPU route and a
    staged expert cost on this primary, from the calibration record, plus the overlap the caller grants."""
    record = calibration(primary)
    return AssignCalibration(stage_us_per_expert=record.stage_us_per_expert, cpu_us_per_route=record.cpu_us_per_route,
                             cpu_lanes=record.cpu_lanes, overlap_us=record.overlap_us if parameters.overlap_us is None else parameters.overlap_us)


def configure_expert_store(device, banks, experts, grant):
    device.configure_expert_store([planes[0] for planes in banks], banks, experts, grant)


def configure_residency(device, banks, extents, experts, grant, transient, parameters):
    """Pass gate keys and packed expert sizes to the policy, leaving room for transient slots."""
    keys = [planes[0] for planes in banks]
    sizes = [sum(extents[tensor][1] for tensor in planes) // experts for planes in banks]
    grant = max(0, grant - transient * sum(sizes))
    limit = min(max(256, experts) - transient - 1, experts)
    device.configure_expert_residency(keys, sizes, experts, grant, min(limit, parameters.max_slots) if parameters.max_slots else limit, transient,
                                      parameters.lag, parameters.hysteresis, parameters.promotion_bytes,
                                      parameters.heat_keep, parameters.seed_tokens, parameters.exchange)


def configure_cuda_residency(program, parameters, cpu, *, cost=None, graph=False, vendor="nvidia"):
    """Prepare an eager native binding with the same policy as the replay and SYCL."""
    p = parameters
    cost = cost or assignment_calibration(vendor, p)
    program._configure_expert_residency(p.lag, p.hysteresis, p.promotion_bytes, p.heat_keep,
                                        p.seed_tokens, p.max_slots, p.exchange)
    program._begin_expert_replay(cpu, False, True, 5, p.promotion_bytes, p.admission_window, True,
                                 cost.cpu_us_per_route, cost.stage_us_per_expert,
                                 cost.cpu_lanes, cost.overlap_us, True, notify=graph and cpu, graph=graph)
