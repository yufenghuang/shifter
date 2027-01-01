"""The first calibration record: what each primary's link, copy queues, pools and file reads were measured to do.

Measured with `tools/phase6/*_probe.*` (docs/2-front-direction/4th-implementation/measurements.md, Phase 6 step 1).
Policy parameters follow from the record, not from a per-primary constant: the hysteresis of a swap is the calibrated
swap cost over the calibrated miss cost, and a copy queue pair is used only where it measured faster than one queue.
A host without a record falls back to the conservative `FALLBACK`; a probe run replaces a record without code changes.
"""
from __future__ import annotations

from typing import NamedTuple

HEAT_ONE = 1 << 20          # the policy's heat unit (recipes/shared/native/common/residency_policy.h)


class Calibration(NamedTuple):
    device: str
    h2d_gbps: float                 # one direction, pinned or driver-allocated host memory
    d2h_gbps: float
    duplex_one_queue_gbps: float    # both directions at once from one queue
    duplex_two_queues_gbps: float   # both directions at once, one queue each
    expert_h2d_us: float            # one expert (1.5-1.7 MB) host to device, submit to fence
    swap_one_queue_us: float        # promote one expert and demote another through one queue
    swap_two_queues_us: float       # the same through two queues
    pool_rebind_us: float           # remap one slot range in a sparse pool; 0 when the pool cannot be remapped
    file_gbps_one_thread: float     # direct reads of 1 MiB random blocks
    file_gbps_peak: float
    file_threads_peak: int
    cpu_us_per_route: int = 360     # one expert-route on one CPU lane (measured 280-440 us)
    stage_us_per_expert: int = 200  # H2D copy + queue wait of one expert
    cpu_lanes: int = 8
    # GPU time per layer visit that CPU and copy work for its misses hides behind. A6000, 120 positions, 12 GiB profile, overlap
    # 0/100/200/400 us: 102.0-104.0 / 98.8-100.9 / 100.5 / 101.6 tok/s (CPU-loaded host, +-2 noise), identical logits (KL 0, 120/120
    # exact); 0-200 give the same split (38 CPU routes), 400 sends 20. No setting beat 0, so the record keeps 0 until a quiet-host run.
    overlap_us: int = 0

    @property
    def concurrent_queues(self) -> bool:
        """Two copy queues, one per direction, pay off when the pair beats one queue by a clear margin."""
        return self.duplex_two_queues_gbps > 1.1 * self.duplex_one_queue_gbps

    @property
    def swap_us(self) -> float:
        return self.swap_two_queues_us if self.concurrent_queues else self.swap_one_queue_us

    @property
    def sparse_pool(self) -> bool:
        return self.pool_rebind_us > 0


# Reference measurements for placement. The AMD and Intel samples predate the native HIP and SYCL backends.
RECORDS = {
    "nvidia": Calibration("NVIDIA RTX A6000", 10.9, 10.7, 10.8, 15.85, 200, 405, 272, 0, 1.7, 6.7, 8, 360, 200, 8),
    "amd": Calibration("AMD Radeon AI PRO R9700", 23.9, 20.4, 22.2, 17.6, 117, 215, 276, 10, 1.7, 6.7, 8, 300, 117, 8),
    "intel": Calibration("Intel Arc Pro B70", 7.3, 6.2, 6.7, 9.2, 233, 1191, 791, 200, 2.3, 3.6, 8, 440, 233, 8),
}
# A host with no record: one queue, no pool remapping, the slowest measured link and file.
FALLBACK = Calibration("unmeasured", 7.0, 6.0, 6.0, 6.0, 250, 1200, 1200, 0, 1.0, 1.0, 1)


def calibration(primary: str) -> Calibration:
    return RECORDS.get(primary, FALLBACK)


def hysteresis(record: Calibration, margin_routes: int = 1) -> int:
    """Heat units a swap must gain: its cost in misses plus a margin of routes. An inclusive swap is one copy that
    overlaps compute; a miss stalls its layer, so the swap is charged the cost ratio of a promotion to a miss."""
    miss = record.expert_h2d_us
    swap = max(record.expert_h2d_us, record.swap_us / 2)   # the promotion half of the pair
    return round(HEAT_ONE * (swap / miss + margin_routes))
