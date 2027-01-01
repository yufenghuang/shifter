"""Process-level tuning inputs of the SYCL engine."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class SyclOverrides:
    full_qsa: bool
    automatic_kicks: bool
    kick_layers: int
    kick_head: tuple[int, ...]
    prefill_kick_layers: int
    prefill_batch: bool
    head_rows: int | None
    dflash2_runtime_q8: bool = False      # quantize the drafter at load, whatever its file holds: a control for measurements
    moe_join_rows: int = 16
    replay_mlp: bool = False
    overlap_rounds: bool = True


def read_overrides() -> SyclOverrides:
    env = os.environ
    return SyclOverrides(
        moe_join_rows=int(env.get("SHIFTER_SYCL_MOE_JOIN_ROWS", "16")),
        overlap_rounds=env.get("SHIFTER_SYCL_OVERLAP_ROUNDS", "1") != "0",
        replay_mlp=env.get("SHIFTER_SYCL_REPLAY_MLP") == "1",
        full_qsa="SHIFTER_SYCL_QSA_FULL_PROJECTION" in env,
        automatic_kicks="SHIFTER_SYCL_KICK_LAYERS" not in env and "SHIFTER_SYCL_KICK_HEAD" not in env,
        kick_layers=int(env.get("SHIFTER_SYCL_KICK_LAYERS", "8")),
        kick_head=tuple(int(v) for v in env.get("SHIFTER_SYCL_KICK_HEAD", "0,2,6").split(",") if v),
        prefill_kick_layers=int(env.get("SHIFTER_SYCL_PREFILL_KICK_LAYERS", "2")),
        prefill_batch="SHIFTER_SYCL_NO_PREFILL_BATCH" not in env,
        head_rows=int(env["SHIFTER_D2_HEAD_ROWS"]) if "SHIFTER_D2_HEAD_ROWS" in env else None,
        dflash2_runtime_q8="SHIFTER_D2_RUNTIME_Q8" in env,
    )


def device_uuid() -> str:
    """Resolve device selection at launch, separately from process tuning."""
    return os.environ["SHIFTER_SYCL_DEVICE_UUID"]


overrides = read_overrides()
