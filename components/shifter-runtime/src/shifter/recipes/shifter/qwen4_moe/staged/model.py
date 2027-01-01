"""What a drafter asks of the program that verifies its drafts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TargetNeeds:
    """What a drafter requires from the target it drafts for."""

    tap_layers: tuple[int, ...] = ()   # target layers whose attention-hyperconnection read is kept as a tap
    tap_positions: int = 0             # positions kept per tap layer
    verification_rows: int = 1         # candidates verified in one target step
    tree: bool = False                 # candidates carry parent links
    embedding: bool = False            # the drafter reads the target's token embedding rows
    head: bool = False                 # the drafter scores its rows with the target's output head
    consistent_verification: bool = False  # single-token decode keeps the verifier's arithmetic; each verification
                                           # row reserves expert staging slots
    device_bytes: int = 0              # the drafter's own device memory on the target's GPU

    @property
    def snapshot_slots(self):
        """Recurrent-state snapshots: one after every prefix of a verification window."""
        return self.verification_rows
