"""A refusal of the shared RAM budget says what was asked for and what was left."""

import pytest


def test_a_refused_host_charge_names_the_bytes():
    ledger_type = pytest.importorskip("shifter._cuda").HostLedger
    ledger = ledger_type(8 << 20)
    held = ledger.allocate(6 << 20)
    with pytest.raises(MemoryError, match=r"no 4 MiB left: 2 MiB of 8 MiB are free \(memory\.ram_limit_gib\)"):
        ledger.allocate(4 << 20)
    held.free()
    ledger.allocate(8 << 20).free()


def test_a_refusal_further_up_does_not_blame_the_models_own_limit():
    """A profile may grant more RAM than the machine had free. The model's grant then has room, and the machine has none."""
    ledger_type = pytest.importorskip("shifter._cuda").HostLedger
    machine = ledger_type(8 << 20)
    model = machine.subgrant(12 << 20)
    held = model.allocate(6 << 20)
    with pytest.raises(MemoryError, match=r"2 MiB of 8 MiB are free of what all models may use.*granted 12 MiB.*machine"):
        model.allocate(4 << 20)
    held.free()
    small = machine.subgrant(4 << 20)
    with pytest.raises(MemoryError, match=r"4 MiB of 4 MiB are free \(memory\.ram_limit_gib\)"):
        small.allocate(6 << 20)
    assert machine.used == 0
