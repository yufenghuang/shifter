"""Refuse to start beside a GPU that is stuck between two power states.

Every driver API lists GPUs by opening them, those that a model does not use too, and an open of a card whose driver never finishes
a suspend hangs in the kernel, where nothing can stop it. The power state is readable without opening the card. Only Linux
publishes it; elsewhere there is nothing to read and this does nothing.
"""
from pathlib import Path
import time

PCI_DEVICES = Path("/sys/bus/pci/devices")
CHANGING = ("suspending", "resuming")       # a healthy card leaves these within about a second


def _changing():
    """PCI address -> power state of the display adapters that are between two states."""
    found = {}
    try:
        cards = sorted(PCI_DEVICES.iterdir())
    except OSError:
        return found
    for card in cards:
        try:
            if (card / "class").read_text().startswith("0x03"):
                state = (card / "power" / "runtime_status").read_text().strip()
                if state in CHANGING:
                    found[card.name] = state
        except OSError:                     # removed meanwhile, or without power management
            continue
    return found


def _name(address):
    try:
        driver = (PCI_DEVICES / address / "driver").resolve(strict=True).name
    except OSError:
        return address
    return f"{address} ({driver})"


def check_gpus_respond(seconds=5.0, *, clock=time.monotonic, sleep=time.sleep):
    """Return when no GPU is between two power states; RuntimeError with its address when one stays there for `seconds`."""
    stuck, end = _changing(), clock() + seconds
    while stuck and clock() < end:
        sleep(0.1)
        now = _changing()
        stuck = {address: state for address, state in stuck.items() if now.get(address) == state}
    if stuck:
        cards = ", ".join(f"{_name(address)} is stuck in \"{state}\"" for address, state in stuck.items())
        raise RuntimeError(f"a GPU does not respond: {cards}. Any program that lists the GPUs would hang on it, whichever GPU it uses. "
                           "Reset that GPU or restart the computer.")
