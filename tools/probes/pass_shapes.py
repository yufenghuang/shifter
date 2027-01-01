"""Which pass made each token of a request, to tell a numerical difference from a fault.

Kernels depend on how many rows a pass holds, and requests meet in passes by arrival time. So a greedy answer may differ
from the same request alone once the shape of its passes has differed. A difference before that is a fault. That the
neighbours' content changes nothing is checked by isolation_probe.py.
"""


class Passes:
    """The shape of the pass that made each row of each request, for the layer split behind ``bridge``.

    A request is known by its prompt's length, the position of its first decoded token, so requests watched together
    need prompts of different lengths. A later pass over a position replaces an earlier one: that window's rows were
    not kept."""

    WATCHED = ("verify_slots", "verify_async", "decode_slots")

    def __init__(self, bridge):
        self.bridge, self.shapes, self.at = bridge, {}, {}
        self.replaced = {name: vars(bridge).get(name) for name in self.WATCHED}
        verify, queued, decode = (getattr(bridge, name) for name in self.WATCHED)

        def windows(call):
            def run(slots, windows, *, positions, **rest):
                width = len(windows[0])
                self.note(slots, positions, width, bridge._limit("verify_rows") // width)
                return call(slots, windows, positions=positions, **rest)
            return run

        def single(slots, ids, *, positions, **rest):
            self.note(slots, positions, 1, bridge._limit("packed_rows"), "decode")
            return decode(slots, ids, positions=positions, **rest)

        bridge.verify_slots, bridge.verify_async, bridge.decode_slots = windows(verify), windows(queued), single

    def close(self):
        """Stop watching and let go of the bridge."""
        for name, original in self.replaced.items():
            if original is None:
                delattr(self.bridge, name)
            else:
                setattr(self.bridge, name, original)
        self.bridge, self.replaced = None, {}

    def note(self, slots, positions, width, count, kind="window"):
        for i, (slot, position) in enumerate(zip(slots, positions)):
            first, last = self.at.get(slot, (None, None))
            if first is None or position < last or position > last + 64:
                first = position
            self.at[slot] = first, position
            together = min(count, len(slots) - i // count * count)
            for row in range(width):
                self.shapes.setdefault(first, {})[position + row] = kind, width, together, row

    def take(self):
        shapes, self.shapes, self.at = self.shapes, {}, {}
        return shapes


def explained(start, answer, other, shapes, others):
    """Where two answers to a prompt of ``start`` tokens differ first, where the shape of their passes did, and whether
    the shape came first. Different answers whose passes were not seen are not explained."""
    token = next((i for i, (a, b) in enumerate(zip(answer, other)) if a != b), None)
    if token is None and len(answer) != len(other):
        token = min(len(answer), len(other))
    mine, theirs = shapes.get(start, {}), others.get(start, {})
    shape = next((p - start for p in sorted(mine.keys() | theirs.keys()) if mine.get(p) != theirs.get(p)), None)
    # The row at `start` makes the second token; the prompt makes the first.
    return token, shape, token is None or bool(mine and theirs) and shape is not None and shape < token
