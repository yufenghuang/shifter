"""What a speculative method reads of a prompt, stated by the method and filled by the prefill.

The prefill computes the target's state and logits. With a request it also leaves the inputs of the named layers in the sequence's ring and
hands the final rows to a reader registered in the native engine. It does not know which method asked, so a new method that needs no other
output leaves the prefill as it is.
"""
from dataclasses import dataclass
from typing import Callable


def _nothing(*_):
    pass


@dataclass(frozen=True)
class PromptFeatures:
    layers: tuple = ()                      # layers whose token mixers' inputs go to the ring, in the ring's order
    reader: str = ""                        # the native reader of the final rows
    caches: Callable = dict                 # () -> {name: (attention state, index)}: the method's own caches, which the reader fills
    window: Callable = _nothing             # (index stage row, first position, rows): the reader has left a window's rows
    finish: Callable = _nothing             # (tokens, start, read): these tokens were read at `start`, behind what the method already has of the text;
                                            # `read(name, dtype)` returns the reader's planes
    last: Callable = _nothing               # () -> the final row (FP32) of the last position, which a reader that goes on behind a kept text begins with


NONE = PromptFeatures()


def requested(program, slot=0):
    """The request of the program's own speculative method, or of the one that keeps a ring for this sequence elsewhere (a layer split)."""
    if program.mtp is not None:
        return program.mtp.prompt_features(slot) if getattr(program, "slots", 1) > 1 else program.mtp.prompt_features()
    return PromptFeatures(tuple(program.TAP_LAYERS)) if slot in program._tap_rings else NONE
