"""Qwen4's part of the shared draft head (shifter.recipes.draft_head): its base vocabulary, control tokens and output head."""
from dataclasses import dataclass

from shifter.recipes import draft_head as shared

from .proposal_tokens import proposal_token_ids

# What a text needs whatever its frequency: end of text, turn marks, thinking and tool calls of the Qwen4 tokenizer.
CONTROL_TOKENS = (248044, 248045, 248046, 248058, 248059, 248068, 248069)


@dataclass(frozen=True)
class DraftHead(shared.DraftHead):
    tokens: int = 65536


def output_head_bits(config):
    """Bits of the packed rows of a file's output head, where the draft head's kernels take its width; else 0."""
    return config.get("output_head_bits", 0) if config.get("hidden_size") == 2048 else 0


def base_vocabulary(weights, vocabulary, count, control=CONTROL_TOKENS):
    """`count` distinct tokens, most frequent first, the control tokens included."""
    return shared.hold_control_tokens(proposal_token_ids(weights, vocabulary, count), vocabulary, control)
