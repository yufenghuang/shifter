"""The most frequent tokens of the Qwen4 vocabulary, most frequent first: the output-head rows a drafter scores."""

from pathlib import Path

import numpy as np

VOCABULARY = 248320
BANK = "mtp.proposal_token_ids"
# the first 65,536 entries of the list that SQ2_K_XL, SQ3_K_XL and SQ4_K_S carry; it depends on the tokenizer only
_PACKAGED = Path(__file__).with_name("proposal_tokens.i32")


def proposal_token_ids(weights, vocabulary, count):
    """The first `count` tokens: from the model file, or for a file without the list the packaged one."""
    try:
        ids = weights.host_vector(BANK, "<i4")
    except KeyError:
        if vocabulary != VOCABULARY:
            raise ValueError(f"the model file has no proposal tokens, and the packaged list is for {VOCABULARY} tokens, not {vocabulary}") from None
        ids = np.fromfile(_PACKAGED, "<i4")
    ids = np.ascontiguousarray(ids[:count])
    if not count or ids.size != count or ids.min() < 0 or ids.max() >= vocabulary:
        raise ValueError("the artifact's proposal token ids do not name vocabulary rows")
    return ids
