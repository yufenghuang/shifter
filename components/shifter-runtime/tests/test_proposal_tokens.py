"""The drafter's token list: the model file's own, or the packaged one for files that have none."""

import numpy as np
import pytest

from shifter.recipes.shifter.qwen4_moe.proposal_tokens import BANK, VOCABULARY, proposal_token_ids


class File:
    def __init__(self, ids=None):
        self.banks = {} if ids is None else {BANK: ids}

    def host_vector(self, name, dtype):
        return np.asarray(self.banks[name], dtype)


def test_a_file_without_the_list_uses_the_packaged_one():
    ids = proposal_token_ids(File(), VOCABULARY, 65536)
    assert ids.size == len(set(ids.tolist())) == 65536 and ids[:3].tolist() == [13, 11, 198]


def test_the_files_own_list_comes_first():
    assert proposal_token_ids(File([5, 4, 3, 2]), VOCABULARY, 3).tolist() == [5, 4, 3]


@pytest.mark.parametrize("ids, vocabulary, count", [(None, 1000, 16), ([5, 4], VOCABULARY, 3), ([5, 2000], 1000, 2), ([5], 1000, 0)])
def test_a_list_that_does_not_fit_is_refused(ids, vocabulary, count):
    with pytest.raises(ValueError):
        proposal_token_ids(File(ids), vocabulary, count)


@pytest.mark.parametrize("bits", [4, 5, 6, 8, 9])
def test_the_drafter_decodes_an_embedding_row_as_the_target_does(bits):
    """The decode of d2_anchor_decode and of the CUDA drafter's begin_stream, against the target's own rows."""
    from shifter.recipes.shifter.qwen4_moe.host_inputs import _RowBank
    from shifter.recipes.shifter.qwen4_moe.sycl_dflash2 import PACKED_WORDS, PackedEmbedding

    rows, width, name = 3, 2048, {4: "SQ4-G4A1S1", 5: "SQ5-G4A1S1", 6: "SQ6-G4A1S1", 8: "SQ8", 9: "SQ9"}[bits]
    block = 4 * bits + (2 if bits < 8 else 0)
    stride = width // 32 * block
    random = np.random.default_rng(bits)
    codes = random.integers(0, 256, rows * stride, np.uint8)
    gains = (random.uniform(0.001, 0.1, rows).astype("<f4").view("<u4") >> 16).astype("<u2")
    bank = _RowBank({"codec": name, "residency": "host", "shape": [rows, width], "fields": {
        "q": {"segments": [[0, rows, stride]]}, "co": {"segments": [[codes.size, rows, 2]]}}})
    backing = codes.tobytes() + gains.tobytes()
    for token in range(rows):
        words = PackedEmbedding(bank, backing).row(token)
        assert words.size == PACKED_WORDS
        packed, base_bits = words[1:].view(np.uint8), int(words[0]) >> 16
        assert base_bits == bits
        decoded = []
        for column in range(width):
            at, inside = column // 32 * block, column % 32
            bit = inside * bits
            word = int(packed[at + bit // 8]) | int(packed[at + bit // 8 + 1]) << 8
            sign = 1 << (bits - 1)
            code = ((word >> (bit % 8) & ((1 << bits) - 1)) ^ sign) - sign
            if bits < 8:
                states = int(packed[at + 4 * bits]) | int(packed[at + 4 * bits + 1]) << 8
                state = states >> (inside // 4 * 2) & 3
                code = (code * 2 + (state & 1)) * (1 << (state >> 1))
            decoded.append(code)
        gain = (np.array([words[0] & 0xFFFF], np.uint32) << 16).view(np.float32)[0]
        value = (np.array(decoded, np.float32) * gain).view(np.uint32)
        expected = ((value + 0x7FFF + (value >> 16 & 1)) >> 16).astype(np.uint16)
        assert np.array_equal(bank.read_rows(backing, np.array([token]))[0], expected)
