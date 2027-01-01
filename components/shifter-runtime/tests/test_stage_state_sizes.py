"""What a stage reserves for state counts its own layers, on every engine that sizes state in Python."""
from types import SimpleNamespace

import pytest

from shifter.recipes.shifter.qwen4_moe.sycl import SyclProgram
from shifter.recipes.shifter.qwen4_moe.weight_layout import snapshot_bytes

CONFIG = {"layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10, "linear_num_value_heads": 32,
          "linear_value_head_dim": 128, "linear_num_key_heads": 16, "num_key_value_heads": 2,
          "indexer_compress_ratio": 128, "indexer_budget": 2048}
FIXED = 1 << 20                                                     # of every slot, whatever it holds
RECURRENT = 32 * 128 * 128 * 4 + (2 * 16 * 128 + 32 * 128) * 3 * 4  # one linear layer: state and convolution history


def attention(capacity):
    index = min(capacity, 8192 + 128) * 256 + capacity // 128 * 130 + 2048 * 8 if capacity > 2048 + 128 - 1 else 0
    return 2 * 129 * 4 * capacity, index


def program(owned, in_ram=()):
    return SimpleNamespace(config=CONFIG, MAX_CHUNK=8192, draft_block_bytes=0, slots=1, v_heads=32, v_width=128, qk_heads=16,
                           dense_limit=2048 + 128 - 1, _size_owned_context=False,
                           weights=SimpleNamespace(owned_layers=owned and frozenset(owned), host_qsa_layers=frozenset(in_ram)))


@pytest.mark.parametrize("capacity", [1024, 8192, 65536])
@pytest.mark.parametrize("owned", [None, range(40), range(27), range(27, 40), range(3, 4), range(4, 5), range(4, 7)])
def test_a_slot_holds_the_state_of_the_layers_a_stage_owns(capacity, owned):
    layers = range(40) if owned is None else owned
    full = [layer for layer in layers if layer % 4 == 3]
    kv, index = attention(capacity)
    expected = FIXED + (len(layers) - len(full)) * RECURRENT + len(full) * (kv + index)
    assert SyclProgram.slot_bytes(program(owned), capacity) == expected
    assert SyclProgram.slot_bytes(program(owned, full), capacity) == expected - len(full) * kv       # history in RAM


def test_undo_states_count_the_layers_a_stage_owns():
    assert snapshot_bytes(CONFIG, 8) == 8 * 31 * (2 << 20)
    assert snapshot_bytes(CONFIG, 8, owned=range(4, 8)) == 8 * 4 * (2 << 20)
    assert snapshot_bytes(CONFIG, 8, owned=[3]) == 8 * (2 << 20)
    # an engine that folds accepted rows keeps the inputs of each row, not whole states: 32 rows need less than one narrow window did
    assert snapshot_bytes(CONFIG, 32, folded_slots=1) == 32 * 31 * (192 << 10) < snapshot_bytes(CONFIG, 4)
