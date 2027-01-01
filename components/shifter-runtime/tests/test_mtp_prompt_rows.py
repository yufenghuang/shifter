"""The MTP block's working rows on SYCL: bounded, whatever prompt lengths a server has seen."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from shifter.recipes.shifter.qwen4_moe import sycl_mtp
from shifter.recipes.shifter.qwen4_moe.sycl_mtp import PROMPT_ROWS, WORKSPACE_BYTES, MtpEngine

WIDTH, ROW = 2048, 4 * 2048


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(sycl_mtp, "_submission", lambda weights: nullcontext())
    device = SimpleNamespace(create_rows=lambda elements: elements, copy_rows=lambda *_: None)
    engine = MtpEngine.__new__(MtpEngine)
    engine.program = SimpleNamespace(weights=SimpleNamespace(device=device), tap=1, tap_embedding=1, tap_count=0, _media=None)
    engine.width, engine.row, engine.depth, engine.max_rows = WIDTH, ROW, 3, 4
    engine.head = None
    engine._start_text()
    engine._scratch, engine._wide, engine._tap0_rows, engine.tap0 = {}, 0, None, 1

    def block(embedding, prior, tokens, start, kv_only):
        for name, elements in (("projected", WIDTH), ("normalized_prior", ROW), ("hidden_rows", ROW), ("pending", WIDTH),
                               ("hidden", WIDTH), ("gates", 4), ("index", 640)):
            engine._rows(name, tokens * elements)
    engine.block = block
    return engine


def test_many_prompt_lengths_keep_one_set_of_rows(engine):
    for name, elements in (("projected", WIDTH), ("hidden_rows", ROW)):
        engine._rows(name, elements)        # a decode step's
    step = dict(engine._scratch)
    residual = 4 * PROMPT_ROWS * ROW        # allocated by each call of the block
    for count in (655, 3556, 8192, 5864, 224, 592, 3632, *range(100, 8192, 331)):
        engine.program.tap_count = count
        engine.extend([0] * count, 0)
        assert 4 * sum(engine._scratch.values()) + residual <= WORKSPACE_BYTES
    assert step.items() <= engine._scratch.items()
