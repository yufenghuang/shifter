"""A sequence that goes on from a kept prefix: the target's checkpoint and the text that a drafter of its own followed (recipes.contracts.SequenceCheckpoint)."""
from types import SimpleNamespace as Fake

import pytest

from shifter.recipes.drafting import NoDrafter
from shifter.recipes.contracts import SequenceCheckpoint
from shifter.recipes.features import FeatureCollector, FeatureSpec
from shifter.recipes.proposals import CandidateDrafter, ProposalStrategy
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning
from shifter.recipes.shifter.qwen4_moe.staged.dflash2 import _Sequence

TARGET = Fake(position=5, size_bytes=100)


def drafter(slots=2):
    made = CandidateDrafter(0, 3, ProposalStrategy(Tuning(), Fake(takes_trees=False)))
    made.sequences = [_Sequence(Fake(), made.strategy.policy(())) for _ in range(slots)]
    return made


def test_a_block_drafter_goes_on_behind_the_kept_text():
    made = drafter()
    made.extend(0, [1, 2, 3, 4], 0)
    made.commit(0, [5])
    kept = SequenceCheckpoint.of(TARGET, made, 0)
    assert (kept.position, kept.size_bytes, kept.drafter.text) == (5, 140, (1, 2, 3, 4, 5))
    made.extend(0, [6], 5)                          # the kept text is a copy
    made.extend(1, [9] * 7, 0)                      # what the other sequence read before
    kept.resume(made, 1)
    sequence = made.sequences[1]
    assert sequence.history == [1, 2, 3, 4, 5]
    assert sequence.first == sequence.ctx_end == sequence.synced == 5       # no context below: none of the slot's old rows is read
    made.extend(1, [7, 8], 5)                       # the prompt goes on behind it
    assert sequence.history == [1, 2, 3, 4, 5, 7, 8] and kept.drafter.text == (1, 2, 3, 4, 5)
    made.reset(1)
    assert sequence.first == sequence.ctx_end == 0


def test_a_drafter_that_lost_the_text_is_no_checkpoint():
    made = drafter()
    made.extend(0, [1, 2, 3], 0)
    with pytest.raises(RuntimeError, match="does not follow"):
        SequenceCheckpoint.of(TARGET, made, 0)


@pytest.mark.parametrize("follower", [None, NoDrafter()])
def test_without_a_drafter_of_its_own_only_the_target_is_kept(follower):
    kept = SequenceCheckpoint.of(TARGET, follower, 0)
    assert kept.drafter is None and kept.size_bytes == 100
    kept.resume(follower, 0)


def test_features_go_on_at_the_position():
    kernels = [Fake(capture_features=lambda *_: 64, read_features=lambda *_: None)]
    collector = FeatureCollector(FeatureSpec((0,), "rows", 4, 32), [Fake(first_layer=0, stop_layer=1)], kernels, 1, 8)
    collector.commit(0, 0, 9)
    collector.resume(0, 5)
    collector.commit(0, 5, 3)
    assert collector.committed(0) == 8
    with pytest.raises(ValueError, match="committed up to 8"):
        collector.commit(0, 5, 1)
    collector.close()


def test_a_b70_checkpoint_copies_only_new_keys_and_goes_back():
    """The bytes come back where they were; a second checkpoint of the sequence shares the keys of the first."""
    from shifter.recipes.shifter.qwen4_moe import sycl_checkpoint as checkpoint

    log = []
    device = Fake(begin_export=lambda: None, finish_export=lambda: None, export_gdn=lambda state, slot: b"S" * 6 + b"H" * 2, export_ple=lambda state, slot: b"E" * 4,
                  export_attention=lambda state, first, last: log.append(("export", first, last)) or bytes([last]) * (last - first),
                  export_index=lambda index, last: b"I" * last,
                  import_attention=lambda state, first, data: log.append(("keys", state, first, len(data))),
                  import_index=lambda index, last, data: log.append(("index", index, last, len(data))),
                  _import_prefill=lambda *args: log.append(("state", args[4], args[5], args[6], args[7])))

    def program(positions):
        gdn = Fake(sequence_bytes=8, _prefill_buffers=lambda slot: [(0, 0, 0, 6), (0, 0, 0, 2)])
        made = Fake(positions=positions, weights=Fake(device=device), config={"num_key_value_heads": 2}, _kept_prefix={}, _failed=False, changes=0, _ple="ple",
                    _history=[(8, 9), ()], _gdn_layers={0: (gdn, None)}, _attn_states={(1, slot): (f"kv{slot}", f"index{slot}") for slot in (0, 1)})
        made._gdn_entry, made._ple_state = made._gdn_layers.get, lambda: "ple"
        made._attention_state = lambda layer, slot: made._attn_states[layer, slot]
        return made

    target = program([5, 0])
    assert checkpoint.save(target, 0, 5 * 516 * 2 + 7) is None              # over the budget
    first = checkpoint.save(target, 0, 1 << 20)
    target.positions[0] = 9
    second = checkpoint.save(target, 0, 1 << 20)
    assert log == [("export", 0, 5), ("export", 5, 9)] and second.keys[0] is first.keys[0]
    assert (second.position, second.size_bytes) == (9, 4 + 8 + 9 + 9)
    log.clear()
    checkpoint.restore(target, 1, second)
    assert log == [("state", 9, b"S" * 6, b"H" * 2, 1), ("state", 9, b"E" * 4, b"", 1), ("keys", "kv1", 0, 5), ("keys", "kv1", 5, 4), ("index", "index1", 9, 9)]
    assert target.positions == [9, 9] and target._history[1] == (8, 9) and not target._failed
    with pytest.raises(ValueError, match="fresh sequence"):
        checkpoint.restore(target, 1, second)
    log.clear()
    del first, second                                                       # the prefix cache dropped both: nothing keeps their bytes
    target.positions[0] = 10
    checkpoint.save(target, 0, 1 << 20)
    assert log == [("export", 0, 10)]


def test_the_b70_block_drafter_saves_and_resumes_its_text():
    from shifter.recipes.shifter.qwen4_moe.sycl_dflash2 import DflashEngine

    engine = Fake(history=[5, 6, 7], launch_pending_restore=lambda batched: None, first=0, ctx_end=2)
    engine.reset = lambda: engine.__dict__.update(history=[], first=0, ctx_end=0)
    kept = DflashEngine.save(engine)
    engine.history = [1]
    DflashEngine.resume(engine, 0, kept)
    assert kept.text == (5, 6, 7) and (engine.history, engine.first, engine.ctx_end) == ([5, 6, 7], 3, 3)


def test_the_native_prefill_reads_the_finished_keys_of_the_index_before_their_rotation():
    import numpy as np

    from shifter.recipes.shifter.qwen4_moe.sycl_checkpoint import KEY, bf16, index_keys
    keys = np.random.default_rng(3).standard_normal((5, KEY)).astype(np.float32)
    sign = np.array([[(-1) ** bin(i & j).count("1") for j in range(KEY)] for i in range(KEY)], np.float32)
    turned = keys @ sign * np.float32(KEY ** -0.5)
    gains = (np.abs(turned).max(1) / 127).astype(np.float16)
    codes = np.rint(np.clip(turned / gains[:, None], -127, 127)).astype(np.int8)
    data = codes.tobytes() + gains.tobytes() + bytes(2)                             # the engine keeps the scales in whole words
    found = (index_keys(data, 5).astype(np.uint32) << 16).view(np.float32)
    assert np.abs(found - keys).max() < 0.03
    assert bf16(np.array([1.0, -2.5], np.float32)).tolist() == [0x3f80, 0xc020]


def test_a_prompt_behind_kept_state_goes_on_in_the_native_prefill():
    """A chat's next turn: 4,044 new tokens took 924 ms in the general prefill, because the native session had not begun that prompt."""
    from types import SimpleNamespace

    import numpy as np

    from shifter.recipes.shifter.qwen4_moe import sycl, sycl_prefill
    log, execution = [], object.__new__(sycl.SyclExecution)
    stage = object.__new__(sycl_prefill.StagePrefill)
    stage.held, stage.last_stage, stage.runs = None, True, {}
    stage.session = SimpleNamespace(chunk_end=lambda: 0)
    stage.program = execution.program = SimpleNamespace(chunk_prefill=stage, capacity=32768, positions=[7063], cancel_ahead=lambda: None, settle_drafter=lambda: None)

    def take_over(slot):
        log.append(("take over", slot))
        stage.held, stage.session.chunk_end = slot, lambda: 7168
    stage.take_over = take_over
    stage.run = lambda slot, ids, start, rows, outputs: log.append(("native", start, len(ids), outputs)) or [[0.5]]
    execution._program_prefill = lambda slot, ids, start, selected, speculative: log.append(("general", start, len(ids), len(selected))) or []
    execution.context_size, execution.capacity, execution._prompt_paths, execution.speculative_program = 32768, 1, {}, None
    execution._native_prefill = SimpleNamespace(min_tokens=32, last={})
    assert execution._native_scores(0, [1] * 4044, 7063, np.array([4043]), False) == [[0.5]]
    assert log == [("general", 7063, 105, 0), ("take over", 0), ("native", 7168, 3939, (3938,))]
    assert stage.lead(0, 7168, 600, [599]) is None                                  # held: it just goes on
    stage.held = None
    assert stage.lead(0, 7063, 500, [499]) is None and stage.lead(0, 7168, 600, [599]) == 0
    assert stage.lead(0, 7063, 4044, [5]) is None                                   # scores inside the prompt


def test_an_export_that_fails_leaves_no_copy_under_way(tmp_path):
    """The pinned ring and the sequence's memory are reused after a failed export: no queued copy may still touch them."""
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    program = tmp_path / "staged_download"
    subprocess.run(["g++", "-std=c++20", "-O1", "-pthread", f"-I{root / 'src'}", str(root / "tests/native/staged_download.cpp"), "-o", str(program)], check=True)
    done = subprocess.run([program], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
