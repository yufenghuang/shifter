"""Native MTP transaction parity with an actual Qwen4 checkpoint."""

import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("adaptive", ["0", "1"])
def test_qwen4_native_mtp_transactions(adaptive, monkeypatch):
    root = os.environ.get("SHIFTER_QWEN4_MODEL")
    if not root:
        pytest.skip("Set SHIFTER_QWEN4_MODEL to a Qwen4 release GGUF")
    import numpy as np
    import shifter

    if build := os.environ.get("SHIFTER_CUDA_BUILD"):
        shifter.__path__.append(build)
    from shifter import _cuda
    from shifter.processing.qwen4 import load_tokenizer

    # Adaptive proposals may be shorter than three drafts; greedy output must not change.
    tokenizer = load_tokenizer(Path(root))
    ids = tokenizer.encode_chat(
        [{"role": "user", "content": "List the first twelve months in order, each on its own line."}],
        {"enable_thinking": False},
    )
    model = _cuda.Qwen4Program(root, 0, 8192, 512, True, True, False, True, True, 3, adaptive_depth=adaptive != "0")

    def prefill():
        model.reset()
        model.execute(ids[:5], 0, [])
        return int(model.execute(ids[5:], 5, [len(ids) - 6]).argmax())

    pending = prefill()
    predicted = [pending]
    for round_index in range(12):
        proposals = model.draft(0, pending, 3)
        scores, _ = model.verify(0, [pending, *proposals])
        winners = scores.argmax(axis=1).tolist()
        accepted = next((i for i, token in enumerate(proposals) if token != winners[i]), len(proposals))
        keep = accepted + 1
        if round_index % 3 == 0:
            keep = min(keep, 2)
        model.commit(0, keep)
        predicted.extend(winners[:keep])
        pending = predicted[-1]

    pending = prefill()
    ordinary = [pending]
    for i in range(len(predicted) - 1):
        pending = model.execute_argmax([pending], len(ids) + i, 0)
        ordinary.append(pending)
    assert predicted == ordinary
    if adaptive == "1":
        return

    pending = prefill()
    proposals = model.draft(0, pending, 3)
    scores, _ = model.verify(0, [pending, *proposals])
    model.abort(0)
    assert model.frontier == len(ids)
    replay = model.draft(0, pending, 3)
    replay_scores, _ = model.verify(0, [pending, *replay])
    assert proposals == replay
    np.testing.assert_array_equal(scores, replay_scores)

    # Compare every dense verifier row (including rejected drafts) against a
    # causal run that has never received any later position in the window.
    pending = prefill()
    dense_rows = []
    for keep in (2, 4, 1):
        proposals = model.draft(0, pending, 3)
        candidates = [pending, *proposals]
        scores, _ = model.verify(0, candidates)
        dense_rows.append((candidates, scores.copy(), keep))
        model.commit(0, keep)
        pending = int(scores[keep - 1].argmax())
    prefix = []
    for candidates, scores, keep in dense_rows:
        prefill()
        for i, token in enumerate(prefix + candidates):
            actual = model.execute([token], len(ids) + i, [0])[0]
            if i >= len(prefix):
                np.testing.assert_array_equal(actual, scores[i - len(prefix)])
        prefix.extend(candidates[:keep])

    # Exercise a mixed dense/sparse window and reuse the same sparse graph at
    # different logical positions, including partial commits and zero-token aborts.
    from shifter.weights.adapters.ggml_qwen4 import reader_for
    text = reader_for(root).config
    boundary = text["indexer_budget"] + text["indexer_compress_ratio"] - 1
    length = boundary - 2
    prompt = (ids * ((length + len(ids) - 1) // len(ids)))[:length]

    def long_prefill(size=length):
        model.reset()
        for start in range(0, size, 512):
            batch = prompt[start:min(size, start + 512)]
            rows = [len(batch) - 1] if start + len(batch) == size else []
            logits = model.execute(batch, start, rows)
        return int(logits.argmax())

    # Exercise the dense path near its upper limit and across KV partition sizes.
    for dense_length in (127, 513, boundary - 4):
        pending = long_prefill(dense_length)
        candidates = [pending, *model.draft(0, pending, 3)]
        logits, _ = model.verify(0, candidates)
        model.abort(0)
        for i, token in enumerate(candidates):
            actual = model.execute([token], dense_length + i, [0])[0]
            np.testing.assert_array_equal(actual, logits[i], err_msg=f"dense frontier {dense_length}, row {i}")
    pending = long_prefill()
    verified_inputs = []
    reference_scores = []
    for keep in (2, 1, 3, 4, 2, 1):
        draft = model.draft(0, pending, 3)
        candidates = [pending, *draft]
        logits, _ = model.verify(0, candidates)
        model.abort(0)
        assert model.draft(0, pending, 3) == draft
        repeated, _ = model.verify(0, candidates)
        np.testing.assert_array_equal(logits, repeated)
        verified_inputs.extend(candidates[:keep])
        reference_scores.extend(logits[:keep].copy())
        model.commit(0, keep)
        pending = int(logits[keep - 1].argmax())
    long_prefill()
    for i, (token, expected) in enumerate(zip(verified_inputs, reference_scores)):
        actual = model.execute([token], length + i, [0])[0]
        np.testing.assert_array_equal(actual, expected)


def test_qwen4_native_slots_match_solo_sequences():
    """Interleaved prefill and MTP rounds in separate slots reproduce each solo greedy sequence."""
    root = os.environ.get("SHIFTER_QWEN4_MODEL")
    if not root:
        pytest.skip("Set SHIFTER_QWEN4_MODEL to a Qwen4 release GGUF")
    import shifter

    if build := os.environ.get("SHIFTER_CUDA_BUILD"):
        shifter.__path__.append(build)
    from shifter import _cuda
    from shifter.processing.qwen4 import load_tokenizer

    tokenizer = load_tokenizer(Path(root))
    texts = ["List the first twelve months in order, each on its own line.",
             "Write a short poem about the sea and the wind. " * 6,
             "Explain how a binary search works, step by step. " * 4]
    prompts = [tokenizer.encode_chat([{"role": "user", "content": t}], {"enable_thinking": False})
               for t in texts]
    chunk = 64
    model = _cuda.Qwen4Program(root, 0, 4096, chunk, True, True, False, True, True, 3, sequences=len(prompts))

    def prefill(slot, ids):
        for start in range(0, len(ids), chunk):
            part = ids[start:start + chunk]
            final = start + len(part) == len(ids)
            scores = model.execute(part, start, [len(part) - 1] if final else [], slot=slot)
            yield int(scores[0].argmax()) if final else None

    def mtp_round(slot, output):
        proposals = model.draft(slot, output[-1], 3)
        scores, _ = model.verify(slot, [output[-1], *proposals])
        winners = scores.argmax(axis=1).tolist()
        accepted = next((i for i, t in enumerate(proposals) if t != winners[i]), len(proposals))
        model.commit(slot, accepted + 1)
        output.extend(winners[:accepted + 1])

    solo = []
    for ids in prompts:
        model.reset(slot=0)
        output = [list(prefill(0, ids))[-1]]
        for _ in range(8):
            mtp_round(0, output)
        solo.append(output)
    for slot in range(len(prompts)):
        model.reset(slot=slot)
    streams = [prefill(slot, ids) for slot, ids in enumerate(prompts)]
    outputs = [None] * len(prompts)
    live = set(range(len(prompts)))
    while live:
        for slot in sorted(live):
            try:
                outputs[slot] = next(streams[slot])
            except StopIteration:
                live.discard(slot)
    outputs = [[token] for token in outputs]
    for _ in range(8):
        for slot in range(len(prompts)):
            mtp_round(slot, outputs[slot])
    for expected, actual in zip(solo, outputs):
        assert actual[:len(expected)] == expected[:len(actual)]
    for slot in range(len(prompts)):
        model.release(slot)
    assert model.free_kv_pages == model.kv_pages
