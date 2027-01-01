"""Qwen4 speculation on a layer split: which card may draft, supply features or verify. No GPU is needed."""
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.recipes.shifter.qwen4_moe import speculative
from shifter.recipes.shifter.qwen4_moe.staged import speculation as qwen4
from shifter.recipes.shifter.qwen4_moe.staged.bindings import MODEL
from shifter.recipes.split import resolve as split
from shifter.recipes.split.speculation import draft_ms, verifier
from shifter.recipes.staged_speculation import StagedVerification

R9700, B70, A6000 = "00000000-0300-0000-0000-000000000000", "868023e2-0000-0000-0600-000000000000", "b6678f7a-8dc7-2233-1a8c-f86423406257"
UUIDS = {"hip": R9700, "sycl": B70, "cuda": A6000}


def resolve(backends, stops, monkeypatch, method="dflash2", limits=None, **settings):
    from uuid import UUID

    monkeypatch.setattr(qwen4.Qwen4Drafting, "drafter_bytes", lambda self, declaration, target, slots: 5 << 29)
    if method == "dflash2":
        settings["draft_model"] = __file__          # any readable file: the resolution only names it
    config = {"mtp_draft_layers": 1, "num_hidden_layers": 40, "vocab_size": 248320, "hidden_size": 2048, "hc_count": 4}
    context = SimpleNamespace(artifact=SimpleNamespace(metadata={"config": config}, path="model.gguf"))
    place = {name: settings.pop(name) for name in ("device", "backend") if name in settings}
    request = speculative.resolve({"speculative": {"method": method, **settings}}, config)
    return split.resolve_speculation(MODEL, MODEL.geometry(config), context, request, {"speculative": place}, [UUID(UUIDS[b]) for b in backends],
                                      backends, stops, 4, limits)


@pytest.mark.parametrize("backends, stops", [(("sycl", "cuda"), (24, 40)), (("hip", "sycl"), (20, 40)),
                                             (("sycl", "hip", "cuda"), (12, 24, 40)), (("hip", "sycl", "cuda"), (12, 26, 40)),
                                             (("cuda", "hip"), (20, 40)), (("cuda", "cuda"), (20, 40)),
                                             (("cuda",), (40,)), (("sycl",), (40,)), (("hip", "hip"), (20, 40))])
@pytest.mark.parametrize("drafts", ["hip", "sycl", "cuda"])
def test_any_card_drafts_for_any_verifying_chain(backends, stops, drafts, monkeypatch):
    found = resolve(backends, stops, monkeypatch, device=UUIDS[drafts], backend=drafts)
    assert found["card"].backend == drafts
    assert all(able.window == 8 for able in found["verifiers"])


def test_a_card_without_target_layers_needs_its_engine_named(monkeypatch):
    with pytest.raises(ValueError, match="speculative.backend"):
        resolve(("hip", "cuda"), (24, 40), monkeypatch, device=B70)


@pytest.mark.parametrize("last", ["hip", "sycl", "cuda"])
def test_mtp_runs_behind_any_engines_last_stage_and_nowhere_else(last, monkeypatch):
    first = "cuda" if last != "cuda" else "hip"
    assert resolve((first, last), (20, 40), monkeypatch, method="mtp")["card"].backend == last
    with pytest.raises(ValueError, match="shares state with layer 39"):
        resolve((first, last), (20, 40), monkeypatch, method="mtp", device=UUIDS[first])


def test_mtp_stays_beside_the_last_layer_whatever_verifies_before_it(monkeypatch):
    assert resolve(("sycl", "hip", "cuda"), (12, 24, 40), monkeypatch, method="mtp")["card"].backend == "cuda"


def test_a_final_stage_without_device_scores_writes_host_rows():
    class Bridge:
        def verify_slots(self, slots, windows, positions, scores, row_bytes):
            import ctypes
            assert row_bytes == 5 * 4
            rows = np.arange(len(slots) * len(windows[0]) * 5, dtype=np.float32)
            ctypes.memmove(scores, rows.ctypes.data, rows.nbytes)

    from contextlib import nullcontext
    execution = SimpleNamespace(bridge=Bridge(), _positions={0: 3, 1: 9}, vocabulary=5, _run_stages=nullcontext)
    rows, ids = StagedVerification(execution, None).verify_batch([0, 1], [[1, 2, 3], [4, 5, 6]])
    assert ids is None and rows.shape == (6, 5) and rows[5, 4] == 29


def test_a_sycl_drafter_on_a_cuda_card_is_declared_to_the_cuda_ledger(monkeypatch):
    import sys
    from types import SimpleNamespace

    from shifter.recipes.split.speculation import declare_to_cuda
    from shifter.recipes.types.cuda import devices

    held = []
    monkeypatch.setattr(devices, "cuda_device_uuids", lambda: ("aa", "bb"))
    monkeypatch.setitem(sys.modules, "shifter._cuda",
                        SimpleNamespace(ExternalDeviceMemory=lambda device, size: held.append((device, size)) or "held"))
    ledger = SimpleNamespace(used=3, limit=5)        # it grows to its limit when more sequences draft
    assert declare_to_cuda(SimpleNamespace(backend="cuda", device="bb"), ledger) == "held"
    assert declare_to_cuda(SimpleNamespace(backend="hip", device="cc"), ledger) is None
    assert declare_to_cuda(SimpleNamespace(backend="cuda", device="bb"), None) is None
    assert held == [(1, 5)]



def test_automatic_drafter_placement_passes_over_a_card_whose_limit_is_too_small(monkeypatch):
    split = ("hip", "cuda"), (24, 40), monkeypatch            # the drafter takes 2.5 GiB
    assert resolve(*split, limits=[16, 4])["card"].backend == "cuda"
    assert resolve(*split, limits=[16, 3])["card"].backend == "hip"
    with pytest.raises(ValueError, match="speculative.device.*2.5 GiB of that card's limit of 3 GiB"):
        resolve(*split, limits=[16, 3], device=A6000)           # a named card is refused, never replaced
    with pytest.raises(ValueError, match="no GPU of the split .*speculative.device"):
        resolve(*split, limits=[2, 3])


def test_every_engine_brings_its_own_verification_and_draft_times(monkeypatch):
    """A split adds the stages' times by their share of the layers; without one stage's times the round has none (R06)."""
    from shifter.recipes.drafting import Card, common_verification

    recipes = {"cuda": SimpleNamespace(supplied_rows=32, verify_ms={1: 8.0, 8: 12.0}, draft_ms={"dflash2": 1.0}),
               "hip": SimpleNamespace(supplied_rows=8, verify_ms={1: 6.0, 8: 20.0}, draft_ms={"dflash2": 3.0})}
    monkeypatch.setattr(qwen4, "native_recipe", recipes.__getitem__)
    for recipe in recipes.values():
        recipe.round_costs = {"dflash2": SimpleNamespace(pass_rows=8)}
    declaration = SimpleNamespace(method="dflash2", needs=SimpleNamespace(max_window=8))
    assert [draft_ms(MODEL.drafting, declaration, Card("a", name)) for name in ("cuda", "hip")] == [1.0, 3.0]
    assert draft_ms(MODEL.drafting, SimpleNamespace(method="mtp", needs=declaration.needs), Card("a", "cuda")) == 0.0

    def pair(hip_share):
        return common_verification([verifier(MODEL.drafting, "hip", hip_share, True, final=False),
                                    verifier(MODEL.drafting, "cuda", 1 - hip_share, True)])
    mixed = pair(0.25)
    assert mixed.greedy_rows[-1] == 8                       # the narrower stage bounds the window
    assert (mixed.cost(1), mixed.cost(8)) == (7.5, 14.0)
    assert pair(0.75).cost(8) == 18.0
    recipes["hip"].verify_ms = None
    assert pair(0.25).costs(8) == ()                        # not measured: the policy falls back to its cautious guess
