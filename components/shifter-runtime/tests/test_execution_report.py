"""execution_report.py: what effectively runs each role on each GPU, and what the launcher and /v1/stats say about it."""
from types import SimpleNamespace

from shifter.recipes.execution_report import execution_rows, lines, vision_row
from shifter.recipes.kernel_report import KernelReport, by_device
from shifter.recipes.stages import StagePlacement
from shifter.runtime.service import InferenceService

KERNELS = {"experts": {"prefill": {"balanced matrix": {"SIQ3.50/SQ4/SQ8": 40}}, "decode": {"fused": {"SIQ3.50/SQ4/SQ8": 40}},
                       "verify": {"fused": {"SIQ3.50/SQ4/SQ8": 40}}},
           "attention": {"prefill": {"int8 matrix": {"SQ6": 40}}, "decode": {"format kernel": {"SQ6": 40}}, "verify": {"general": {"SQ6": 40}}}}


class Engine:
    kernel_backend, device_name = "sycl", "Intel Arc Pro B70"
    batch_size, capacity = 8192, 1

    def __init__(self, runs=(), **more):
        self.runs = list(runs)
        self.__dict__.update(more)

    kernel_paths = staticmethod(lambda: KERNELS)
    kernel_runs = lambda self: self.runs
    kernel_passes = lambda self: {"prefill": 1, "decode": 3}

    def kernel_report(self):
        return by_device([KernelReport(self, StagePlacement("sycl", "97", 0, 40, 0, 0))])

    def memory_statistics(self):
        return {"residency_hits": 90, "residency_misses": 10, "device_buffer_limit_bytes": 24, "device_buffer_live_bytes": 20,
                "device_buffer_peak_bytes": 23, "device_uncharged_bytes": 1, "device_loading_peak_bytes": 25,
                "resident_weights_bytes": 18, "prepared_weights_bytes": 2}


def by_role(rows):
    return {row["role"]: row for row in rows}


def test_each_role_names_its_device_formats_arithmetic_and_width():
    engine = Engine(mtp=SimpleNamespace(depth=7, method="dflash2", external=None), drafter_record=lambda: {
        "api": "sycl", "checkpoint": "Q8_0", "weights": "INT8 codes of the file", "activations": "FP16"})
    rows = by_role(execution_rows(engine))
    assert list(rows) == ["target prefill", "ordinary decode", "verification", "drafter", "expert residency", "memory"]
    assert all(row["device_uuid"] == "97" and row["backend"] == "sycl" for row in rows.values())
    prefill, decode, verify, drafter = (rows[name] for name in ("target prefill", "ordinary decode", "verification", "drafter"))
    assert (prefill["arithmetic"], prefill["width"], prefill["passes"]) == (["INT8"], 8192, 1)
    assert (decode["arithmetic"], decode["quantization"]) == (["BF16"], ["SIQ3.50/SQ4/SQ8", "SQ6"])
    assert verify["width"] == 8 and [row["region"] for row in verify["fallbacks"]] == ["attention"]
    assert (drafter["method"], drafter["quantization"], drafter["arithmetic"], drafter["width"]) == ("dflash2", "Q8_0", "FP16", 7)
    engine.drafter_record = lambda: {"api": "cuda", "device": "nvidia", "device_uuid": "97"}       # a split names the vendor
    assert by_role(execution_rows(engine))["drafter"]["device"] == "Intel Arc Pro B70"
    assert rows["expert residency"]["residency_misses"] == 10 and rows["memory"]["peak_bytes"] == 23
    assert (rows["memory"]["weight_bytes"], rows["memory"]["prepared_weight_bytes"]) == (18, 2)
    assert (rows["memory"]["uncharged_bytes"], rows["memory"]["loading_peak_bytes"]) == (1, 25)


def test_a_pass_with_int8_and_bf16_products_names_both():
    engine = Engine([("experts", "decode", "narrow pass int8", "SIQ3.50/SQ4/SQ8", "", 40)])
    decode = by_role(execution_rows(engine))["ordinary decode"]
    assert decode["arithmetic"] == ["BF16", "INT8"] and decode["kernels"]["experts"] == ["narrow pass int8"]


def test_a_launched_fallback_replaces_what_was_selected_and_keeps_its_reason():
    engine = Engine([("experts", "prefill", "general", "SIQ3.50/SQ4/SQ8", "the expert weights are in RAM", 5)])
    rows = by_role(execution_rows(engine))
    assert "verification" not in rows and "drafter" not in rows         # nothing speculates
    assert rows["target prefill"]["kernels"] == {"experts": ["general"], "attention": ["int8 matrix"]}
    assert rows["target prefill"]["fallbacks"][0]["reason"] == "the expert weights are in RAM"
    (line,) = [line for line in lines(rows.values()) if line.startswith("Target prefill")]
    assert "Intel Arc Pro B70 (sycl)" in line and "FALLBACK experts SIQ3.50/SQ4/SQ8: the expert weights are in RAM" in line


def test_statistics_carry_the_roles_and_do_not_hold_the_admission_lock():
    service = InferenceService.__new__(InferenceService)
    held = []

    class Lock:
        __enter__ = lambda self: held.append(1)
        __exit__ = lambda self, *error: held.pop() and None

    def report():
        assert not held, "the report was made under the lock that admits requests"
        return execution_rows(Engine())

    service._lock, service.resources, service.owners = Lock(), [], [SimpleNamespace(execution_report=report)]
    service.scheduler = SimpleNamespace(snapshot=dict)
    vision = {"kind": "vision_encoder", "device": "RTX A6000", "device_uuid": "a6", "backend": "cuda", "projector_quant": "SQ8", "precision": "int8"}
    service._vision_services = lambda: [SimpleNamespace(statistics=lambda: vision)]
    service.server = SimpleNamespace(data=dict)
    service.run_id, service.started, service.virtual, service.logical, service.deployments = "r", 0, {}, {}, {}
    (found,) = [row for row in service.statistics()["resources"] if row["kind"] == "execution"]
    assert [row["role"] for row in found["roles"]] == ["target prefill", "ordinary decode", "expert residency", "memory", "vision"]
    assert vision_row(vision)["arithmetic"] == "int8"


def test_the_drafter_row_names_what_the_draft_head_scores_and_how():
    from shifter.recipes.draft_head import DraftHead, describe

    def drafter(tokens, bits):
        head = describe(DraftHead(tokens, 1024 if tokens else 0), bits)
        engine = Engine(mtp=SimpleNamespace(depth=3, method="mtp", external=None),
                        drafter_record=lambda: {"checkpoint": "the MTP block of the model file", "activations": "INT8", **head})
        return by_role(execution_rows(engine))["drafter"]

    row = drafter(65536, 6)
    assert (row["head_tokens"], row["context_tokens"], row["candidates"]) == (65536, 1024, 32)
    assert row["screen"] == "2-bit proxy, INT8 activations" and row["refinement"] == "best 32, SQ6 weights"
    full = drafter(0, 6)            # the whole vocabulary is scored directly: no proxy and nothing to refine
    assert full["head"] == "all tokens" and not {"screen", "refinement", "context_tokens"} & full.keys()


def test_verification_says_how_the_output_head_is_scored():
    state = dict(setting=1, bits=6, verifies=True, whole=True, on_card=True, experts_on_card=True, kernel=True, needed=10, room=10, bytes=9)
    drafter = SimpleNamespace(depth=7, method="dflash2", external=None)
    rows = by_role(execution_rows(Engine(mtp=drafter, screened_head_state=state)))
    assert rows["verification"]["output head"]["head"] == "greedy rows screened"
    assert "output head" not in rows["target prefill"]
    rows = by_role(execution_rows(Engine(mtp=drafter, screened_head_state={**state, "experts_on_card": False, "bytes": 0})))
    assert rows["verification"]["output head"]["not screened"] == "experts in RAM need the memory"
    assert "output head" not in by_role(execution_rows(Engine(mtp=drafter)))["verification"]


# --- a split: who holds what, in the order of its stages

class Split:
    """Three stages. ``head`` is what the bridge says of the output head."""
    device_addresses = {"A" * 32: "0000:0c:00.0"}
    mtp = None

    def __init__(self, ranges, effective, drafter=None):
        stops = (0, 16, 28, 40)
        self.stages = [SimpleNamespace(placement=StagePlacement(backend, letter * 32, stops[i], stops[i + 1], 0, 0))
                       for i, (backend, letter) in enumerate((("cuda", "A"), ("hip", "B"), ("sycl", "C")))]
        self.bridge = SimpleNamespace(head_ranges=ranges)
        self.effective, self.drafter = effective, drafter

    def component_bindings(self):
        return {"transport": {"lm_head": {"requested": "divided", "effective": self.effective}}}


def split_lines(split, drafter=None):
    from shifter.recipes.execution_report import _placement_rows
    from shifter.runtime.devices import device_uuid

    devices = [{"device": f"GPU {letter}", "device_uuid": letter * 32, "backend": "x"} for letter in "ABC"]
    memory = [{"role": "memory", "layers": [0, 16], "used_bytes": 8 << 30, "limit_bytes": 44 << 30}]
    assert device_uuid("A" * 32)
    return list(lines(list(_placement_rows(split, devices, memory, drafter))))


def test_a_split_names_for_each_stage_its_gpu_layers_head_rows_drafter_and_memory():
    drafter = {"device": "GPU B", "device_uuid": "B" * 32, "backend": "hip"}
    first, second, third, head = split_lines(Split([(0, 0, 124160), (2, 124160, 248320)], {"greedy steps": "divided", "prompts": "whole"}), drafter)
    assert first == ("Placement | stage 1 of 3 | GPU A (cuda, 0000:0c:00.0) | layers [0, 16), 16 of them | output head rows [0, 124,160) | "
                     "8.0 GiB of at most 44.0")
    assert "no output head rows | drafter" in second and "drafter" not in first + third and "rows [124,160, 248,320)" in third
    assert head == "Output head | divided in greedy steps; the last GPU scores all rows in prompts"


def test_a_head_division_without_effect_is_said_and_the_usual_head_is_not_mentioned_twice():
    *_, head = split_lines(Split([(1, 0, 248320)], {"prompts": "whole", "verification": "whole"}))
    assert "the division is not used with these settings" in head
    rows = split_lines(Split(None, {"prompts": "whole"}))
    assert len(rows) == 3 and "the whole output head" in rows[2] and "no output head rows" in rows[0]
