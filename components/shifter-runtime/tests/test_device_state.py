"""Native code must not keep one GPU's or context's state where another can see it.

The scan lists every mutable static, global and thread-local in native sources. State that is safe to share is
named below with the reason. Anything new fails until it moves to its device or context, or is added with a reason.
"""
from pathlib import Path
import re

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "shifter"
NATIVE = {".cpp", ".cu", ".h", ".cuh", ".hpp", ".inc", ".hip"}

DIAGNOSTIC = "opt-in diagnostics; does not choose work"
IMMUTABLE = "filled before main or once, then read-only"
SCOPED = "a pointer or flag an owner installs for one call on this thread"
KEYED = "one entry for each device or queue"
THREAD = "work the calling thread stages and consumes within one submission"
HOST = "host-only state, not tied to a GPU"

# path below src/shifter -> {name: reason}
ALLOWED = {
    "kernels/cuda/common/host/launch.h": {"cache": KEYED},
    "kernels/cuda/linear/library/prepare.cpp": {"active": SCOPED},
    "kernels/cuda/linear/pquant/a8_blas.cu": {"active_blas": SCOPED, "fallback": KEYED, "fallbacks": KEYED},
    "kernels/cuda/linear/pquant/balanced_a8.cuh": {"cached_device": KEYED, "resident_blocks": KEYED},
    "kernels/cuda/linear/pquant/dispatch.cu": {"active_verifier_schedule": SCOPED},
    "kernels/cuda/linear/pquant/outliers.cu": {"prepared_protection": SCOPED},
    "kernels/cuda/linear/projection/bf16/bf16_dispatch.cpp": {"handles": KEYED},
    "kernels/cuda/linear/projection/linear.cpp": {"projection_phase": SCOPED},
    "kernels/sycl/common/dependency.h": {"bound": SCOPED, "unbound": "conservative defaults outside every scope"},
    "recipes/shared/native/common/region_ledger.h": {"last": "numbers the regions of all cards, so that no card's ledger knows another one's"},
    "recipes/shared/native/common/resize.h": {"point": "one injected failure, planned and taken by a test"},
    "recipes/types/cuda/native/experts/bank.cpp": {"row_storage": HOST},
    "recipes/shifter/qwen4_moe/native/program_impl.h": {"load_ledger": HOST},
    "recipes/shifter/qwen4_moe/sycl_native/token_forward.cpp": {
        "bound": SCOPED, "started": DIAGNOSTIC, "warned": DIAGNOSTIC, "previous_end": DIAGNOSTIC,
        "total_us": DIAGNOSTIC, "calls": DIAGNOSTIC, "megabytes": DIAGNOSTIC, "totals": DIAGNOSTIC,
        "dumped": DIAGNOSTIC, "score_stats_calls": DIAGNOSTIC, "seen": DIAGNOSTIC, "reported": DIAGNOSTIC,
        "dump_calls": DIAGNOSTIC, "traced": DIAGNOSTIC, "dump_spec": DIAGNOSTIC, "probe": DIAGNOSTIC,
        "frames": DIAGNOSTIC, "counts": DIAGNOSTIC, "total": DIAGNOSTIC},
    "recipes/types/cuda/native/core/buffer.cpp": {"active_budget": SCOPED, "id": SCOPED},
    "recipes/types/cuda/native/core/device.cu": {"cached": KEYED},
    "recipes/types/cuda/native/core/device_memory.cpp": {"accounts": KEYED, "mutex": "guards the account table",
                                                            "recordings_here": "this thread's recordings on each card"},
    "recipes/types/cuda/native/core/nvtx.h": {"handle": DIAGNOSTIC},
    "recipes/types/cuda/native/core/startup.h": {"next": DIAGNOSTIC},
    "recipes/types/sycl/intel/engine/weights.cpp": {
        "inventory": SCOPED, "exact": HOST, "sycl_intel_backend": "an inline namespace, not state"},
    "recipes/types/sycl/intel/kernel.h": {
        "kernels": IMMUTABLE, "pairs": IMMUTABLE, "uses": IMMUTABLE, "table": IMMUTABLE, "mask": THREAD, "variant": DIAGNOSTIC},
    "recipes/types/sycl/intel/captured_pass.h": {"registered": "opt-in diagnostics: set before main by SHIFTER_NATIVE_REPLAY"},
    "recipes/types/sycl/intel/gpu/card.cpp": {
        "entries": "one entry for each kernel name: function pointers, the same for every card", "mutex": "guards the entries"},
    "recipes/types/sycl/intel/native/core/captured.cpp": {"registered": IMMUTABLE},
    "recipes/types/sycl/intel/kernels/stream_ahead.cpp": {"g_zero": "never written; volatile, so that the compiler keeps a read"},
}

# The HIP backend mirrors the CUDA sources file by file, so a mirrored file keeps the allowances of its origin.
MIRROR = (("/hip_native/", "/native/"), ("recipes/types/hip/", "recipes/types/cuda/"), ("kernels/hip/", "kernels/cuda/"),
          ("regions/shared/hip/", "regions/shared/cuda/"), ("processing/hip/", "processing/cuda/"))
ALLOWED["recipes/types/hip/native/core/chain.cpp"] = {"g_mutex": "guards the table beside it", "g_states": KEYED}

# Submission through our own HSA queues, reviewed 2026-12-29. The HSA runtime is one for the process: one address space, one queue
# numbering, one list of agents. What belongs to a card sits in a slot of its own or is found by an address, which names its card.
PROCESS = "the HSA runtime's own scope: one for the process, whatever the card"
ADDRESS = "found by address or handle, unique in the process; the entry names its card"
ONCE = "asked or said once in a process"
LAUNCH = "this thread's state between two calls of one launch or recording"
CACHE = "this thread's cache; an entry carries its card and the epoch it was read in"


def reviewed(**reasons):
    return {name: reason for reason, names in ((globals()[key], names) for key, names in reasons.items()) for name in names.split()}


ALLOWED["recipes/types/hip/native/aql/entry.cpp"] = {"mutex": "guards the table beside it", "streams": KEYED}
ALLOWED["recipes/types/hip/native/aql/radiance/device/directio.h"] = {
    "dio_progress": DIAGNOSTIC, "dio_progress_owner": DIAGNOSTIC}
ALLOWED["recipes/types/hip/native/core/launch_fences.cpp"] = reviewed(LAUNCH="has_record held own_acquire record unseen")
ALLOWED["recipes/types/hip/native/aql/radiance/device/aql.cpp"] = reviewed(
    # g holds the cards, a slot each. Its `faulted` ends every wait of the process: a fault on one AMD card stops work on another.
    PROCESS="g g_aql g_hip_streams_used g_vres_any g_vres_off pool have p r st making",
    KEYED="known ok g_stuck g_queue_free g_queue_next_slot",
    ADDRESS="g_live g_freed g_alloc_seq g_names g_pinned g_vmaps g_vres g_tape_retired",
    ONCE="once said told g_force_host_kargs",
    DIAGNOSTIC="g_cp_profiler g_fault_at g_mbind_errno g_stuck_watch",
    CACHE="t_cache t_loc t_loc_next t_left age g_stub_epoch g_loc_gen",
    LAUNCH="o t_err t_ours t_next_fence t_overlap t_token t_peer t_tape t_tape_pause",
) | dict.fromkeys("g_alloc_mu g_names_mu g_pinned_mu g_queue_slot_mu g_spare_mu g_stuck_mu g_tape_mu g_vres_mu".split(), "guards the table beside it")


def allowed(relative):
    origin = relative
    for hip, cuda in MIRROR:
        origin = origin.replace(hip, cuda)
    return ALLOWED.get(origin, {}).keys() | ALLOWED.get(relative, {}).keys()


DECLARATION = re.compile(
    r"^\s*(?:(?:inline|static|thread_local|extern)\s+)*(?:static|thread_local|inline)\s+(?P<body>[^;={(]*?[\w>\]*&]\s+[*&]*)"
    r"(?P<name>\w+)\s*(?:\[[^\]]*\]\s*)*(?:=|;|\{|,)")
GLOBAL = re.compile(r"^(?!using|return|namespace|struct|class|enum|template|typedef|extern|#)[A-Za-z_][\w:<>,\* ]*[\w>\*]\s+\**"
                    r"(?P<name>g_\w+)\s*(?:=|;|\{)")
SKIP = re.compile(r"\bconst(?:expr|eval|init)?\b(?!\s*std::byte\*)|__shared__|__constant__|__device__|__global__|\boperator\b")


def shared_state(text):
    names = set()
    for line in text.split("\n"):
        line = line.split("//")[0]
        match = GLOBAL.match(line) or DECLARATION.match(line)
        if match is None or SKIP.search(line[:match.start("name")]) or "getenv" in line:
            continue
        names.add(match["name"])
    return names


HIP_TYPE = "recipes/types/hip/"


@pytest.mark.parametrize("hip", (False, True), ids=("engine", "hip-type"))
def test_no_unreviewed_process_wide_state(hip):
    unreviewed = []
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in NATIVE or not path.is_file():
            continue
        relative = str(path.relative_to(SRC))
        if relative.startswith(HIP_TYPE) != hip:
            continue
        unreviewed += [f"{relative}: {name}" for name in sorted(shared_state(path.read_text(errors="ignore")))
                       if name not in allowed(relative)]
    assert not unreviewed, ("mutable state shared by every GPU and context (move it to its owner, or explain it in "
                            "ALLOWED):\n" + "\n".join(unreviewed))


def test_every_allowance_names_a_file_that_exists():
    assert not [path for path in ALLOWED if not (SRC / path).is_file()]


def test_the_scan_sees_the_defects_it_was_written_for():
    found = shared_state("\n".join((
        "SubmitFunction g_submit = nullptr;",
        "Trace g_trace;",
        "    static bool skip = false;",
        "    static const sycl::event* event = nullptr;",
        "    static int sms = 0;",
        "        static std::size_t scale_rows[2] = {};",
        "    thread_local BlasHandle fallback;",
        "    static constexpr int kSlots = 16;",
        "    static const bool enabled = std::getenv(\"X\") != nullptr;",
        "static int helper(int value) {")))
    assert found >= {"g_submit", "g_trace", "skip", "sms", "scale_rows", "fallback"}
    assert not found & {"kSlots", "enabled", "helper"}


def test_no_device_attribute_is_read_from_a_fixed_ordinal():
    pattern = re.compile(r"(?:cudaDeviceGetAttribute|cudaGetDeviceProperties|hipDeviceGetAttribute|hipGetDeviceProperties)"
                         r"\((?:[^;]*,)?\s*\d+\s*\)|\b(?:cuda|hip)SetDevice\(\s*\d+\s*\)|Device::cuda\(\s*\d+\s*\)")
    found = [f"{path.relative_to(SRC)}: {match[0]}" for path in SRC.rglob("*") if path.suffix in NATIVE
             for match in pattern.finditer(path.read_text(errors="ignore"))]
    assert not found, "\n".join(found)


def test_hip_unmaps_device_pages_in_one_place():
    """The card keeps the translations of an unmapped address until they are flushed. `unmap` in core/tiered.cu counts what the next map has
    to flush behind, so nothing may unmap beside it. The direct queues only pass the call on."""
    core = "recipes/types/hip/native/core/"
    calls = {str(path.relative_to(SRC)): len(re.findall(r"\bhipMemUnmap\(", re.sub(r"//.*", "", path.read_text(errors="ignore"))))
             for path in SRC.rglob("*") if path.suffix in NATIVE and "/aql/" not in str(path)}
    # The header adapts the call to integer addresses: its own name and the call it makes.
    assert {path: count for path, count in calls.items() if count} == {core + "tiered.h": 2, core + "tiered.cu": 1}
