"""kernel_report.py: what `shifter serve` says about the kernels of each physical GPU, single or split."""
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from shifter.recipes.kernel_report import warnings
from shifter.recipes.stages import StagedExecution, StagePlacement
from shifter.runtime.service import InferenceService


class Engine:
    """The diagnostics of one stage. ``step`` launches as a native dispatch would."""

    def __init__(self, name, paths, backend=None):
        self.name, self.paths, self.asked = name, paths, 0
        self.runs, self.passes = {}, {}
        if backend:
            self.kernel_backend = backend

    def device_name(self):
        return self.name

    def kernel_paths(self):
        self.asked += 1
        return self.paths

    def kernel_runs(self):
        return [(*key, count) for key, count in self.runs.items()]

    def kernel_passes(self):
        return self.passes

    def step(self, phase, *launches):
        self.passes[phase] = self.passes.get(phase, 0) + 1
        for region, path, codec, reason in launches:
            key = region, phase, path, codec, reason
            self.runs[key] = self.runs.get(key, 0) + 1


class Bridge:
    def drain(self):
        pass


def experts(prefill, decode, verify, codec="SIQ3.50/SQ4/SQ8", count=10):
    return {"experts": {phase: {path: {codec: count}} for phase, path in
                        (("prefill", prefill), ("decode", decode), ("verify", verify))}}


def split(*stages):
    built = [SimpleNamespace(placement=StagePlacement(backend, device, first, stop, 0, 0), diagnostics=engine)
             for backend, device, first, stop, engine in stages]
    return StagedExecution(built, Bridge(), None, context_size=64, batch_size=8, vocabulary=16, min_prefill=2, close=lambda: None)


@pytest.fixture
def three():
    cuda = Engine("RTX A6000", experts("direct grouped int8", "fused", "fused"))
    amd = Engine("Radeon AI PRO R9700", experts("balanced matrix", "fused", "general", "SIQ4.25/SQ5/SQ9"))
    intel = Engine("Arc Pro B70", experts("grouped matrix", "fused", "fused"), backend="sycl")
    return SimpleNamespace(cuda=cuda, amd=amd, intel=intel, execution=split(
        ("cuda", "a6", 0, 14, cuda), ("hip", "97", 14, 28, amd), ("sycl", "b7", 28, 40, intel)))


def test_every_gpu_of_a_split_names_its_backend_device_layers_and_kernels(three):
    report = three.execution.kernel_report()
    assert [(d["backend"], d["device_uuid"], d["device"], d["stages"][0]["layers"]) for d in report] == [
        ("cuda", "a6", "RTX A6000", [0, 14]), ("hip", "97", "Radeon AI PRO R9700", [14, 28]),
        ("sycl", "b7", "Arc Pro B70", [28, 40])]
    assert report[1]["stages"][0]["selected"]["experts"]["prefill"] == {"balanced matrix": {"SIQ4.25/SQ5/SQ9": 10}}
    assert three.execution.kernel_paths()["b7"]["experts"]["decode"] == {"fused": {"SIQ3.50/SQ4/SQ8": 10}}


def test_an_available_kernel_is_not_reported_as_launched_until_it_was(three):
    def stage():
        return three.execution.kernel_report()[0]["stages"][0]

    assert stage()["launched"] == {} and stage()["not_launched"] == []          # nothing ran, so nothing is missing
    three.cuda.step("decode", ("experts", "fused", "SIQ3.50/SQ4/SQ8", ""))
    three.cuda.step("prefill", ("experts", "grouped int8", "SIQ3.50/SQ4/SQ8", ""))
    seen = stage()
    assert seen["launched"]["experts"]["decode"] == {"fused": {"SIQ3.50/SQ4/SQ8": 1}}
    assert seen["passes"] == {"decode": 1, "prefill": 1}
    assert seen["not_launched"] == [
        {"region": "experts", "phase": "prefill", "path": "direct grouped int8", "formats": {"SIQ3.50/SQ4/SQ8": 10}}]
    assert seen["fallbacks"] == []


def test_a_fallback_is_counted_with_its_reason_on_the_gpu_it_happened_on(three):
    for _ in range(3):
        three.amd.step("verify", ("experts", "general", "SIQ4.25/SQ5/SQ9", "the expert weights are in RAM"))
    three.amd.step("prefill", ("attention", "general", "SQ5", "no kernel for this format, shape or device"))
    cuda, amd, intel = three.execution.kernel_report()
    assert amd["stages"][0]["fallbacks"][0] == {
        "region": "experts", "phase": "verify", "path": "general", "format": "SIQ4.25/SQ5/SQ9",
        "reason": "the expert weights are in RAM", "launches": 3}
    assert len(amd["stages"][0]["fallbacks"]) == 2
    assert not cuda["stages"][0]["fallbacks"] and not intel["stages"][0]["fallbacks"]


def test_a_format_without_an_optimized_kernel_is_warned_about_before_any_request(three):
    (line,) = warnings(three.execution.kernel_report())
    assert "Radeon AI PRO R9700 (97), layers 14-27: experts verify" in line and "SIQ4.25/SQ5/SQ9" in line


def test_two_stages_on_one_card_are_one_gpu():
    first, last = Engine("RTX 5090", experts("grouped int8", "fused", "fused")), Engine("RTX 5090", {})
    other = Engine("RTX 5090", {})
    report = split(("cuda", "x", 0, 10, first), ("cuda", "y", 10, 30, other), ("cuda", "x", 30, 40, last)).kernel_report()
    assert [(d["device_uuid"], [s["layers"] for s in d["stages"]]) for d in report] == [
        ("x", [[0, 10], [30, 40]]), ("y", [[10, 30]])]


def test_the_report_waits_for_no_step_and_asks_for_the_paths_once(three):
    three.execution.kernel_report()
    done = threading.Event()

    def read():
        three.execution.kernel_report()
        done.set()

    with three.execution._lock:         # a step holds this for as long as it runs
        threading.Thread(target=read, daemon=True).start()
        assert done.wait(5), "the report waited for the running step"
    assert three.cuda.asked == three.amd.asked == three.intel.asked == 1


def test_a_stage_without_diagnostics_is_still_listed():
    (device,) = split(("cuda", "x", 0, 4, None)).kernel_report()
    assert device["device_uuid"] == "x" and device["stages"][0]["selected"] == {}


def test_the_server_statistics_carry_the_live_report(three):
    service = InferenceService.__new__(InferenceService)
    service._lock, service.resources, service.owners = threading.RLock(), [], [SimpleNamespace(
        kernel_report=three.execution.kernel_report), SimpleNamespace()]
    service.scheduler = SimpleNamespace(snapshot=dict)
    service._vision_services = list
    service.server = SimpleNamespace(data=dict)
    service.run_id, service.started, service.virtual, service.logical, service.deployments = "r", 0, {}, {}, {}
    three.intel.step("decode", ("experts", "fused", "SIQ3.50/SQ4/SQ8", ""))
    (kernels,) = [row for row in service.statistics()["resources"] if row["kind"] == "kernels"]
    assert kernels["devices"][2]["stages"][0]["launched"]["experts"] == {"decode": {"fused": {"SIQ3.50/SQ4/SQ8": 1}}}


NATIVE = r"""
#include "shifter/recipes/shared/native/common/kernel_runs.h"
#include <cstdio>
#include <thread>
using shifter_native::KernelRuns;
int main() {
    static KernelRuns runs;
    const char* region = "other";
    std::atomic<bool> stop{false};
    std::atomic<bool> torn{false};
    std::thread reader([&] {        // a statistics request while steps run
        while (!stop) for (const auto& row : runs.rows())
            if (std::get<0>(row).empty() || std::get<2>(row).empty() || !std::get<5>(row)) torn = true;
    });
    for (int step = 0; step < 100000; ++step) {
        runs.begin(step % 3 == 0 ? KernelRuns::Verify : KernelRuns::Decode);
        {
            shifter_native::KernelRegion scope(region, "experts");
            runs.ran(region, "fused", nullptr, 14, 4, 9);
        }
        if (step % 3 == 0) runs.ran(region, "general", "no kernel", 16);
    }
    stop = true;
    reader.join();
    for (const auto& [r, phase, path, format, why, count] : runs.rows())
        std::printf("%s|%s|%s|%s|%s|%llu\n", r.c_str(), phase.c_str(), path.c_str(), format.c_str(), why.c_str(), (unsigned long long)count);
    std::printf("verify=%llu lost=%llu torn=%d\n", (unsigned long long)runs.passes()["verify"], (unsigned long long)runs.lost(), int(torn));
}
"""


def test_the_native_record_counts_launches_while_another_thread_reads(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    source = tmp_path / "runs.cpp"
    source.write_text(NATIVE)
    include = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([compiler, "-std=c++20", "-O1", "-pthread", f"-I{include}", source, "-o", tmp_path / "runs"], check=True)
    out = subprocess.run([tmp_path / "runs"], check=True, capture_output=True, text=True).stdout.splitlines()
    assert out == ["experts|decode|fused|SIQ3.50/SQ4/SQ9||66666", "experts|verify|fused|SIQ3.50/SQ4/SQ9||33334",
                   "other|verify|general|BF16|no kernel|33334", "verify=33334 lost=0 torn=0"]


def test_the_record_takes_no_lock_and_queries_no_device():
    header = Path(__file__).resolve().parents[1] / "src/shifter/recipes/shared/native/common/kernel_runs.h"
    code = "\n".join(line.partition("//")[0] for line in header.read_text().splitlines())
    assert not [word for word in ("mutex", "lock_guard", "fetch_add", "compare_exchange", "vk", "cuda", "sycl") if word in code]
