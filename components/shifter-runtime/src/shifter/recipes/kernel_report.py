"""What each physical GPU of an execution runs: the kernels chosen for its weights, those launched so far, and every fallback.

An engine or a stage supplies its own diagnostics:

    kernel_paths()   {region: {phase: {path: {weight format: projections}}}}, by the rules its dispatch uses. Asked once.
    kernel_runs()    (region, phase, path, format, reason, launches) of what it launched. A reason means a slower path was taken.
    kernel_passes()  {phase: passes}. A replayed graph or command buffer counts as a pass; its launches were counted when it
                     was recorded.
    device_name      as the driver gives it
    kernel_backend   the runtime that launches, if the placement names another (SYCL on an Intel card)

The last three are plain reads of counters: no lock, no device query, so a report may be taken while a step runs.
The phases are "prefill", "decode" and "verify". The path for any weight format is always called "general".
"""

GENERAL = "general"
PHASES = ("prefill", "decode", "verify")


class KernelReport:
    """The report of one engine on one device. ``placement`` is its StagePlacement."""

    def __init__(self, source, placement):
        self.source, self.placement = source, placement
        self._selected = self.device = None

    def _ask(self, name, empty):
        found = getattr(self.source, name, None)
        return (found() if callable(found) else found) or empty

    def selected(self):
        """Fixed once the weights are prepared; the first call may wait for the engine, so the launcher makes it."""
        if self._selected is None:
            self.device = {"backend": self._ask("kernel_backend", self.placement.backend),
                           "device_uuid": self.placement.device_uuid, "device": self._ask("device_name", "")}
            self._selected = self._ask("kernel_paths", {})
        return self._selected

    def data(self):
        selected, launched, fallbacks = self.selected(), {}, []
        for region, phase, path, codec, reason, count in self._ask("kernel_runs", ()):
            formats = launched.setdefault(region, {}).setdefault(phase, {}).setdefault(path, {})
            formats[codec] = formats.get(codec, 0) + count
            if reason:
                fallbacks.append({"region": region, "phase": phase, "path": path, "format": codec, "reason": reason,
                                  "launches": count})
        passes = self._ask("kernel_passes", {})
        return {
            "layers": [self.placement.first_layer, self.placement.stop_layer],
            "selected": selected, "launched": launched, "passes": dict(passes),
            "not_launched": unused(selected, launched, passes),
            "without_optimized_kernel": [
                {"region": region, "phase": phase, "formats": dict(paths[GENERAL])}
                for region, phases in selected.items() for phase, paths in phases.items() if GENERAL in paths],
            "fallbacks": sorted(fallbacks, key=lambda row: -row["launches"]),
        }


def by_device(reports):
    """One row for each physical GPU, with the layer ranges it runs: a card may hold several stages."""
    devices = {}
    for report in reports:
        stage, device = report.data(), report.device
        devices.setdefault((device["device_uuid"], device["backend"]), {**device, "stages": []})["stages"].append(stage)
    return list(devices.values())


def unused(selected, launched, passes):
    """The optimized kernels that are there and were not launched, of the phases that have run."""
    return [{"region": region, "phase": phase, "path": path, "formats": dict(formats)}
            for region, phases in selected.items() for phase, paths in phases.items() if passes.get(phase)
            for path, formats in paths.items()
            if path != GENERAL and path not in launched.get(region, {}).get(phase, {})]


def warnings(devices):
    """One line for each region of a GPU that has no optimized kernel for a weight format it holds."""
    return [f"{device['device'] or device['backend']} ({device['device_uuid']}), layers {stage['layers'][0]}-"
            f"{stage['layers'][1] - 1}: {row['region']} {row['phase']} has no optimized kernel for "
            f"{', '.join(sorted(row['formats']))}; the general one runs, which is much slower"
            for device in devices for stage in device["stages"] for row in stage["without_optimized_kernel"]]
