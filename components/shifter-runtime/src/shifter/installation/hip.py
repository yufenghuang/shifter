"""Settings of the HIP runtime. It reads them once, at the first HIP call of the process."""
import os

# Graph replay stays on the launch stream: branches on other hardware queues wait for each other.
RUNTIME_DEFAULTS = {"GPU_MAX_HW_QUEUES": "6", "DEBUG_HIP_FORCE_GRAPH_QUEUES": "1"}


def configure_runtime():
    for name, value in RUNTIME_DEFAULTS.items():
        os.environ.setdefault(name, value)
