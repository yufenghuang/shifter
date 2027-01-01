"""Join wheels of the same sources, each built with its vendor's compiler, into one that holds all their backends.

    python tools/combine_backend_wheels.py CUDA.whl HIP.whl SYCL.whl --output-dir dist

The first wheel gives the metadata and the Quant library, and takes over what the others require at run time."""

import argparse
import base64
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from check_wheel import BLACKWELL_METADATA, CUDA_METADATA, SYCL_MODULES, check_wheel


def write_wheel(path, record, files):
    """A wheel of `files` (name, bytes) with a new RECORD."""
    rows = []
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as wheel:
        for name, data in files:
            wheel.writestr(name, data)
            digest = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            rows.append((name, "sha256=" + digest, str(len(data))))
        contents = StringIO(newline="")
        csv.writer(contents, lineterminator="\n").writerows(rows + [(record, "", "")])
        wheel.writestr(record, contents.getvalue())


def backends(wheel):
    compiled = {Path(name).name.partition(".")[0] for name in wheel.namelist() if name.startswith("shifter/") and name.endswith(".so")}
    return {"cuda": CUDA_METADATA in wheel.namelist(), "hip": "_hip" in compiled, "sycl": set(SYCL_MODULES) <= compiled}


def merge_requirements(metadata, other):
    """`metadata` with the unconditional requirements of ``other`` that it lacks: each backend brings its vendor's runtime packages."""
    lines, prefix = metadata.decode().splitlines(keepends=True), "Requires-Dist: "
    have = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    new = [line for line in other.decode().splitlines(keepends=True) if line.startswith(prefix) and ";" not in line and line not in lines]
    at = next((i for i in have if ";" in lines[i]), have[-1] + 1)
    return "".join(lines[:at] + new + lines[at:]).encode()


def combine(paths, output_dir):
    if len({path.name for path in paths}) != 1:
        raise ValueError("the wheels must have the same distribution, version and Python/platform tags")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / paths[0].name
    if destination.exists():
        raise FileExistsError(destination)
    held, files = dict.fromkeys(("cuda", "hip", "sycl"), False), {}
    for path in paths:
        with ZipFile(path) as wheel:
            mine = backends(wheel)
            check_wheel(path, **mine)
            if both := [name for name in held if held[name] and mine[name]]:
                raise ValueError(f"two wheels hold the {both[0]} backend")
            held = {name: held[name] or mine[name] for name in held}
            first = not files
            for entry in wheel.infolist():
                name = entry.filename
                if not first and name.endswith(".dist-info/METADATA"):
                    files[name] = merge_requirements(files[name], wheel.read(entry))
                if entry.is_dir() or (not first and not name.startswith("shifter/")):
                    continue
                data = wheel.read(entry)
                if files.setdefault(name, data) != data:
                    raise ValueError(f"the wheels differ in {name}")
    (record,) = (name for name in files if name.endswith(".dist-info/RECORD"))
    del files[record]
    with TemporaryDirectory(dir=output_dir) as directory:
        staged = Path(directory) / destination.name
        write_wheel(staged, record, files.items())
        check_wheel(staged, **held, blackwell=BLACKWELL_METADATA in files)
        staged.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wheels", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(combine(args.wheels, args.output_dir))
