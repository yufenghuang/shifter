"""Assemble a general CUDA wheel and a staged Blackwell wheel of the same ABI."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from check_wheel import BLACKWELL_METADATA, CUDA_METADATA, blackwell_members, check_wheel
from combine_backend_wheels import write_wheel


def combine(general: Path, blackwell: Path, output_dir: Path) -> Path:
    if general.name != blackwell.name:
        raise ValueError("both inputs must use the same distribution, version and Python/platform tags")
    check_wheel(general, cuda=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / general.name
    if destination.exists():
        raise FileExistsError(destination)

    with ZipFile(general) as base, ZipFile(blackwell) as optimized:
        (record,) = (name for name in base.namelist() if name.endswith(".dist-info/RECORD"))
        info = record.removesuffix("RECORD")
        for name in ("METADATA", "WHEEL", "entry_points.txt"):
            if base.read(info + name) != optimized.read(info + name):
                raise ValueError(f"input wheel {name} files differ")
        architectures = json.loads(base.read(CUDA_METADATA)).get("cuda_architectures", [])
        if "80" not in architectures:
            raise ValueError("the general backend must include SM80 with forward-compatible PTX")
        members = blackwell_members(optimized, CUDA_METADATA)
        if set(base.namelist()) & (members | {BLACKWELL_METADATA}):
            raise ValueError("the general wheel already contains Blackwell backend files")
        for name in base.namelist():
            if name.startswith(("shifter/", "shifter_quant/")) and name.endswith(".py"):
                if base.read(name) != optimized.read(name):
                    raise ValueError(f"input wheel Python sources differ for {name}")

        with TemporaryDirectory(dir=output_dir) as directory:
            staged = Path(directory) / destination.name
            files = [(entry.filename, base.read(entry)) for entry in base.infolist() if not entry.is_dir() and entry.filename != record]
            files += [(name, optimized.read(name)) for name in sorted(members)] + [(BLACKWELL_METADATA, optimized.read(CUDA_METADATA))]
            write_wheel(staged, record, files)
            check_wheel(staged, cuda=True, blackwell=True)
            staged.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("general", type=Path)
    parser.add_argument("blackwell", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(combine(args.general, args.blackwell, args.output_dir))
