"""Write the launcher manifest for verified GitHub release assets."""
import argparse
import json
from pathlib import Path
import shutil

from verify_wheels import PLATFORM, SYSTEM_SOURCES, read_manifest, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="verified release build directory")
    parser.add_argument("--python-archive", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    build, wheels = read_manifest(args.output)
    version = build["version"]
    filename = f"shifter_runtime-{version}-cp312-cp312-{PLATFORM}.whl"
    wheel, = (path for path in wheels if path.name == filename)
    paths = {"wheel": wheel, "python": args.python_archive}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"missing asset: {path}")
    args.assets.mkdir(parents=True, exist_ok=False)
    # Publish sources alongside the wheel without making the launcher download them.
    shutil.copyfile(args.output / SYSTEM_SOURCES, args.assets / SYSTEM_SOURCES)
    target = {}
    for kind, path in paths.items():
        copied = args.assets / path.name
        shutil.copyfile(path, copied)
        target[kind] = {"name": copied.name, "sha256": sha256_file(copied)}
    manifest = {"schema": 1, "tag": f"v{version}", "targets": {"linux-x86_64-cuda": target}}
    (args.assets / "runtime-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
