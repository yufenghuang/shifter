# SPDX-License-Identifier: Apache-2.0
"""Rewrite the supported SM120 MMA instruction encoding for E0M3 operands."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


SASS_ENCODING = re.compile(
    r"OMMA\.SF\.16864\.F32\.E2M1\.E2M1\.UE4M3\.4X[^\n]*?/"
    r"\* 0x([0-9a-f]{16}) \*/\s*/\* 0x([0-9a-f]{16}) \*/"
)


def patch(source, destination, cuobjdump="cuobjdump"):
    blob = source.read_bytes()
    # cuobjdump starts nvdisasm and looks for it on PATH only, not beside itself.
    path = os.pathsep.join(filter(None, (os.path.dirname(cuobjdump), os.environ.get("PATH"))))
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(source)], text=True, env={**os.environ, "PATH": path})
    replacements = {}
    for low, high in SASS_ENCODING.findall(sass):
        operand_mode = int(high, 16)
        if operand_mode & (3 << 14):
            raise ValueError("Unexpected MMA operand mode bits")
        prefix = int(low, 16).to_bytes(8, "little")
        original = prefix + operand_mode.to_bytes(8, "little")
        replacements[original] = prefix + (operand_mode | (3 << 14)).to_bytes(8, "little")
    if not replacements:
        raise ValueError("No supported instruction encoding found")

    # The leading bytes carry the opcode. Find their occurrences in the
    # unmodified binary, then verify the full 16-byte instruction before editing.
    patched = bytearray(blob)
    found = set()
    count = 0
    for opcode in {instruction[:2] for instruction in replacements}:
        offset = blob.find(opcode)
        while offset != -1:
            instruction = blob[offset:offset + 16]
            replacement = replacements.get(instruction)
            if replacement is not None:
                patched[offset:offset + 16] = replacement
                found.add(instruction)
                count += 1
            offset = blob.find(opcode, offset + 1)
    if found != replacements.keys():
        raise ValueError("SASS encoding absent from binary; compile the private target with --no-compress")
    destination.write_bytes(patched)
    return {
        "source_sha256": hashlib.sha256(blob).hexdigest(),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
        "instructions": count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()
    print(json.dumps(patch(args.source, args.destination, args.cuobjdump)))
