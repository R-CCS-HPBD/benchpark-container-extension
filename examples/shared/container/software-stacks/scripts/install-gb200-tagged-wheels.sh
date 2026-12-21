#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
exec python3 - "$0" <<'PYTHON'
import base64
import copy
import csv
import hashlib
import io
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

inputs = Path(os.environ["BPCE_BUILD_INPUTS"])
install = Path(sys.argv[1]).with_name("install-resolved-wheels.sh")
name = "nvidia_cusparselt_cu13-0.8.0-py3-none-manylinux2014_aarch64.whl"
source = inputs / name
if not source.exists():
    os.execl("/bin/sh", "sh", str(install))

# The official SBSA binary is AArch64. Its internal tag disagrees with its
# published filename. Only adapt this exact upstream archive for this stack.
with source.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if platform.machine() != "aarch64" or digest != "400c6ed1cf6780fc6efedd64ec9f1345871767e6a1a0a552a1ea0578117ea77c":
    sys.exit("Unexpected cuSPARSELt input for the GB200 stack")
info = "nvidia_cusparselt_cu13-0.8.0.dist-info/"
wheel = info + "WHEEL"
record = info + "RECORD"
with tempfile.TemporaryDirectory() as directory:
    stage = Path(directory)
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(stage / name, "x") as derived:
        with original.open("nvidia/cusparselt/lib/libcusparseLt.so.0") as lib:
            elf = lib.read(20)
        if elf[:6] != b"\x7fELF\x02\x01" or int.from_bytes(elf[18:20], "little") != 183:
            sys.exit("Expected a 64-bit AArch64 ELF library")
        metadata = original.read(wheel)
        tag = b"Tag: py3-none-manylinux2014_sbsa\n"
        if [line for line in metadata.splitlines(True) if line.startswith(b"Tag:")] != [tag]:
            sys.exit("Unexpected cuSPARSELt platform metadata")
        metadata = metadata.replace(tag, b"Tag: py3-none-manylinux2014_aarch64\n")
        rows = list(csv.reader(io.StringIO(original.read(record).decode())))
        wheel_row, = [row for row in rows if row[0] == wheel]
        wheel_hash = base64.urlsafe_b64encode(hashlib.sha256(metadata).digest()).rstrip(b"=").decode()
        wheel_row[1:] = ["sha256=" + wheel_hash, str(len(metadata))]
        updated = io.StringIO(newline="")
        csv.writer(updated, lineterminator="\n").writerows(rows)
        for entry in original.infolist():
            descriptor = copy.copy(entry)
            if entry.filename in (wheel, record):
                derived.writestr(descriptor, metadata if entry.filename == wheel else updated.getvalue().encode())
            else:
                with original.open(entry) as src, derived.open(descriptor, "w") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
    for path in inputs.glob("*.whl"):
        if path.name != name:
            (stage / path.name).symlink_to(path.resolve(strict=True))
    print("GB200 cuSPARSELt 0.8.0: verified upstream SHA-256 and AArch64 ELF, normalized SBSA tag", flush=True)
    subprocess.run(["/bin/sh", str(install)], env={**os.environ, "BPCE_BUILD_INPUTS": str(stage)}, check=True)
PYTHON
