#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
exec python3 - "$0" <<'PYTHON'
import json
import os
from pathlib import Path
import platform
import re
import sys

scripts = Path(sys.argv[1]).parent
lock = json.loads((scripts.parent / "locks/python312-amd64-cuda-vllm.json").read_text())
if json.loads(os.environ["STACK_COMPONENTS"]) != lock["components"]:
    # Explicitly different versions are a new exploratory configuration.
    os.execl("/bin/sh", "sh", str(scripts / "resolve-pip-wheels.sh"))
if platform.machine() != lock["architecture"] or list(sys.version_info[:2]) != lock["python"]:
    raise SystemExit("Pinned CUDA distribution set is incompatible with target Python/platform")
# Replay the named environment. The platform receipt identifies the bytes for each pin.
def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()

receipt = lock["distributions"]
available = {normalize(item["name"]): item for item in receipt}
if len(available) != len(receipt):
    raise SystemExit("Duplicate distribution in the platform receipt")
frozen = []
requirements = scripts.parent / "locks/python312-amd64-cuda-vllm.requirements.txt"
for line in requirements.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    match = re.fullmatch(r"([a-zA-Z0-9][a-zA-Z0-9._-]*)[ \t]*==[ \t]*([a-zA-Z0-9][a-zA-Z0-9.!+_-]*)", line)
    if not match:
        raise SystemExit(f"Expected a complete name==version pin: {line}")
    name, version = match.groups()
    item = available.pop(normalize(name), None)
    if item is None or item["version"] != version:
        raise SystemExit(f"Platform receipt does not match requirement {line}")
    frozen.append(item)
if available:
    raise SystemExit("Platform receipt has unpinned packages: " + ", ".join(sorted(available)))
print(json.dumps(frozen))
PYTHON
