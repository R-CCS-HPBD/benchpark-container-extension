#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
exec python3 - "$0" <<'PYTHON'
import json
import os
from pathlib import Path
import platform
import sys

scripts = Path(sys.argv[1]).parent
lock = json.loads((scripts.parent / "locks/python312-arm64-cuda-vllm.json").read_text())
if platform.machine() != lock["architecture"] or list(sys.version_info[:2]) != lock["python"]:
    raise SystemExit("Incompatible CPU or Python ABI for the arm64 CUDA lock")
if json.loads(os.environ["STACK_COMPONENTS"]) != lock["components"]:
    os.execl("/bin/sh", "sh", str(scripts / "resolve-pip-wheels.sh"))
print(json.dumps(lock["distributions"]))
PYTHON
