#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
exec /opt/bpce-stack-python/bin/python - "$1" <<'PYTHON'
import importlib.metadata as dist
import json
import sys
from packaging.specifiers import SpecifierSet

for name, selected in json.loads(sys.argv[1]).items():
    distribution = {"cuda": "cuda-toolkit", "pytorch": "torch"}.get(name, name)
    version = dist.version(distribution)
    constraint = selected if selected.startswith(("<", ">", "=", "~", "!")) else "==" + selected
    if version not in SpecifierSet(constraint):
        sys.exit(f"{name}: installed {version}, requested {selected}")
    print(f"{name}=={version}")
    if name == "cuda":
        import torch
        if torch.version.cuda != ".".join(version.split(".")[:2]):
            sys.exit(f"PyTorch was built for CUDA {torch.version.cuda}, toolkit {version}")
import subprocess
print(json.dumps({"python_packages": sorted(subprocess.check_output(
    [sys.executable, "-m", "pip", "freeze", "--all"], text=True).splitlines()),
    "deb_packages": sorted(subprocess.check_output(
    ["dpkg-query", "-W", "-f=" + r"${binary:Package}=${Version} ${Architecture}\n"], text=True).splitlines())},
    sort_keys=True))
PYTHON
