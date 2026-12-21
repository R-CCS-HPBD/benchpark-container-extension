#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
exec /opt/bpce-stack-python/bin/python - <<'PYTHON'
import ctypes
import json
import os
from importlib.metadata import distribution
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import sys

dist = distribution("nvidia-cuda-nvcc")
expected, = (Path(dist.locate_file(f)).resolve(strict=True) for f in dist.files
             if f.parts[-2:] == ("bin", "nvcc"))
found = shutil.which("nvcc")
home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
root = Path(home) if home else (Path(found).parent.parent if found else Path("/usr/local/cuda"))
if not found or Path(found).resolve() != expected or (root / "bin/nvcc").resolve() != expected:
    raise SystemExit(f"CUDA discovery mismatch: PATH found {found}, toolkit root {root}, expected {expected}")
version = subprocess.check_output([found, "--version"], text=True)
match = re.search(r"\bV([0-9.]+)\b", version)
if not match or match[1] != dist.version:
    raise SystemExit(f"Compiler version differs from {dist.version}: {version}")
ninja = shutil.which("ninja")
stack_ninja = Path(sys.executable).parent / "ninja"
if not ninja or Path(ninja).resolve() != stack_ninja.resolve(strict=True):
    raise SystemExit(f"JIT discovery mismatch: PATH found {ninja!r}, expected {stack_ninja}")
ninja_dist = distribution("ninja")
ninja_version = subprocess.check_output([ninja, "--version"], text=True).strip()
if ninja_version.split(".git.", 1)[0] != ninja_dist.version:
    raise SystemExit(f"Ninja binary reports {ninja_version}, distribution is {ninja_dist.version}")
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "probe.cu").write_text(
        '#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n'
        '__global__ void probe(int *p) { *p = 1; }\n'
        'extern "C" int header_version() { return CUDART_VERSION; }\n'
    )
    (work / "build.ninja").write_text(
        "rule compile_and_link\n"
        "  command = nvcc --shared --cudart=shared -Xcompiler=-fPIC $in -o $out\n"
        "build probe.so: compile_and_link probe.cu\n"
    )
    subprocess.run([ninja, "-v", "probe.so"], cwd=work, check=True)
    result = ctypes.CDLL(str(work / "probe.so")).header_version()
    major, minor = map(int, dist.version.split(".")[:2])
    if result != major * 1000 + minor * 10:
        raise SystemExit(f"Loaded CUDA header version {result} differs from compiler {dist.version}")
print(json.dumps({"compiler": str(expected), "version": dist.version, "cuda_home": str(root),
                  "ninja": ninja, "ninja_version": ninja_version, "loaded_cuda_header": result}))
PYTHON
