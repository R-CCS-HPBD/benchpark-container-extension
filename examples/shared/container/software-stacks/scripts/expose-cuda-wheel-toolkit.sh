#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
py=/opt/bpce-stack-python/bin/python
"$py" - <<'PYTHON'
from importlib.metadata import distribution
from pathlib import Path

dist = distribution("nvidia-cuda-nvcc")
compiler, = (Path(dist.locate_file(f)).resolve(strict=True) for f in dist.files
             if f.parts[-2:] == ("bin", "nvcc"))
root = compiler.parent.parent
if not (root / "include/cuda_runtime.h").is_file():
    raise SystemExit(f"Incomplete CUDA toolkit at {root}")
runtime = distribution("nvidia-cuda-runtime")
soname = "libcudart.so." + runtime.version.split(".")[0]
library, = (Path(runtime.locate_file(f)).resolve(strict=True) for f in runtime.files
            if f.name == soname)
lib = root / "lib"
if library.parent != lib or not (lib / "libcudadevrt.a").is_file():
    raise SystemExit(f"CUDA compiler and runtime libraries have different roots: {library}, {root}")
# nvcc and dependent build systems link against the standard Toolkit layout.
for link, target in ((root / "lib64", lib), (lib / "libcudart.so", library)):
    if link.exists() or link.is_symlink():
        if link.resolve(strict=True) != target:
            raise SystemExit(f"Conflicting CUDA linker entry: {link}")
    else:
        link.symlink_to(target.name, target_is_directory=target.is_dir())
alias = Path("/usr/local/cuda")
if alias.exists() or alias.is_symlink():
    if alias.resolve(strict=True) != root:
        raise SystemExit(f"Conflicting CUDA installation: {alias} and {root}")
else:
    alias.symlink_to(root, target_is_directory=True)
PYTHON
envfile=${APPTAINER_ENVIRONMENT:-${SINGULARITY_ENVIRONMENT:-}}
: "${envfile:?SIF builder did not provide its runtime environment file}"
printf '%s\n' 'export CUDA_HOME=/usr/local/cuda' 'export PATH="/opt/bpce-stack-python/bin:$CUDA_HOME/bin:$PATH"' 'export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"' >> "$envfile"
