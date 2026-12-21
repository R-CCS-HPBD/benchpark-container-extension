#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source "${1:?fixed versions file required}"
export ROCM_HOME=/opt/rocm
export PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_EXPECTED TORCH_EXPECTED TRITON_EXPECTED AITER_EXPECTED
test -x /usr/bin/rocminfo
test ! -L /usr/bin/rocminfo
cmp /usr/bin/rocminfo /opt/rocm/bin/rocminfo
python=/opt/bpce-stack-python/bin/python
scratch=$(mktemp -d "${TMPDIR:?}/mi350x-stack-check.XXXXXX")
cd "$scratch"
"$python" -m pip check
env -u LD_LIBRARY_PATH "$python" - <<'PY'
import importlib.metadata as metadata
import os
import pathlib
import sys
import sysconfig
import tensorizer
import torch
import triton
import vllm

assert sys.version_info[:2] == (3, 12), sys.version
assert sysconfig.get_config_var("SOABI") == "cpython-312-x86_64-linux-gnu"
assert (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file()
for pkg, key in (("vllm", "VLLM_EXPECTED"), ("torch", "TORCH_EXPECTED"),
                 ("triton", "TRITON_EXPECTED"), ("amd-aiter", "AITER_EXPECTED")):
    version = metadata.version(pkg)
    assert version == os.environ[key], (pkg,version,os.environ[key])
    print(pkg, version)
assert torch.version.hip.startswith("7.2"), torch.version.hip
assert any(entry.name == "vllm" for entry in metadata.distribution("vllm").entry_points)
print("HIP", torch.version.hip)
PY
cat > bpce_probe.c <<'C'
#include <Python.h>
static PyObject *answer(PyObject *self, PyObject *args) { return PyLong_FromLong(42); }
static PyMethodDef methods[] = {{"answer", answer, METH_NOARGS, NULL}, {NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "bpce_probe", NULL, -1, methods};
PyMODINIT_FUNC PyInit_bpce_probe(void) { return PyModule_Create(&module); }
C
include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
cc -shared -fPIC -I"$include" bpce_probe.c -o "bpce_probe$suffix"
"$python" -c 'import bpce_probe; assert bpce_probe.answer() == 42; print("Python C extension: 42")'
printf '%s\n' '#include <hip/hip_runtime.h>' '__global__ void probe(int* out) { out[0] = 42; }' > probe.hip
read -r target < /opt/bpce-build-receipts/rocm-target
[[ $target =~ ^gfx[1-9][0-9a-f]{2,4}$ ]]
hipcc --offload-arch="$target" -c probe.hip -o probe.o
printf 'Verified HIP compilation for %s\n' "$target"
test -s probe.o
vllm=$("$python" -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).parent)')
torch_lib=$("$python" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
compgen -G "$vllm/_C*.so" > libs.txt
while IFS= read -r elf; do
    readelf -h "$elf"
    ldd "$elf" | tee -a linked.txt
done < libs.txt
if grep -q 'not found' linked.txt; then
    echo 'Unresolved vLLM shared-library dependencies' >&2
    exit 1
fi
printf '%s\n' SOFTWARE_STACK_CHECK_OK
