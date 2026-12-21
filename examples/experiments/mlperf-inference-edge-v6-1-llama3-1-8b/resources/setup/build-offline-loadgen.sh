#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
py=/opt/bpce-stack-python/bin/python
base="$BPCE_BUILD_INPUTS/mlcommons_loadgen-6.0.17.tar.gz"
# Stage 2 is private. Keep source/build paths stable across independent builds.
work=/bpce-build/loadgen-build
mkdir "$work"
"$py" - "$base" "$work" <<'PYTHON'
import sys
import tarfile
with tarfile.open(sys.argv[1]) as source:
    source.extractall(sys.argv[2], filter="data")
PYTHON
src="$work/mlcommons_loadgen-6.0.17"
patch --batch --fuzz=0 -d "$src" -p1 < "$BPCE_BUILD_CONTEXT/resources/setup/loadgen-source-date.patch"
"$py" -m venv "$work/build-env"
buildpy="$work/build-env/bin/python"
"$buildpy" -m pip --isolated install --no-index --find-links "$BPCE_BUILD_INPUTS" setuptools==80.10.2 wheel==0.45.1 pybind11==2.11.1
export SOURCE_DATE_EPOCH=1784914675 TZ=UTC LC_ALL=C PYTHONHASHSEED=0
export CFLAGS="-g0 -ffile-prefix-map=$work=/usr/src/loadgen"
export CXXFLAGS="$CFLAGS"
out="$work/wheels"
receipt=/opt/bpce-build-artifacts/loadgen
mkdir -p "$out" "$receipt"
# Local wheel paths from pip freeze are not usable in a different container.
"$py" -m pip list --format=freeze > "$receipt/stack.requirements.txt"
echo "BEGIN stack.requirements.txt"
cat "$receipt/stack.requirements.txt"
echo "END stack.requirements.txt"
"$buildpy" -VV
"$buildpy" -m pip list --format=freeze > "$receipt/build.requirements.txt"
echo "BEGIN build.requirements.txt"
cat "$receipt/build.requirements.txt"
echo "END build.requirements.txt"
c++ --version
printf 'SOURCE_DATE_EPOCH=%s CFLAGS=%s CXXFLAGS=%s\n' "$SOURCE_DATE_EPOCH" "$CFLAGS" "$CXXFLAGS"
sha256sum "$base" "$BPCE_BUILD_CONTEXT/resources/setup/loadgen-source-date.patch"
"$buildpy" -m pip --isolated wheel --no-cache-dir --verbose --no-index --no-build-isolation --no-deps --wheel-dir "$out" "$src"
set -- "$out"/mlcommons_loadgen-*.whl
test "$#" -eq 1 && test -f "$1"
(cd "$out" && sha256sum ./*.whl) > "$receipt/generated-wheel.sha256"
cat "$receipt/generated-wheel.sha256"
"$py" -m pip --isolated install --no-index --find-links "$BPCE_BUILD_INPUTS" -r "$BPCE_BUILD_CONTEXT/resources/container/recipes/offline-source.lock.txt"
"$py" -m pip --isolated install --no-index "$1"
"$py" -m pip check
"$py" -c 'import importlib.metadata as m, mlperf_loadgen; assert m.version("mlcommons-loadgen") == "6.0.17"; print(mlperf_loadgen.__file__)'
"$py" -m pip list --format=freeze > "$receipt/benchmark.requirements.txt"
echo "BEGIN benchmark.requirements.txt"
cat "$receipt/benchmark.requirements.txt"
echo "END benchmark.requirements.txt"
# Created exclusively above by mkdir; all accepted receipts live outside it.
rm -r -- "$work"
