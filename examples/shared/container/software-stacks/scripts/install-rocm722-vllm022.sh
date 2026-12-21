#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source "${STACK_VERSION_FILE:?}"
: "${PYTORCH_ROCM_ARCH:?Initialize the System on the target GPU node or set rocm_target to its ROCm ISA}"
[[ $PYTORCH_ROCM_ARCH =~ ^gfx[1-9][0-9a-f]{2,4}$ ]] || { echo "Invalid ROCm build target: $PYTORCH_ROCM_ARCH" >&2; exit 1; }
export DEBIAN_FRONTEND=noninteractive LC_ALL=C PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
unset PIP_NO_INDEX VLLM_USE_PRECOMPILED VLLM_USE_PRECOMPILED_RUST
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
export ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm
export PATH="/opt/rocm/llvm/bin:/opt/rocm/bin:$PATH"
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64
receipt=/opt/bpce-build-receipts
mkdir -p "$receipt" /bpce-build/{tmp,source,triton,wheel}
export TMPDIR=/bpce-build/tmp
apt-get -o APT::Update::Error-Mode=any update
apt-get -y --no-install-recommends install ca-certificates gpg
gpg --batch --no-options --dearmor < "$BPCE_BUILD_INPUTS/rocm-archive-key.asc" > /usr/share/keyrings/bpce-rocm.gpg
printf 'deb [arch=amd64 signed-by=/usr/share/keyrings/bpce-rocm.gpg] %s noble main\n' "$ROCM_APT" > /etc/apt/sources.list.d/bpce-rocm.list
printf '%s\n' 'Package: *' 'Pin: origin repo.radeon.com' 'Pin-Priority: 600' > /etc/apt/preferences.d/bpce-rocm
apt-get -o APT::Update::Error-Mode=any update
packages=(python3.12 python3.12-dev python3.12-venv build-essential cmake ninja-build git libnuma-dev
          libsqlite3-dev libfmt-dev libmsgpack-dev libsuitesparse-dev libprotobuf-dev protobuf-compiler
          pkg-config "rocm-hip-sdk=$ROCM_DEB" miopen-hip-dev=3.5.1.70202-86~24.04 rccl-dev amd-smi-lib)
apt-get -s --no-install-recommends install "${packages[@]}" > "$receipt/apt-plan.txt"
if grep -Eq '^Inst (amdgpu-dkms|amdgpu-install|dkms|linux-(image|modules|headers))([ :-]|$)' "$receipt/apt-plan.txt"; then
    echo "Unexpected driver, DKMS or kernel package in the Stack plan" >&2
    exit 1
fi
apt-get -y --no-install-recommends install "${packages[@]}"
printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/bpce-rocm.conf
ldconfig
ldconfig -p | grep -F libroctx64.so.4 > "$receipt/rocm-loader.txt"
# Keep the site-qualified host-tool destination a regular file.
rocminfo=$(readlink -e /usr/bin/rocminfo)
test "$rocminfo" = "$(readlink -e /opt/rocm/bin/rocminfo)"
test -L /usr/bin/rocminfo
update-alternatives --remove-all rocminfo
install -m 0755 "$rocminfo" /usr/bin/rocminfo
cmp "$rocminfo" /usr/bin/rocminfo
sha256sum /usr/bin/rocminfo "$rocminfo" > "$receipt/rocminfo.sha256"
apt-get clean
dpkg-query -W > "$receipt/dpkg.tsv"
tar --extract --gzip --file "$BPCE_BUILD_INPUTS/$VLLM_SOURCE" --directory /bpce-build/source --strip-components=1
tar --extract --gzip --file "$BPCE_BUILD_INPUTS/$TRITON_SOURCE" --directory /bpce-build/triton --strip-components=1
python3.12 -m venv /opt/bpce-stack-python
python=/opt/bpce-stack-python/bin/python
constraints="$(dirname "$STACK_VERSION_FILE")/mi350x-rocm722-vllm022.constraints"
cd /bpce-build/source
"$python" -m pip install --no-cache-dir -c "$constraints" "$BPCE_BUILD_INPUTS/"*.whl -r requirements/rocm.txt -r "$(dirname "$STACK_VERSION_FILE")/mi350x-rocm722-vllm022.build-requirements"
amd_smi_dir=/opt/rocm/share/amd_smi
test -d "$amd_smi_dir"
"$python" -m pip install --no-cache-dir -c "$constraints" "$amd_smi_dir"
export PATH="/opt/bpce-stack-python/bin:$PATH"
export VLLM_TARGET_DEVICE=rocm VLLM_VERSION_OVERRIDE="$VLLM_EXPECTED"
printf '%s\n' "$PYTORCH_ROCM_ARCH" > "$receipt/rocm-target"
export TRITON_KERNELS_SRC_DIR=/bpce-build/triton/python/triton_kernels/triton_kernels
export MAX_JOBS=8
env -u LD_LIBRARY_PATH "$python" -c 'import torch; assert torch.version.hip.startswith("7.2"), torch.version.hip; print(torch.__version__, torch.version.hip)'
"$python" setup.py bdist_wheel --dist-dir /bpce-build/wheel
sha256sum /bpce-build/wheel/vllm-*.whl > "$receipt/vllm-wheel.sha256"
"$python" -m pip install --no-cache-dir -c "$constraints" /bpce-build/wheel/vllm-*.whl
"$python" -m pip check
"$python" -m pip freeze > "$receipt/pip-freeze.txt"
printf '%s\n' "$VLLM_COMMIT" "$TRITON_COMMIT" > "$receipt/source-commits.txt"
rm -rf /bpce-build/{inputs,tmp,source,triton,wheel} /var/lib/apt/lists/*
