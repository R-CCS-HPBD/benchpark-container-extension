# SPDX-License-Identifier: Apache-2.0
"""One GPU on Linux with a local Apptainer installation."""
import hashlib
from pathlib import Path
import platform
import re
import sys

from benchpark.directives import variant
from benchpark.system import System


class LocalGpu(System):
    variant("gpu_passthrough", default="nvidia", values=("nvidia", "amd"), description="GPU family")
    variant("rocm_target", default="none", description="AMD compute target, e.g. gfx950")
    variant("image_cache", default="auto", description="Shared local cache directory")
    variant("runtime_executable", default="apptainer", description="Apptainer executable")
    variant("apptainer_config", default="none", description="Optional approved Apptainer configuration file")
    variant("config_sha256", default="none", description="Expected digest of the approved configuration")
    id_to_resources = {"default": {"sys_cores_per_node": 1, "scheduler": "mpi"}}

    def __init__(self, spec):
        super().__init__(spec)
        self.sys_cores_per_node = 1
        self.scheduler = "mpi"
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise ValueError("Local GPU examples require Linux x86_64")
        gpu = spec.variants["gpu_passthrough"][0]
        execution = {"worker_python": sys.executable, "gpu": gpu}
        cache = spec.variants["image_cache"][0]
        if cache != "auto":
            execution["image_cache"] = str(Path(cache).expanduser().resolve())
        rootfs = {"mode": "disposable", "driver": "tmpfs"}
        config = spec.variants["apptainer_config"][0]
        expected = spec.variants["config_sha256"][0]
        local = self.resource_location / "apptainer.conf"
        if config == expected == "none" and local.exists():
            config = str(local.absolute())
            expected = "0590721a12e4be63345d693691ed5371c12d95a72c8b531dde0f4e1f24bb91e3"
        if config != "none" or expected != "none":
            path = Path(config)
            if (not path.is_absolute() or path.is_symlink() or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
                raise ValueError("Provide the approved absolute apptainer_config and matching config_sha256")
            rootfs["apptainer_config"] = {"path": str(path.resolve(strict=True)), "sha256": expected}
        runtime = {"executable": spec.variants["runtime_executable"][0],
                   "backend_options": {"rootfs": rootfs}}
        self.extension_settings = {"container": {
            "schema_version": 3, "platform": "linux/amd64", "default_runtime": "apptainer",
            "runtimes": {"apptainer": runtime},
            "execution": execution, "artifact_roots": {},
        }}

        target = spec.variants["rocm_target"][0]
        if gpu == "amd":
            # Match the explicit ISA syntax used by ROCm Stack build and validation.
            if not re.fullmatch(r"gfx[1-9][0-9a-f]{2,4}", target):
                raise ValueError("Specify rocm_target for the AMD compute device")
            self.extension_settings["container"]["build_environment"] = {"PYTORCH_ROCM_ARCH": target}
        elif target != "none":
            raise ValueError("rocm_target requires gpu_passthrough=amd")

    def enforce(self, attr):
        # Container GPU capability is selected by this concrete System spec,
        # not by the launcher. Reuse Benchpark's standard cuda/rocm experiment
        # requirements while validating against the container passthrough policy.
        if attr in ('cuda', 'rocm'):
            expected = {'cuda': 'nvidia', 'rocm': 'amd'}[attr]
            actual = self.extension_settings['container']['execution']['gpu']
            if actual != expected:
                raise AttributeError(
                    f'{self.spec.name} with gpu_passthrough={actual} does not provide "{attr}"'
                )
            return
        return super().enforce(attr)

    def compute_software_section(self):
        return {"software": {"packages": {}}}
