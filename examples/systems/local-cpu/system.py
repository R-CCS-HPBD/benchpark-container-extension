# SPDX-License-Identifier: Apache-2.0
"""One CPU process on Linux with a local Apptainer installation."""
import hashlib
from pathlib import Path
import platform
import sys

from benchpark.directives import variant
from benchpark.system import System


class LocalCpu(System):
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
            raise ValueError("These CPU examples require Linux x86_64")
        execution = {"worker_python": sys.executable, "gpu": "none"}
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

    def compute_software_section(self):
        return {"software": {"packages": {}}}
